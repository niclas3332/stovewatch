import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Badge, Card, ErrorText, Loading, OnOff, Row } from "../components/ui";
import { api, type PlateName, type Status } from "../lib/api";
import { clock, clockSeconds, duration } from "../lib/format";
import { useStove } from "../lib/stove";
import { Ceran, KnobPanel } from "../components/Stove";

function useTick(ms: number) {
  const [n, setN] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setN((x) => x + 1), ms);
    return () => window.clearInterval(id);
  }, [ms]);
  return n;
}

export default function StatusPage() {
  const { t } = useTranslation();
  const q = useQuery({ queryKey: ["status"], queryFn: () => api<Status>("/api/status"), refetchInterval: 3000 });
  const tick = useTick(5000); // new photo every 5 s

  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <Card title={t("status.photo")} right={q.data && <span className="text-xs text-muted">{t("status.photoTaken", { time: clockSeconds(q.data.time) })}</span>}>
        <img src={`/api/photo?t=${tick}`} alt={t("status.photo")} className="w-full rounded-lg bg-raised" />
      </Card>
      <div className="space-y-4">
        {q.isPending && <Loading />}
        {q.isError && <ErrorText error={q.error} />}
        {q.data && <Details s={q.data} />}
      </div>
    </div>
  );
}

function Details({ s }: { s: Status }) {
  const { t } = useTranslation();
  const stove = useStove().data;
  const hob = s.hob;
  const oven = s.oven;
  const levels: Partial<Record<PlateName, string | null>> = {};
  for (const [knob, plate] of Object.entries(stove?.plates ?? {})) levels[plate] = hob?.levels?.[knob] ?? null;
  const tempLabel = (v: string | null) => (v == null ? t("common.none") : v === "max" || v === "0" ? v : `${v} °C`);
  const line = (part: "hob" | "oven", p: Status["hob"] | Status["oven"]) => (
    <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5 py-1 text-sm">
      <span className="flex items-center gap-2">
        <span className="font-medium">{t(`status.${part}`)}</span>
        <OnOff value={p?.on} />
      </span>
      <span className="text-right">
        {p?.on && p.since && (
          <span className="text-warm">{t("common.since", { time: clock(p.since) })} · {t("common.running", { duration: duration(p.minutes) })}</span>
        )}
        {part === "oven" && p?.on && oven?.temp && <span className="ml-2 text-muted">{tempLabel(oven.temp)}</span>}
        {p?.held && p.last_seen && <span className="block text-xs text-muted">{t("status.held", { time: clock(p.last_seen) })}</span>}
      </span>
    </div>
  );
  return (
    <>
      <Card title={t("status.stove")}>
        <div className="space-y-2">
          <Ceran levels={levels} />
          <KnobPanel stove={stove} levels={hob?.levels ?? {}} ovenTemp={oven?.temp} ovenMode={oven?.mode} />
        </div>
        <div className="mt-3 divide-y divide-line">
          {line("hob", hob)}
          {line("oven", oven)}
        </div>
      </Card>
      <Card title={t("status.camera")}>
        {s.camera_offline && <p className="mb-2 text-sm text-heat">{t("status.offline")}</p>}
        <Row label={t("status.lastCheck")}>{clockSeconds(s.time)}</Row>
        <Row label={t("status.cameraState")}>{t(`camera.${s.camera ?? "unknown"}`)}</Row>
        <Row label={t("status.pictureMode")}>{s.mode ? t(`picture.${s.mode}`) : t("common.none")}</Row>
        <Row label={t("status.person")}>{s.person == null ? t("common.unknown") : s.person ? t("common.yes") : t("common.no")}</Row>
        <Row label={t("status.fast")}>{s.fast ? t("common.on") : t("common.off")}</Row>
        {s.issues?.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1">
            {s.issues.map((i) => <Badge key={i} tone="warm">{t(`issue.${i}`, { defaultValue: i })}</Badge>)}
          </div>
        )}
      </Card>
    </>
  );
}
