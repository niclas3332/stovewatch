import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Badge, Card, ErrorText, Loading, OnOff, Row } from "../components/ui";
import { api, type Status } from "../lib/api";
import { clock, clockSeconds, duration } from "../lib/format";
import { capitalize, knobOf, PLATE_GRID, useStove } from "../lib/stove";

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
  const tempLabel = (v: string | null) => (v == null ? t("common.none") : v === "max" || v === "0" ? v : `${v} °C`);
  return (
    <>
      <Card title={t("status.hob")} right={<OnOff value={hob?.on} />}>
        {hob?.on && hob.since && (
          <p className="mb-2 text-sm text-warm">{t("common.since", { time: clock(hob.since) })} · {t("common.running", { duration: duration(hob.minutes) })}</p>
        )}
        {hob?.held && hob.last_seen && <p className="mb-2 text-xs text-muted">{t("status.held", { time: clock(hob.last_seen) })}</p>}
        <Row label={t("status.highest")}>
          <span className="font-display text-2xl font-semibold">{hob?.level ?? t("common.none")}</span>
        </Row>
        {/* the plates as they sit on the hob: back row on top */}
        <div className="mt-2 grid grid-cols-2 gap-2 rounded-lg bg-[#0a0b0d] p-2">
          {PLATE_GRID.flat().map((plate) => {
            const k = knobOf(stove, plate);
            const level = k ? hob?.levels?.[k] : undefined;
            return (
              <div key={plate} className={clsx("rounded-lg p-2 text-center", Number(level) > 0 ? "bg-heat/15 ring-1 ring-heat/40" : "bg-raised")}>
                <div className="text-xs text-muted">{capitalize(t(`plate.${plate}`))}</div>
                <div className={clsx("font-display text-xl font-semibold", Number(level) > 0 && "text-heat")}>{level ?? "–"}</div>
                {k && hob?.level_since?.[k] && <div className="text-[11px] text-faint">{clock(hob.level_since[k])}</div>}
              </div>
            );
          })}
        </div>
      </Card>
      <Card title={t("status.oven")} right={<OnOff value={oven?.on} />}>
        {oven?.on && oven.since && (
          <p className="mb-2 text-sm text-warm">{t("common.since", { time: clock(oven.since) })} · {t("common.running", { duration: duration(oven.minutes) })}</p>
        )}
        {oven?.held && oven.last_seen && <p className="mb-2 text-xs text-muted">{t("status.held", { time: clock(oven.last_seen) })}</p>}
        <Row label={t("status.temperature")}>{tempLabel(oven?.temp ?? null)}</Row>
        <Row label={t("status.mode")}>{oven?.mode ? t(`ovenMode.${oven.mode}`) : t("common.none")}</Row>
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
