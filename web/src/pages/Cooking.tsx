import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useParams } from "react-router";
import { Badge, Card, ErrorText, Loading, Row } from "../components/ui";
import { api, type CookingDay, type CookingPhoto } from "../lib/api";
import { clockSeconds, dateLabel, dayToIso } from "../lib/format";

type DayData = { day: string; photos: CookingPhoto[]; labels: string[] };

const LABEL_TONE: Record<string, "good" | "warm" | "heat" | "signal"> = {
  ok: "good",
  smoke: "warm",
  burnt: "heat",
  boiling_over: "signal",
};

export default function Cooking() {
  const { day } = useParams();
  return day ? <DayView day={day} /> : <DayList />;
}

function DayList() {
  const { t } = useTranslation();
  const q = useQuery({ queryKey: ["cooking"], queryFn: () => api<{ days: CookingDay[] }>("/api/cooking") });
  if (q.isPending) return <Loading />;
  if (q.isError) return <ErrorText error={q.error} />;
  return (
    <div className="space-y-4">
      <p className="text-sm text-muted">{t("cooking.intro")}</p>
      {!q.data.days.length && <p className="text-sm text-muted">{t("cooking.noDays")}</p>}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {q.data.days.map((d) => (
          <Link key={d.day} to={`/cooking/${d.day}`}
            className="rounded-xl border border-line bg-panel p-4 hover:border-signal">
            <div className="font-display text-lg font-semibold">{dateLabel(dayToIso(d.day))}</div>
            <div className="mt-1 flex gap-2 text-sm">
              <Badge>{t("cooking.photos", { count: d.count })}</Badge>
              <Badge tone={d.labeled ? "good" : "muted"}>{t("cooking.labeled", { count: d.labeled })}</Badge>
            </div>
          </Link>
        ))}
      </div>
    </div>
  );
}

function DayView({ day }: { day: string }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["cooking", day], queryFn: () => api<DayData>(`/api/cooking/${day}`) });
  const [onlyUnlabeled, setOnlyUnlabeled] = useState(false);
  const [open, setOpen] = useState<string | null>(null);

  const photos = useMemo(
    () => (q.data?.photos ?? []).filter((p) => !onlyUnlabeled || !p.label),
    [q.data, onlyUnlabeled],
  );

  const label = useMutation({
    mutationFn: ({ file, value }: { file: string; value: string | null }) =>
      api(`/api/cooking/${day}/${file}/label`, { method: "PUT", body: JSON.stringify({ label: value }) }),
    onSuccess: (_, { file, value }) => {
      qc.setQueryData<DayData>(["cooking", day], (old) =>
        old && { ...old, photos: old.photos.map((p) => (p.file === file ? { ...p, label: value } : p)) });
      void qc.invalidateQueries({ queryKey: ["cooking"], exact: true });
    },
  });

  if (q.isPending) return <Loading />;
  if (q.isError) return <ErrorText error={q.error} />;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <Link to="/cooking" className="flex items-center gap-1 text-sm text-muted hover:text-ink">
          <ChevronLeft className="size-4" />{t("cooking.back")}
        </Link>
        <h1 className="font-display text-lg font-semibold">{dateLabel(dayToIso(day))}</h1>
        <label className="ml-auto flex items-center gap-2 text-sm text-muted">
          <input type="checkbox" checked={onlyUnlabeled} onChange={(e) => setOnlyUnlabeled(e.target.checked)} />
          {t("cooking.onlyUnlabeled")}
        </label>
      </div>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
        {photos.map((p) => (
          <button key={p.file} onClick={() => setOpen(p.file)}
            className="group relative overflow-hidden rounded-lg border border-line bg-raised text-left">
            <img src={`/api/cooking/${day}/${p.file}?w=360`} loading="lazy" alt={p.file}
              className="aspect-[9/10] w-full object-cover transition group-hover:opacity-80" />
            <div className="absolute inset-x-0 bottom-0 flex items-center justify-between bg-page/80 px-2 py-1 text-xs">
              <span>{clockSeconds(p.time)}</span>
              {p.label && <Badge tone={LABEL_TONE[p.label]}>{t(`cooking.label.${p.label}`)}</Badge>}
            </div>
          </button>
        ))}
      </div>
      {open && (
        <Viewer day={day} photos={photos} file={open} labels={q.data.labels} onClose={() => setOpen(null)}
          onMove={setOpen} onLabel={(file, value) => label.mutate({ file, value })} />
      )}
    </div>
  );
}

function Viewer({ day, photos, file, labels, onClose, onMove, onLabel }: {
  day: string;
  photos: CookingPhoto[];
  file: string;
  labels: string[];
  onClose: () => void;
  onMove: (file: string) => void;
  onLabel: (file: string, value: string | null) => void;
}) {
  const { t } = useTranslation();
  const index = photos.findIndex((p) => p.file === file);
  const photo = photos[index];
  const step = useCallback((d: number) => {
    const next = photos[index + d];
    if (next) onMove(next.file);
  }, [photos, index, onMove]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowRight") step(1);
      else if (e.key === "ArrowLeft") step(-1);
      else if (e.key === "0") onLabel(file, null);
      else if (/^[1-9]$/.test(e.key) && labels[Number(e.key) - 1]) {
        onLabel(file, labels[Number(e.key) - 1]);
        step(1);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [file, labels, onClose, onLabel, step]);

  if (!photo) return null;
  const levels = Object.entries(photo.hob_levels ?? {}).map(([k, v]) => `${k.slice(-1)}: ${v ?? "–"}`).join(" · ");
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-page/90 p-4" onClick={onClose}>
      <div className="grid max-h-full w-full max-w-5xl gap-4 overflow-auto rounded-xl border border-line bg-panel p-4 md:grid-cols-[minmax(0,1fr)_16rem]"
        onClick={(e) => e.stopPropagation()}>
        <div className="relative">
          <img src={`/api/cooking/${day}/${photo.file}`} alt={photo.file} className="w-full rounded-lg" />
          <button onClick={() => step(-1)} disabled={index <= 0} aria-label="previous"
            className="absolute left-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronLeft /></button>
          <button onClick={() => step(1)} disabled={index >= photos.length - 1} aria-label="next"
            className="absolute right-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronRight /></button>
        </div>
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <span className="font-display text-lg font-semibold">{clockSeconds(photo.time)}</span>
            <button onClick={onClose} aria-label="close" className="text-muted hover:text-ink"><X /></button>
          </div>
          <Card title={t("cooking.settings")}>
            <Row label={t("status.hob")}>{photo.hob_on ? levels : t("common.off")}</Row>
            <Row label={t("status.oven")}>
              {photo.oven_on ? `${photo.oven_temp ?? "–"} · ${photo.oven_mode ? t(`ovenMode.${photo.oven_mode}`) : "–"}` : t("common.off")}
            </Row>
            <Row label={t("status.person")}>{photo.person ? t("common.yes") : t("common.no")}</Row>
          </Card>
          <div className="space-y-2">
            {labels.map((l, i) => (
              <button key={l} onClick={() => onLabel(photo.file, l)}
                className={clsx("flex w-full items-center justify-between rounded-lg border px-3 py-2 text-sm",
                  photo.label === l ? "border-signal bg-signal/15" : "border-line hover:border-muted")}>
                <span>{t(`cooking.label.${l}`)}</span>
                <kbd className="text-xs text-faint">{i + 1}</kbd>
              </button>
            ))}
            {photo.label && (
              <button onClick={() => onLabel(photo.file, null)} className="w-full text-sm text-muted hover:text-ink">
                {t("cooking.clear")} <kbd className="text-xs text-faint">0</kbd>
              </button>
            )}
          </div>
          <p className="text-xs text-faint">{t("cooking.keys")}</p>
        </div>
      </div>
    </div>
  );
}
