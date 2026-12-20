import { useQuery } from "@tanstack/react-query";
import { X } from "lucide-react";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Badge, Card, ErrorText, Loading } from "../components/ui";
import { api, type History as HistoryData, type HistoryEvent } from "../lib/api";
import { clock, dateLabel, duration } from "../lib/format";

export function useEventText() {
  const { t } = useTranslation();
  const mode = (v?: string) => (v ? t(`ovenMode.${v}`, { defaultValue: v }) : "–");
  return (e: HistoryEvent) => {
    switch (e.event) {
      case "hob_off":
      case "oven_off":
        return t(`history.event.${e.event}`, { duration: duration(e.minutes) });
      case "level":
        return t("history.event.level", { n: e.knob?.slice(-1), from: e.from, to: e.to });
      case "oven_temp":
        return t("history.event.oven_temp", { from: e.from, to: e.to });
      case "oven_mode":
        return t("history.event.oven_mode", { from: mode(e.from), to: mode(e.to) });
      default:
        return t(`history.event.${e.event}`, { defaultValue: e.event });
    }
  };
}

const frameUrl = (file: string, opts: { w?: number; panel?: boolean } = {}) => {
  const q = new URLSearchParams();
  if (opts.w) q.set("w", String(opts.w));
  if (opts.panel) q.set("panel", "1");
  return `/api/frames/${file.slice(0, 8)}/${file}${q.size ? `?${q}` : ""}`;
};

/** Small picture of the control panel (knobs + lamps with the detection drawn in) for one event. */
function PhotoThumb({ file, onOpen }: { file?: string | null; onOpen: (file: string) => void }) {
  const { t } = useTranslation();
  if (!file) return <span className="w-28 shrink-0" />;
  return (
    <button onClick={() => onOpen(file)} title={t("history.photo")}
      className="w-28 shrink-0 overflow-hidden rounded border border-line hover:border-signal">
      <img src={frameUrl(file, { w: 224, panel: true })} alt={t("history.panel")} loading="lazy"
        className="block w-full" />
    </button>
  );
}

function PhotoViewer({ file, onClose }: { file: string; onClose: () => void }) {
  const { t } = useTranslation();
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  const stamp = file.slice(9, 15);
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-page/90 p-4" onClick={onClose}>
      <div className="max-h-full w-full max-w-5xl space-y-3 overflow-auto rounded-xl border border-line bg-panel p-4"
        onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between">
          <span className="font-display text-lg font-semibold">
            {t("history.photo")} · {stamp.slice(0, 2)}:{stamp.slice(2, 4)}:{stamp.slice(4, 6)}
          </span>
          <button onClick={onClose} aria-label={t("history.close")} className="text-muted hover:text-ink"><X /></button>
        </div>
        <img src={frameUrl(file, { panel: true })} alt={t("history.panel")} className="w-full rounded-lg" />
        <img src={frameUrl(file, { w: 1600 })} alt={t("history.photo")} className="w-full rounded-lg" />
      </div>
    </div>
  );
}

export default function History() {
  const { t } = useTranslation();
  const days = useQuery({ queryKey: ["history-days"], queryFn: () => api<HistoryData>("/api/history") });
  const [picked, setPicked] = useState<string | null>(null);
  const day = picked ?? days.data?.days[0] ?? null;
  const detail = useQuery({
    queryKey: ["history", day],
    queryFn: () => api<HistoryData>(`/api/history?day=${day}`),
    enabled: !!day,
    refetchInterval: 30_000,
  });
  const text = useEventText();
  const [open, setOpen] = useState<string | null>(null);

  if (days.isPending) return <Loading />;
  if (days.isError) return <ErrorText error={days.error} />;
  if (!days.data.days.length) return <p className="text-sm text-muted">{t("history.noData")}</p>;

  return (
    <div className="space-y-4">
      <label className="flex items-center gap-2 text-sm">
        <span className="text-muted">{t("history.day")}</span>
        <select value={day ?? ""} onChange={(e) => setPicked(e.target.value)}
          className="rounded-lg border border-line bg-panel px-2 py-1">
          {days.data.days.map((d) => <option key={d} value={d}>{dateLabel(d)}</option>)}
        </select>
      </label>
      {detail.isPending && <Loading />}
      {detail.isError && <ErrorText error={detail.error} />}
      {detail.data && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card title={t("history.sessions")}>
            {!detail.data.sessions?.length && <p className="text-sm text-muted">{t("history.noSessions")}</p>}
            <ol className="space-y-3">
              {detail.data.sessions?.map((s, i) => (
                <li key={i} className="rounded-lg bg-raised p-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold">{s.part === "hob" ? t("status.hob") : t("status.oven")}</span>
                    {s.end ? <Badge>{duration(s.minutes)}</Badge> : <Badge tone="heat">{t("history.stillOn")} · {duration(s.minutes)}</Badge>}
                  </div>
                  <div className="text-sm text-muted">{clock(s.start)} – {s.end ? clock(s.end) : "…"}</div>
                  {(s.start_photo || s.end_photo) && (
                    <div className="mt-2 flex gap-2">
                      <PhotoThumb file={s.start_photo} onOpen={setOpen} />
                      <PhotoThumb file={s.end_photo} onOpen={setOpen} />
                    </div>
                  )}
                  {s.changes.length > 0 && (
                    <ul className="mt-2 space-y-1 text-sm">
                      {s.changes.map((c, j) => (
                        <li key={j} className="flex items-center gap-3">
                          <PhotoThumb file={c.photo} onOpen={setOpen} />
                          <span><span className="text-faint">{clock(c.time)}</span> {text(c)}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </li>
              ))}
            </ol>
          </Card>
          <Card title={t("history.events")}>
            <ul className="space-y-1 text-sm">
              {[...(detail.data.events ?? [])].reverse().map((e, i) => (
                <li key={i} className="flex items-center gap-3">
                  <PhotoThumb file={e.photo} onOpen={setOpen} />
                  <span className="w-12 shrink-0 text-faint">{clock(e.time)}</span>
                  <span>{text(e)}</span>
                </li>
              ))}
            </ul>
          </Card>
        </div>
      )}
      {open && <PhotoViewer file={open} onClose={() => setOpen(null)} />}
    </div>
  );
}
