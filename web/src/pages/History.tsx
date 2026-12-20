import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { ChevronLeft, ChevronRight, ImageOff, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { ErrorText, Loading } from "../components/ui";
import { api, type History as HistoryData, type HistoryEvent, type Session } from "../lib/api";
import { clock, clockSeconds, dateLabel, duration } from "../lib/format";
import { plateOf, useStove } from "../lib/stove";

export function useEventText() {
  const { t } = useTranslation();
  const stove = useStove().data;
  const mode = (v?: string) => (v ? t(`ovenMode.${v}`, { defaultValue: v }) : "–");
  return (e: HistoryEvent) => {
    switch (e.event) {
      case "hob_off":
      case "oven_off":
        return t(`history.event.${e.event}`, { duration: duration(e.minutes) });
      case "level":
        return t("history.event.level", {
          plate: plateOf(stove, e.knob) ? t(`plate.${plateOf(stove, e.knob)}`) : e.knob,
          from: e.from,
          to: e.to,
        });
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

/** Events of one check (same saved frame, or within 2 s) shown together with one picture. */
type Moment = { time: string; photo: string | null; events: HistoryEvent[] };

function moments(events: HistoryEvent[]): Moment[] {
  const out: Moment[] = [];
  for (const e of [...events].reverse()) {
    const last = out[out.length - 1];
    const close = last && Math.abs(Date.parse(last.time) - Date.parse(e.time)) <= 2000;
    if (last && ((e.photo && e.photo === last.photo) || (close && (!e.photo || !last.photo)))) {
      last.events.push(e);
      last.photo ??= e.photo ?? null;
    } else {
      out.push({ time: e.time, photo: e.photo ?? null, events: [e] });
    }
  }
  return out;
}

const tone = (event: string) =>
  event.endsWith("_on")
    ? "bg-heat/15 text-heat ring-heat/30"
    : event.endsWith("_off")
      ? "bg-good/15 text-good ring-good/30"
      : "bg-signal/15 text-signal ring-signal/30";

/** 24 h strip: one lane per part, each session a bar at its time of day. */
function DayStrip({ day, sessions }: { day: string; sessions: Session[] }) {
  const { t } = useTranslation();
  const start = new Date(`${day}T00:00:00`).getTime();
  const span = 24 * 3600 * 1000;
  const pos = (iso: string | null, fallback: number) =>
    Math.min(1, Math.max(0, ((iso ? Date.parse(iso) : fallback) - start) / span));
  const lanes: { part: Session["part"]; label: string; color: string }[] = [
    { part: "hob", label: t("status.hob"), color: "bg-heat shadow-[0_0_12px] shadow-heat/60" },
    { part: "oven", label: t("status.oven"), color: "bg-warm shadow-[0_0_12px] shadow-warm/60" },
  ];
  return (
    <section className="rounded-xl border border-line bg-panel px-4 pb-3 pt-4">
      <div className="grid grid-cols-[5.5rem_1fr] items-center gap-y-3">
        {lanes.map((lane) => (
          <div key={lane.part} className="contents">
            <span className="text-sm text-muted">{lane.label}</span>
            <div className="relative h-3 rounded-full bg-raised">
              {sessions.filter((s) => s.part === lane.part).map((s, i) => {
                const a = pos(s.start, start);
                const b = pos(s.end, Date.now());
                return (
                  <div key={i} title={`${clock(s.start)}–${s.end ? clock(s.end) : "…"} (${duration(s.minutes)})`}
                    className={clsx("absolute inset-y-0 min-w-1.5 rounded-full", s.doubtful ? "bg-faint/50" : lane.color)}
                    style={{ left: `${a * 100}%`, width: `${(b - a) * 100}%` }} />
                );
              })}
            </div>
          </div>
        ))}
        <span />
        <div className="relative h-4 text-[11px] text-faint">
          {[0, 6, 12, 18, 24].map((h) => (
            <span key={h} className={clsx("absolute -translate-x-1/2 first:translate-x-0 last:-translate-x-full",
              h % 12 !== 0 && "max-sm:hidden")}
              style={{ left: `${(h / 24) * 100}%` }}>
              {String(h).padStart(2, "0")}:00
            </span>
          ))}
        </div>
      </div>
      {sessions.length > 0 && (
        <ul className="mt-3 flex flex-wrap gap-2 border-t border-line pt-3 text-sm">
          {sessions.map((s, i) => (
            <li key={i} className={clsx("rounded-lg bg-raised px-3 py-1.5", s.doubtful && "opacity-50")}
              title={s.doubtful ? t("history.doubtful") : undefined}>
              <span className="font-semibold">{s.part === "hob" ? t("status.hob") : t("status.oven")}</span>{" "}
              <span className="text-muted">{clock(s.start)}–{s.end ? clock(s.end) : "…"}</span>{" "}
              <span className={clsx("ml-1", s.end ? "text-faint" : "text-heat")}>
                {s.end ? duration(s.minutes) : `${t("history.stillOn")}, ${duration(s.minutes)}`}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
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
            {stamp.slice(0, 2)}:{stamp.slice(2, 4)}:{stamp.slice(4, 6)}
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
  // false detections (light seen while every knob stood at 0) are hidden unless asked for
  const [showDoubtful, setShowDoubtful] = useState(false);
  const doubtfulCount = (detail.data?.sessions ?? []).filter((s) => s.doubtful).length;
  const shownSessions = useMemo(
    () => (detail.data?.sessions ?? []).filter((s) => showDoubtful || !s.doubtful),
    [detail.data, showDoubtful],
  );
  const list = useMemo(
    () => moments((detail.data?.events ?? []).filter((e) => showDoubtful || !e.doubtful)),
    [detail.data, showDoubtful],
  );

  if (days.isPending) return <Loading />;
  if (days.isError) return <ErrorText error={days.error} />;
  if (!days.data.days.length) return <p className="text-sm text-muted">{t("history.noData")}</p>;

  const all = days.data.days; // newest first
  const idx = day ? all.indexOf(day) : 0;
  const arrow = "rounded-lg border border-line bg-panel p-1.5 text-muted hover:text-ink disabled:opacity-30";

  return (
    <div className="mx-auto max-w-4xl space-y-5">
      <div className="flex items-center gap-2">
        <button className={arrow} disabled={idx >= all.length - 1} onClick={() => setPicked(all[idx + 1])}
          aria-label={t("history.previousDay")}><ChevronLeft className="size-4" /></button>
        <select value={day ?? ""} onChange={(e) => setPicked(e.target.value)} aria-label={t("history.day")}
          className="rounded-lg border border-line bg-panel px-3 py-1.5 font-display font-semibold">
          {all.map((d) => <option key={d} value={d}>{dateLabel(d)}</option>)}
        </select>
        <button className={arrow} disabled={idx <= 0} onClick={() => setPicked(all[idx - 1])}
          aria-label={t("history.nextDay")}><ChevronRight className="size-4" /></button>
        {doubtfulCount > 0 && (
          <label className="ml-auto flex items-center gap-2 text-sm text-muted">
            <input type="checkbox" checked={showDoubtful} onChange={(e) => setShowDoubtful(e.target.checked)} />
            {t("history.showDoubtful", { count: doubtfulCount })}
          </label>
        )}
      </div>

      {detail.isPending && <Loading />}
      {detail.isError && <ErrorText error={detail.error} />}
      {detail.data && day && (
        <>
          <DayStrip day={day} sessions={shownSessions} />
          {!list.length && <p className="text-sm text-muted">{t("history.noSessions")}</p>}
          <ol className="relative space-y-4 before:absolute before:bottom-2 before:left-[4.6rem] before:top-2 before:w-px before:bg-line max-sm:before:hidden">
            {list.map((m) => (
              <li key={m.time + m.events[0].event} className="grid gap-3 sm:grid-cols-[4rem_1fr] sm:gap-5">
                <div className="relative flex items-baseline gap-1.5 pt-1 font-display text-lg font-semibold sm:block sm:text-right">
                  {clock(m.time)}
                  <span className="text-xs font-normal text-faint sm:block">{clockSeconds(m.time).slice(-2)} s</span>
                  <span className={clsx("absolute -right-[0.91rem] top-2.5 size-2.5 rounded-full ring-4 ring-page max-sm:hidden",
                    m.events.some((e) => e.event.endsWith("_on")) ? "bg-heat"
                      : m.events.some((e) => e.event.endsWith("_off")) ? "bg-good" : "bg-signal")} />
                </div>
                <div className="flex flex-col gap-3 rounded-xl border border-line bg-panel p-3 md:flex-row md:items-center">
                  {m.photo ? (
                    <button onClick={() => setOpen(m.photo!)} title={t("history.photo")}
                      className="shrink-0 overflow-hidden rounded-lg ring-1 ring-line hover:ring-signal focus-visible:ring-2 focus-visible:ring-signal md:w-80">
                      <img src={frameUrl(m.photo, { w: 640, panel: true })} alt={t("history.panel")} loading="lazy"
                        className="block aspect-[15/4] w-full object-cover" />
                    </button>
                  ) : (
                    <div className="flex aspect-[15/4] shrink-0 items-center justify-center gap-2 rounded-lg bg-raised text-xs text-faint md:w-80">
                      <ImageOff className="size-4" />{t("history.noPhoto")}
                    </div>
                  )}
                  <ul className="flex flex-wrap content-center gap-2">
                    {m.events.map((e, i) => (
                      <li key={i} className={clsx("rounded-full px-3 py-1 text-sm ring-1", e.doubtful ? "text-faint ring-line line-through" : tone(e.event))}
                        title={e.doubtful ? t("history.doubtful") : undefined}>{text(e)}</li>
                    ))}
                  </ul>
                </div>
              </li>
            ))}
          </ol>
        </>
      )}
      {open && <PhotoViewer file={open} onClose={() => setOpen(null)} />}
    </div>
  );
}
