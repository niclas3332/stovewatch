import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Ban, ChevronLeft, ChevronRight, ImageOff, Tags, Undo2, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Badge, ErrorText, Loading } from "../components/ui";
import {
  api,
  type Fix,
  type History as HistoryData,
  type HistoryEvent,
  type HistoryRun,
  type PlateEntry,
  type PlateName,
  type Plates,
  type Session,
  type Stove,
} from "../lib/api";
import { clock, clockSeconds, dateLabel, duration } from "../lib/format";
import { capitalize, plateOf, useStove } from "../lib/stove";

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

/** The other half of an on/off pair: marking one of them wrong marks both. */
function pairOf(e: HistoryEvent, all: HistoryEvent[]): HistoryEvent[] {
  const [part, kind] = e.event.split("_");
  if (kind === "on") return [e, ...all.filter((o) => o.event === `${part}_off` && o.since === e.time)];
  if (kind === "off") return [e, ...all.filter((o) => o.event === `${part}_on` && o.time === e.since)];
  return [e];
}

const SELECT = "w-full min-w-0 rounded-md border border-line bg-raised px-2 py-1 text-sm";

/** One label for a whole run: real level per plate, what stood on it and how it went, the oven. */
function RunLabelForm({ run, stove, day, onDone }: { run: HistoryRun; stove: Stove | undefined; day: string; onDone: () => void }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const [fix, setFix] = useState<Fix>(run.label?.fix ?? {});
  const [plates, setPlates] = useState<Plates>(run.label?.plates ?? {});
  const save = useMutation({
    mutationFn: (body: { fix: Fix; plates: Plates }) =>
      api("/api/runs/label", {
        method: "PUT",
        // a run still going is labelled up to now
        body: JSON.stringify({ start: run.start, end: run.end ?? new Date().toISOString(), ...body }),
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["history", day] });
      void qc.invalidateQueries({ queryKey: ["cooking"] });
      onDone();
    },
  });

  const setLevel = (p: PlateName, v: string) =>
    setFix((f) => {
      const levels = { ...f.levels };
      if (v) levels[p] = v;
      else delete levels[p];
      const next: Fix = { ...f, levels };
      if (!Object.keys(levels).length) delete next.levels;
      return next;
    });
  const setOven = (key: "oven_temp" | "oven_mode", v: string) =>
    setFix((f) => {
      const next: Fix = { ...f };
      if (v) next[key] = v;
      else delete next[key];
      return next;
    });
  const setPlate = (p: PlateName, key: keyof PlateEntry, v: string) =>
    setPlates((ps) => {
      const entry: PlateEntry = { ...ps[p], [key]: v || undefined };
      if (!v) delete entry[key];
      const next: Plates = { ...ps };
      if (Object.keys(entry).length) next[p] = entry;
      else delete next[p];
      return next;
    });

  const plateList = Object.values(stove?.plates ?? {}) as PlateName[];
  const asDetected = <option value="">{t("history.run.asDetected")}</option>;
  return (
    <div className="space-y-3 border-t border-line px-4 py-3">
      <div className="grid grid-cols-[auto_repeat(3,minmax(0,1fr))] items-center gap-x-3 gap-y-1.5">
        <span />
        <span className="text-xs text-muted">{t("history.run.level")}</span>
        <span className="text-xs text-muted">{t("history.run.vessel")}</span>
        <span className="text-xs text-muted">{t("history.run.state")}</span>
        {plateList.map((p) => (
          <div key={p} className="contents">
            <span className="text-sm">{capitalize(t(`plate.${p}`))}</span>
            <select className={SELECT} value={fix.levels?.[p] ?? ""} onChange={(e) => setLevel(p, e.target.value)}>
              {asDetected}
              {(stove?.settings.hob ?? []).map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
            <select className={SELECT} value={plates[p]?.vessel ?? ""} onChange={(e) => setPlate(p, "vessel", e.target.value)}>
              <option value="">–</option>
              {(stove?.vessels ?? []).map((v) => <option key={v} value={v}>{t(`vessel.${v}`)}</option>)}
            </select>
            <select className={SELECT} value={plates[p]?.state ?? ""} onChange={(e) => setPlate(p, "state", e.target.value)}>
              <option value="">–</option>
              {(stove?.labels ?? []).map((v) => <option key={v} value={v}>{t(`cooking.label.${v}`)}</option>)}
            </select>
          </div>
        ))}
        <span className="text-sm">{t("history.run.oven")}</span>
        <select className={SELECT} value={fix.oven_temp ?? ""} onChange={(e) => setOven("oven_temp", e.target.value)}
          aria-label={t("history.run.temp")}>
          {asDetected}
          {(stove?.settings.oven_temp ?? []).map((v) => (
            <option key={v} value={v}>{v === "0" ? "0" : v === "max" ? "max" : `${v} °C`}</option>
          ))}
        </select>
        <select className={SELECT} value={fix.oven_mode ?? ""} onChange={(e) => setOven("oven_mode", e.target.value)}
          aria-label={t("history.run.mode")}>
          {asDetected}
          {(stove?.settings.oven_mode ?? []).map((v) => <option key={v} value={v}>{t(`ovenMode.${v}`)}</option>)}
        </select>
        <span />
      </div>
      <p className="text-xs text-faint">{t("history.run.hint")}</p>
      {save.isError && <ErrorText error={save.error} />}
      <div className="flex flex-wrap gap-2">
        <button onClick={() => save.mutate({ fix, plates })} disabled={save.isPending}
          className="rounded-lg bg-signal px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">
          {t("history.run.save")}
        </button>
        {run.label && (
          <button onClick={() => save.mutate({ fix: {}, plates: {} })} disabled={save.isPending}
            className="rounded-lg border border-line px-3 py-1.5 text-sm text-muted hover:text-ink">
            {t("history.run.remove")}
          </button>
        )}
        <button onClick={onDone} className="px-3 py-1.5 text-sm text-muted hover:text-ink">{t("history.run.cancel")}</button>
      </div>
    </div>
  );
}

/** Runs of the day (newest first), each with its coarse label. */
function RunList({ runs, stove, day }: { runs: HistoryRun[]; stove: Stove | undefined; day: string }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState<string | null>(null);
  if (!runs.length) return null;
  return (
    <section className="space-y-2">
      {[...runs].reverse().map((r) => ( // newest first, like the timeline below
        <div key={r.start} className="rounded-xl border border-line bg-panel">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 px-4 py-2.5">
            <span className="font-semibold">{r.parts.map((p) => t(p === "hob" ? "status.hob" : "status.oven")).join(" + ")}</span>
            <span className="tabular-nums">{clock(r.start)}–{r.end ? clock(r.end) : "…"}</span>
            <span className="text-sm text-faint">{t("history.run.photos", { count: r.photos })}</span>
            {r.label && <Badge tone="good">{t("history.run.done")}</Badge>}
            <button onClick={() => setOpen(open === r.start ? null : r.start)}
              className="ml-auto flex items-center gap-1.5 rounded-lg border border-line px-2.5 py-1 text-sm text-muted hover:border-muted hover:text-ink">
              <Tags className="size-4" />{r.label ? t("history.run.edit") : t("history.run.label")}
            </button>
          </div>
          {open === r.start && <RunLabelForm run={r} stove={stove} day={day} onDone={() => setOpen(null)} />}
        </div>
      ))}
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
  const stove = useStove().data;
  const qc = useQueryClient();
  const markWrong = useMutation({
    mutationFn: ({ events, wrong }: { events: HistoryEvent[]; wrong: boolean }) =>
      api("/api/events/wrong", {
        method: "PUT",
        body: JSON.stringify({ events: events.map(({ time, event, knob }) => ({ time, event, knob })), wrong }),
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["history", day] });
      void qc.invalidateQueries({ queryKey: ["run"] });
    },
  });
  const [open, setOpen] = useState<string | null>(null);
  // false detections (light seen while every knob stood at 0) are hidden unless asked for
  const [showDoubtful, setShowDoubtful] = useState(false);
  const doubtfulCount =
    (detail.data?.sessions ?? []).filter((s) => s.doubtful).length +
    (detail.data?.events ?? []).filter((e) => e.wrong).length;
  const shownSessions = useMemo(
    () => (detail.data?.sessions ?? []).filter((s) => showDoubtful || !s.doubtful),
    [detail.data, showDoubtful],
  );
  const list = useMemo(
    () => moments((detail.data?.events ?? []).filter((e) => showDoubtful || (!e.doubtful && !e.wrong))),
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
          <RunList runs={detail.data.runs ?? []} stove={stove} day={day} />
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
                    {m.events.map((e, i) => {
                      const off = e.doubtful || e.wrong;
                      return (
                        <li key={i} className={clsx("flex items-center gap-1.5 rounded-full py-1 pl-3 pr-1.5 text-sm ring-1", off ? "text-faint ring-line" : tone(e.event))}
                          title={e.wrong ? t("history.wrong") : e.doubtful ? t("history.doubtful") : undefined}>
                          <span className={clsx(off && "line-through")}>{text(e)}</span>
                          <button disabled={markWrong.isPending}
                            onClick={() => markWrong.mutate({ events: pairOf(e, detail.data?.events ?? []), wrong: !e.wrong })}
                            title={e.wrong ? t("history.unmarkWrong") : t("history.markWrong")}
                            aria-label={e.wrong ? t("history.unmarkWrong") : t("history.markWrong")}
                            className="rounded-full p-0.5 opacity-50 hover:bg-raised hover:opacity-100">
                            {e.wrong ? <Undo2 className="size-3.5" /> : <Ban className="size-3.5" />}
                          </button>
                        </li>
                      );
                    })}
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
