import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Ban, Check, ChevronLeft, ChevronRight, Gauge, ImageOff, Pencil, Undo2, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { MomentConfirm } from "../components/Confirm";
import { HobMap } from "../components/HobMap";
import { useElementName } from "../components/Ml";
import { Badge, ErrorText, Loading } from "../components/ui";
import {
  api,
  type Fix,
  type History as HistoryData,
  type HistoryEvent,
  type HistoryMoment,
  type LearnedFromFix,
  type MomentLabel,
  type MomentPicture,
  type PlateEntry,
  type PlateName,
  type Plates,
  type Session,
  type Stove,
} from "../lib/api";
import { clock, clockSeconds, dateLabel, duration } from "../lib/format";
import { capitalize, ovenOff, plateKeys, plateOf, useStove } from "../lib/stove";
import { Choices } from "./Cooking";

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

/** Why an on/off event was detected: "indicator lamp lit, front left at 5". */
export function useWhyText() {
  const { t } = useTranslation();
  const stove = useStove().data;
  const knob = (name: string) => {
    const plate = plateOf(stove, name);
    return plate ? capitalize(t(`plate.${plate}`)) : t(`history.why.${name}`, { defaultValue: name });
  };
  return (e: HistoryEvent) => {
    if (!e.why) return null;
    if (!e.why.length) return t("history.why.none");
    return e.why
      .map((w) => {
        const [kind, name, level] = w.split(":");
        if (kind === "knob") return t("history.why.knob", { knob: knob(name), level: name === "oven_function" ? t(`ovenMode.${level}`, { defaultValue: level }) : level });
        if (kind === "notch") return t("history.why.notch", { knob: knob(name) });
        return t(`history.why.${kind}`, { defaultValue: kind });
      })
      .join(", ");
  };
}

const frameUrl = (file: string, opts: { w?: number; panel?: boolean } = {}) => {
  const q = new URLSearchParams();
  if (opts.w) q.set("w", String(opts.w));
  if (opts.panel) q.set("panel", "1");
  return `/api/frames/${file.slice(0, 8)}/${file}${q.size ? `?${q}` : ""}`;
};

/** Picture of a moment: the stove part of a cooking photo or of a saved full frame. */
const pictureUrl = (p: MomentPicture, w?: number) =>
  p.kind === "cooking"
    ? `/api/cooking/${p.day}/${p.file}${w ? `?w=${w}` : ""}`
    : `/api/frames/${p.day}/${p.file}?stove=1${w ? `&w=${w}` : ""}`;

const VESSEL_KEYS: Record<string, string> = { n: "none", t: "pot", d: "pot_lid", p: "pan", o: "other", g: "object" };
const tempText = (v: string | null | undefined) => (!v || v === "0" ? "0" : v === "max" ? "max" : `${v} °C`);

/** Detected level per plate after the moment, and the level in effect (correction first). */
function levelsAfter(m: HistoryMoment, fix: Fix | undefined, stove: Stove | undefined) {
  const detected: Partial<Record<PlateName, string | null>> = {};
  const shown: Partial<Record<PlateName, string | null>> = {};
  for (const [knob, plate] of Object.entries(stove?.plates ?? {})) {
    detected[plate] = m.state.levels[knob] ?? (m.state.hob_on === false ? "0" : null);
    shown[plate] = fix?.levels?.[plate] ?? detected[plate];
  }
  return { detected, shown };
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

/**
 * One history moment in the editor: the picture large, the hob to click on. Every click saves at once: the level
 * per plate, cookware and state, the oven. Picking the detected value again removes the correction.
 */
function MomentEditor({ moment: m, list, stove, day, onMove, onClose }: {
  moment: HistoryMoment;
  list: HistoryMoment[]; // shown moments, newest first
  stove: Stove | undefined;
  day: string;
  onMove: (start: string) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const text = useEventText();
  const whyText = useWhyText();
  const qc = useQueryClient();
  const [label, setLabel] = useState<MomentLabel>({ fix: m.label?.fix ?? {}, plates: m.label?.plates ?? {} });
  const [plate, setPlate] = useState<PlateName | null>(null);
  const [learned, setLearned] = useState<LearnedFromFix>(null); // training pictures from the last save
  const save = useMutation({
    mutationFn: (next: MomentLabel) =>
      api<{ learned?: LearnedFromFix }>("/api/history/label", { method: "PUT", body: JSON.stringify({ start: m.start, ...next }) }),
    onSuccess: (data) => {
      setLearned(data.learned ?? null);
      void qc.invalidateQueries({ queryKey: ["history", day] });
      void qc.invalidateQueries({ queryKey: ["cooking"] });
    },
  });
  const store = useCallback((next: MomentLabel) => {
    setLabel(next);
    save.mutate(next);
  }, [save]);

  const index = list.findIndex((x) => x.start === m.start);
  const older = list[index + 1];
  const newer = list[index - 1];
  const { detected, shown } = levelsAfter(m, label.fix, stove);
  const plates: Plates = { ...m.plates, ...label.plates }; // carried over, own entries on top
  const entry = plate ? plates[plate] : undefined;
  const ovenTemp = label.fix.oven_temp ?? m.state.oven_temp;
  const ovenMode = label.fix.oven_mode ?? m.state.oven_mode;

  const setFix = useCallback((key: "oven_temp" | "oven_mode" | PlateName, value: string, found: string | null | undefined) => {
    const next: Fix = { ...label.fix, levels: { ...label.fix.levels } };
    const remove = value === found;
    if (key === "oven_temp" || key === "oven_mode") {
      if (remove) delete next[key];
      else next[key] = value;
    } else if (remove) delete next.levels![key];
    else next.levels![key] = value;
    if (!Object.keys(next.levels!).length) delete next.levels;
    store({ ...label, fix: next });
  }, [label, store]);

  const setEntry = useCallback((p: PlateName, change: PlateEntry) => {
    const merged = Object.fromEntries(
      Object.entries({ ...plates[p], ...change }).filter(([, v]) => v != null),
    ) as PlateEntry;
    const own: Plates = { ...label.plates };
    if (Object.keys(merged).length) own[p] = merged;
    else delete own[p];
    store({ ...label, plates: own });
  }, [label, plates, store]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const key = e.key.toLowerCase();
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft" && older) onMove(older.start);
      else if (e.key === "ArrowRight" && newer) onMove(newer.start);
      else if (plateKeys(stove)[key]) setPlate(plateKeys(stove)[key]);
      else if (plate && /^[0-9]$/.test(e.key) && stove?.settings.hob?.includes(e.key)) setFix(plate, e.key, detected[plate]);
      else if (plate && VESSEL_KEYS[key]) setEntry(plate, { vessel: VESSEL_KEYS[key] });
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [older, newer, plate, stove, detected, onClose, onMove, setFix, setEntry]);

  const choice = (active: boolean) =>
    clsx("rounded-lg border px-2.5 py-1.5 text-sm", active ? "border-signal bg-signal/15 text-ink" : "border-line text-muted hover:border-muted hover:text-ink");
  const corrected = Object.keys(label.fix).length > 0 || Object.keys(label.plates).length > 0;

  return (
    <div className="fixed inset-0 z-50 bg-page/90 p-3" onClick={onClose}>
      <div className="mx-auto grid h-full w-full max-w-[1700px] gap-5 overflow-auto rounded-xl border border-line bg-panel p-4 lg:grid-cols-[minmax(0,1fr)_21rem] lg:overflow-hidden"
        onClick={(e) => e.stopPropagation()}>
        <div className="relative flex min-h-0 flex-col items-center justify-center gap-2">
          {m.picture ? (
            <img src={pictureUrl(m.picture)} alt={t("history.photo")} className="min-h-0 max-w-full flex-1 rounded-lg object-contain" />
          ) : (
            <div className="flex aspect-video w-full items-center justify-center gap-2 rounded-lg bg-raised text-sm text-faint">
              <ImageOff className="size-5" />{t("history.noPhoto")}
            </div>
          )}
          {m.picture && (
            <div className="text-xs text-faint">
              {clockSeconds(m.picture.time)} · {m.picture.clear ? t("history.moment.pictureHint") : t("history.moment.person")}
            </div>
          )}
          <button onClick={() => older && onMove(older.start)} disabled={!older} aria-label={t("history.moment.previous")}
            className="absolute left-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronLeft /></button>
          <button onClick={() => newer && onMove(newer.start)} disabled={!newer} aria-label={t("history.moment.next")}
            className="absolute right-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronRight /></button>
        </div>

        <div className="min-h-0 space-y-4 lg:overflow-auto">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="font-display text-xl font-semibold">{t("history.moment.title", { time: clockSeconds(m.start) })}</div>
              <ul className="mt-1 space-y-0.5 text-sm text-muted">
                {m.events.map((e, i) => (
                  <li key={i} className={clsx(e.hidden && "line-through opacity-60")}>
                    {text(e)}
                    {whyText(e) && <span className="text-faint"> ({whyText(e)})</span>}
                  </li>
                ))}
              </ul>
            </div>
            <button onClick={onClose} aria-label={t("history.close")} className="text-muted hover:text-ink"><X /></button>
          </div>

          <HobMap levels={shown} plates={plates} selected={plate} onSelect={setPlate} />
          {!plate && <p className="text-sm text-faint">{t("history.moment.pick")}</p>}
          {plate && stove && (
            <div className="space-y-3 rounded-lg bg-raised p-3">
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-semibold">{capitalize(t(`plate.${plate}`))}</span>
                {entry && !label.plates[plate] && <span className="text-xs text-faint">{t("history.moment.inherited")}</span>}
              </div>
              <div>
                <div className="mb-1.5 text-xs text-muted">{t("history.moment.level")}</div>
                <Choices small values={stove.settings.hob ?? []} detected={detected[plate]} value={shown[plate]}
                  label={(v) => v} onPick={(v) => setFix(plate, v, detected[plate])} />
              </div>
              <div>
                <div className="mb-1.5 text-xs text-muted">{t("cooking.vessel")}</div>
                <div className="flex flex-wrap gap-1.5">
                  {stove.vessels.map((v) => (
                    <button key={v} className={choice(entry?.vessel === v)}
                      onClick={() => setEntry(plate, { vessel: entry?.vessel === v ? undefined : v })}>
                      {t(`vessel.${v}`)}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <div className="mb-1.5 text-xs text-muted">{t("cooking.state")}</div>
                <div className="flex flex-wrap gap-1.5">
                  {stove.labels.map((l) => (
                    <button key={l} className={choice(entry?.state === l)}
                      onClick={() => setEntry(plate, { state: entry?.state === l ? undefined : l })}>
                      {t(`cooking.label.${l}`)}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {stove && (
            <div className="space-y-3 rounded-lg border border-line p-3">
              <div>
                <div className="mb-1 text-xs text-muted">{t("cooking.oven")} · {t("cooking.temp")}</div>
                <Choices small values={stove.settings.oven_temp ?? []} detected={m.state.oven_temp} value={ovenTemp}
                  label={(v) => (v === "0" ? "0" : v === "max" ? "max" : `${v}°`)}
                  onPick={(v) => setFix("oven_temp", v, m.state.oven_temp)} />
              </div>
              <div>
                <div className="mb-1 text-xs text-muted">{t("cooking.oven")} · {t("cooking.mode")}</div>
                <Choices small values={stove.settings.oven_mode ?? []} detected={m.state.oven_mode} value={ovenMode}
                  label={(v) => t(`ovenMode.${v}`)} onPick={(v) => setFix("oven_mode", v, m.state.oven_mode)} />
              </div>
            </div>
          )}

          <MomentConfirm key={m.start} start={m.start} />
          <p className="text-xs leading-relaxed text-faint">{t("history.moment.hint")}</p>
          {save.isError && <ErrorText error={save.error} />}
          <LearnedNote learned={learned} stove={stove} />
          {corrected && (
            <button onClick={() => store({ fix: {}, plates: {} })} disabled={save.isPending}
              className="rounded-lg border border-line px-3 py-1.5 text-sm text-muted hover:text-ink">
              {t("history.moment.reset")}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

/** After a correction: how many training pictures were cut from this moment's frame, and why knobs were left out. */
function LearnedNote({ learned, stove }: { learned: LearnedFromFix; stove: Stove | undefined }) {
  const { t } = useTranslation();
  const name = useElementName(stove);
  if (!learned) return null;
  const skipped = Object.entries(learned.skipped);
  if (!learned.added.length && !skipped.length) return null;
  return (
    <div role="status" className="space-y-1 rounded-lg bg-raised px-3 py-2 text-xs">
      {learned.added.length > 0 && (
        <p className="flex items-center gap-1.5 text-good"><Check className="size-3.5" />{t("ml.fix.added", { count: learned.added.length })}</p>
      )}
      {skipped.map(([knob, why]) => (
        <p key={knob} className="text-muted">
          {t("ml.fix.skipped", { knob: name(`knob:${knob}`), why: t(`ml.fix.skippedWhy.${why}`, { defaultValue: why }) })}
        </p>
      ))}
    </div>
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
  const whyText = useWhyText();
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
  const [open, setOpen] = useState<string | null>(null); // full frame with the detection
  const [editing, setEditing] = useState<string | null>(null); // moment start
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
    () => (detail.data?.moments ?? []).filter((m) => showDoubtful || m.counts),
    [detail.data, showDoubtful],
  );
  const editMoment = list.find((m) => m.start === editing);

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
            {list.map((m) => {
              const { shown } = levelsAfter(m, m.label?.fix, stove);
              const visible = m.events.filter((e) => !e.hidden);
              const ovenTemp = m.label?.fix.oven_temp ?? m.state.oven_temp;
              const ovenMode = m.label?.fix.oven_mode ?? m.state.oven_mode;
              const ovenOn = m.state.oven_on || m.label?.fix.oven_mode != null;
              return (
                <li key={m.start} className="grid gap-3 sm:grid-cols-[4rem_1fr] sm:gap-5">
                  <div className="relative flex items-baseline gap-1.5 pt-1 font-display text-lg font-semibold sm:block sm:text-right">
                    {clock(m.start)}
                    <span className="text-xs font-normal text-faint sm:block">{clockSeconds(m.start).slice(-2)} s</span>
                    <span className={clsx("absolute -right-[0.91rem] top-2.5 size-2.5 rounded-full ring-4 ring-page max-sm:hidden",
                      !visible.length ? "bg-faint" : visible.some((e) => e.event.endsWith("_on")) ? "bg-heat"
                        : visible.some((e) => e.event.endsWith("_off")) ? "bg-good" : "bg-signal")} />
                  </div>
                  <div className={clsx("flex flex-col gap-3 rounded-xl border border-line bg-panel p-3 md:flex-row md:items-start", !m.counts && "opacity-60")}>
                    <button onClick={() => setEditing(m.start)} title={t("history.moment.edit")}
                      className="shrink-0 overflow-hidden rounded-lg ring-1 ring-line hover:ring-signal focus-visible:ring-2 focus-visible:ring-signal md:w-56">
                      {m.picture ? (
                        <img src={pictureUrl(m.picture, 480)} alt={t("history.photo")} loading="lazy"
                          className="block aspect-[4/3] w-full object-cover" />
                      ) : (
                        <div className="flex aspect-[4/3] w-full items-center justify-center gap-2 bg-raised text-xs text-faint">
                          <ImageOff className="size-4" />{t("history.noPhoto")}
                        </div>
                      )}
                    </button>
                    <button onClick={() => setEditing(m.start)} title={t("history.moment.edit")} aria-label={t("history.moment.edit")}
                      className="w-32 shrink-0 self-center rounded-2xl hover:ring-1 hover:ring-signal focus-visible:ring-2 focus-visible:ring-signal max-md:w-40">
                      <HobMap size="md" levels={shown} plates={m.plates} />
                    </button>
                    <div className="flex min-w-0 flex-1 flex-col gap-2">
                      <ul className="flex flex-wrap gap-2">
                        {m.events.map((e, i) => {
                          const off = e.hidden || e.wrong;
                          return (
                            <li key={i} className={clsx("flex items-center gap-1.5 rounded-full py-1 pl-3 pr-1.5 text-sm ring-1", off ? "text-faint ring-line" : tone(e.event))}
                              title={e.wrong ? t("history.wrong") : e.hidden ? t("history.doubtful") : undefined}>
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
                      {m.events.some((e) => e.why) && (
                        <ul className="space-y-0.5 text-xs text-muted">
                          {m.events.filter((e) => e.why).map((e, i) => (
                            <li key={i}><span className="text-faint">{t("history.why.title")} {text(e)}:</span> {whyText(e)}</li>
                          ))}
                        </ul>
                      )}
                      <div className="flex flex-wrap items-center gap-2 text-sm">
                        {ovenOn && (
                          <Badge tone="warm">
                            {t("cooking.oven")} {tempText(ovenTemp)}{ovenMode && ovenMode !== ovenOff(stove, "oven_mode") ? `, ${t(`ovenMode.${ovenMode}`)}` : ""}
                          </Badge>
                        )}
                        {m.label && <Badge tone="good">{t("history.moment.corrected")}</Badge>}
                        {m.frame && (
                          <button onClick={() => setOpen(m.frame!)}
                            className="flex items-center gap-1 text-xs text-faint hover:text-ink">
                            <Gauge className="size-3.5" />{t("history.moment.detection")}
                          </button>
                        )}
                      </div>
                      <div className="flex flex-wrap items-start gap-2">
                        <button onClick={() => setEditing(m.start)} title={t("history.moment.edit")}
                          className="flex h-9 items-center gap-1.5 rounded-lg border border-line px-3 text-sm text-muted hover:text-ink">
                          <Pencil className="size-4" />{t("history.moment.fix")}
                        </button>
                        <MomentConfirm start={m.start} className="min-w-0" />
                      </div>
                    </div>
                  </div>
                </li>
              );
            })}
          </ol>
        </>
      )}
      {open && <PhotoViewer file={open} onClose={() => setOpen(null)} />}
      {editMoment && day && (
        <MomentEditor key={editMoment.start} moment={editMoment} list={list} stove={stove} day={day}
          onMove={setEditing} onClose={() => setEditing(null)} />
      )}
    </div>
  );
}
