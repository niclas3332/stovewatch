import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { ChevronLeft, ChevronRight, Flame, Moon, TriangleAlert, User, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { KnobPanel, OvenWindow } from "../components/Stove";
import { Badge, ErrorText, Loading } from "../components/ui";
import { api } from "../lib/api";
import { clockSeconds, dateLabel, dayToIso } from "../lib/format";
import { useStove } from "../lib/stove";

/** One saved full frame with what the check saw (GET /api/frames/<day>). */
type Frame = {
  file: string;
  time: string;
  mode: string | null;
  camera: string | null;
  hob_on: boolean | null;
  oven_on: boolean | null;
  levels: Record<string, string | null>;
  oven_temp: string | null;
  oven_mode: string | null;
  person: boolean | null;
  issues: string[];
  lamps?: Record<string, boolean | null>; // indicator lamps by name (missing in old frames)
  oven_window?: { lit: boolean | null; ratio?: number } | null; // oven light (null: not readable)
};

const FILTERS = ["all", "on", "person", "issues"] as const;
type Filter = (typeof FILTERS)[number];

const issuesOf = (f: Frame) => f.issues.filter((i) => i !== "person_in_front");
const MATCH: Record<Filter, (f: Frame) => boolean> = {
  all: () => true,
  on: (f) => !!(f.hob_on || f.oven_on),
  person: (f) => !!f.person,
  issues: (f) => issuesOf(f).length > 0,
};

const url = (f: Frame, opts: { w?: number; panel?: boolean } = {}) => {
  const q = new URLSearchParams();
  if (opts.w) q.set("w", String(opts.w));
  if (opts.panel) q.set("panel", "1");
  return `/api/frames/${f.file.slice(0, 8)}/${f.file}${q.size ? `?${q}` : ""}`;
};

/** Small symbols on a thumbnail: stove on, person, dark, problems. */
function Marks({ f }: { f: Frame }) {
  return (
    <span className="flex gap-1 [&>svg]:size-5 [&>svg]:rounded-md [&>svg]:bg-page/75 [&>svg]:p-[3px]">
      {(f.hob_on || f.oven_on) && <Flame className="text-heat" />}
      {f.person && <User className="text-signal" />}
      {f.mode && f.mode !== "color" && <Moon className="text-muted" />}
      {issuesOf(f).length > 0 && <TriangleAlert className="text-warm" />}
    </span>
  );
}

export default function Frames() {
  const { t } = useTranslation();
  const days = useQuery({ queryKey: ["frame-days"], queryFn: () => api<{ day: string; count: number }[]>("/api/frames") });
  const [picked, setPicked] = useState<string | null>(null);
  const day = picked ?? days.data?.[0]?.day ?? null;
  const list = useQuery({
    queryKey: ["frames", day],
    queryFn: () => api<Frame[]>(`/api/frames/${day}`),
    enabled: !!day,
    refetchInterval: 60_000,
  });
  const [filter, setFilter] = useState<Filter>("all");
  const [open, setOpen] = useState<string | null>(null);

  const frames = useMemo(() => [...(list.data ?? [])].reverse().filter(MATCH[filter]), [list.data, filter]); // newest first
  const hours = useMemo(() => {
    const out: { hour: string; frames: Frame[] }[] = [];
    for (const f of frames) {
      const hour = f.file.slice(9, 11);
      if (out[out.length - 1]?.hour !== hour) out.push({ hour, frames: [] });
      out[out.length - 1].frames.push(f);
    }
    return out;
  }, [frames]);

  if (days.isPending) return <Loading />;
  if (days.isError) return <ErrorText error={days.error} />;
  if (!days.data.length) return <p className="text-sm text-muted">{t("frames.noData")}</p>;

  const all = days.data.map((d) => d.day); // newest first
  const idx = day ? all.indexOf(day) : 0;
  const arrow = "rounded-lg border border-line bg-panel p-1.5 text-muted hover:text-ink disabled:opacity-30";

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
        <div className="flex items-center gap-2">
          <button className={arrow} disabled={idx >= all.length - 1} onClick={() => setPicked(all[idx + 1])}
            aria-label={t("history.previousDay")}><ChevronLeft className="size-4" /></button>
          <select value={day ?? ""} onChange={(e) => setPicked(e.target.value)} aria-label={t("history.day")}
            className="rounded-lg border border-line bg-panel px-3 py-1.5 font-display font-semibold">
            {days.data.map((d) => (
              <option key={d.day} value={d.day}>{dateLabel(dayToIso(d.day))} ({d.count})</option>
            ))}
          </select>
          <button className={arrow} disabled={idx <= 0} onClick={() => setPicked(all[idx - 1])}
            aria-label={t("history.nextDay")}><ChevronRight className="size-4" /></button>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {FILTERS.map((f) => {
            const n = (list.data ?? []).filter(MATCH[f]).length;
            return (
              <button key={f} onClick={() => setFilter(f)} disabled={f !== "all" && !n}
                className={clsx("rounded-full border px-3 py-1 text-sm disabled:opacity-40",
                  filter === f ? "border-signal bg-signal/15 text-ink" : "border-line text-muted hover:text-ink")}>
                {t(`frames.filter.${f}`)} <span className="text-faint">{n}</span>
              </button>
            );
          })}
        </div>
      </div>

      {list.isPending && <Loading />}
      {list.isError && <ErrorText error={list.error} />}
      {list.data && !frames.length && <p className="text-sm text-muted">{t("frames.none")}</p>}
      {hours.map((h) => (
        <section key={h.hour} className="space-y-2">
          <h2 className="font-display text-sm font-semibold text-muted">{h.hour}:00</h2>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
            {h.frames.map((f) => (
              <button key={f.file} onClick={() => setOpen(f.file)}
                className="group relative overflow-hidden rounded-lg bg-raised ring-1 ring-line hover:ring-signal focus-visible:ring-2 focus-visible:ring-signal">
                <img src={url(f, { w: 480 })} alt={clockSeconds(f.time)} loading="lazy" className="block aspect-video w-full object-cover" />
                <span className="absolute bottom-1.5 left-1.5 rounded-md bg-page/75 px-1.5 py-0.5 text-xs tabular-nums">
                  {clockSeconds(f.time)}
                </span>
                <span className="absolute right-1.5 top-1.5"><Marks f={f} /></span>
              </button>
            ))}
          </div>
        </section>
      ))}
      {open && (
        <Viewer frames={frames} file={open} onMove={setOpen} onClose={() => setOpen(null)} />
      )}
    </div>
  );
}

function Viewer({ frames, file, onMove, onClose }: {
  frames: Frame[]; // newest first, as on the page
  file: string;
  onMove: (file: string) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const stove = useStove().data;
  const [panel, setPanel] = useState(false);
  const index = frames.findIndex((f) => f.file === file);
  const f = frames[index];
  // arrow right = later in time = towards the start of the list
  const step = useCallback((d: number) => {
    const next = frames[index - d];
    if (next) onMove(next.file);
  }, [frames, index, onMove]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowRight") step(1);
      else if (e.key === "ArrowLeft") step(-1);
      else if (e.key.toLowerCase() === "b") setPanel((p) => !p);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, step]);

  if (!f) return null;
  // the camera row already names these
  const issues = issuesOf(f).filter((i) => !(i === "no_picture" || i === "camera_moved" || i === "camera_offline"));
  const yesNo = (v: boolean | null) => (v == null ? t("common.unknown") : v ? t("common.on") : t("common.off"));
  return (
    <div className="fixed inset-0 z-50 bg-page/90 p-3" onClick={onClose}>
      <div className="mx-auto grid h-full w-full max-w-[1900px] gap-5 overflow-auto rounded-xl border border-line bg-panel p-4 lg:grid-cols-[minmax(0,1fr)_20rem] lg:overflow-hidden"
        onClick={(e) => e.stopPropagation()}>
        <div className="relative flex min-h-0 items-center justify-center">
          <img src={panel ? url(f, { panel: true }) : url(f, { w: 1920 })} alt={clockSeconds(f.time)}
            className="max-h-full w-full rounded-lg object-contain" />
          <button onClick={() => step(-1)} disabled={index >= frames.length - 1} aria-label={t("frames.earlier")}
            className="absolute left-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronLeft /></button>
          <button onClick={() => step(1)} disabled={index <= 0} aria-label={t("frames.later")}
            className="absolute right-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronRight /></button>
        </div>

        <div className="min-h-0 space-y-4 lg:overflow-auto">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="font-display text-xl font-semibold">{clockSeconds(f.time)}</div>
              <div className="text-sm text-muted">{dateLabel(dayToIso(f.file.slice(0, 8)))}</div>
            </div>
            <button onClick={onClose} aria-label={t("history.close")} className="text-muted hover:text-ink"><X /></button>
          </div>

          <div className="grid grid-cols-2 gap-1 rounded-lg bg-raised p-1">
            {[false, true].map((p) => (
              <button key={String(p)} onClick={() => setPanel(p)}
                className={clsx("rounded-md px-2 py-1.5 text-sm", panel === p ? "bg-panel text-ink" : "text-muted hover:text-ink")}>
                {p ? t("frames.panel") : t("frames.whole")}
              </button>
            ))}
          </div>

          <KnobPanel stove={stove} levels={f.levels} ovenTemp={f.oven_temp} ovenMode={f.oven_mode}
            lamps={Object.entries(stove?.lamps ?? {}).map(([name, l]) => ({ name, ...l, on: f.lamps?.[name] }))} />

          <div className="flex items-start gap-3">
            <dl className="grid min-w-0 flex-1 grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
              <dt className="text-muted">{t("status.hob")}</dt>
              <dd className={clsx("text-right", f.hob_on && "text-heat")}>{yesNo(f.hob_on)}</dd>
              <dt className="text-muted">{t("status.oven")}</dt>
              <dd className={clsx("text-right", f.oven_on && "text-heat")}>{yesNo(f.oven_on)}</dd>
              <dt className="text-muted">{t("status.person")}</dt>
              <dd className="text-right">{f.person == null ? t("common.unknown") : f.person ? t("common.yes") : t("common.no")}</dd>
              <dt className="text-muted">{t("status.pictureMode")}</dt>
              <dd className="text-right">{f.mode ? t(`picture.${f.mode}`, { defaultValue: f.mode }) : t("common.none")}</dd>
              <dt className="text-muted">{t("status.cameraState")}</dt>
              <dd className={clsx("text-right", f.camera && f.camera !== "in_place" && "text-warm")}>
                {f.camera ? t(`camera.${f.camera}`, { defaultValue: f.camera }) : t("common.none")}
              </dd>
            </dl>
            {stove?.oven_window && <OvenWindow lit={f.oven_window?.lit} ratio={f.oven_window?.ratio} />}
          </div>
          {issues.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {issues.map((i) => <Badge key={i} tone="warm">{t(`issue.${i}`, { defaultValue: i })}</Badge>)}
            </div>
          )}
          <p className="text-xs text-faint">{t("frames.keys")}</p>
        </div>
      </div>
    </div>
  );
}
