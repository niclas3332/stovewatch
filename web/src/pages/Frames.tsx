import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { useWindowVirtualizer } from "@tanstack/react-virtual";
import clsx from "clsx";
import {
  ChevronLeft, ChevronRight, CircleDot, CookingPot, Download, File, FileText, Flame, Gauge, GraduationCap, Image,
  Moon, Tag, TriangleAlert, User, X,
} from "lucide-react";
import { type ReactNode, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useSearchParams } from "react-router";
import { KnobPanel, OvenWindow } from "../components/Stove";
import { Badge, ErrorText, Loading } from "../components/ui";
import { api } from "../lib/api";
import { bytes, clockSeconds, dateLabel, dayToIso } from "../lib/format";
import { useStove } from "../lib/stove";

// Every file of the captures dir (GET /api/files*), see files.py on the server.
const KINDS = ["frame", "stove", "panel", "knob", "learn", "sample", "data", "other"] as const;
type Kind = (typeof KINDS)[number];
const CHECKS = ["on", "person", "issues"] as const;
type CheckFilter = (typeof CHECKS)[number];

/** What the check saw for a full frame (from the day's log). */
type Check = {
  mode: string | null;
  camera: string | null;
  hob_on: boolean | null;
  oven_on: boolean | null;
  levels: Record<string, string | null>;
  oven_temp: string | null;
  oven_mode: string | null;
  person: boolean | null;
  issues: string[];
  lamps?: Record<string, boolean | null>;
  oven_window?: { lit: boolean | null; ratio?: number } | null;
};

type FileItem = {
  path: string;
  kind: Kind;
  time: string; // local time
  day: string; // YYYYMMDD
  size: number;
  stamp?: string;
  knob?: string;
  mode?: string;
  state?: string;
  run?: string;
  step?: number;
  label?: string;
  check?: Check;
};

type Summary = {
  total: number;
  bytes: number;
  kinds: Record<Kind, number>;
  days: { day: string; count: number; kinds: Record<Kind, number> }[];
  knobs: Record<string, number>;
  modes: Record<string, number>;
  states: Record<string, number>;
};

const KIND_ICON: Record<Kind, typeof Image> = {
  frame: Image, stove: CookingPot, panel: Gauge, knob: CircleDot, learn: GraduationCap, sample: Tag, data: FileText, other: File,
};
const isPicture = (f: FileItem) => /\.(jpe?g|png)$/i.test(f.path);
const fileName = (f: FileItem) => f.path.split("/").pop() ?? f.path;
const thumb = (f: FileItem, w: number) => `/api/files/thumb/${f.path}?w=${w}`;
const raw = (f: FileItem) => `/api/files/raw/${f.path}`;
const issuesOf = (c: Check | undefined) => (c?.issues ?? []).filter((i) => i !== "person_in_front");

/** Small symbols on a thumbnail of a full frame: stove on, person, dark, problems. */
function Marks({ c }: { c: Check | undefined }) {
  if (!c) return null;
  return (
    <span className="flex gap-1 [&>svg]:size-5 [&>svg]:rounded-md [&>svg]:bg-page/75 [&>svg]:p-[3px]">
      {(c.hob_on || c.oven_on) && <Flame className="text-heat" />}
      {c.person && <User className="text-signal" />}
      {c.mode && c.mode !== "color" && <Moon className="text-muted" />}
      {issuesOf(c).length > 0 && <TriangleAlert className="text-warm" />}
    </span>
  );
}

type Row =
  | { type: "day"; key: string; day: string; count: number }
  | { type: "hour"; key: string; hour: string }
  | { type: "grid"; key: string; items: FileItem[] };

const GAP = 8;
const DAY_H = 44;
const HOUR_H = 30;

export default function Frames() {
  const { t } = useTranslation();
  const [params, setParams] = useSearchParams();
  const kind = (params.get("kind") as Kind | null) ?? null;
  const day = params.get("day");
  const knob = params.get("knob");
  const mode = params.get("mode");
  const state = params.get("state");
  const check = (params.get("check") as CheckFilter | null) ?? null;
  const open = params.get("open");

  const set = useCallback((changes: Record<string, string | null>, push = false) => {
    setParams((p) => {
      const next = new URLSearchParams(p);
      for (const [k, v] of Object.entries(changes)) {
        if (v == null) next.delete(k);
        else next.set(k, v);
      }
      return next;
    }, { replace: !push });
  }, [setParams]);

  const summary = useQuery({ queryKey: ["files-summary"], queryFn: () => api<Summary>("/api/files/summary"), refetchInterval: 60_000 });
  const filters = { kind, day, knob, mode, state, check };
  const list = useInfiniteQuery({
    queryKey: ["files", filters],
    initialPageParam: null as string | null,
    queryFn: ({ pageParam }) => {
      const q = new URLSearchParams({ limit: "240" });
      for (const [k, v] of Object.entries(filters)) if (v) q.set(k, v);
      if (pageParam) q.set("cursor", pageParam);
      return api<{ items: FileItem[]; next: string | null }>(`/api/files?${q}`);
    },
    getNextPageParam: (last) => last.next,
    refetchInterval: 60_000,
  });
  const items = useMemo(() => list.data?.pages.flatMap((p) => p.items) ?? [], [list.data]);

  // grid columns from the width of the list
  const listRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = listRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, [summary.isSuccess]);
  const cols = width >= 1280 ? 8 : width >= 1024 ? 6 : width >= 640 ? 4 : 3;
  const cell = width ? (width - GAP * (cols - 1)) / cols : 120;

  const dayCount = useMemo(() => {
    const out: Record<string, number> = {};
    for (const d of summary.data?.days ?? []) out[d.day] = kind ? d.kinds[kind] : d.count;
    return out;
  }, [summary.data, kind]);
  const filtered = !!(knob || mode || state || check);

  const rows = useMemo(() => {
    const out: Row[] = [];
    let curDay = "";
    let curHour = "";
    let grid: FileItem[] = [];
    const flush = () => {
      if (grid.length) out.push({ type: "grid", key: `g-${grid[0].path}`, items: grid });
      grid = [];
    };
    for (const f of items) {
      const hour = f.time.slice(11, 13);
      if (f.day !== curDay) {
        flush();
        curDay = f.day;
        curHour = "";
        out.push({ type: "day", key: `d-${f.day}`, day: f.day, count: dayCount[f.day] ?? 0 });
      }
      if (hour !== curHour) {
        flush();
        curHour = hour;
        out.push({ type: "hour", key: `h-${f.day}-${hour}`, hour });
      }
      grid.push(f);
      if (grid.length === cols) flush();
    }
    flush();
    return out;
  }, [items, cols, dayCount]);

  const virtual = useWindowVirtualizer({
    count: rows.length,
    estimateSize: (i) => (rows[i].type === "grid" ? cell + GAP : rows[i].type === "day" ? DAY_H : HOUR_H),
    overscan: 6,
    scrollMargin: listRef.current?.offsetTop ?? 0,
  });
  useEffect(() => virtual.measure(), [cell, virtual]);
  const virtualRows = virtual.getVirtualItems();
  const lastShown = virtualRows[virtualRows.length - 1]?.index ?? 0;
  useEffect(() => {
    if (lastShown >= rows.length - 4 && list.hasNextPage && !list.isFetchingNextPage) void list.fetchNextPage();
  }, [lastShown, rows.length, list]);

  if (summary.isPending) return <Loading />;
  if (summary.isError) return <ErrorText error={summary.error} />;
  const s = summary.data;
  if (!s.total) return <p className="text-sm text-muted">{t("frames.noData")}</p>;
  const counts = day ? (s.days.find((d) => d.day === day)?.kinds ?? null) : s.kinds;
  const shownKinds = KINDS.filter((k) => k !== "other" || s.kinds.other > 0);
  const chip = (active: boolean) =>
    clsx("shrink-0 rounded-full border px-3 py-1 text-sm disabled:opacity-40",
      active ? "border-signal bg-signal/15 text-ink" : "border-line text-muted hover:text-ink");
  const select = "rounded-lg border border-line bg-panel px-2.5 py-1.5 text-sm";
  const pickKind = (k: Kind | null) => set({ kind: k, knob: null, mode: null, state: null, check: null });

  return (
    <div className="space-y-4">
      <div className="space-y-3">
        <div className="-mx-1 flex gap-1.5 overflow-x-auto px-1 pb-1">
          <button className={chip(!kind)} onClick={() => pickKind(null)}>
            {t("frames.kind.all")} <span className="text-faint">{day ? (s.days.find((d) => d.day === day)?.count ?? 0) : s.total}</span>
          </button>
          {shownKinds.map((k) => {
            const Icon = KIND_ICON[k];
            return (
              <button key={k} className={clsx(chip(kind === k), "inline-flex items-center gap-1.5")} onClick={() => pickKind(k)}
                disabled={!counts?.[k] && kind !== k}>
                <Icon className="size-3.5" />{t(`frames.kind.${k}`)} <span className="text-faint">{counts?.[k] ?? 0}</span>
              </button>
            );
          })}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select value={day ?? ""} onChange={(e) => set({ day: e.target.value || null })} aria-label={t("history.day")} className={select}>
            <option value="">{t("frames.allDays")}</option>
            {s.days.filter((d) => (kind ? d.kinds[kind] : d.count) > 0).map((d) => (
              <option key={d.day} value={d.day}>{dateLabel(dayToIso(d.day))} ({kind ? d.kinds[kind] : d.count})</option>
            ))}
          </select>
          {kind === "knob" && (
            <>
              <select value={knob ?? ""} onChange={(e) => set({ knob: e.target.value || null })} aria-label={t("frames.knob")} className={select}>
                <option value="">{t("frames.allKnobs")}</option>
                {Object.entries(s.knobs).map(([k, n]) => <option key={k} value={k}>{k} ({n})</option>)}
              </select>
              <select value={mode ?? ""} onChange={(e) => set({ mode: e.target.value || null })} aria-label={t("status.pictureMode")} className={select}>
                <option value="">{t("frames.allModes")}</option>
                {Object.entries(s.modes).map(([k, n]) => <option key={k} value={k}>{t(`picture.${k}`, { defaultValue: k })} ({n})</option>)}
              </select>
              <select value={state ?? ""} onChange={(e) => set({ state: e.target.value || null })} aria-label={t("diag.state")} className={select}>
                <option value="">{t("frames.allStates")}</option>
                {Object.entries(s.states).map(([k, n]) => <option key={k} value={k}>{t(`frames.state.${k}`, { defaultValue: k })} ({n})</option>)}
              </select>
            </>
          )}
          {(kind === "frame" || kind === "panel") && CHECKS.map((c) => (
            <button key={c} className={chip(check === c)} onClick={() => set({ check: check === c ? null : c })}>
              {t(`frames.filter.${c}`)}
            </button>
          ))}
          <span className="ml-auto text-xs text-faint">{t("frames.total", { count: s.total, size: bytes(s.bytes) })}</span>
        </div>
      </div>

      {list.isError && <ErrorText error={list.error} />}
      {list.isPending && <Loading />}
      {list.isSuccess && !items.length && <p className="text-sm text-muted">{t("frames.none")}</p>}
      {filtered && list.isSuccess && items.length > 0 && <p className="text-xs text-faint">{t("frames.filteredHint")}</p>}

      <div ref={listRef} className="relative" style={{ height: virtual.getTotalSize() }}>
        {virtualRows.map((v) => {
          const row = rows[v.index];
          return (
            <div key={row.key} data-index={v.index} ref={virtual.measureElement} className="absolute left-0 top-0 w-full"
              style={{ transform: `translateY(${v.start - virtual.options.scrollMargin}px)` }}>
              {row.type === "day" && (
                <h2 className="flex items-baseline gap-2 pb-1 pt-3 font-display text-lg font-semibold">
                  {dateLabel(dayToIso(row.day))}
                  {!filtered && <span className="text-sm font-normal text-faint">{t("frames.files", { count: row.count })}</span>}
                </h2>
              )}
              {row.type === "hour" && <h3 className="pb-1.5 pt-1 text-sm font-semibold text-muted">{row.hour}:00</h3>}
              {row.type === "grid" && (
                <div className="grid pb-2" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`, gap: GAP }}>
                  {row.items.map((f) => (
                    <Tile key={f.path} f={f} size={cell} showKind={!kind} onOpen={() => set({ open: f.path }, true)} />
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>
      {list.isFetchingNextPage && <Loading />}

      {open && (
        <Viewer items={items} path={open} hasMore={!!list.hasNextPage} loadMore={() => void list.fetchNextPage()}
          onMove={(p) => set({ open: p })} onClose={() => set({ open: null })} />
      )}
    </div>
  );
}

function Tile({ f, size, showKind, onOpen }: { f: FileItem; size: number; showKind: boolean; onOpen: () => void }) {
  const { t } = useTranslation();
  const Icon = KIND_ICON[f.kind];
  const w = size * (window.devicePixelRatio || 1) > 260 ? 480 : 260;
  return (
    <button onClick={onOpen} title={f.path}
      className="group relative aspect-square overflow-hidden rounded-lg bg-raised ring-1 ring-line hover:ring-signal focus-visible:ring-2 focus-visible:ring-signal">
      {isPicture(f) ? (
        <img src={thumb(f, w)} alt={fileName(f)} loading="lazy" decoding="async"
          className={clsx("block size-full", f.kind === "knob" || f.kind === "learn" ? "object-contain p-1" : "object-cover")} />
      ) : (
        <span className="flex size-full flex-col items-center justify-center gap-1.5 p-2 text-center">
          <Icon className="size-7 text-muted" />
          <span className="break-all text-[11px] leading-tight text-muted">{fileName(f)}</span>
        </span>
      )}
      <span className="absolute bottom-1 left-1 rounded-md bg-page/75 px-1 py-0.5 text-[11px] tabular-nums">
        {clockSeconds(f.time)}
      </span>
      <span className="absolute right-1 top-1 flex gap-1">
        {f.kind === "frame" || f.kind === "panel" ? <Marks c={f.check} /> : null}
        {f.kind === "knob" && (
          <span className={clsx("rounded-md bg-page/75 px-1 py-0.5 text-[11px]",
            f.state === "turned" ? "text-heat" : f.state === "zero" ? "text-good" : "text-muted")}>
            {f.knob}
          </span>
        )}
        {f.kind === "learn" && <span className="rounded-md bg-page/75 px-1 py-0.5 text-[11px] text-good">{f.label}</span>}
        {showKind && isPicture(f) && (
          <span title={t(`frames.kind.${f.kind}`)} className="rounded-md bg-page/75 p-[3px]"><Icon className="size-3.5 text-muted" /></span>
        )}
      </span>
    </button>
  );
}

function Viewer({ items, path, hasMore, loadMore, onMove, onClose }: {
  items: FileItem[]; // newest first, as on the page
  path: string;
  hasMore: boolean;
  loadMore: () => void;
  onMove: (path: string) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const stove = useStove().data;
  const [view, setView] = useState<"whole" | "panel" | "stove">("whole");
  const index = items.findIndex((f) => f.path === path);
  const f = items[index];
  // arrow right = later in time = towards the start of the list
  const step = useCallback((d: number) => {
    const next = items[index - d];
    if (next) onMove(next.path);
    else if (d < 0 && hasMore) loadMore();
  }, [items, index, onMove, hasMore, loadMore]);
  useEffect(() => {
    if (index >= items.length - 3 && hasMore) loadMore();
  }, [index, items.length, hasMore, loadMore]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowRight") step(1);
      else if (e.key === "ArrowLeft") step(-1);
      else if (e.key.toLowerCase() === "b") setView((v) => (v === "panel" ? "whole" : "panel"));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, step]);

  const name = path.split("/").pop() ?? path;
  const shown = f ?? { path, kind: "other" as Kind, time: "", day: "", size: 0 };
  const isFrame = shown.kind === "frame";
  let src: string | null = null;
  if (isPicture(shown)) {
    if (isFrame && view === "panel") src = `/api/files/raw/${path.replace(/\.jpg$/, "_panel.jpg")}`;
    else if (isFrame && view === "stove") src = `/api/frames/${name.slice(0, 8)}/${name}?stove=1&w=1600`;
    else if (shown.kind === "knob" || shown.kind === "learn") src = raw(shown);
    else src = thumb(shown, 1920);
  }
  const c = shown.check;
  const yesNo = (v: boolean | null) => (v == null ? t("common.unknown") : v ? t("common.on") : t("common.off"));
  const issues = issuesOf(c).filter((i) => !(i === "no_picture" || i === "camera_moved" || i === "camera_offline"));
  const facts: [string, ReactNode][] = [];
  if (shown.kind === "knob") {
    facts.push([t("frames.knob"), shown.knob], [t("status.pictureMode"), t(`picture.${shown.mode}`, { defaultValue: shown.mode })],
      [t("diag.state"), t(`frames.state.${shown.state}`, { defaultValue: shown.state })]);
  }
  if (shown.kind === "learn") {
    facts.push([t("frames.run"), shown.run], [t("frames.step"), String((shown.step ?? 0) + 1)], [t("frames.label"), shown.label]);
  }

  return (
    <div className="fixed inset-0 z-50 bg-page/90 p-2 sm:p-3" onClick={onClose}>
      <div className="mx-auto grid h-full w-full max-w-[1900px] grid-rows-[minmax(0,1fr)_auto] gap-4 overflow-auto rounded-xl border border-line bg-panel p-3 sm:p-4 lg:grid-cols-[minmax(0,1fr)_20rem] lg:grid-rows-1 lg:overflow-hidden"
        onClick={(e) => e.stopPropagation()}>
        <div className="relative flex min-h-[40vh] items-center justify-center">
          {src ? (
            <img src={src} alt={name} className={clsx("max-h-full w-full rounded-lg object-contain",
              (shown.kind === "knob" || shown.kind === "learn") && "[image-rendering:pixelated]")} />
          ) : (
            <TextFile path={path} />
          )}
          <button onClick={() => step(-1)} disabled={index >= items.length - 1 && !hasMore} aria-label={t("frames.earlier")}
            className="absolute left-1 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronLeft /></button>
          <button onClick={() => step(1)} disabled={index <= 0} aria-label={t("frames.later")}
            className="absolute right-1 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronRight /></button>
        </div>

        <div className="min-h-0 space-y-4 lg:overflow-auto">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="font-display text-xl font-semibold">{shown.time ? clockSeconds(shown.time) : name}</div>
              {shown.day && <div className="text-sm text-muted">{dateLabel(dayToIso(shown.day))} · {t(`frames.kind.${shown.kind}`)}</div>}
            </div>
            <button onClick={onClose} aria-label={t("history.close")} className="text-muted hover:text-ink"><X /></button>
          </div>

          {isFrame && (
            <div className="grid grid-cols-3 gap-1 rounded-lg bg-raised p-1">
              {(["whole", "panel", "stove"] as const).map((v) => (
                <button key={v} onClick={() => setView(v)}
                  className={clsx("rounded-md px-2 py-1.5 text-sm", view === v ? "bg-panel text-ink" : "text-muted hover:text-ink")}>
                  {t(`frames.view.${v}`)}
                </button>
              ))}
            </div>
          )}

          {c && (
            <>
              <KnobPanel stove={stove} levels={c.levels} ovenTemp={c.oven_temp} ovenMode={c.oven_mode}
                lamps={Object.entries(stove?.lamps ?? {}).map(([n, l]) => ({ name: n, ...l, on: c.lamps?.[n] }))} />
              <div className="flex items-start gap-3">
                <dl className="grid min-w-0 flex-1 grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
                  <dt className="text-muted">{t("status.hob")}</dt>
                  <dd className={clsx("text-right", c.hob_on && "text-heat")}>{yesNo(c.hob_on)}</dd>
                  <dt className="text-muted">{t("status.oven")}</dt>
                  <dd className={clsx("text-right", c.oven_on && "text-heat")}>{yesNo(c.oven_on)}</dd>
                  <dt className="text-muted">{t("status.person")}</dt>
                  <dd className="text-right">{c.person == null ? t("common.unknown") : c.person ? t("common.yes") : t("common.no")}</dd>
                  <dt className="text-muted">{t("status.pictureMode")}</dt>
                  <dd className="text-right">{c.mode ? t(`picture.${c.mode}`, { defaultValue: c.mode }) : t("common.none")}</dd>
                  <dt className="text-muted">{t("status.cameraState")}</dt>
                  <dd className={clsx("text-right", c.camera && c.camera !== "in_place" && "text-warm")}>
                    {c.camera ? t(`camera.${c.camera}`, { defaultValue: c.camera }) : t("common.none")}
                  </dd>
                </dl>
                {stove?.oven_window && <OvenWindow lit={c.oven_window?.lit} ratio={c.oven_window?.ratio} />}
              </div>
              {issues.length > 0 && (
                <div className="flex flex-wrap gap-1">
                  {issues.map((i) => <Badge key={i} tone="warm">{t(`issue.${i}`, { defaultValue: i })}</Badge>)}
                </div>
              )}
            </>
          )}

          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
            {facts.map(([k, v]) => (
              <div key={k} className="contents"><dt className="text-muted">{k}</dt><dd className="text-right">{v}</dd></div>
            ))}
            <dt className="text-muted">{t("frames.file")}</dt>
            <dd className="break-all text-right font-mono text-xs leading-5">{path}</dd>
            <dt className="text-muted">{t("frames.size")}</dt>
            <dd className="text-right">{bytes(shown.size)}</dd>
          </dl>
          <a href={raw(shown)} download={name} className="inline-flex items-center gap-1.5 text-sm text-muted hover:text-ink">
            <Download className="size-4" />{t("frames.download")}
          </a>
          <p className="text-xs text-faint max-lg:hidden">{t("frames.keys")}</p>
        </div>
      </div>
    </div>
  );
}

const TEXT_HEAD = 200_000;

/** A data file as text (big logs: only the start, the whole file is a download). */
function TextFile({ path }: { path: string }) {
  const { t } = useTranslation();
  const text = useQuery({
    queryKey: ["file-text", path],
    queryFn: async () => {
      const res = await fetch(`/api/files/raw/${path}?head=${TEXT_HEAD}`, { credentials: "same-origin" });
      if (!res.ok) throw new Error(res.statusText);
      return res.text();
    },
  });
  if (text.isPending) return <Loading />;
  if (text.isError) return <ErrorText error={text.error} />;
  let shown = text.data;
  if (path.endsWith(".json")) {
    try {
      shown = JSON.stringify(JSON.parse(shown), null, 2);
    } catch {
      // cut off or not JSON: as it is
    }
  }
  return (
    <div className="flex h-full w-full flex-col gap-2">
      <pre className="min-h-0 flex-1 overflow-auto rounded-lg bg-raised p-3 text-xs leading-relaxed">{shown}</pre>
      {text.data.length >= TEXT_HEAD && <p className="text-xs text-faint">{t("frames.textCut")}</p>}
    </div>
  );
}
