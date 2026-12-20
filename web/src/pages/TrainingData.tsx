import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useWindowVirtualizer } from "@tanstack/react-virtual";
import clsx from "clsx";
import { Check, CircleAlert, Expand, ListChecks, LoaderCircle, Pencil, Trash2, Undo2, X } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useValueText } from "../components/Ml";
import { ErrorText, Loading } from "../components/ui";
import { api, type MlSample, type MlSamples, type MlTraining, type SetupState } from "../lib/api";
import { LIGHTS } from "../lib/ml";
import { capitalize, knobType, useStove } from "../lib/stove";
import {
  NO_FILTERS,
  type SampleFilters,
  buildRows,
  bulkAction,
  cardsPerRow,
  groupByElement,
  lampShortNames,
  sampleQuery,
  sortElements,
  toggled,
  totals,
} from "../lib/trainingData";

const PAGE = 120;
const GAP = 12;
const HEAD_H = 76;

type Change = { ids: number[]; excluded?: boolean; label?: string };

/** "20.12., 10:00" */
const when = (iso: string) =>
  new Date(iso).toLocaleString([], { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });

/** Short name of an element on this page: plate place, "Temperature", "Function", lamps as on the setup page. */
function useSampleName() {
  const { t } = useTranslation();
  const stove = useStove().data;
  const setup = useQuery({ queryKey: ["setup"], queryFn: () => api<SetupState>("/api/setup"), refetchOnWindowFocus: false });
  const lamps = useMemo(() => lampShortNames(setup.data?.setup.lamps), [setup.data]);
  return useCallback((element: string) => {
    const [kind, name = ""] = element.split(":");
    const knob = (n: string) => {
      const type = knobType(stove, n);
      if (type === "temperature") return t("ml.samples.temperature");
      if (type === "mode") return t("ml.samples.mode");
      const plate = stove?.plates[n];
      return plate ? capitalize(t(`plate.${plate}`)) : n;
    };
    if (kind === "knob") return knob(name);
    if (kind === "covered") return t("ml.covered", { knob: knob(name) });
    if (kind === "window") return t("ml.window");
    if (kind === "lamp") return lamps[name] ? t("setup.lampShort", { n: lamps[name] }) : name;
    return element;
  }, [t, stove, lamps]);
}

function useLightText() {
  const { t } = useTranslation();
  return (light: string) =>
    light === "unknown" ? t("ml.samples.lightUnknown")
      : t(`learn.lightText.${light}`, { defaultValue: t(`learn.mode.${light}`, { defaultValue: light }) });
}

/**
 * Training data: every picture the models learn from, grouped by part, newest first. Wrong ones can be taken out
 * (the file stays, it can be taken back), relabelled, or removed several at once. Mounted inside the settings layout
 * (title there), so no own header.
 */
export default function TrainingData() {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const name = useSampleName();
  const value = useValueText();
  const lightText = useLightText();
  const [filters, setFilters] = useState<SampleFilters>(NO_FILTERS);
  const [selecting, setSelecting] = useState(false);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [open, setOpen] = useState<MlSample | null>(null);
  const [note, setNote] = useState<MlTraining | null>(null);

  const list = useInfiniteQuery({
    queryKey: ["ml-samples", filters],
    initialPageParam: 0,
    queryFn: ({ pageParam }) => api<MlSamples>(`/api/ml/samples?${sampleQuery(filters, pageParam, PAGE)}`),
    getNextPageParam: (last) => last.next ?? undefined,
  });
  const first = list.data?.pages[0];
  const items = useMemo(() => list.data?.pages.flatMap((p) => p.items) ?? [], [list.data]);

  const change = useMutation({
    mutationFn: ({ ids, ...body }: Change) =>
      ids.length === 1
        ? api<{ items: MlSample[]; training: MlTraining | null }>(`/api/ml/samples/${ids[0]}`, { method: "PATCH", body: JSON.stringify(body) })
        : api<{ items: MlSample[]; training: MlTraining | null }>("/api/ml/samples", { method: "PATCH", body: JSON.stringify({ ids, ...body }) }),
    onSuccess: (data) => {
      setNote(data.training);
      setSelected(new Set());
      setOpen((o) => (o ? (data.items.find((s) => s.id === o.id) ?? o) : o));
      void qc.invalidateQueries({ queryKey: ["ml-samples"] });
      void qc.invalidateQueries({ queryKey: ["ml"] });
    },
  });

  const set = (next: Partial<SampleFilters>) => {
    setFilters((f) => ({ ...f, ...next }));
    setSelected(new Set());
  };

  // virtual list: rows of cards, as many per row as fit
  const listRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = listRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, [list.isSuccess]);
  const perRow = cardsPerRow(width || 360);
  const cell = width ? (width - GAP * (perRow - 1)) / perRow : 170;
  const groups = useMemo(() => groupByElement(items), [items]);
  const rows = useMemo(() => buildRows(groups, perRow), [groups, perRow]);
  const virtual = useWindowVirtualizer({
    count: rows.length,
    estimateSize: (i) => (rows[i].kind === "head" ? HEAD_H : cell + 112 + GAP),
    overscan: 4,
    scrollMargin: listRef.current?.offsetTop ?? 0,
  });
  useEffect(() => virtual.measure(), [cell, virtual]);
  const shown = virtual.getVirtualItems();
  const lastShown = shown[shown.length - 1]?.index ?? 0;
  useEffect(() => {
    if (lastShown >= rows.length - 3 && list.hasNextPage && !list.isFetchingNextPage) void list.fetchNextPage();
  }, [lastShown, rows.length, list]);

  const counts = first?.counts ?? {};
  const sums = totals(counts);
  const elementChoices = sortElements(Object.keys(first?.elements ?? {}).filter((e) => sums[e] || filters.element === e || first?.elements[e].in_setup));
  const labelChoices = filters.element ? (first?.elements[filters.element]?.labels ?? Object.keys(counts[filters.element] ?? {})) : [];
  const filtered = JSON.stringify(filters) !== JSON.stringify(NO_FILTERS);
  const select = "h-10 min-w-0 rounded-lg border border-line bg-panel px-2.5 text-sm";
  const toggle = (on: boolean) => clsx("flex h-10 items-center gap-2 rounded-lg border px-3 text-sm",
    on ? "border-signal bg-signal/15 text-ink" : "border-line text-muted hover:text-ink");
  const action = bulkAction(items, selected);

  return (
    <div className="space-y-4 pb-24">
      <p className="text-sm leading-relaxed text-muted">{t("ml.samples.intro")}</p>

      <div className="space-y-2">
        <div className="grid grid-cols-2 gap-2 sm:flex sm:flex-wrap">
          <select value={filters.element} onChange={(e) => set({ element: e.target.value, label: "" })} aria-label={t("ml.samples.element")} className={select}>
            <option value="">{t("ml.samples.element")}: {t("ml.samples.all")}</option>
            {elementChoices.map((e) => <option key={e} value={e}>{name(e)} ({sums[e] ?? 0})</option>)}
          </select>
          <select value={filters.label} onChange={(e) => set({ label: e.target.value })} aria-label={t("ml.samples.value")} className={select}
            disabled={!filters.element}>
            <option value="">{t("ml.samples.value")}: {t("ml.samples.all")}</option>
            {labelChoices.map((l) => <option key={l} value={l}>{value(filters.element, l)} ({counts[filters.element]?.[l] ?? 0})</option>)}
          </select>
          <select value={filters.source} onChange={(e) => set({ source: e.target.value })} aria-label={t("ml.samples.source")} className={select}>
            <option value="">{t("ml.samples.source")}: {t("ml.samples.all")}</option>
            {(first?.sources ?? []).map((s) => <option key={s} value={s}>{t(`ml.sourceKind.${s}`, { defaultValue: s })}</option>)}
          </select>
          <select value={filters.light} onChange={(e) => set({ light: e.target.value })} aria-label={t("ml.samples.light")} className={select}>
            <option value="">{t("ml.samples.light")}: {t("ml.samples.all")}</option>
            {[...LIGHTS, "ir", "unknown"].map((l) => <option key={l} value={l}>{lightText(l)}</option>)}
          </select>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button className={toggle(filters.doubt)} onClick={() => set({ doubt: !filters.doubt })} aria-pressed={filters.doubt}>
            <CircleAlert className="size-4" />{t("ml.samples.doubt")}
          </button>
          <button className={toggle(filters.showExcluded)} onClick={() => set({ showExcluded: !filters.showExcluded })} aria-pressed={filters.showExcluded}>
            <Trash2 className="size-4" />{t("ml.samples.showExcluded")}
          </button>
          <button className={toggle(selecting)} onClick={() => { setSelecting(!selecting); setSelected(new Set()); }} aria-pressed={selecting}>
            <ListChecks className="size-4" />{t("ml.samples.select")}
          </button>
          {filtered && (
            <button onClick={() => set(NO_FILTERS)} className="h-10 px-2 text-sm text-muted underline-offset-2 hover:text-ink hover:underline">
              {t("ml.samples.reset")}
            </button>
          )}
          {first && <span className="ml-auto text-sm tabular-nums text-faint">{t("ml.samples.count", { count: first.total })}</span>}
        </div>
      </div>

      {note && (
        <p role="status" className="flex items-center gap-2 rounded-xl bg-good/15 px-4 py-3 text-sm text-good">
          <Check className="size-4 shrink-0" />{t("ml.samples.changed")}
          {note.due_in_s != null && <span className="text-good/80">({t("ml.trainingState.due", { s: note.due_in_s })})</span>}
        </p>
      )}
      {change.isError && <ErrorText error={change.error} />}
      {list.isError && <ErrorText error={list.error} />}
      {list.isPending && <Loading />}
      {list.isSuccess && !items.length && (
        <p className="rounded-xl border border-line bg-panel p-4 text-sm text-muted">
          {filtered ? t("ml.samples.empty") : t("ml.samples.emptyAll")}
        </p>
      )}

      <div ref={listRef} className="relative" style={{ height: virtual.getTotalSize() }}>
        {shown.map((v) => {
          const row = rows[v.index];
          return (
            <div key={`${row.element}-${v.index}`} data-index={v.index} ref={virtual.measureElement} className="absolute left-0 top-0 w-full"
              style={{ transform: `translateY(${v.start - virtual.options.scrollMargin}px)` }}>
              {row.kind === "head" ? (
                <GroupHead element={row.element} name={name(row.element)} counts={counts[row.element] ?? {}} filters={filters}
                  selecting={selecting} onLabel={(l) => set({ element: row.element, label: filters.label === l && filters.element === row.element ? "" : l })}
                  onSelectAll={() => setSelected(new Set([...selected, ...items.filter((s) => s.element === row.element).map((s) => s.id)]))} />
              ) : (
                <div className="grid pb-3" style={{ gridTemplateColumns: `repeat(${perRow}, minmax(0, 1fr))`, gap: GAP }}>
                  {row.items.map((s) => (
                    <SampleCard key={s.id} s={s} selecting={selecting} selected={selected.has(s.id)} busy={change.isPending}
                      lightText={lightText}
                      onToggle={() => setSelected(toggled(selected, s.id))} onOpen={() => setOpen(s)}
                      onExclude={(excluded) => change.mutate({ ids: [s.id], excluded })} />
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>
      {list.isFetchingNextPage && <Loading />}

      {selecting && (
        <div className="fixed inset-x-0 bottom-0 z-40 border-t border-line bg-panel/95 px-4 py-3 backdrop-blur">
          <div className="mx-auto flex max-w-4xl items-center gap-2">
            <span className="min-w-0 flex-1 text-sm">{t("ml.samples.selected", { count: selected.size })}</span>
            <button onClick={() => { setSelecting(false); setSelected(new Set()); }}
              className="h-11 rounded-xl border border-line px-4 text-sm text-muted hover:text-ink">{t("ml.samples.cancel")}</button>
            <button disabled={!selected.size || change.isPending}
              onClick={() => change.mutate({ ids: [...selected], excluded: action === "remove" })}
              className={clsx("flex h-11 items-center gap-2 rounded-xl px-4 text-sm font-medium disabled:opacity-40",
                action === "remove" ? "bg-heat text-page" : "bg-good text-page")}>
              {change.isPending ? <LoaderCircle className="size-4 animate-spin" /> : action === "remove" ? <Trash2 className="size-4" /> : <Undo2 className="size-4" />}
              {action === "remove" ? t("ml.samples.remove") : t("ml.samples.restore")}
            </button>
          </div>
        </div>
      )}

      {open && (
        <SampleSheet s={open} name={name(open.element)} labels={first?.elements[open.element]?.labels ?? []} busy={change.isPending}
          lightText={lightText} onClose={() => setOpen(null)} onChange={(c) => change.mutate({ ids: [open.id], ...c })} />
      )}
    </div>
  );
}

function GroupHead({ element, name, counts, filters, selecting, onLabel, onSelectAll }: {
  element: string;
  name: string;
  counts: Record<string, number>;
  filters: SampleFilters;
  selecting: boolean;
  onLabel: (label: string) => void;
  onSelectAll: () => void;
}) {
  const { t } = useTranslation();
  const value = useValueText();
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  return (
    <div className="pb-2 pt-3">
      <div className="mb-1.5 flex items-baseline gap-2">
        <h2 className="font-display text-lg font-semibold">{name}</h2>
        <span className="text-sm text-faint">{t("ml.samples.count", { count: total })}</span>
        {selecting && (
          <button onClick={onSelectAll} className="ml-auto text-sm text-signal hover:underline">{t("ml.samples.selectGroup")}</button>
        )}
      </div>
      <div className="-mx-1 flex gap-1 overflow-x-auto px-1 pb-1">
        {Object.entries(counts).map(([l, n]) => {
          const on = filters.element === element && filters.label === l;
          return (
            <button key={l} onClick={() => onLabel(l)} aria-pressed={on}
              className={clsx("flex h-7 shrink-0 items-center gap-1.5 rounded-lg px-2 text-xs tabular-nums ring-1",
                on ? "bg-signal/15 text-ink ring-signal" : "bg-raised text-ink ring-transparent hover:ring-line")}>
              <span className="font-medium">{value(element, l)}</span><span className="text-muted">{n}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

function SourceChip({ source }: { source: string }) {
  const { t } = useTranslation();
  return (
    <span className={clsx("inline-flex h-5 shrink-0 items-center rounded px-1.5 text-[11px] font-medium",
      source === "confirmed" ? "bg-good/15 text-good" : source === "correction" ? "bg-warm/15 text-warm"
        : source === "learn" ? "bg-signal/15 text-signal" : "bg-white/10 text-muted")}>
      {t(`ml.sourceKind.${source}`, { defaultValue: source })}
    </span>
  );
}

function DoubtChip({ s }: { s: MlSample }) {
  const { t } = useTranslation();
  const value = useValueText();
  if (!s.doubt) return null;
  return (
    <span className="inline-flex items-center gap-1 rounded-md bg-page/85 px-1.5 py-0.5 text-[11px] text-warm">
      <CircleAlert className="size-3 shrink-0" />
      {s.model ? t("ml.samples.modelPct", { value: value(s.element, s.model[0]), pct: Math.round(s.model[1] * 100) })
        : t("ml.samples.doubt")}
    </span>
  );
}

function SampleCard({ s, selecting, selected, busy, lightText, onToggle, onOpen, onExclude }: {
  s: MlSample;
  selecting: boolean;
  selected: boolean;
  busy: boolean;
  lightText: (l: string) => string;
  onToggle: () => void;
  onOpen: () => void;
  onExclude: (excluded: boolean) => void;
}) {
  const { t } = useTranslation();
  const value = useValueText();
  return (
    <div className={clsx("overflow-hidden rounded-xl border bg-panel",
      selected ? "border-signal ring-1 ring-signal" : "border-line", s.excluded && "opacity-60")}>
      <button onClick={selecting ? onToggle : onOpen} aria-pressed={selecting ? selected : undefined}
        aria-label={selecting ? t("ml.samples.select") : t("ml.samples.picture")}
        className="relative block aspect-square w-full bg-raised focus-visible:outline-2 focus-visible:outline-signal">
        <img src={s.image} alt="" loading="lazy" decoding="async" className="block size-full object-contain" />
        {selecting && (
          <span className={clsx("absolute left-1.5 top-1.5 flex size-6 items-center justify-center rounded-md ring-1",
            selected ? "bg-signal text-white ring-signal" : "bg-page/80 ring-line")}>
            {selected && <Check className="size-4" />}
          </span>
        )}
        {s.excluded && (
          <span className="absolute right-1.5 top-1.5 rounded-md bg-page/85 px-1.5 py-0.5 text-[11px] text-heat">{t("ml.samples.excluded")}</span>
        )}
        <span className="absolute bottom-1.5 left-1.5 right-1.5 flex"><DoubtChip s={s} /></span>
      </button>
      <div className="space-y-1.5 p-2">
        <div className="flex items-center justify-between gap-1.5">
          <span className="truncate font-display text-lg font-semibold leading-none">{value(s.element, s.label)}</span>
          <SourceChip source={s.source} />
        </div>
        <div className="truncate text-[11px] text-faint">{when(s.created)} · {lightText(s.light)}</div>
        <div className="grid grid-cols-2 gap-1.5">
          <button onClick={onOpen} disabled={busy} title={t("ml.samples.change")}
            className="flex h-9 items-center justify-center gap-1 rounded-lg border border-line text-xs text-muted hover:text-ink disabled:opacity-40">
            <Pencil className="size-3.5" />{t("ml.samples.changeShort")}
          </button>
          {s.excluded ? (
            <button onClick={() => onExclude(false)} disabled={busy} title={t("ml.samples.restore")}
              className="flex h-9 items-center justify-center gap-1 rounded-lg border border-good/40 text-xs text-good hover:bg-good/10 disabled:opacity-40">
              <Undo2 className="size-3.5" />{t("ml.samples.restoreShort")}
            </button>
          ) : (
            <button onClick={() => onExclude(true)} disabled={busy} title={t("ml.samples.remove")}
              className="flex h-9 items-center justify-center gap-1 rounded-lg border border-line text-xs text-muted hover:border-heat/50 hover:text-heat disabled:opacity-40">
              <Trash2 className="size-3.5" />{t("ml.samples.removeShort")}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

/** One picture large: the crop (and the whole frame it was cut from, if kept), its facts, change value, remove. */
function SampleSheet({ s, name, labels, busy, lightText, onClose, onChange }: {
  s: MlSample;
  name: string;
  labels: string[];
  busy: boolean;
  lightText: (l: string) => string;
  onClose: () => void;
  onChange: (c: { excluded?: boolean; label?: string }) => void;
}) {
  const { t } = useTranslation();
  const value = useValueText();
  const [full, setFull] = useState(false);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center bg-page/80 sm:items-center sm:p-4" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label={name} onClick={(e) => e.stopPropagation()}
        className="max-h-[92vh] w-full overflow-y-auto rounded-t-2xl border border-line bg-panel p-4 pb-6 sm:max-w-xl sm:rounded-2xl">
        <div className="mb-3 flex items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 className="truncate font-display text-lg font-semibold">{name}</h2>
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted">
              <SourceChip source={s.source} />
              <span>{when(s.created)}</span>
              <span>{lightText(s.light)}{s.panel != null && <span className="tabular-nums text-faint"> ({Math.round(s.panel)})</span>}</span>
              {s.excluded && <span className="text-heat">{t("ml.samples.excluded")}</span>}
            </div>
          </div>
          <button onClick={onClose} aria-label={t("ml.samples.close")}
            className="flex size-10 shrink-0 items-center justify-center rounded-lg text-muted hover:text-ink"><X className="size-5" /></button>
        </div>

        <div className="relative overflow-hidden rounded-xl bg-raised">
          <img src={full ? `${s.image}?full=1&w=1600` : s.image} alt={t("ml.samples.picture")}
            className={clsx("mx-auto block w-full object-contain", full ? "max-h-[60vh]" : "aspect-square max-h-[50vh]")} />
          {s.has_frame && (
            <button onClick={() => setFull(!full)}
              className="absolute bottom-2 right-2 flex h-9 items-center gap-1.5 rounded-lg bg-page/85 px-3 text-xs text-ink">
              <Expand className="size-3.5" />{full ? t("ml.samples.picture") : t("ml.samples.full")}
            </button>
          )}
        </div>
        {s.doubt && <div className="mt-2"><DoubtChip s={s} /></div>}

        {labels.length > 0 && (
          <>
            <h3 className="mb-1.5 mt-4 text-xs font-medium text-muted">{t("ml.samples.pickValue")}</h3>
            <div className="grid grid-cols-5 gap-1.5">
              {labels.map((l) => (
                <button key={l} onClick={() => l !== s.label && onChange({ label: l })} disabled={busy} aria-pressed={l === s.label}
                  className={clsx("flex h-11 items-center justify-center rounded-lg px-1 text-sm font-medium ring-1 disabled:opacity-50",
                    l === s.label ? "bg-signal/15 text-ink ring-signal" : "bg-raised text-ink ring-line hover:ring-signal")}>
                  <span className="truncate">{value(s.element, l)}</span>
                </button>
              ))}
            </div>
          </>
        )}

        <button onClick={() => onChange({ excluded: !s.excluded })} disabled={busy}
          className={clsx("mt-4 flex h-12 w-full items-center justify-center gap-2 rounded-xl border font-medium disabled:opacity-40",
            s.excluded ? "border-good/40 text-good hover:bg-good/10" : "border-heat/40 text-heat hover:bg-heat/10")}>
          {busy ? <LoaderCircle className="size-4 animate-spin" /> : s.excluded ? <Undo2 className="size-4" /> : <Trash2 className="size-4" />}
          {s.excluded ? t("ml.samples.restore") : t("ml.samples.remove")}
        </button>
      </div>
    </div>
  );
}
