import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Check, ChevronLeft, ChevronRight, CopyCheck, GraduationCap, ListEnd, LoaderCircle, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useParams } from "react-router";
import { ConfirmNote } from "../components/Confirm";
import { HobMap } from "../components/HobMap";
import { Badge, ErrorText, Loading } from "../components/ui";
import { api, type ConfirmResult, type CookingDay, type CookingPhoto, type CookingSession, type Fix, type PlateEntry, type PlateName, type Plates, type Stove } from "../lib/api";
import { clock, clockSeconds, dateLabel, dayToIso, duration } from "../lib/format";
import { capitalize, knobOf, ovenOff, plateKeys, useStove } from "../lib/stove";

type DayData = { day: string; photos: CookingPhoto[]; sessions: CookingSession[]; labels: string[] };
type Group = CookingSession & { photos: CookingPhoto[] };

const LABEL_TONE: Record<string, "good" | "warm" | "heat" | "signal"> = {
  ok: "good",
  smoke: "warm",
  burnt: "heat",
  boiling_over: "signal",
};

const VESSEL_KEYS: Record<string, string> = { n: "none", t: "pot", d: "pot_lid", p: "pan", o: "other", g: "object" };
const FIX_OPEN_KEY = "stovewatch:fixOpen";
const SESSION_GAP_MS = 5 * 60 * 1000; // a longer break between photos = a new cooking session

const hasPlates = (p: CookingPhoto) => Object.keys(p.plates ?? {}).length > 0;

/** Level per plate: the correction if there is one, else what the camera read. */
function levelsOf(photo: CookingPhoto, stove: Stove | undefined) {
  const out: Partial<Record<PlateName, string | null>> = {};
  for (const [knob, plate] of Object.entries(stove?.plates ?? {})) {
    out[plate] = photo.fix?.levels?.[plate] ?? photo.hob_levels?.[knob] ?? null;
  }
  return out;
}

const tempText = (v: string | null | undefined) => (!v || v === "0" ? "" : v === "max" ? "max" : `${v} °C`);

/** Row of choices for one setting: the active one highlighted, the detected one marked with a dot. */
export function Choices({ values, detected, value, label, onPick, small }: {
  small?: boolean;
  values: string[];
  detected: string | null | undefined;
  value: string | null | undefined;
  label: (v: string) => string;
  onPick: (v: string) => void;
}) {
  const { t } = useTranslation();
  return (
    <div className={values.length === 10 ? "grid grid-cols-10 gap-0.5" : "flex flex-wrap gap-1"}>
      {values.map((v) => (
        <button key={v} onClick={() => onPick(v)} title={v === detected ? t("cooking.detected") : undefined}
          className={clsx("relative rounded-md border", small ? (values.length === 10 ? "py-0.5 text-xs" : "min-w-6 px-1.5 py-0.5 text-xs") : "min-w-8 px-2 py-1 text-sm",
            v === value ? (value !== detected ? "border-warm bg-warm/15 text-ink" : "border-signal bg-signal/15 text-ink")
              : "border-line text-muted hover:border-muted hover:text-ink")}>
          {label(v)}
          {v === detected && <span className="absolute -top-1 left-1/2 size-1.5 -translate-x-1/2 rounded-full bg-signal" />}
        </button>
      ))}
    </div>
  );
}

/** Photos after `index` that still have no plates of their own, within the same cooking session. */
function followingWithoutPlates(all: CookingPhoto[], index: number): string[] {
  const out: string[] = [];
  for (let i = index + 1; i < all.length; i++) {
    if (hasPlates(all[i]) || Date.parse(all[i].time) - Date.parse(all[i - 1].time) > SESSION_GAP_MS) break;
    out.push(all[i].file);
  }
  return out;
}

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
  const stove = useStove().data;
  const q = useQuery({ queryKey: ["cooking", day], queryFn: () => api<DayData>(`/api/cooking/${day}`) });
  const [onlyUnlabeled, setOnlyUnlabeled] = useState(false);
  // false detections (light seen while every knob stood at 0) are hidden unless asked for
  const [showDoubtful, setShowDoubtful] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  const [plate, setPlate] = useState<PlateName | null>(null); // stays selected while browsing
  // "correct detected values" stays open once opened (also after a reload)
  const [fixOpen, setFixOpen] = useState(() => localStorage.getItem(FIX_OPEN_KEY) === "1");
  const toggleFix = useCallback((open: boolean) => {
    setFixOpen(open);
    localStorage.setItem(FIX_OPEN_KEY, open ? "1" : "0");
  }, []);

  const all = useMemo(() => q.data?.photos ?? [], [q.data]);
  // one group per cooking run, newest run first; inside a run the photos go from first to last
  const groups = useMemo<Group[]>(() => {
    const byFile = new Map(all.map((p) => [p.file, p]));
    return (q.data?.sessions ?? [])
      .filter((g) => showDoubtful || !g.doubtful)
      .map((g) => ({
        ...g,
        photos: g.files
          .map((f) => byFile.get(f))
          .filter((p): p is CookingPhoto => !!p && (!onlyUnlabeled || (!p.label && !hasPlates(p)))),
      }))
      .filter((g) => g.photos.length > 0);
  }, [all, q.data, showDoubtful, onlyUnlabeled]);
  const photos = useMemo(() => groups.flatMap((g) => g.photos), [groups]); // order of the viewer
  const doubtfulCount = (q.data?.sessions ?? []).filter((g) => g.doubtful).length;

  const patch = useCallback((files: string[], change: Partial<CookingPhoto>) => {
    qc.setQueryData<DayData>(["cooking", day], (old) =>
      old && { ...old, photos: old.photos.map((p) => (files.includes(p.file) ? { ...p, ...change } : p)) });
    void qc.invalidateQueries({ queryKey: ["cooking"], exact: true });
  }, [qc, day]);

  const label = useMutation({
    mutationFn: ({ file, value }: { file: string; value: string | null }) =>
      api(`/api/cooking/${day}/${file}/label`, { method: "PUT", body: JSON.stringify({ label: value }) }),
    onSuccess: (_, { file, value }) => patch([file], { label: value }),
  });
  const plates = useMutation({
    mutationFn: ({ files, value }: { files: string[]; value: Plates }) =>
      api(`/api/cooking/${day}/plates`, { method: "PUT", body: JSON.stringify({ files, plates: value }) }),
    onSuccess: (_, { files, value }) => patch(files, { plates: value }),
  });

  const fix = useMutation({
    mutationFn: ({ file, value }: { file: string; value: Fix }) =>
      api(`/api/cooking/${day}/${file}/fix`, { method: "PUT", body: JSON.stringify({ fix: value }) }),
    onSuccess: (_, { file, value }) => patch([file], { fix: value }),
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
        <div className="ml-auto flex flex-wrap items-center gap-x-5 gap-y-1">
          {doubtfulCount > 0 && (
            <label className="flex items-center gap-2 text-sm text-muted">
              <input type="checkbox" checked={showDoubtful} onChange={(e) => setShowDoubtful(e.target.checked)} />
              {t("cooking.showDoubtful", { count: doubtfulCount })}
            </label>
          )}
          <label className="flex items-center gap-2 text-sm text-muted">
            <input type="checkbox" checked={onlyUnlabeled} onChange={(e) => setOnlyUnlabeled(e.target.checked)} />
            {t("cooking.onlyUnlabeled")}
          </label>
        </div>
      </div>
      {!groups.length && doubtfulCount > 0 && !showDoubtful && (
        <p className="text-sm text-muted">{t("cooking.onlyDoubtful")}</p>
      )}
      {groups.map((g) => (
        <section key={g.start} className="space-y-2">
          <GroupHeader group={g} />
          <div className={clsx("grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5", g.doubtful && "opacity-60")}>
            {g.photos.map((p) => (
              <button key={p.file} onClick={() => setOpen(p.file)}
                className="group relative overflow-hidden rounded-lg border border-line bg-raised text-left focus-visible:outline-2 focus-visible:outline-signal">
                <img src={`/api/cooking/${day}/${p.file}?w=360`} loading="lazy" alt={p.file}
                  className="aspect-[9/10] w-full object-cover group-hover:opacity-80" />
                <div className="absolute right-1.5 top-1.5">
                  <HobMap size="sm" levels={levelsOf(p, stove)} plates={p.plates} />
                </div>
                <div className="absolute inset-x-0 bottom-0 flex items-center justify-between bg-page/80 px-2 py-1 text-xs">
                  <span>{clockSeconds(p.time)}</span>
                  {p.label && <Badge tone={LABEL_TONE[p.label]}>{t(`cooking.label.${p.label}`)}</Badge>}
                </div>
              </button>
            ))}
          </div>
        </section>
      ))}
      {open && (
        <Viewer day={day} all={all} photos={photos} file={open} labels={q.data.labels} stove={stove}
          plate={plate} onPlate={setPlate} fixOpen={fixOpen} onFixOpen={toggleFix} onClose={() => setOpen(null)} onMove={setOpen}
          onLabel={(file, value) => label.mutate({ file, value })}
          onPlates={(files, value) => plates.mutate({ files, value })}
          onFix={(file, value) => fix.mutate({ file, value })} />
      )}
    </div>
  );
}

/** Which parts were on, from when to when, how many photos; marked if it was a false detection. */
function GroupHeader({ group: g }: { group: Group }) {
  const { t } = useTranslation();
  const parts = g.parts.map((p) => t(p === "hob" ? "status.hob" : "status.oven")).join(" + ") || t("cooking.noSession");
  const end = g.end ?? g.photos[g.photos.length - 1]?.time ?? g.start;
  const minutes = Math.round((Date.parse(end) - Date.parse(g.start)) / 60000);
  return (
    <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 border-b border-line pb-1.5 pt-2">
      <h2 className="font-display text-base font-semibold">{parts}</h2>
      <span className="text-sm tabular-nums">{clock(g.start)}–{g.end ? clock(g.end) : "…"}</span>
      <span className="text-sm text-muted">{duration(minutes)}</span>
      <span className="text-sm text-faint">{t("cooking.photos", { count: g.photos.length })}</span>
      {g.doubtful && (
        <span title={t("cooking.doubtfulHint")}><Badge tone="warm">{t("cooking.doubtful")}</Badge></span>
      )}
      {g.photos.some((p) => p.from_history) && <Badge tone="good">{t("cooking.historyLabeled")}</Badge>}
    </div>
  );
}

function Viewer({ day, all, photos, file, labels, stove, plate, onPlate, fixOpen, onFixOpen, onClose, onMove, onLabel, onPlates, onFix }: {
  fixOpen: boolean;
  onFixOpen: (open: boolean) => void;
  day: string;
  all: CookingPhoto[];
  photos: CookingPhoto[];
  file: string;
  labels: string[];
  stove: Stove | undefined;
  plate: PlateName | null;
  onPlate: (plate: PlateName | null) => void;
  onClose: () => void;
  onMove: (file: string) => void;
  onLabel: (file: string, value: string | null) => void;
  onPlates: (files: string[], value: Plates) => void;
  onFix: (file: string, value: Fix) => void;
}) {
  const { t } = useTranslation();
  const index = photos.findIndex((p) => p.file === file);
  const photo = photos[index];
  const allIndex = all.findIndex((p) => p.file === file);
  const previous = useMemo(() => all.slice(0, Math.max(allIndex, 0)).reverse().find(hasPlates), [all, allIndex]);
  const following = useMemo(() => followingWithoutPlates(all, allIndex), [all, allIndex]);

  const step = useCallback((d: number) => {
    const next = photos[index + d];
    if (next) onMove(next.file);
  }, [photos, index, onMove]);

  const setEntry = useCallback((p: PlateName, change: PlateEntry) => {
    if (!photo) return;
    const entry = Object.fromEntries(
      Object.entries({ ...photo.plates?.[p], ...change }).filter(([, v]) => v != null),
    ) as PlateEntry;
    const next: Plates = { ...photo.plates };
    if (Object.keys(entry).length) next[p] = entry;
    else delete next[p];
    onPlates([photo.file], next);
  }, [photo, onPlates]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.metaKey || e.ctrlKey || e.altKey || !photo) return;
      const key = e.key.toLowerCase();
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowRight") step(1);
      else if (e.key === "ArrowLeft") step(-1);
      else if (e.key === "0") onLabel(file, null);
      else if (/^[1-9]$/.test(e.key) && labels[Number(e.key) - 1]) {
        onLabel(file, labels[Number(e.key) - 1]);
        step(1);
      } else if (plateKeys(stove)[key]) onPlate(plateKeys(stove)[key]);
      else if (VESSEL_KEYS[key] && plate) setEntry(plate, { vessel: VESSEL_KEYS[key] });
      else if (key === "v" && previous) onPlates([file], previous.plates);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [file, photo, labels, plate, previous, stove, onClose, onLabel, onPlate, onPlates, setEntry, step]);

  if (!photo) return null;
  const entry = plate ? photo.plates?.[plate] : undefined;
  const knob = plate ? knobOf(stove, plate) : undefined;
  const plateLevel = (plate && photo.fix?.levels?.[plate]) ?? (knob ? photo.hob_levels?.[knob] : undefined);
  const ovenTemp = photo.fix?.oven_temp ?? photo.oven_temp;
  const ovenMode = photo.fix?.oven_mode ?? photo.oven_mode;
  const ovenFixed = photo.fix?.oven_temp != null || photo.fix?.oven_mode != null;

  /** Set one corrected value; picking the detected value again removes the correction. */
  const setFix = (key: "oven_temp" | "oven_mode" | PlateName, value: string | null, detected: string | null | undefined) => {
    const next: Fix = { ...photo.fix, levels: { ...photo.fix?.levels } };
    const remove = value == null || value === detected;
    if (key === "oven_temp" || key === "oven_mode") {
      if (remove) delete next[key];
      else next[key] = value;
    } else if (remove) delete next.levels![key];
    else next.levels![key] = value;
    if (!Object.keys(next.levels!).length) delete next.levels;
    onFix(photo.file, next);
  };
  const choice = (active: boolean) =>
    clsx("rounded-lg border px-2.5 py-1.5 text-sm", active ? "border-signal bg-signal/15 text-ink" : "border-line text-muted hover:border-muted hover:text-ink");

  const anyFix = Object.keys(photo.fix ?? {}).length > 0;
  const plateList = Object.entries(stove?.plates ?? {}) as [string, PlateName][];
  const hobScale = stove?.settings.hob;

  return (
    <div className="fixed inset-0 z-50 bg-page/90 p-3" onClick={onClose}>
      <div className="mx-auto grid h-full w-full max-w-[1900px] gap-5 overflow-auto rounded-xl border border-line bg-panel p-4 lg:grid-cols-[minmax(0,1fr)_19rem] xl:grid-cols-[minmax(0,1fr)_19rem_17rem] xl:overflow-hidden"
        onClick={(e) => e.stopPropagation()}>
        {/* photo: as large as the window allows */}
        <div className="relative flex min-h-0 items-center justify-center">
          <img src={`/api/cooking/${day}/${photo.file}`} alt={photo.file} className="max-h-full w-full rounded-lg object-contain" />
          <button onClick={() => step(-1)} disabled={index <= 0} aria-label="previous"
            className="absolute left-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronLeft /></button>
          <button onClick={() => step(1)} disabled={index >= photos.length - 1} aria-label="next"
            className="absolute right-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronRight /></button>
        </div>

        {/* hob: what stands where */}
        <div className="min-h-0 space-y-4 xl:overflow-auto">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="font-display text-xl font-semibold">{clockSeconds(photo.time)}</div>
              <div className="mt-1 flex flex-wrap gap-1">
                {(photo.oven_on || ovenFixed) && (
                  <Badge tone="warm">
                    {t("cooking.oven")} {tempText(ovenTemp)}
                    {ovenMode && ovenMode !== ovenOff(stove, "oven_mode") ? `, ${t(`ovenMode.${ovenMode}`)}` : ""}
                  </Badge>
                )}
                {photo.person && <Badge>{t("status.person")}</Badge>}
              </div>
              {photo.values === "history" && <p className="mt-1.5 max-w-xs text-xs text-warm">{t("cooking.valuesFromHistory")}</p>}
            </div>
            <button onClick={onClose} aria-label={t("history.close")} className="text-muted hover:text-ink xl:hidden"><X /></button>
          </div>
          <HobMap levels={levelsOf(photo, stove)} plates={photo.plates} selected={plate} onSelect={onPlate} />
          {!plate && <p className="text-sm text-faint">{t("cooking.pick")}</p>}
          {plate && (
            <div className="space-y-3 rounded-lg bg-raised p-3">
              <div className="flex items-baseline justify-between">
                <span className="font-semibold">{capitalize(t(`plate.${plate}`))}</span>
                {Number(plateLevel) > 0 && <span className="text-sm text-heat">{t("cooking.level", { n: plateLevel })}</span>}
              </div>
              <div>
                <div className="mb-1.5 text-xs text-muted">{t("cooking.vessel")}</div>
                <div className="flex flex-wrap gap-1.5">
                  {(stove?.vessels ?? []).map((v) => (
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
                  {labels.map((l) => (
                    <button key={l} className={choice(entry?.state === l)}
                      onClick={() => setEntry(plate, { state: entry?.state === l ? undefined : l })}>
                      {t(`cooking.label.${l}`)}
                    </button>
                  ))}
                </div>
              </div>
              {entry && (
                <button className="text-xs text-muted hover:text-ink"
                  onClick={() => setEntry(plate, { vessel: undefined, state: undefined })}>
                  {t("cooking.removePlate")}
                </button>
              )}
            </div>
          )}
          <div className="grid gap-1.5">
            <button disabled={!previous} onClick={() => previous && onPlates([photo.file], previous.plates)}
              className="flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-sm hover:border-muted disabled:opacity-40">
              <CopyCheck className="size-4 text-muted" />
              {previous ? t("cooking.copyPrevious") : t("cooking.noPrevious")}
              <kbd className="ml-auto text-xs text-faint">V</kbd>
            </button>
            <button disabled={!hasPlates(photo) || !following.length}
              onClick={() => onPlates(following, photo.plates)} title={t("cooking.applyHint")}
              className="flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-left text-sm hover:border-muted disabled:opacity-40">
              <ListEnd className="size-4 shrink-0 text-muted" />
              {t("cooking.applyFollowing", { count: following.length })}
            </button>
          </div>
        </div>

        {/* whole photo, corrections, keys */}
        <div className="min-h-0 space-y-4 lg:col-start-2 xl:col-start-auto xl:overflow-auto">
          <div className="hidden justify-end xl:flex">
            <button onClick={onClose} aria-label={t("history.close")} className="text-muted hover:text-ink"><X /></button>
          </div>
          <section className="space-y-2">
            <h2 className="text-sm text-muted">{t("cooking.photoLabel")}</h2>
            <div className="grid grid-cols-2 gap-1.5">
              {labels.map((l, i) => (
                <button key={l} onClick={() => onLabel(photo.file, photo.label === l ? null : l)}
                  className={clsx(choice(photo.label === l), "flex items-center justify-between text-left")}>
                  <span>{t(`cooking.label.${l}`)}</span>
                  <kbd className="text-xs text-faint">{i + 1}</kbd>
                </button>
              ))}
            </div>
          </section>

          <details open={fixOpen} onToggle={(e) => onFixOpen(e.currentTarget.open)} className="rounded-lg border border-line px-3 py-2">
            <summary className="flex cursor-pointer items-center justify-between gap-2 text-sm text-muted">
              <span>{t("cooking.fixTitle")}</span>
              {anyFix && <Badge tone="warm">{t("cooking.corrected")}</Badge>}
            </summary>
            <div className="mt-3 space-y-3">
              <p className="text-xs text-faint">{t("cooking.fixHint")}</p>
              {hobScale && plateList.map(([knob, p]) => (
                <div key={p}>
                  <div className="mb-1 text-xs text-muted">{capitalize(t(`plate.${p}`))}</div>
                  <Choices small values={hobScale} detected={photo.hob_levels?.[knob]}
                    value={photo.fix?.levels?.[p] ?? photo.hob_levels?.[knob]} label={(v) => v}
                    onPick={(v) => setFix(p, v, photo.hob_levels?.[knob])} />
                </div>
              ))}
              {stove?.settings.oven_temp && (
                <div>
                  <div className="mb-1 text-xs text-muted">{t("cooking.oven")} · {t("cooking.temp")}</div>
                  <Choices small values={stove.settings.oven_temp} detected={photo.oven_temp} value={ovenTemp}
                    label={(v) => (v === "0" ? "0" : v === "max" ? "max" : `${v}°`)}
                    onPick={(v) => setFix("oven_temp", v, photo.oven_temp)} />
                </div>
              )}
              {stove?.settings.oven_mode && (
                <div>
                  <div className="mb-1 text-xs text-muted">{t("cooking.oven")} · {t("cooking.mode")}</div>
                  <Choices small values={stove.settings.oven_mode} detected={photo.oven_mode} value={ovenMode}
                    label={(v) => t(`ovenMode.${v}`)} onPick={(v) => setFix("oven_mode", v, photo.oven_mode)} />
                </div>
              )}
            </div>
          </details>
          <TrainPhoto key={photo.file} day={day} photo={photo} />
          <p className="text-xs leading-relaxed text-faint">{t("cooking.keys")}</p>
        </div>
      </div>
    </div>
  );
}

/** The knob positions of this photo (corrected ones if corrected) as training pictures for the model. */
function TrainPhoto({ day, photo }: { day: string; photo: CookingPhoto }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const corrected = Object.keys(photo.fix ?? {}).length > 0;
  const send = useMutation({
    mutationFn: () =>
      api<ConfirmResult>(`/api/cooking/${day}/${photo.file}/train`, {
        method: "POST",
        body: JSON.stringify(corrected ? { source: "correction", fix: photo.fix } : { source: "confirmed" }),
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["ml"] });
      void qc.invalidateQueries({ queryKey: ["ml-samples"] });
    },
  });
  return (
    <section className="space-y-2 rounded-lg border border-line p-3">
      <h2 className="flex items-center gap-1.5 text-sm text-muted"><GraduationCap className="size-4" />{t("cooking.train.title")}</h2>
      <p className="text-xs leading-relaxed text-faint">{t(corrected ? "cooking.train.hintFixed" : "cooking.train.hint")}</p>
      <button onClick={() => send.mutate()} disabled={send.isPending}
        className="flex h-10 w-full items-center justify-center gap-2 rounded-lg bg-good/15 text-sm font-medium text-good hover:bg-good/25 disabled:opacity-50">
        {send.isPending ? <LoaderCircle className="size-4 animate-spin" /> : <Check className="size-4" />}
        {t(corrected ? "cooking.train.saveFixed" : "cooking.train.save")}
      </button>
      {send.isError && <ErrorText error={send.error} />}
      {send.data && <ConfirmNote result={send.data} compact />}
    </section>
  );
}
