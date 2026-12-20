import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { ChevronLeft, ChevronRight, CopyCheck, ListEnd, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useParams } from "react-router";
import { HobMap } from "../components/HobMap";
import { Badge, ErrorText, Loading } from "../components/ui";
import { api, type CookingDay, type CookingPhoto, type PlateEntry, type PlateName, type Plates, type Stove } from "../lib/api";
import { clockSeconds, dateLabel, dayToIso } from "../lib/format";
import { capitalize, knobOf, PLATE_KEYS, useStove } from "../lib/stove";

type DayData = { day: string; photos: CookingPhoto[]; labels: string[] };

const LABEL_TONE: Record<string, "good" | "warm" | "heat" | "signal"> = {
  ok: "good",
  smoke: "warm",
  burnt: "heat",
  boiling_over: "signal",
};

const VESSEL_KEYS: Record<string, string> = { n: "none", t: "pot", d: "pot_lid", p: "pan", o: "other" };
const SESSION_GAP_MS = 5 * 60 * 1000; // a longer break between photos = a new cooking session

const hasPlates = (p: CookingPhoto) => Object.keys(p.plates ?? {}).length > 0;

function levelsOf(photo: CookingPhoto, stove: Stove | undefined) {
  const out: Partial<Record<PlateName, string | null>> = {};
  for (const [knob, plate] of Object.entries(stove?.plates ?? {})) out[plate] = photo.hob_levels?.[knob] ?? null;
  return out;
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
  const [open, setOpen] = useState<string | null>(null);
  const [plate, setPlate] = useState<PlateName | null>(null); // stays selected while browsing

  const all = useMemo(() => q.data?.photos ?? [], [q.data]);
  const photos = useMemo(
    () => all.filter((p) => !onlyUnlabeled || (!p.label && !hasPlates(p))),
    [all, onlyUnlabeled],
  );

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
      {open && (
        <Viewer day={day} all={all} photos={photos} file={open} labels={q.data.labels} stove={stove}
          plate={plate} onPlate={setPlate} onClose={() => setOpen(null)} onMove={setOpen}
          onLabel={(file, value) => label.mutate({ file, value })}
          onPlates={(files, value) => plates.mutate({ files, value })} />
      )}
    </div>
  );
}

function Viewer({ day, all, photos, file, labels, stove, plate, onPlate, onClose, onMove, onLabel, onPlates }: {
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
      } else if (PLATE_KEYS[key]) onPlate(PLATE_KEYS[key]);
      else if (VESSEL_KEYS[key] && plate) setEntry(plate, { vessel: VESSEL_KEYS[key] });
      else if (key === "v" && previous) onPlates([file], previous.plates);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [file, photo, labels, plate, previous, onClose, onLabel, onPlate, onPlates, setEntry, step]);

  if (!photo) return null;
  const entry = plate ? photo.plates?.[plate] : undefined;
  const knob = plate ? knobOf(stove, plate) : undefined;
  const plateLevel = knob ? photo.hob_levels?.[knob] : undefined;
  const choice = (active: boolean) =>
    clsx("rounded-lg border px-2.5 py-1.5 text-sm", active ? "border-signal bg-signal/15 text-ink" : "border-line text-muted hover:border-muted hover:text-ink");

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-page/90 p-4" onClick={onClose}>
      <div className="grid max-h-full w-full max-w-6xl gap-5 overflow-auto rounded-xl border border-line bg-panel p-4 md:grid-cols-[minmax(0,1fr)_21rem]"
        onClick={(e) => e.stopPropagation()}>
        <div className="relative self-start">
          <img src={`/api/cooking/${day}/${photo.file}`} alt={photo.file} className="w-full rounded-lg" />
          <button onClick={() => step(-1)} disabled={index <= 0} aria-label="previous"
            className="absolute left-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronLeft /></button>
          <button onClick={() => step(1)} disabled={index >= photos.length - 1} aria-label="next"
            className="absolute right-2 top-1/2 rounded-full bg-page/70 p-2 disabled:opacity-30"><ChevronRight /></button>
        </div>

        <div className="space-y-5">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="font-display text-xl font-semibold">{clockSeconds(photo.time)}</div>
              <div className="mt-1 flex flex-wrap gap-1">
                {photo.oven_on && (
                  <Badge tone="warm">
                    {t("cooking.oven")} {photo.oven_temp && photo.oven_temp !== "0" ? `${photo.oven_temp}${photo.oven_temp === "max" ? "" : " °C"}` : ""}
                    {photo.oven_mode && photo.oven_mode !== "off" ? `, ${t(`ovenMode.${photo.oven_mode}`)}` : ""}
                  </Badge>
                )}
                {photo.person && <Badge>{t("status.person")}</Badge>}
              </div>
            </div>
            <button onClick={onClose} aria-label={t("history.close")} className="text-muted hover:text-ink"><X /></button>
          </div>

          <section className="space-y-3">
            <h2 className="text-sm text-muted">{t("cooking.hob")}</h2>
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
          </section>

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
          <p className="text-xs leading-relaxed text-faint">{t("cooking.keys")}</p>
        </div>
      </div>
    </div>
  );
}
