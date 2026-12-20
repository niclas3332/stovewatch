import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Check, ChevronLeft, ChevronRight, ImagePlus, Maximize2, Minimize2, Trash2, TriangleAlert, ZoomIn, ZoomOut } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router";
import { ErrorText, Loading } from "../components/ui";
import {
  api, type KnobType, type LampShows, type Rel, type RelRect, type SetupKnob, type SetupPicture,
  type SetupReport, type SetupState, type StoveSetup,
} from "../lib/api";
import { clockSeconds } from "../lib/format";
import { closer, fromCrop, inside, knobBand, pictureWidth, rectOf } from "../lib/setupView";

const STEPS = ["picture", "stove", "panel", "knobs", "lamps", "window", "summary"] as const;
type Step = (typeof STEPS)[number];
const MODE_DEFAULT = ["off", "top_bottom_heat", "fan", "grill", "grill_fan"];
const TEMP_DEFAULT = ["0", "50", "100", "150", "200", "250", "max"];

type Gesture = { start: Rel; moved: boolean };

/** A part of the still picture (full resolution, as sharp as the screen) with an overlay in picture pixels; reports
 * taps and drags in picture fractions. Never taller than most of the screen, so the page can still be scrolled
 * next to it on a phone. */
function MarkView({ view, size, version, onDown, onMove, onUp, children }: {
  view: RelRect;
  size: [number, number];
  version: number;
  onDown?: (p: Rel) => void;
  onMove?: (p: Rel, g: Gesture) => void;
  onUp?: (p: Rel, g: Gesture) => void;
  children?: ReactNode;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const gesture = useRef<(Gesture & { sx: number; sy: number }) | null>(null);
  const [shown, setShown] = useState(800);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setShown(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const [W, H] = size;
  const [vx, vy, vx1, vy1] = [view[0] * W, view[1] * H, view[2] * W, view[3] * H];
  const ratio = (vx1 - vx) / Math.max(1, vy1 - vy);
  const at = (e: React.PointerEvent): Rel => {
    const r = svg.current?.getBoundingClientRect();
    if (!r || !r.width || !r.height) return [0, 0];
    return fromCrop([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height], view);
  };
  const w = pictureWidth(shown, window.devicePixelRatio || 1, view, size);
  const src = `/api/setup/picture?rect=${view.map((v) => v.toFixed(4)).join(",")}&w=${w}&v=${version}`;
  return (
    <div ref={box} className="relative mx-auto overflow-hidden rounded-xl border border-line bg-raised"
      style={{ aspectRatio: `${vx1 - vx} / ${vy1 - vy}`, width: `min(100%, calc(72vh * ${ratio.toFixed(4)}))` }}>
      <img src={src} alt="" draggable={false} className="absolute inset-0 size-full select-none object-fill" />
      <svg ref={svg} viewBox={`${vx} ${vy} ${vx1 - vx} ${vy1 - vy}`} preserveAspectRatio="none"
        className="absolute inset-0 size-full touch-none"
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          const p = at(e);
          gesture.current = { start: p, moved: false, sx: e.clientX, sy: e.clientY };
          onDown?.(p);
        }}
        onPointerMove={(e) => {
          const g = gesture.current;
          if (!g) return;
          if (Math.hypot(e.clientX - g.sx, e.clientY - g.sy) > 6) g.moved = true;
          if (g.moved) onMove?.(at(e), g);
        }}
        onPointerUp={(e) => {
          const g = gesture.current;
          gesture.current = null;
          if (g) onUp?.(at(e), g);
        }}
        onPointerCancel={() => { gesture.current = null; }}>
        {children}
      </svg>
    </div>
  );
}

function Segmented<T extends string>({ value, options, onChange }: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex rounded-lg border border-line bg-page p-0.5">
      {options.map((o) => (
        <button key={o.value} type="button" onClick={() => onChange(o.value)}
          className={clsx("h-10 flex-1 rounded-md px-2 text-sm", value === o.value ? "bg-raised font-medium text-ink" : "text-muted")}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="block space-y-1.5">
      <span className="text-sm text-muted">{label}</span>
      {children}
      {hint && <span className="block text-xs text-faint">{hint}</span>}
    </label>
  );
}

const inputClass = "h-11 w-full rounded-lg border border-line bg-page px-3 text-base";

export default function Setup() {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["setup"], queryFn: () => api<SetupState>("/api/setup"), refetchOnWindowFocus: false });
  const [draft, setDraft] = useState<StoveSetup | null>(null);
  const [step, setStep] = useState<Step>("picture");
  const [version, setVersion] = useState(0);
  const [picture, setPicture] = useState<SetupPicture | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [whole, setWhole] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [focus, setFocus] = useState<Rel | null>(null);
  const [drawing, setDrawing] = useState<RelRect | null>(null);
  const drag = useRef<number | null>(null);

  useEffect(() => {
    if (q.data && !draft) {
      setDraft(structuredClone(q.data.setup));
      setPicture(q.data.picture);
    }
  }, [q.data, draft]);

  const take = useMutation({
    mutationFn: () => api<SetupPicture>("/api/setup/picture", { method: "POST" }),
    onSuccess: (p) => { setPicture(p); setVersion((v) => v + 1); },
  });
  const check = useMutation({
    mutationFn: (s: StoveSetup) => api<SetupReport>("/api/setup/check", { method: "POST", body: JSON.stringify({ setup: s }) }),
  });
  const apply = useMutation({
    mutationFn: (s: StoveSetup) => api<SetupReport>("/api/setup/apply", { method: "POST", body: JSON.stringify({ setup: s }) }),
    onSuccess: (r) => {
      setDraft(structuredClone(r.setup));
      qc.invalidateQueries({ queryKey: ["setup"] });
      qc.invalidateQueries({ queryKey: ["learn"] });
    },
  });

  const checkMutate = check.mutate;
  useEffect(() => {
    if (step === "summary" && draft) checkMutate(draft);
  }, [step, draft, checkMutate]);
  useEffect(() => { setSelected(null); setWhole(false); setZoom(1); setFocus(null); }, [step]);

  if (q.isPending || (q.data && !draft)) return <Loading />;
  if (q.isError) return <ErrorText error={q.error} />;
  if (!draft) return null;
  const state = q.data;
  const size: [number, number] = picture?.size ?? state.frame_size;
  const [W] = size;
  const index = STEPS.indexOf(step);
  const update = (f: (d: StoveSetup) => void) => {
    const next = structuredClone(draft);
    f(next);
    setDraft(next);
    apply.reset();
  };
  // The steps after "stove" show only the stove area; knobs and lamps a band of it around the panel (zoom inside).
  const stove = draft.stove;
  const zoomed: RelRect = whole || step === "window" || step === "panel" || step === "summary"
    ? stove
    : closer(knobBand(stove, draft.panel, size), zoom, focus, stove);
  const panelOutside = !inside(draft.panel, stove);
  const select = (i: number | null) => {
    setSelected(i);
    if (i === null) return;
    if (step === "knobs" && draft.knobs[i]) setFocus(draft.knobs[i].center);
    if (step === "lamps" && draft.lamps[i]) setFocus(draft.lamps[i].pos);
  };

  // -- overlays (picture pixels) -------------------------------------------------------------------------
  const px = (p: Rel): Rel => [p[0] * size[0], p[1] * size[1]];
  const stroke = (w: number) => w;
  const rectEl = (r: RelRect, color: string, key: string, dashed = false) => (
    <rect key={key} x={r[0] * size[0]} y={r[1] * size[1]} width={(r[2] - r[0]) * size[0]} height={(r[3] - r[1]) * size[1]}
      fill="none" stroke={color} strokeWidth={stroke(3)} strokeDasharray={dashed ? `${stroke(10)} ${stroke(6)}` : undefined}
      vectorEffect="non-scaling-stroke" />
  );
  const knobEls = draft.knobs.map((k, i) => {
    const [x, y] = px(k.center);
    const on = selected === i && step === "knobs";
    return (
      <g key={`k${i}`} opacity={step === "knobs" ? 1 : 0.5}>
        <circle cx={x} cy={y} r={k.r * W} fill={on ? "rgba(51,140,237,0.18)" : "none"} stroke="#338ced"
          strokeWidth={on ? 3 : 2} vectorEffect="non-scaling-stroke" />
        <circle cx={x} cy={y} r={Math.max(2, k.r * W * 0.08)} fill="#338ced" />
        <text x={x} y={y - k.r * W - 6} textAnchor="middle" fontSize={Math.max(14, k.r * W * 0.45)} fill="#eceef1"
          stroke="#0f1115" strokeWidth={3} paintOrder="stroke">{i + 1}</text>
      </g>
    );
  });
  const lampR = W * 0.0045;
  const lampEls = draft.lamps.map((l, i) => {
    const [x, y] = px(l.pos);
    const on = selected === i && step === "lamps";
    return (
      <g key={`l${i}`} opacity={step === "lamps" ? 1 : 0.5}>
        <circle cx={x} cy={y} r={lampR} fill={on ? "rgba(240,96,58,0.25)" : "none"} stroke={l.shows === "always" ? "#5d6573" : "#f0603a"}
          strokeWidth={on ? 3 : 2} vectorEffect="non-scaling-stroke" />
        <text x={x} y={y - lampR - 5} textAnchor="middle" fontSize={Math.max(14, lampR * 1.4)} fill="#eceef1"
          stroke="#0f1115" strokeWidth={3} paintOrder="stroke">{i + 1}</text>
      </g>
    );
  });
  const overlay = (
    <>
      {(step === "picture" || step === "stove") && rectEl(stove, "#7cc4ff", "stove", step !== "stove")}
      {rectEl(draft.panel, "#f2a33a", "panel", step !== "panel")}
      {draft.oven_window && rectEl(draft.oven_window.rect, "#3fb97f", "window", step !== "window")}
      {drawing && rectEl(drawing, "#eceef1", "drawing")}
      {knobEls}
      {lampEls}
    </>
  );

  // -- gestures per step -----------------------------------------------------------------------------------
  const nearest = (p: Rel, items: Rel[], radius: (i: number) => number) => {
    let best: number | null = null;
    let dist = Infinity;
    items.forEach((c, i) => {
      const d = Math.hypot((c[0] - p[0]) * size[0], (c[1] - p[1]) * size[1]);
      if (d <= radius(i) && d < dist) { best = i; dist = d; }
    });
    return best as number | null;
  };
  const rectGesture = (set: (r: RelRect) => void) => ({
    onMove: (p: Rel, g: Gesture) => setDrawing(rectOf(g.start, p)),
    onUp: (p: Rel, g: Gesture) => {
      setDrawing(null);
      const r = rectOf(g.start, p);
      if (g.moved && r[2] - r[0] > 0.005 && r[3] - r[1] > 0.005) set(r);
    },
  });
  const pointGesture = (items: Rel[], radius: (i: number) => number, move: (i: number, p: Rel) => void, add: (p: Rel) => void) => ({
    onDown: (p: Rel) => {
      drag.current = nearest(p, items, radius);
      if (drag.current !== null) setSelected(drag.current);
    },
    onMove: (p: Rel) => { if (drag.current !== null) move(drag.current, p); },
    onUp: (p: Rel, g: Gesture) => {
      if (!g.moved && drag.current === null) add(p);
      drag.current = null;
    },
  });

  const knob = step === "knobs" && selected !== null ? draft.knobs[selected] : null;
  const lamp = step === "lamps" && selected !== null ? draft.lamps[selected] : null;
  const learnedOf = (name: string | null) => (name ? state.knobs[name] : undefined);

  return (
    <div className="mx-auto max-w-5xl space-y-4">
      <div className="space-y-1.5">
        <h1 className="font-display text-2xl font-semibold">{t("setup.title")}</h1>
        <p className="text-sm leading-relaxed text-muted">{t("setup.intro")}</p>
      </div>

      <ol className="flex gap-1 overflow-x-auto pb-1">
        {STEPS.map((s, i) => (
          <li key={s}>
            <button onClick={() => setStep(s)}
              className={clsx("flex h-9 items-center gap-1.5 whitespace-nowrap rounded-full px-3 text-sm",
                s === step ? "bg-signal text-white" : i < index ? "bg-good/15 text-good" : "bg-raised text-muted")}>
              {i < index ? <Check className="size-3.5" /> : <span className="tabular-nums">{i + 1}</span>}
              {t(`setup.step.${s}`)}
            </button>
          </li>
        ))}
      </ol>

      <p className="text-sm leading-relaxed text-muted">{t(`setup.hint.${step}`)}</p>

      {step === "picture" && (
        <section className="space-y-3">
          <MarkView view={[0, 0, 1, 1]} size={size} version={version}>{overlay}</MarkView>
          <div className="flex flex-wrap items-center gap-3">
            <button onClick={() => take.mutate()} disabled={take.isPending}
              className="flex h-11 items-center gap-2 rounded-xl border border-line px-4 text-sm disabled:opacity-40">
              <ImagePlus className="size-4" />{t("setup.newPicture")}
            </button>
            {picture && <span className="text-sm text-faint">{t("setup.pictureFrom", { time: clockSeconds(picture.time) })}</span>}
          </div>
          {take.isError && <ErrorText error={take.error} />}
          {picture && picture.mode !== "color" && (
            <p className="flex items-start gap-2 rounded-xl bg-warm/15 px-4 py-3 text-sm text-warm">
              <TriangleAlert className="mt-0.5 size-4 shrink-0" />{t("setup.dark")}
            </p>
          )}
        </section>
      )}

      {step === "stove" && (
        <MarkView view={[0, 0, 1, 1]} size={size} version={version}
          {...rectGesture((r) => update((d) => { d.stove = r; }))}>{overlay}</MarkView>
      )}

      {step === "panel" && (
        <MarkView view={zoomed} size={size} version={version}
          {...rectGesture((r) => update((d) => { d.panel = r; }))}>{overlay}</MarkView>
      )}

      {(step === "panel" || step === "summary") && panelOutside && (
        <p className="flex items-start gap-2 rounded-xl bg-warm/15 px-4 py-3 text-sm text-warm">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" />{t("setup.outside")}
        </p>
      )}

      {(step === "knobs" || step === "lamps" || step === "window") && (
        <section className="space-y-3">
          {step === "knobs" && (
            <MarkView view={zoomed} size={size} version={version}
              {...pointGesture(draft.knobs.map((k) => k.center), (i) => draft.knobs[i].r * W * 1.2,
                (i, p) => update((d) => { d.knobs[i].center = p; }),
                (p) => update((d) => {
                  const like = (selected !== null && d.knobs[selected]) || d.knobs[d.knobs.length - 1];
                  d.knobs.push({
                    name: null, type: like?.type ?? "plate",
                    positions: like ? [...like.positions] : ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
                    plate: null, center: p, r: like?.r ?? 0.009,
                  });
                  setSelected(d.knobs.length - 1);
                }))}>
              {overlay}
            </MarkView>
          )}
          {step === "lamps" && (
            <MarkView view={zoomed} size={size} version={version}
              {...pointGesture(draft.lamps.map((l) => l.pos), () => lampR * 2.2,
                (i, p) => update((d) => { d.lamps[i].pos = p; }),
                (p) => update((d) => {
                  d.lamps.push({ name: null, pos: p, parts: ["hob"], shows: "on" });
                  setSelected(d.lamps.length - 1);
                }))}>
              {overlay}
            </MarkView>
          )}
          {step === "window" && (
            <>
              <label className="flex items-center gap-3 rounded-xl border border-line bg-panel px-4 py-3 text-sm">
                <input type="checkbox" className="size-5 accent-signal" checked={!!draft.oven_window}
                  onChange={(e) => update((d) => {
                    d.oven_window = e.target.checked
                      ? { rect: [d.panel[0], Math.min(d.stove[3] - 0.02, d.panel[3] + 0.02), d.panel[2], Math.min(d.stove[3], d.panel[3] + 0.15)], shows: "on" }
                      : null;
                  })} />
                {t("setup.windowVisible")}
              </label>
              <MarkView view={zoomed} size={size} version={version}
                {...(draft.oven_window ? rectGesture((r) => update((d) => { if (d.oven_window) d.oven_window.rect = r; })) : {})}>
                {overlay}
              </MarkView>
              {draft.oven_window && (
                <Field label={t("setup.windowShows")}>
                  <Segmented value={draft.oven_window.shows}
                    options={(["on", "heating"] as const).map((v) => ({ value: v, label: t(`setup.windowShowsOpt.${v}`) }))}
                    onChange={(v) => update((d) => { if (d.oven_window) d.oven_window.shows = v; })} />
                </Field>
              )}
            </>
          )}
          {step !== "window" && <div className="flex flex-wrap items-center gap-1">
            <button onClick={() => setWhole((w) => !w)}
              className="flex h-10 items-center gap-2 rounded-lg px-3 text-sm text-muted hover:text-ink">
              {whole ? <Minimize2 className="size-4" /> : <Maximize2 className="size-4" />}
              {whole ? t("setup.zoom") : t("setup.whole")}
            </button>
            {!whole && (
              <div className="ml-auto flex items-center gap-1">
                <button aria-label={t("setup.zoomOut")} onClick={() => setZoom((z) => Math.max(1, z - 1))} disabled={zoom <= 1}
                  className="flex size-10 items-center justify-center rounded-lg border border-line text-muted disabled:opacity-40">
                  <ZoomOut className="size-4" />
                </button>
                <span className="w-8 text-center text-sm text-muted">{zoom}×</span>
                <button aria-label={t("setup.zoomIn")} onClick={() => setZoom((z) => Math.min(4, z + 1))} disabled={zoom >= 4}
                  className="flex size-10 items-center justify-center rounded-lg border border-line text-muted disabled:opacity-40">
                  <ZoomIn className="size-4" />
                </button>
              </div>
            )}
          </div>}
        </section>
      )}

      {step === "knobs" && (
        <section className="space-y-3">
          <Chips items={draft.knobs.map((k, i) => `${i + 1} · ${t(`setup.type.${k.type}`)}${k.plate ? ` ${t(`plate.${k.plate}`, { defaultValue: k.plate })}` : ""}`)}
            selected={selected} onSelect={select} empty={t("setup.noneYet")} />
          {knob && selected !== null && (
            <KnobEditor knob={knob} n={selected + 1} plates={state.choices.plates} width={W}
              learned={learnedOf(knob.name)}
              onChange={(f) => update((d) => f(d.knobs[selected]))}
              onDelete={() => { update((d) => { d.knobs.splice(selected, 1); }); setSelected(null); }} />
          )}
        </section>
      )}

      {step === "lamps" && (
        <section className="space-y-3">
          <Chips items={draft.lamps.map((l, i) => `${i + 1} · ${l.parts.length > 1 ? t("setup.parts.both") : t(`setup.parts.${l.parts[0]}`)}, ${t(`setup.shows.${l.shows}`)}`)}
            selected={selected} onSelect={select} empty={t("setup.noneYet")} />
          {lamp && selected !== null && (
            <div className="space-y-4 rounded-xl border border-line bg-panel p-4">
              <div className="flex items-center justify-between">
                <span className="font-semibold">{t("setup.lamp", { n: selected + 1 })}</span>
                <DeleteButton onClick={() => { update((d) => { d.lamps.splice(selected, 1); }); setSelected(null); }} />
              </div>
              <Segmented value={lamp.parts.length > 1 ? "both" : lamp.parts[0]}
                options={(["hob", "oven", "both"] as const).map((v) => ({ value: v, label: t(`setup.parts.${v}`) }))}
                onChange={(v) => update((d) => { d.lamps[selected].parts = v === "both" ? ["hob", "oven"] : [v]; })} />
              <div className="space-y-1.5">
                <Segmented<LampShows> value={lamp.shows}
                  options={(["on", "heating", "always"] as const).map((v) => ({ value: v, label: t(`setup.shows.${v}`) }))}
                  onChange={(v) => update((d) => { d.lamps[selected].shows = v; })} />
                <p className="text-xs text-faint">{t(`setup.showsHint.${lamp.shows}`)}</p>
              </div>
            </div>
          )}
        </section>
      )}

      {step === "summary" && <MarkView view={zoomed} size={size} version={version}>{overlay}</MarkView>}

      {step === "summary" && (
        <Summary state={state} draft={draft} check={check} applied={apply.data}
          busy={apply.isPending} error={apply.error} onApply={() => apply.mutate(draft)} />
      )}

      <div className="grid grid-cols-2 gap-2 pt-2">
        <button onClick={() => setStep(STEPS[Math.max(0, index - 1)])} disabled={index === 0}
          className="flex h-12 items-center justify-center gap-1 rounded-xl border border-line text-sm disabled:opacity-40">
          <ChevronLeft className="size-4" />{t("setup.back")}
        </button>
        <button onClick={() => setStep(STEPS[Math.min(STEPS.length - 1, index + 1)])} disabled={index === STEPS.length - 1}
          className="flex h-12 items-center justify-center gap-1 rounded-xl bg-signal text-sm font-medium text-white disabled:opacity-40">
          {t("setup.next")}<ChevronRight className="size-4" />
        </button>
      </div>
    </div>
  );
}

function Chips({ items, selected, onSelect, empty }: {
  items: string[];
  selected: number | null;
  onSelect: (i: number) => void;
  empty: string;
}) {
  if (!items.length) return <p className="text-sm text-faint">{empty}</p>;
  return (
    <div className="flex flex-wrap gap-1.5">
      {items.map((label, i) => (
        <button key={i} onClick={() => onSelect(i)}
          className={clsx("h-9 rounded-full px-3 text-sm", selected === i ? "bg-signal text-white" : "bg-raised text-muted")}>
          {label}
        </button>
      ))}
    </div>
  );
}

function DeleteButton({ onClick }: { onClick: () => void }) {
  const { t } = useTranslation();
  return (
    <button onClick={onClick} className="flex h-9 items-center gap-1.5 rounded-lg px-2 text-sm text-heat hover:bg-heat/10">
      <Trash2 className="size-4" />{t("setup.delete")}
    </button>
  );
}

function KnobEditor({ knob, n, plates, width, learned, onChange, onDelete }: {
  knob: SetupKnob;
  n: number;
  plates: string[];
  width: number;
  learned: { learned: boolean; samples: number } | undefined;
  onChange: (f: (k: SetupKnob) => void) => void;
  onDelete: () => void;
}) {
  const { t } = useTranslation();
  const [text, setText] = useState(knob.positions.join(", "));
  useEffect(() => setText(knob.positions.join(", ")), [knob.positions]);
  const levels = knob.type === "plate" ? knob.positions.length - 1 : 0;
  const setType = (type: KnobType) => onChange((k) => {
    if (k.type === type) return;
    k.type = type;
    k.positions = type === "plate" ? Array.from({ length: 10 }, (_, i) => String(i)) : type === "mode" ? [...MODE_DEFAULT] : [...TEMP_DEFAULT];
    k.plate = null;
  });
  return (
    <div className="space-y-4 rounded-xl border border-line bg-panel p-4">
      <div className="flex items-center justify-between gap-2">
        <div>
          <span className="font-semibold">{t("setup.knob", { n })}</span>
          <span className="ml-2 text-xs text-faint">{knob.name ?? t("setup.newKnob")}</span>
          {learned && (learned.learned || learned.samples > 0) && (
            <span className="block text-xs text-good">{t("setup.carried")}</span>
          )}
        </div>
        <DeleteButton onClick={onDelete} />
      </div>
      <Segmented<KnobType> value={knob.type}
        options={(["plate", "temperature", "mode"] as const).map((v) => ({ value: v, label: t(`setup.type.${v}`) }))}
        onChange={setType} />
      {knob.type === "plate" ? (
        <div className="grid grid-cols-2 gap-3">
          <Field label={t("setup.levels")}>
            <input type="number" min={1} max={20} inputMode="numeric" value={levels} className={inputClass}
              onChange={(e) => {
                const v = Math.round(Number(e.target.value));
                if (v >= 1 && v <= 20) onChange((k) => { k.positions = Array.from({ length: v + 1 }, (_, i) => String(i)); });
              }} />
          </Field>
          <Field label={t("setup.plate")}>
            <select value={knob.plate ?? ""} className={inputClass}
              onChange={(e) => onChange((k) => { k.plate = e.target.value || null; })}>
              <option value="">–</option>
              {plates.map((p) => <option key={p} value={p}>{t(`plate.${p}`, { defaultValue: p })}</option>)}
            </select>
          </Field>
        </div>
      ) : (
        <Field label={t("setup.positions")} hint={t("setup.positionsHint")}>
          <input value={text} className={inputClass} onChange={(e) => setText(e.target.value)}
            onBlur={() => {
              const list = text.split(",").map((s) => s.trim()).filter(Boolean);
              if (list.length >= 2) onChange((k) => { k.positions = list; });
              else setText(knob.positions.join(", "));
            }} />
        </Field>
      )}
      <Field label={`${t("setup.radius")}: ${Math.round(knob.r * width)} px`}>
        <input type="range" min={0.002} max={0.03} step={0.0002} value={knob.r} className="h-10 w-full accent-signal"
          onChange={(e) => onChange((k) => { k.r = Number(e.target.value); })} />
      </Field>
    </div>
  );
}

function Summary({ state, draft, check, applied, busy, error, onApply }: {
  state: SetupState;
  draft: StoveSetup;
  check: { isPending: boolean; isError: boolean; error: unknown; data?: SetupReport };
  applied: SetupReport | undefined;
  busy: boolean;
  error: unknown;
  onApply: () => void;
}) {
  const { t } = useTranslation();
  const report = applied ?? check.data;
  const lamps = draft.lamps.filter((l) => l.shows !== "always").length;
  return (
    <section className="space-y-3">
      {check.isPending && <p className="text-sm text-muted">{t("setup.checking")}</p>}
      {check.isError && <ErrorText error={check.error} />}
      {report && (
        <ul className="divide-y divide-line overflow-hidden rounded-xl border border-line bg-panel">
          {report.setup.knobs.map((k, i) => {
            const r = report.knobs[i];
            return (
              <li key={i} className="flex items-start justify-between gap-3 px-4 py-3 text-sm">
                <div className="min-w-0">
                  <span className="font-medium">{i + 1} · {t(`setup.type.${k.type}`)}</span>
                  {k.plate && <span className="text-muted"> {t(`plate.${k.plate}`, { defaultValue: k.plate })}</span>}
                  <span className="block text-xs text-faint">{k.name} · {t("setup.positionsCount", { count: k.positions.length })}</span>
                </div>
                <span className={clsx("shrink-0 text-right text-xs", r?.carried ? "text-good" : "text-warm")}>
                  {r?.carried && !r.learned && r.samples === 0 ? t("setup.sameKnob") : r?.carried ? (
                    <>
                      {t("setup.carried")}
                      <span className="block text-faint">
                        {[r.learned && t("setup.learned"), r.samples > 0 && t("setup.samples", { count: r.samples })].filter(Boolean).join(", ")}
                      </span>
                    </>
                  ) : t("setup.isNew")}
                </span>
              </li>
            );
          })}
        </ul>
      )}
      {report && report.dropped.length > 0 && (
        <p className="rounded-xl bg-warm/15 px-4 py-3 text-sm text-warm">{t("setup.dropped", { names: report.dropped.join(", ") })}</p>
      )}
      <p className="text-sm text-muted">
        {t("setup.lampsCount", { count: lamps })} · {draft.oven_window ? t("setup.windowYes") : t("setup.windowNo")}
      </p>
      {state.learning && <p className="rounded-xl bg-warm/15 px-4 py-3 text-sm text-warm">{t("setup.learningRunning")}</p>}
      {!state.can_apply && <p className="rounded-xl bg-heat/15 px-4 py-3 text-sm text-heat">{t("setup.noApply")}</p>}
      {error != null && <ErrorText error={error} />}
      {applied ? (
        <div className="space-y-3 rounded-xl bg-good/15 px-4 py-3 text-sm text-good">
          <p className="flex items-center gap-2"><Check className="size-4" />{t("setup.applied")}</p>
          {applied.knobs.some((k) => !k.carried) && (
            <Link to="/learn" className="inline-flex h-10 items-center rounded-lg bg-good/20 px-3 font-medium">{t("setup.toLearn")}</Link>
          )}
        </div>
      ) : (
        <button onClick={onApply} disabled={busy || !report || check.isError || state.learning || !state.can_apply}
          className="h-12 w-full rounded-xl bg-signal font-medium text-white disabled:opacity-40">
          {busy ? t("setup.applying") : t("setup.apply")}
        </button>
      )}
    </section>
  );
}
