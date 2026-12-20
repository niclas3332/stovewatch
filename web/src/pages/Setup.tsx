import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import {
  ArrowDown, ArrowUp, Camera, Check, ChevronLeft, ChevronRight, ImagePlus, Maximize2, Minimize2, PenLine, Plus,
  RotateCcw, Trash2, TriangleAlert, Undo2, X, ZoomIn, ZoomOut,
} from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router";
import { ErrorText, Loading } from "../components/ui";
import {
  api, ApiError, type KnobType, type LampShows, type Rel, type RelRect, type SetupKnob, type SetupPicture,
  type SetupReport, type SetupState, type StoveSetup,
} from "../lib/api";
import { clockSeconds } from "../lib/format";
import {
  cleanPosition, defaultWindow, draftKey, grabTolerance, growStove, handlePoints, keyAction, KNOWN_MODES, LAMP_R,
  lampCircle, lampR, lampRadiusLimits, MODE_DEFAULT, movePosition, nudge, parseDraft, plateLevels, problems, radiusAt,
  radiusHandle, remember, sameSetup, stepOf, STEPS, tapKnob, tapLamp, TEMP_DEFAULT, togglePosition, undo, warnings,
  type Problem, type Step,
} from "../lib/setupRules";
import { closer, editRect, fromCrop, hitRect, knobBand, pictureWidth, RECT_CURSOR, rectOf, type RectMode } from "../lib/setupView";

const MAX_ZOOM = 8;
const FULL: RelRect = [0, 0, 1, 1];

/** tol: how far a touch may be from an edge to grab it, in picture fractions (x, y): ~22 px on touch, 12 with a mouse.
 * pan: set by onDown when the press is on empty space: dragging then moves the view (onMove is not called), a tap
 * without moving still ends in onUp. */
type Gesture = { start: Rel; moved: boolean; tol: Rel; pan?: boolean };

/** Where rectangle `r` sits inside view `v`, as CSS percentages (to place a picture of `r` while `v` is shown). */
function placeIn(r: RelRect, v: RelRect) {
  const vw = v[2] - v[0];
  const vh = v[3] - v[1];
  return {
    left: `${((r[0] - v[0]) / vw) * 100}%`, top: `${((r[1] - v[1]) / vh) * 100}%`,
    width: `${((r[2] - r[0]) / vw) * 100}%`, height: `${((r[3] - r[1]) / vh) * 100}%`,
  };
}

/** A part of the still picture (full resolution, as sharp as the screen) with an overlay in picture pixels; reports
 * taps and drags in picture fractions. Never taller than most of the screen, so the page can still be scrolled
 * next to it on a phone. Zoom/pan (onPinch): two fingers, the mouse wheel (at the cursor), or dragging with the
 * right mouse button or with Space held, or dragging on empty space (when onDown sets `pan`). One finger / the left
 * button marks. Text in the overlay can never be selected. While the view changes, the last
 * sharp picture stays in place (scaled) on top of a small picture of the whole frame, and the new cut-out is loaded
 * when the view rests for a moment. */
function MarkView({ view, size, version, onDown, onMove, onUp, onCancel, onPinch, cursor, children }: {
  view: RelRect;
  size: [number, number];
  version: number;
  onDown?: (p: Rel, g: Gesture) => void;
  onMove?: (p: Rel, g: Gesture) => void;
  onUp?: (p: Rel, g: Gesture) => void;
  onCancel?: () => void; // a second finger came: the one-finger gesture is dropped
  onPinch?: (factor: number, at: Rel, pan: Rel) => void; // zoom by factor around `at`, then move the view by `pan`
  cursor?: (p: Rel, tol: Rel) => string; // mouse pointer while hovering (e.g. resize arrows on an edge)
  /** the overlay; unit = picture pixels per screen pixel (for handles of a fixed screen size) */
  children?: ReactNode | ((unit: number) => ReactNode);
}) {
  const svg = useRef<SVGSVGElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const gesture = useRef<(Gesture & { sx: number; sy: number; lx: number; ly: number }) | null>(null);
  const fingers = useRef(new Map<number, [number, number]>());
  const pinch = useRef<{ dist: number; mid: [number, number] } | null>(null);
  const panning = useRef<[number, number] | null>(null); // right button / Space: last pointer position
  const space = useRef(false);
  const hover = useRef(false);
  const latest = useRef({ view, onPinch });
  latest.current = { view, onPinch };
  const [shown, setShown] = useState(800);
  const [loaded, setLoaded] = useState<RelRect>(view);
  const key = view.map((v) => v.toFixed(4)).join(",");
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setShown(Math.round(e.contentRect.width)));
    ro.observe(el);
    // mouse wheel: zoom at the cursor; only over the picture (the page scrolls everywhere else)
    const onWheel = (e: WheelEvent) => {
      const { view: v, onPinch: zoomAt } = latest.current;
      const r = svg.current?.getBoundingClientRect();
      if (!zoomAt || !r || !r.width) return;
      e.preventDefault();
      const factor = Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015));
      zoomAt(factor, fromCrop([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height], v), [0, 0]);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    // Space held over the picture: dragging pans (and the page does not scroll)
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== " " || !hover.current) return;
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "SELECT" || target.tagName === "TEXTAREA")) return;
      e.preventDefault();
      space.current = e.type === "keydown";
      if (svg.current) svg.current.style.cursor = space.current ? "grab" : "";
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKey);
    return () => {
      ro.disconnect();
      el.removeEventListener("wheel", onWheel);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKey);
    };
  }, []);
  useEffect(() => {
    const id = setTimeout(() => setLoaded(key.split(",").map(Number) as RelRect), 250);
    return () => clearTimeout(id);
  }, [key]);
  const [W, H] = size;
  const [vx, vy, vx1, vy1] = [view[0] * W, view[1] * H, view[2] * W, view[3] * H];
  const ratio = (vx1 - vx) / Math.max(1, vy1 - vy);
  const tolOf = (e: React.PointerEvent): Rel => {
    const r = svg.current?.getBoundingClientRect();
    const px = e.pointerType === "mouse" ? 12 : 22;
    if (!r || !r.width || !r.height) return [0.01, 0.01];
    return [(px / r.width) * (view[2] - view[0]), (px / r.height) * (view[3] - view[1])];
  };
  const atXY = (x: number, y: number): Rel => {
    const r = svg.current?.getBoundingClientRect();
    if (!r || !r.width || !r.height) return [0, 0];
    return fromCrop([(x - r.left) / r.width, (y - r.top) / r.height], view);
  };
  const at = (e: React.PointerEvent): Rel => atXY(e.clientX, e.clientY);
  const twoFingers = () => {
    const [a, b] = [...fingers.current.values()];
    return { dist: Math.hypot(a[0] - b[0], a[1] - b[1]), mid: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] as [number, number] };
  };
  const lw = pictureWidth(shown, window.devicePixelRatio || 1, loaded, size);
  const src = `/api/setup/picture?rect=${loaded.map((v) => v.toFixed(4)).join(",")}&w=${lw}&v=${version}`;
  const zoomedIn = view[2] - view[0] < 0.999 || view[3] - view[1] < 0.999;
  return (
    <div ref={box} className="relative mx-auto select-none overflow-hidden rounded-xl border border-line bg-raised"
      style={{
        aspectRatio: `${vx1 - vx} / ${vy1 - vy}`, width: `min(100%, calc(62vh * ${ratio.toFixed(4)}))`,
        WebkitUserSelect: "none", WebkitTouchCallout: "none",
      }}
      onPointerEnter={() => { hover.current = true; }} onPointerLeave={() => { hover.current = false; }}>
      {zoomedIn && onPinch && (
        <img src={`/api/setup/picture?w=1200&v=${version}`} alt="" draggable={false}
          className="absolute max-w-none select-none" style={placeIn(FULL, view)} />
      )}
      <img src={src} alt="" draggable={false} className="absolute max-w-none select-none" style={placeIn(loaded, view)} />
      <svg ref={svg} viewBox={`${vx} ${vy} ${vx1 - vx} ${vy1 - vy}`} preserveAspectRatio="none"
        className="absolute inset-0 size-full touch-none select-none"
        onContextMenu={(e) => e.preventDefault()}
        onPointerDown={(e) => {
          // no text selection and no focus change by a press on the picture; a field that had the focus lets go
          // of it, so the keyboard works on the picture again
          e.preventDefault();
          const focused = document.activeElement;
          if (focused instanceof HTMLElement && focused !== document.body) focused.blur();
          e.currentTarget.setPointerCapture(e.pointerId);
          if (e.pointerType === "mouse" && (e.button === 2 || space.current)) {
            panning.current = [e.clientX, e.clientY];
            e.currentTarget.style.cursor = "grabbing";
            return;
          }
          if (e.button !== 0) return;
          fingers.current.set(e.pointerId, [e.clientX, e.clientY]);
          if (fingers.current.size >= 2) {
            // two fingers: zoom/pan, never a mark
            if (gesture.current) onCancel?.();
            gesture.current = null;
            pinch.current = onPinch ? twoFingers() : null;
            return;
          }
          const p = at(e);
          gesture.current = { start: p, moved: false, tol: tolOf(e), sx: e.clientX, sy: e.clientY, lx: e.clientX, ly: e.clientY };
          onDown?.(p, gesture.current);
        }}
        onPointerMove={(e) => {
          if (panning.current) {
            const before = atXY(...panning.current);
            const after = at(e);
            onPinch?.(1, before, [before[0] - after[0], before[1] - after[1]]);
            panning.current = [e.clientX, e.clientY];
            return;
          }
          if (fingers.current.has(e.pointerId)) fingers.current.set(e.pointerId, [e.clientX, e.clientY]);
          if (pinch.current && fingers.current.size >= 2) {
            const now = twoFingers();
            const prev = pinch.current;
            const before = atXY(...prev.mid);
            const after = atXY(...now.mid);
            onPinch?.(now.dist / Math.max(1, prev.dist), before, [before[0] - after[0], before[1] - after[1]]);
            pinch.current = now;
            return;
          }
          const g = gesture.current;
          if (!g) {
            if (cursor && e.pointerType === "mouse" && !space.current) e.currentTarget.style.cursor = cursor(at(e), tolOf(e));
            return;
          }
          if (Math.hypot(e.clientX - g.sx, e.clientY - g.sy) > 6) g.moved = true;
          if (g.pan) {
            if (!g.moved) return;
            const before = atXY(g.lx, g.ly);
            const after = at(e);
            onPinch?.(1, before, [before[0] - after[0], before[1] - after[1]]);
            g.lx = e.clientX;
            g.ly = e.clientY;
            e.currentTarget.style.cursor = "grabbing";
            return;
          }
          if (g.moved) onMove?.(at(e), g);
        }}
        onPointerUp={(e) => {
          if (panning.current) {
            panning.current = null;
            e.currentTarget.style.cursor = space.current ? "grab" : "";
            return;
          }
          fingers.current.delete(e.pointerId);
          if (fingers.current.size < 2) pinch.current = null;
          const g = gesture.current;
          gesture.current = null;
          if (g?.pan) e.currentTarget.style.cursor = "";
          if (g) onUp?.(at(e), g);
        }}
        onPointerCancel={(e) => {
          panning.current = null;
          fingers.current.delete(e.pointerId);
          if (fingers.current.size < 2) pinch.current = null;
          if (gesture.current) onCancel?.();
          gesture.current = null;
        }}>
        {typeof children === "function" ? children((vx1 - vx) / Math.max(1, shown)) : children}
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

/** A labelled group of controls (a div: a <label> around buttons would press the first button on a tap). */
function Group({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <span className="block text-sm text-muted">{label}</span>
      {children}
      {hint && <span className="block text-xs text-faint">{hint}</span>}
    </div>
  );
}

const inputClass = "h-11 w-full rounded-lg border border-line bg-page px-3 text-base";
const ghostButton = "flex h-10 items-center gap-2 rounded-lg px-3 text-sm text-muted hover:text-ink";

/** The text of a problem in the user's language (API code or page rule), the English API text if unknown. */
function useProblemText() {
  const { t } = useTranslation();
  return (p: Problem, fallback?: string) => {
    const params: Record<string, string | number> = { ...p.params };
    if (typeof params.kind === "string") params.kind = t(`setup.type.${params.kind}`);
    if (typeof params.part === "string") params.part = t(`setup.part.${params.part}`, { defaultValue: String(params.part) });
    return t(`setup.err.${p.code}`, { ...params, defaultValue: fallback ?? p.message ?? p.code });
  };
}

const problemOf = (e: unknown): Problem | null =>
  e instanceof ApiError && e.code ? { code: e.code, params: e.params, message: e.message } : null;

export default function Setup() {
  const { t } = useTranslation();
  const problemText = useProblemText();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["setup"], queryFn: () => api<SetupState>("/api/setup"), refetchOnWindowFocus: false });
  const [draft, setDraft] = useState<StoveSetup | null>(null);
  const [past, setPast] = useState<StoveSetup[]>([]);
  const [future, setFuture] = useState<StoveSetup[]>([]); // undone states, for redo
  const [restored, setRestored] = useState<string | null>(null); // time of a draft restored from the browser
  const [step, setStep] = useState<Step>("stove");
  const [version, setVersion] = useState(0);
  const [picture, setPicture] = useState<SetupPicture | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [whole, setWhole] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [focus, setFocus] = useState<Rel | null>(null);
  const [drawing, setDrawing] = useState<RelRect | null>(null);
  const [dragging, setDragging] = useState(false);
  const [redraw, setRedraw] = useState(false);
  const drag = useRef<{ kind: "move" | "radius" | "add" | "none"; i: number } | null>(null);
  const rectEdit = useRef<{ mode: RectMode; orig: RelRect | null } | null>(null);
  const recorded = useRef(false); // this gesture already put the state before it into the undo history
  const before = useRef<StoveSetup | null>(null); // the draft when the gesture started (Esc goes back to it)
  const aborted = useRef(false); // Esc during a drag: the rest of the gesture does nothing
  const autoTaken = useRef(false);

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
      try { localStorage.removeItem(draftKey(q.data?.setup_id ?? null)); } catch { /* no storage */ }
      setDraft(structuredClone(r.setup));
      setPast([]);
      setFuture([]);
      setRestored(null);
      qc.invalidateQueries({ queryKey: ["setup"] });
      qc.invalidateQueries({ queryKey: ["learn"] });
    },
  });

  // first load: the draft from the browser if there is one (reload, locked phone), else the active setup
  useEffect(() => {
    if (!q.data || draft) return;
    let saved = null;
    try { saved = parseDraft(localStorage.getItem(draftKey(q.data.setup_id))); } catch { /* no storage */ }
    if (saved && !sameSetup(saved.draft, q.data.setup)) {
      setDraft(saved.draft);
      setStep(saved.step);
      setRestored(saved.saved);
    } else {
      setDraft(structuredClone(q.data.setup));
    }
    setPicture(q.data.picture);
  }, [q.data, draft]);
  // keep the unfinished draft in the browser
  useEffect(() => {
    if (!q.data || !draft || apply.isSuccess) return;
    try {
      const key = draftKey(q.data.setup_id);
      if (sameSetup(draft, q.data.setup)) localStorage.removeItem(key);
      else localStorage.setItem(key, JSON.stringify({ draft, step, saved: new Date().toISOString() }));
    } catch { /* no storage */ }
  }, [draft, step, q.data, apply.isSuccess]);
  // new installation: no still picture yet -> take one at once
  const takeMutate = take.mutate;
  useEffect(() => {
    if (q.data && !q.data.picture && !autoTaken.current) {
      autoTaken.current = true;
      takeMutate();
    }
  }, [q.data, takeMutate]);

  const checkMutate = check.mutate;
  useEffect(() => {
    if (step === "review" && draft && !problems(draft).length) checkMutate(draft);
  }, [step, draft, checkMutate]);
  useEffect(() => { setSelected(null); setWhole(false); setZoom(1); setFocus(null); setRedraw(false); }, [step]);

  // keyboard (not while typing in a field): see keyAction
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => undefined);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && (["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName) || el.isContentEditable)) return;
      keyRef.current(e);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (q.isPending || (q.data && !draft)) return <Loading />;
  if (q.isError) return <ErrorText error={q.error} />;
  if (!draft) return null;
  const state = q.data;
  const index = STEPS.indexOf(step);
  const last = index === STEPS.length - 1;

  /** Change the draft. "gesture": a drag changes it on every move, but only the state before the drag is one undo
   * entry (recorded is reset when the gesture starts). */
  const change = (f: (d: StoveSetup) => void, mode: "once" | "gesture" = "once") => {
    const next = structuredClone(draft);
    f(next);
    if (mode === "once" || !recorded.current) setPast((p) => remember(p, draft));
    if (mode === "gesture") recorded.current = true;
    setDraft(next);
    setFuture([]);
    apply.reset();
  };
  const doUndo = () => {
    const u = undo(past);
    if (!u) return;
    setFuture((f) => remember(f, draft));
    setDraft(u[0]);
    setPast(u[1]);
    setSelected(null);
    apply.reset();
  };
  const doRedo = () => {
    const r = undo(future);
    if (!r) return;
    setPast((p) => remember(p, draft));
    setDraft(r[0]);
    setFuture(r[1]);
    setSelected(null);
    apply.reset();
  };
  const discard = () => {
    try { localStorage.removeItem(draftKey(state.setup_id)); } catch { /* no storage */ }
    setDraft(structuredClone(state.setup));
    setPast([]);
    setFuture([]);
    setRestored(null);
    setStep("stove");
    apply.reset();
  };
  const changed = !sameSetup(draft, state.setup) && !apply.isSuccess;
  // where the draft notice goes: on top only for a draft restored at load; a notice that appears with the first
  // change goes below the picture, so the picture does not move under the finger in the middle of a drag
  const draftNotice = changed && (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-xl border border-line bg-panel px-4 py-2 text-sm">
      <span className="text-muted">
        {restored ? t("setup.draftRestored", { time: clockSeconds(restored) }) : t("setup.draftOpen")}
      </span>
      <button onClick={discard} className="ml-auto flex h-9 items-center gap-1.5 rounded-lg px-2 text-heat hover:bg-heat/10">
        <RotateCcw className="size-4" />{t("setup.discard")}
      </button>
    </div>
  );

  const header = (
    <>
      <div className="space-y-1.5">
        <h1 className="font-display text-2xl font-semibold">{t("setup.title")}</h1>
        {step === "stove" && <p className="text-sm leading-relaxed text-muted">{t("setup.intro")}</p>}
      </div>
      {restored && draftNotice}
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
    </>
  );

  // -- no still picture yet (new installation, camera not ready) --------------------------------------------------
  const size: [number, number] | null = picture?.size ?? null;
  if (!size) {
    const p = problemOf(take.error);
    return (
      <div className="mx-auto max-w-5xl space-y-4">
        {header}
        <div className="space-y-3 rounded-xl border border-line bg-panel px-4 py-6 text-sm">
          <p className="flex items-center gap-2 text-muted"><Camera className="size-4" />
            {take.isPending ? t("setup.cameraWait") : p ? problemText(p, (take.error as Error).message) : take.isError ? String((take.error as Error).message) : t("setup.cameraWait")}
          </p>
          {take.isError && (
            <button onClick={() => take.mutate()} className="flex h-11 items-center gap-2 rounded-xl border border-line px-4">
              <RotateCcw className="size-4" />{t("setup.retry")}
            </button>
          )}
        </div>
      </div>
    );
  }
  const [W, H] = size;

  // -- what is shown: the whole picture in step 1, then the stove area (knobs and lamps: the band at the panel) ----
  const stove = draft.stove;
  const panel = draft.panel;
  const wholeFrame = step === "stove" || !stove;
  const bounds: RelRect = wholeFrame || !stove ? FULL : stove;
  const base: RelRect = wholeFrame || !stove ? FULL
    : !whole && panel && (step === "knobs" || step === "lamps") ? knobBand(stove, panel, size) : stove;
  const zoomed: RelRect = closer(base, zoom, focus, bounds);
  const centre = (r: RelRect): Rel => [(r[0] + r[2]) / 2, (r[1] + r[3]) / 2];
  const zoomTo = (z: number, c: Rel | null) => {
    const z1 = Math.min(MAX_ZOOM, Math.max(1, z));
    setZoom(z1);
    setFocus(z1 <= 1 ? null : centre(closer(base, z1, c, bounds)));
  };
  const zoomProps = {
    onPinch: (f: number, at: Rel, pan: Rel) => {
      const z1 = Math.min(MAX_ZOOM, Math.max(1, zoom * f));
      const k = z1 / zoom;
      const c = centre(zoomed);
      zoomTo(z1, [at[0] + (c[0] - at[0]) / k + pan[0], at[1] + (c[1] - at[1]) / k + pan[1]]);
    },
    onCancel: () => { setDrawing(null); setDragging(false); rectEdit.current = null; drag.current = null; },
  };
  const live = problems(draft);
  const select = (i: number | null) => {
    setSelected(i);
    if (i === null) return;
    if (step === "knobs" && draft.knobs[i]) setFocus(draft.knobs[i].center);
    if (step === "lamps" && draft.lamps[i]) setFocus(draft.lamps[i].pos);
  };

  // -- overlays (picture pixels) -------------------------------------------------------------------------
  const px = (p: Rel): Rel => [p[0] * W, p[1] * H];
  const rectEl = (r: RelRect, color: string, key: string, dashed = false) => (
    <rect key={key} x={r[0] * W} y={r[1] * H} width={(r[2] - r[0]) * W} height={(r[3] - r[1]) * H}
      fill="none" stroke={color} strokeWidth={3} strokeDasharray={dashed ? "10 6" : undefined}
      vectorEffect="non-scaling-stroke" />
  );
  const selKnob = step === "knobs" && selected !== null ? draft.knobs[selected] ?? null : null;
  const knobEls = (unit: number) => draft.knobs.map((k, i) => {
    const [x, y] = px(k.center);
    const on = selKnob === k;
    return (
      <g key={`k${i}`} opacity={step === "knobs" ? 1 : 0.5}>
        <circle cx={x} cy={y} r={k.r * W} fill={on ? "rgba(51,140,237,0.18)" : "none"} stroke="#338ced"
          strokeWidth={on ? 3 : 2} vectorEffect="non-scaling-stroke" />
        <circle cx={x} cy={y} r={Math.max(2 * unit, k.r * W * 0.08)} fill="#338ced" />
        <text x={x} y={y - k.r * W - 6 * unit} textAnchor="middle" fontSize={Math.max(14 * unit, k.r * W * 0.45)} fill="#eceef1"
          stroke="#0f1115" strokeWidth={3} paintOrder="stroke" pointerEvents="none">{i + 1}</text>
      </g>
    );
  });
  // a lamp: the circle detection looks into (its real size, at least a few screen pixels so it can be seen) and its
  // name above it, never on top of it
  const lampEls = (unit: number) => draft.lamps.map((l, i) => {
    const [x, y] = px(l.pos);
    const on = selected === i && step === "lamps";
    const r = Math.max(lampR(l) * W, 3 * unit);
    return (
      <g key={`l${i}`} opacity={step === "lamps" ? 1 : 0.5} pointerEvents="none">
        <circle cx={x} cy={y} r={r} fill={on ? "rgba(240,96,58,0.25)" : "none"} stroke={l.shows === "always" ? "#5d6573" : "#f0603a"}
          strokeWidth={on ? 2.5 : 1.5} vectorEffect="non-scaling-stroke" />
        <text x={x} y={y - r - 7 * unit} textAnchor="middle" fontSize={13 * unit} fill="#ffd2c4"
          stroke="#0f1115" strokeWidth={3} paintOrder="stroke">{t("setup.lampShort", { n: i + 1 })}</text>
      </g>
    );
  });
  // the rectangle this step edits: corner and edge handles (fixed size on screen, inside the shown part, hidden
  // while dragging so they do not cover what is marked)
  const editing: RelRect | null = step === "stove" ? stove : step === "panel" ? panel
    : step === "window" ? draft.oven_window?.rect ?? null : null;
  const handles = (unit: number) => {
    if (!editing || drawing || dragging || redraw) return null;
    const s = 11 * unit;
    return handlePoints(editing, zoomed, size, s).map(([x, y], i) => (
      <rect key={`h${i}`} x={x - s / 2} y={y - s / 2} width={s} height={s} rx={2 * unit} fill="#eceef1" stroke="#0f1115"
        strokeWidth={1.5} vectorEffect="non-scaling-stroke" pointerEvents="none" />
    ));
  };
  const selLamp = step === "lamps" && selected !== null ? draft.lamps[selected] ?? null : null;
  const radiusEl = (unit: number) => {
    const c = selKnob ?? (selLamp && lampCircle(selLamp));
    if (!c || dragging) return null;
    const [x, y] = px(radiusHandle(c));
    return (
      <circle cx={x} cy={y} r={(selLamp ? 5 : 7) * unit} fill="#eceef1" stroke={selLamp ? "#f0603a" : "#338ced"} strokeWidth={2}
        vectorEffect="non-scaling-stroke" pointerEvents="none" />
    );
  };
  const overlay = (unit: number) => (
    <>
      {stove && rectEl(stove, "#7cc4ff", "stove", step !== "stove")}
      {panel && rectEl(panel, "#f2a33a", "panel", step !== "panel")}
      {draft.oven_window && rectEl(draft.oven_window.rect, "#3fb97f", "window", step !== "window")}
      {drawing && rectEl(drawing, "#eceef1", "drawing")}
      {knobEls(unit)}
      {lampEls(unit)}
      {handles(unit)}
      {radiusEl(unit)}
    </>
  );

  // -- gestures per step -----------------------------------------------------------------------------------
  /** Start of a one-finger / left-button gesture: the state before it (for Esc), nothing recorded yet. */
  const begin = () => {
    recorded.current = false;
    aborted.current = false;
    before.current = draft;
  };
  // Rectangle: drag on an edge or corner resizes, inside moves. Outside: in a zoomed view it moves the view, else
  // it draws a new rectangle (and always after "draw new" or while there is none).
  const rectGesture = (current: RelRect | null, set: (d: StoveSetup, r: RelRect) => void) => {
    const fresh = redraw || !current;
    const modeAt = (p: Rel, tol: Rel): RectMode | "pan" => {
      if (fresh) return "new";
      const m = hitRect(current, p, grabTolerance(tol, current));
      return m === "new" && zoom > 1 ? "pan" : m;
    };
    return {
      onDown: (p: Rel, g: Gesture) => {
        begin();
        const m = modeAt(p, g.tol);
        if (m === "pan") {
          g.pan = true;
          rectEdit.current = null;
          return;
        }
        rectEdit.current = { mode: m, orig: current };
      },
      onMove: (p: Rel, g: Gesture) => {
        const e = rectEdit.current;
        if (aborted.current || !e) return;
        setDragging(true);
        if (e.mode === "new" || !e.orig) setDrawing(rectOf(g.start, p));
        else {
          const r = editRect(e.orig, e.mode, g.start, p);
          change((d) => set(d, r), "gesture");
        }
      },
      onUp: (p: Rel, g: Gesture) => {
        const e = rectEdit.current;
        rectEdit.current = null;
        setDragging(false);
        if (aborted.current || !e || (e.mode !== "new" && e.orig)) return;
        setDrawing(null);
        const r = rectOf(g.start, p);
        if (g.moved && r[2] - r[0] > 0.005 && r[3] - r[1] > 0.005) {
          change((d) => set(d, r));
          setRedraw(false);
        }
      },
      cursor: (p: Rel, tol: Rel) => {
        const m = modeAt(p, tol);
        return m === "pan" ? "grab" : RECT_CURSOR[m];
      },
    };
  };
  // Knobs and lamps: a tap on empty space adds one, a drag there moves the (zoomed) view; dragging one moves it,
  // the point on the circle of the selected one sets its size.
  const knobGesture = {
    onDown: (p: Rel, g: Gesture) => {
      begin();
      const touchPx = g.tol[0] * W;
      if (selKnob && selected !== null) {
        const [hx, hy] = radiusHandle(selKnob);
        if (Math.hypot((hx - p[0]) * W, (hy - p[1]) * H) <= touchPx) {
          drag.current = { kind: "radius", i: selected };
          return;
        }
      }
      const tap = tapKnob(p, draft.knobs, size, touchPx);
      if (tap.kind === "add") {
        drag.current = { kind: "add", i: -1 };
        g.pan = true;
      } else {
        drag.current = { kind: tap.kind === "grab" ? "move" : "none", i: tap.i };
        setSelected(tap.i);
      }
    },
    onMove: (p: Rel) => {
      const d0 = drag.current;
      if (aborted.current || !d0 || (d0.kind !== "move" && d0.kind !== "radius")) return;
      setDragging(true);
      change((d) => {
        if (d0.kind === "move") d.knobs[d0.i].center = p;
        else d.knobs[d0.i].r = radiusAt(d.knobs[d0.i], p, size);
      }, "gesture");
    },
    onUp: (p: Rel, g: Gesture) => {
      const d0 = drag.current;
      drag.current = null;
      setDragging(false);
      if (aborted.current || d0?.kind !== "add" || g.moved) return;
      change((d) => {
        const like = (selected !== null && d.knobs[selected]) || d.knobs[d.knobs.length - 1];
        d.knobs.push({
          name: null, type: like?.type === "plate" || !like ? "plate" : like.type === "mode" ? "temperature" : "plate",
          positions: like?.type === "plate" ? [...like.positions] : plateLevels(9),
          plate: null, center: p, r: like?.r ?? 0.009,
        });
      });
      setSelected(draft.knobs.length);
    },
    cursor: (p: Rel, tol: Rel) => {
      const touchPx = tol[0] * W;
      if (selKnob) {
        const [hx, hy] = radiusHandle(selKnob);
        if (Math.hypot((hx - p[0]) * W, (hy - p[1]) * H) <= touchPx) return "ew-resize";
      }
      return tapKnob(p, draft.knobs, size, touchPx).kind === "grab" ? "move" : "crosshair";
    },
  };
  const [lampLo, lampHi] = lampRadiusLimits(W);
  /** The size point of the selected lamp is under `p` (and nearer than the lamp's centre, so a tiny lamp can still
   * be moved). */
  const onLampHandle = (p: Rel, touchPx: number) => {
    if (!selLamp) return false;
    const [hx, hy] = radiusHandle(lampCircle(selLamp));
    const dh = Math.hypot((hx - p[0]) * W, (hy - p[1]) * H);
    return dh <= touchPx && dh < Math.hypot((selLamp.pos[0] - p[0]) * W, (selLamp.pos[1] - p[1]) * H);
  };
  const lampGesture = {
    onDown: (p: Rel, g: Gesture) => {
      begin();
      const touchPx = g.tol[0] * W;
      if (selected !== null && onLampHandle(p, touchPx)) {
        drag.current = { kind: "radius", i: selected };
        return;
      }
      const tap = tapLamp(p, draft.lamps, size, touchPx);
      if (tap.kind === "add") {
        drag.current = { kind: "add", i: -1 };
        g.pan = true;
      } else {
        drag.current = { kind: tap.kind === "grab" ? "move" : "none", i: tap.i };
        setSelected(tap.i);
      }
    },
    onMove: (p: Rel) => {
      const d0 = drag.current;
      if (aborted.current || !d0 || (d0.kind !== "move" && d0.kind !== "radius")) return;
      setDragging(true);
      change((d) => {
        const l = d.lamps[d0.i];
        if (d0.kind === "move") l.pos = p;
        else l.r = radiusAt(lampCircle(l), p, size, lampLo, lampHi);
      }, "gesture");
    },
    onUp: (p: Rel, g: Gesture) => {
      const d0 = drag.current;
      drag.current = null;
      setDragging(false);
      if (aborted.current || d0?.kind !== "add" || g.moved) return;
      change((d) => {
        const like = (selected !== null && d.lamps[selected]) || d.lamps[d.lamps.length - 1];
        d.lamps.push({ name: null, pos: p, parts: ["hob"], shows: "on", r: like ? lampR(like) : LAMP_R });
      });
      setSelected(draft.lamps.length);
    },
    cursor: (p: Rel, tol: Rel) => {
      const touchPx = tol[0] * W;
      if (onLampHandle(p, touchPx)) return "ew-resize";
      return tapLamp(p, draft.lamps, size, touchPx).kind === "grab" ? "move" : "crosshair";
    },
  };

  // -- keyboard --------------------------------------------------------------------------------------------
  const busy = () => rectEdit.current !== null || drag.current !== null;
  /** Esc during a drag: back to the state before it, the rest of the drag does nothing. */
  const abort = () => {
    aborted.current = true;
    if (recorded.current && before.current) {
      setDraft(before.current);
      setPast((p) => p.slice(0, -1));
    }
    recorded.current = false;
    rectEdit.current = null;
    drag.current = null;
    setDrawing(null);
    setDragging(false);
  };
  const removeSelected = () => {
    if (step === "knobs" && selected !== null && draft.knobs[selected]) {
      change((d) => { d.knobs.splice(selected, 1); });
      setSelected(null);
    } else if (step === "lamps" && selected !== null && draft.lamps[selected]) {
      change((d) => { d.lamps.splice(selected, 1); });
      setSelected(null);
    } else if (step === "window" && draft.oven_window) change((d) => { d.oven_window = null; });
    else if (step === "panel" && panel) change((d) => { d.panel = null; });
    else if (step === "stove" && stove) change((d) => { d.stove = null; });
  };
  keyRef.current = (e: KeyboardEvent) => {
    const a = keyAction(e);
    if (!a) return;
    const tag = (e.target as HTMLElement | null)?.tagName;
    const onPicture = step !== "review";
    switch (a.kind) {
      case "undo": if (!busy()) doUndo(); break;
      case "redo": if (!busy()) doRedo(); break;
      case "cancel":
        if (busy() || drawing) abort();
        else if (redraw) setRedraw(false);
        else if (selected !== null) setSelected(null);
        else return;
        break;
      case "delete":
        if (busy() || !onPicture) return;
        removeSelected();
        break;
      case "next":
        // Enter on a focused button or link presses it (browser); elsewhere: next step
        if (tag === "BUTTON" || tag === "A" || last) return;
        setStep(STEPS[index + 1]);
        break;
      case "zoomIn": if (!onPicture) return; zoomTo(zoom * 1.5, centre(zoomed)); break;
      case "zoomOut": if (!onPicture) return; zoomTo(zoom / 1.5, centre(zoomed)); break;
      case "zoomReset": if (!onPicture) return; zoomTo(1, null); break;
      case "arrow": {
        if (busy() || !onPicture) return;
        // the selected knob or lamp moves by about one screen pixel (Shift: ten); without one, the view moves
        const stepPx = (((zoomed[2] - zoomed[0]) * W) / 600) * (a.big ? 10 : 1);
        if (step === "knobs" && selKnob && selected !== null) {
          change((d) => { d.knobs[selected].center = nudge(d.knobs[selected].center, a.dx * stepPx, a.dy * stepPx, size, bounds); });
        } else if (selLamp && selected !== null) {
          change((d) => { d.lamps[selected].pos = nudge(d.lamps[selected].pos, a.dx * stepPx, a.dy * stepPx, size, bounds); });
        } else {
          if (zoom <= 1) return;
          const share = a.big ? 0.25 : 0.05;
          const c = centre(zoomed);
          zoomTo(zoom, [c[0] + a.dx * share * (zoomed[2] - zoomed[0]), c[1] + a.dy * share * (zoomed[3] - zoomed[1])]);
        }
        break;
      }
    }
    e.preventDefault();
  };

  // the stove area with a margin, for step 1 on a small screen
  const stoveZoom = stove ? 1 / (1.25 * Math.max(stove[2] - stove[0], stove[3] - stove[1])) : 1;
  const zoomBar = (extra?: ReactNode) => (
    <div className="flex flex-wrap items-center gap-1">
      {wholeFrame && stove ? (
        <button onClick={() => (zoom > 1 ? zoomTo(1, null) : zoomTo(stoveZoom, centre(stove)))} className={ghostButton}>
          {zoom > 1 ? <Minimize2 className="size-4" /> : <Maximize2 className="size-4" />}
          {zoom > 1 ? t("setup.wholePicture") : t("setup.toStove")}
        </button>
      ) : (step === "knobs" || step === "lamps") && panel ? (
        <button onClick={() => { setWhole((w) => !w); setZoom(1); setFocus(null); }} className={ghostButton}>
          {whole ? <Minimize2 className="size-4" /> : <Maximize2 className="size-4" />}
          {whole ? t("setup.zoom") : t("setup.whole")}
        </button>
      ) : null}
      {extra}
      <div className="ml-auto flex items-center gap-1">
        <button aria-label={t("setup.zoomOut")} title={t("setup.zoomOut")} onClick={() => zoomTo(zoom / 1.5, centre(zoomed))} disabled={zoom <= 1}
          className="flex size-10 items-center justify-center rounded-lg border border-line text-muted disabled:opacity-40">
          <ZoomOut className="size-4" />
        </button>
        <span className="w-10 text-center text-sm tabular-nums text-muted">{zoom.toFixed(1)}×</span>
        <button aria-label={t("setup.zoomIn")} title={t("setup.zoomIn")} onClick={() => zoomTo(zoom * 1.5, centre(zoomed))} disabled={zoom >= MAX_ZOOM}
          className="flex size-10 items-center justify-center rounded-lg border border-line text-muted disabled:opacity-40">
          <ZoomIn className="size-4" />
        </button>
      </div>
      {/* keyboard help, only on screens with a mouse */}
      <p className="hidden w-full text-xs leading-relaxed text-faint pointer-fine:block">{t("setup.keys")}</p>
    </div>
  );
  const redrawButton = (has: boolean) => has && (
    <button onClick={() => setRedraw((r) => !r)} className={clsx(ghostButton, redraw && "bg-signal/15 text-ink")}>
      {redraw ? <X className="size-4" /> : <PenLine className="size-4" />}
      {redraw ? t("setup.cancel") : t("setup.redraw")}
    </button>
  );
  /** A problem of this step with a way to fix it (link to the step it belongs to, or a fix button). */
  const problemBox = (p: Problem, key: string, fix?: ReactNode) => (
    <div key={key} className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl bg-warm/15 px-4 py-3 text-sm text-warm">
      <TriangleAlert className="size-4 shrink-0" />
      <span className="min-w-0 flex-1">{problemText(p)}</span>
      {fix ?? (stepOf(p) !== step && (
        <button onClick={() => setStep(stepOf(p))} className="h-9 rounded-lg bg-warm/20 px-3 font-medium">
          {t("setup.toStep", { step: t(`setup.step.${stepOf(p)}`) })}
        </button>
      ))}
    </div>
  );
  // problems of this step, and those it causes elsewhere (stove area made smaller than the panel in step 1)
  const stepProblems = live.filter((p) => stepOf(p) === step || (p.code === "no_stove" && step !== "stove")
    || (p.code === "no_panel" && (step === "knobs" || step === "lamps")) || (p.code === "panel_outside" && step === "stove"));

  const knob = selKnob;
  const lamp = step === "lamps" && selected !== null ? draft.lamps[selected] ?? null : null;
  const learnedOf = (name: string | null) => (name ? state.knobs[name] : undefined);
  const view = (props: Record<string, unknown>) => (
    <MarkView view={zoomed} size={size} version={version} {...zoomProps} {...props}>{overlay}</MarkView>
  );

  return (
    <div className="mx-auto max-w-5xl space-y-4">
      {header}
      <p className="text-sm leading-relaxed text-muted">{redraw ? t("setup.redrawActive") : t(`setup.hint.${step}`)}</p>

      {step === "stove" && (
        <section className="space-y-3">
          {view(rectGesture(stove, (d, r) => { d.stove = r; }))}
          {zoomBar(redrawButton(!!stove))}
          <div className="flex flex-wrap items-center gap-3">
            <button onClick={() => take.mutate()} disabled={take.isPending}
              className="flex h-11 items-center gap-2 rounded-xl border border-line px-4 text-sm disabled:opacity-40">
              <ImagePlus className="size-4" />{t("setup.newPicture")}
            </button>
            {picture && <span className="text-sm text-faint">{t("setup.pictureFrom", { time: clockSeconds(picture.time) })}</span>}
          </div>
          {take.isError && <p className="text-sm text-heat">{problemOf(take.error) ? problemText(problemOf(take.error)!) : String((take.error as Error).message)}</p>}
          {picture && picture.mode !== "color" && problemBox({ code: "dark_picture", params: {} }, "dark")}
        </section>
      )}

      {step === "panel" && (
        <section className="space-y-3">
          {view(rectGesture(panel, (d, r) => { d.panel = r; }))}
          {zoomBar(redrawButton(!!panel))}
        </section>
      )}

      {step === "knobs" && (
        <section className="space-y-3">
          {view(knobGesture)}
          {zoomBar()}
        </section>
      )}

      {step === "lamps" && (
        <section className="space-y-3">
          {view(lampGesture)}
          {zoomBar()}
        </section>
      )}

      {step === "window" && (
        <section className="space-y-3">
          <label className="flex items-center gap-3 rounded-xl border border-line bg-panel px-4 py-3 text-sm">
            <input type="checkbox" className="size-5 accent-signal" checked={!!draft.oven_window}
              onChange={(e) => {
                const rect = defaultWindow(stove, panel);
                if (!e.target.checked) change((d) => { d.oven_window = null; });
                else if (rect) change((d) => { d.oven_window = { rect, shows: "on" }; });
                else setRedraw(true); // no room for a guess: draw it
              }} />
            {t("setup.windowVisible")}
          </label>
          {view(rectGesture(draft.oven_window?.rect ?? null, (d, r) => {
            d.oven_window = { rect: r, shows: d.oven_window?.shows ?? "on" };
          }))}
          {zoomBar(redrawButton(!!draft.oven_window))}
          {draft.oven_window && (
            <Group label={t("setup.windowShows")}>
              <Segmented value={draft.oven_window.shows}
                options={(["on", "heating"] as const).map((v) => ({ value: v, label: t(`setup.windowShowsOpt.${v}`) }))}
                onChange={(v) => change((d) => { if (d.oven_window) d.oven_window.shows = v; })} />
            </Group>
          )}
        </section>
      )}

      {step !== "review" && stepProblems.map((p, i) => problemBox(p, `p${i}`,
        p.code === "panel_outside" && panel ? (
          <button onClick={() => change((d) => { if (d.panel) d.stove = growStove(d.stove, d.panel); })}
            className="h-9 rounded-lg bg-warm/20 px-3 font-medium">{t("setup.growStove")}</button>
        ) : undefined))}

      {step === "knobs" && (
        <section className="space-y-3">
          <Chips items={draft.knobs.map((k, i) => `${i + 1} · ${t(`setup.type.${k.type}`)}${k.plate ? ` ${t(`plate.${k.plate}`, { defaultValue: k.plate })}` : ""}`)}
            selected={selected} onSelect={select} empty={t("setup.noneYet")} />
          {knob && selected !== null && (
            <KnobEditor key={selected} knob={knob} n={selected + 1} plates={state.choices.plates}
              learned={learnedOf(knob.name)}
              onChange={(f) => change((d) => f(d.knobs[selected]))}
              onDelete={() => { change((d) => { d.knobs.splice(selected, 1); }); setSelected(null); }} />
          )}
        </section>
      )}

      {step === "lamps" && (
        <section className="space-y-3">
          <Chips items={draft.lamps.map((l, i) => `${t("setup.lampShort", { n: i + 1 })} · ${l.parts.length > 1 ? t("setup.parts.both") : t(`setup.parts.${l.parts[0]}`)}, ${t(`setup.shows.${l.shows}`)}`)}
            selected={selected} onSelect={select} empty={t("setup.noLamps")} />
          {lamp && selected !== null && (
            <div className="space-y-4 rounded-xl border border-line bg-panel p-4">
              <div className="flex items-center justify-between">
                <span className="font-semibold">{t("setup.lamp", { n: selected + 1 })}</span>
                <DeleteButton onClick={() => { change((d) => { d.lamps.splice(selected, 1); }); setSelected(null); }} />
              </div>
              <Group label={t("setup.lampBelongs")}>
                <Segmented value={lamp.parts.length > 1 ? "both" : lamp.parts[0]}
                  options={(["hob", "oven", "both"] as const).map((v) => ({ value: v, label: t(`setup.parts.${v}`) }))}
                  onChange={(v) => change((d) => { d.lamps[selected].parts = v === "both" ? ["hob", "oven"] : [v]; })} />
              </Group>
              <Group label={t("setup.lampLights")} hint={t(`setup.showsHint.${lamp.shows}`)}>
                <Segmented<LampShows> value={lamp.shows}
                  options={(["on", "heating", "always"] as const).map((v) => ({ value: v, label: t(`setup.shows.${v}`) }))}
                  onChange={(v) => change((d) => { d.lamps[selected].shows = v; })} />
              </Group>
              <Group label={t("setup.size")} hint={t("setup.lampSizeHint")}>
                <input type="range" min={lampLo} max={lampHi} step={0.00005} value={lampR(lamp)} className="h-10 w-full accent-signal"
                  aria-label={t("setup.size")} onChange={(e) => change((d) => { d.lamps[selected].r = Number(e.target.value); })} />
              </Group>
            </div>
          )}
        </section>
      )}

      {step === "review" && (
        <>
          <MarkView view={stove ?? FULL} size={size} version={version}>{overlay}</MarkView>
          <Review state={state} draft={draft} live={live} check={check} applied={apply.data}
            busy={apply.isPending} error={apply.error} onApply={() => apply.mutate(draft)}
            problemBox={problemBox} problemText={problemText} />
        </>
      )}

      {!restored && draftNotice}

      {/* always reachable: back, undo, next (no "next" on the last step: "apply" is there) */}
      <div className="sticky bottom-0 z-10 -mx-4 flex gap-2 border-t border-line bg-page/95 px-4 py-3 backdrop-blur">
        <button onClick={() => setStep(STEPS[Math.max(0, index - 1)])} disabled={index === 0}
          className="flex h-12 flex-1 items-center justify-center gap-1 rounded-xl border border-line text-sm disabled:opacity-40">
          <ChevronLeft className="size-4" />{t("setup.back")}
        </button>
        <button onClick={doUndo} disabled={!past.length} aria-label={t("setup.undo")} title={t("setup.undo")}
          className="flex h-12 items-center justify-center gap-1.5 rounded-xl border border-line px-4 text-sm disabled:opacity-40">
          <Undo2 className="size-4" /><span className="hidden sm:inline">{t("setup.undo")}</span>
        </button>
        {!last && (
          <button onClick={() => setStep(STEPS[index + 1])}
            className="flex h-12 flex-1 items-center justify-center gap-1 rounded-xl bg-signal text-sm font-medium text-white">
            {t("setup.next")}<ChevronRight className="size-4" />
          </button>
        )}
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

/** Positions of a temperature or function knob, in the order on the knob (off first): known ones by name, own
 * ones as typed. */
function PositionsEditor({ positions, known, labelOf, onChange }: {
  positions: string[];
  known: readonly string[] | null;
  labelOf: (id: string) => string;
  onChange: (list: string[]) => void;
}) {
  const { t } = useTranslation();
  const [text, setText] = useState("");
  const add = () => {
    const v = cleanPosition(text, positions);
    if (v) onChange([...positions, v]);
    setText("");
  };
  const more = (known ?? []).filter((id) => !positions.includes(id));
  return (
    <div className="space-y-3">
      <Group label={t("setup.positionsOrder")}>
        <ol className="divide-y divide-line overflow-hidden rounded-lg border border-line bg-page">
          {positions.map((p, i) => (
            <li key={p} className="flex items-center gap-1 py-1 pl-3 pr-1 text-sm">
              <span className="w-6 tabular-nums text-faint">{i + 1}</span>
              <span className="min-w-0 flex-1 truncate">{labelOf(p)}</span>
              <button aria-label={t("setup.up")} disabled={i <= 1} onClick={() => onChange(movePosition(positions, i, -1))}
                className="flex size-9 items-center justify-center rounded-md text-muted disabled:opacity-30"><ArrowUp className="size-4" /></button>
              <button aria-label={t("setup.down")} disabled={i === 0 || i === positions.length - 1} onClick={() => onChange(movePosition(positions, i, 1))}
                className="flex size-9 items-center justify-center rounded-md text-muted disabled:opacity-30"><ArrowDown className="size-4" /></button>
              <button aria-label={t("setup.delete")} disabled={i === 0 || positions.length <= 2} onClick={() => onChange(togglePosition(positions, p))}
                className="flex size-9 items-center justify-center rounded-md text-heat disabled:opacity-30"><X className="size-4" /></button>
            </li>
          ))}
        </ol>
      </Group>
      {more.length > 0 && (
        <Group label={t("setup.morePositions")}>
          <div className="flex flex-wrap gap-1.5">
            {more.map((id) => (
              <button key={id} onClick={() => onChange(togglePosition(positions, id))}
                className="flex h-9 items-center gap-1 rounded-full bg-raised px-3 text-sm text-muted hover:text-ink">
                <Plus className="size-3.5" />{labelOf(id)}
              </button>
            ))}
          </div>
        </Group>
      )}
      <Group label={t("setup.ownPosition")}>
        <div className="flex gap-2">
          <input value={text} onChange={(e) => setText(e.target.value)} className={inputClass} maxLength={24}
            onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); add(); } }} />
          <button onClick={add} disabled={!cleanPosition(text, positions)}
            className="flex h-11 shrink-0 items-center gap-1 rounded-lg border border-line px-3 text-sm disabled:opacity-40">
            <Plus className="size-4" />{t("setup.add")}
          </button>
        </div>
      </Group>
    </div>
  );
}

function KnobEditor({ knob, n, plates, learned, onChange, onDelete }: {
  knob: SetupKnob;
  n: number;
  plates: string[];
  learned: { learned: boolean; samples: number } | undefined;
  onChange: (f: (k: SetupKnob) => void) => void;
  onDelete: () => void;
}) {
  const { t } = useTranslation();
  const levels = knob.type === "plate" ? knob.positions.length - 1 : 0;
  const setType = (type: KnobType) => onChange((k) => {
    if (k.type === type) return;
    k.type = type;
    k.positions = type === "plate" ? plateLevels(9) : type === "mode" ? [...MODE_DEFAULT] : [...TEMP_DEFAULT];
    k.plate = null;
  });
  const modeLabel = (id: string) => t(`ovenMode.${id}`, { defaultValue: id });
  const tempLabel = (id: string) => (id === "0" ? t("setup.off") : id === "max" ? t("setup.max") : /^\d+$/.test(id) ? `${id} °C` : id);
  return (
    <div className="space-y-4 rounded-xl border border-line bg-panel p-4">
      <div className="flex items-center justify-between gap-2">
        <div>
          <span className="font-semibold">{t("setup.knob", { n })}</span>
          <span className={clsx("block text-xs", learned && (learned.learned || learned.samples > 0) ? "text-good" : "text-faint")}>
            {learned && (learned.learned || learned.samples > 0) ? t("setup.carried") : t("setup.newKnob")}
          </span>
        </div>
        <DeleteButton onClick={onDelete} />
      </div>
      <Segmented<KnobType> value={knob.type}
        options={(["plate", "temperature", "mode"] as const).map((v) => ({ value: v, label: t(`setup.type.${v}`) }))}
        onChange={setType} />
      {knob.type === "plate" ? (
        <div className="grid grid-cols-2 gap-3">
          <label className="block space-y-1.5">
            <span className="text-sm text-muted">{t("setup.levels")}</span>
            <input type="number" min={1} max={20} inputMode="numeric" value={levels} className={inputClass}
              onChange={(e) => {
                const v = Math.round(Number(e.target.value));
                if (v >= 1 && v <= 20) onChange((k) => { k.positions = plateLevels(v); });
              }} />
          </label>
          <label className="block space-y-1.5">
            <span className="text-sm text-muted">{t("setup.plate")}</span>
            <select value={knob.plate ?? ""} className={inputClass}
              onChange={(e) => onChange((k) => { k.plate = e.target.value || null; })}>
              <option value="">–</option>
              {plates.map((p) => <option key={p} value={p}>{t(`plate.${p}`, { defaultValue: p })}</option>)}
            </select>
          </label>
        </div>
      ) : (
        <PositionsEditor positions={knob.positions} known={knob.type === "mode" ? KNOWN_MODES : null}
          labelOf={knob.type === "mode" ? modeLabel : tempLabel}
          onChange={(list) => onChange((k) => { k.positions = list; })} />
      )}
      <Group label={t("setup.size")} hint={t("setup.sizeHint")}>
        <input type="range" min={0.002} max={0.05} step={0.0002} value={knob.r} className="h-10 w-full accent-signal"
          aria-label={t("setup.size")} onChange={(e) => onChange((k) => { k.r = Number(e.target.value); })} />
      </Group>
    </div>
  );
}

function Review({ state, draft, live, check, applied, busy, error, onApply, problemBox, problemText }: {
  state: SetupState;
  draft: StoveSetup;
  live: Problem[];
  check: { isPending: boolean; isError: boolean; error: unknown; data?: SetupReport };
  applied: SetupReport | undefined;
  busy: boolean;
  error: unknown;
  onApply: () => void;
  problemBox: (p: Problem, key: string) => ReactNode;
  problemText: (p: Problem, fallback?: string) => string;
}) {
  const { t } = useTranslation();
  const [confirm, setConfirm] = useState(false);
  const report = applied ?? (live.length ? undefined : check.data);
  const lamps = draft.lamps.filter((l) => l.shows !== "always").length;
  const knobLabel = (k: SetupKnob) =>
    `${t(`setup.type.${k.type}`)}${k.plate ? ` ${t(`plate.${k.plate}`, { defaultValue: k.plate })}` : ""}`;
  // knobs of the active setup that are not marked any more and had learned data: ask before they go
  const lost = (report?.dropped ?? []).filter((name) => {
    const k = state.knobs[name];
    return k && (k.learned || k.samples > 0);
  }).map((name) => {
    const old = state.setup.knobs.find((k) => k.name === name);
    return old ? knobLabel(old) : name;
  });
  const apiProblem = problemOf(check.error) ?? problemOf(error);
  const blocked = live.length > 0 || check.isError || !report || state.learning || !state.can_apply;
  return (
    <section className="space-y-3">
      {live.map((p, i) => problemBox(p, `live${i}`))}
      {!live.length && check.isPending && <p className="text-sm text-muted">{t("setup.checking")}</p>}
      {!live.length && check.isError && (apiProblem ? problemBox(apiProblem, "api") : <ErrorText error={check.error} />)}
      {!live.length && warnings(draft).map((w, i) => (
        <p key={`w${i}`} className="flex items-start gap-2 rounded-xl border border-warm/40 px-4 py-3 text-sm text-warm">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" />{problemText(w)}
        </p>
      ))}
      {report && (
        <ul className="divide-y divide-line overflow-hidden rounded-xl border border-line bg-panel">
          {report.setup.knobs.map((k, i) => {
            const r = report.knobs[i];
            return (
              <li key={i} className="flex items-start justify-between gap-3 px-4 py-3 text-sm">
                <div className="min-w-0">
                  <span className="font-medium">{i + 1} · {knobLabel(k)}</span>
                  <span className="block text-xs text-faint">{t("setup.positionsCount", { count: k.positions.length })}</span>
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
      <p className="text-sm text-muted">
        {t("setup.lampsCount", { count: lamps })} · {draft.oven_window ? t("setup.windowYes") : t("setup.windowNo")}
      </p>
      {state.learning && problemBox({ code: "learning_running", params: {} }, "learning")}
      {!state.can_apply && <p className="rounded-xl bg-heat/15 px-4 py-3 text-sm text-heat">{t("setup.noApply")}</p>}
      {error != null && (problemOf(error) ? problemBox(problemOf(error)!, "apply") : <ErrorText error={error} />)}
      {applied ? (
        <div className="space-y-3 rounded-xl bg-good/15 px-4 py-3 text-sm text-good">
          <p className="flex items-center gap-2"><Check className="size-4" />{t("setup.applied")}</p>
          {applied.knobs.some((k) => !k.learned) && (
            <Link to="/learn" className="inline-flex h-10 items-center rounded-lg bg-good/20 px-3 font-medium">{t("setup.toLearn")}</Link>
          )}
        </div>
      ) : confirm && lost.length ? (
        <div className="space-y-3 rounded-xl border border-heat/50 bg-heat/10 px-4 py-3 text-sm">
          <p className="text-heat">{t("setup.lostData", { names: lost.join(", ") })}</p>
          <div className="flex flex-wrap gap-2">
            <button onClick={() => { setConfirm(false); onApply(); }} disabled={busy}
              className="h-11 rounded-xl bg-heat px-4 font-medium text-white disabled:opacity-40">{t("setup.applyAnyway")}</button>
            <button onClick={() => setConfirm(false)} className="h-11 rounded-xl border border-line px-4">{t("setup.cancel")}</button>
          </div>
        </div>
      ) : (
        <button onClick={() => (lost.length ? setConfirm(true) : onApply())} disabled={busy || blocked}
          className="h-12 w-full rounded-xl bg-signal font-medium text-white disabled:opacity-40">
          {busy ? t("setup.applying") : t("setup.apply")}
        </button>
      )}
    </section>
  );
}
