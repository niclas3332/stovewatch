// Rules of the setup page that need no screen: steps, errors and warnings, undo history, knob positions, taps on
// knobs, handles of rectangles. Positions are fractions of the whole picture (like the setup itself).
import type { Rel, RelRect, SetupKnob, SetupLamp, StoveSetup } from "./api";
import { clamp, inside } from "./setupView";

export const STEPS = ["stove", "panel", "knobs", "lamps", "window", "review"] as const;
export type Step = (typeof STEPS)[number];

// -- errors and warnings ----------------------------------------------------------------------------------------

/** A reason the setup cannot be used (yet), from the API (code + params) or found on the page; message: the
 * English text of the API (shown for a code the page does not know). */
export type Problem = { code: string; params: Record<string, string | number>; message?: string };

/** The step where a problem is fixed. */
export function stepOf(p: Problem): Step {
  switch (p.code) {
    case "no_stove":
    case "dark_picture":
    case "no_picture":
    case "no_camera_picture":
      return "stove";
    case "no_panel":
    case "panel_outside":
      return "panel";
    case "lamp_parts":
    case "lamp_shows":
      return "lamps";
    case "bad_value":
      return p.params.part === "stove" ? "stove" : p.params.part === "panel" ? "panel"
        : p.params.part === "lamp" ? "lamps" : p.params.part === "window" ? "window"
        : p.params.part === "knob" ? "knobs" : "review";
    case "learning_running":
    case "not_writable":
    case "internal":
      return "review";
    default:
      return "knobs"; // no_knobs, knob_*, two_oven_knobs
  }
}

/** Problems that block "apply", checked on the page while marking (the API checks them again). */
export function problems(d: StoveSetup): Problem[] {
  const out: Problem[] = [];
  if (!d.stove) out.push({ code: "no_stove", params: {} });
  if (!d.panel) out.push({ code: "no_panel", params: {} });
  else if (d.stove && !inside(d.panel, d.stove)) out.push({ code: "panel_outside", params: {} });
  if (!d.knobs.length) out.push({ code: "no_knobs", params: {} });
  for (const kind of ["temperature", "mode"] as const) {
    if (d.knobs.filter((k) => k.type === kind).length > 1) out.push({ code: "two_oven_knobs", params: { kind } });
  }
  return out;
}

/** Things that work but are probably a mistake: shown on the review step, do not block. */
export function warnings(d: StoveSetup): Problem[] {
  const out: Problem[] = [];
  d.knobs.forEach((k, i) => {
    if (k.type === "plate" && !k.plate) out.push({ code: "plate_missing", params: { n: i + 1 } });
  });
  if (d.knobs.length && !d.knobs.some((k) => k.type !== "plate")) out.push({ code: "no_oven_knob", params: {} });
  return out;
}

/** The stove area made just big enough for the panel (with a small margin), inside the picture. */
export function growStove(stove: RelRect | null, panel: RelRect, margin = 0.01): RelRect {
  const s = stove ?? panel;
  return [
    clamp(Math.min(s[0], panel[0] - margin)), clamp(Math.min(s[1], panel[1] - margin)),
    clamp(Math.max(s[2], panel[2] + margin)), clamp(Math.max(s[3], panel[3] + margin)),
  ];
}

/** Where the oven window probably is: below the panel, as wide, inside the stove area; null if there is no room. */
export function defaultWindow(stove: RelRect | null, panel: RelRect | null): RelRect | null {
  if (!stove || !panel) return null;
  const y0 = panel[3] + 0.02 * (stove[3] - stove[1]);
  const y1 = Math.min(stove[3], panel[3] + 0.6 * (stove[3] - panel[3]));
  if (y1 - y0 < 0.01) return null;
  return [Math.max(stove[0], panel[0]), y0, Math.min(stove[2], panel[2]), y1];
}

// -- undo -------------------------------------------------------------------------------------------------------

export const UNDO_MAX = 50;

/** The history with `before` added (the state before a change); the oldest entries go beyond `max`. */
export function remember<T>(past: T[], before: T, max = UNDO_MAX): T[] {
  return [...past, before].slice(-max);
}

/** [state to go back to, the rest of the history]; null if there is nothing to undo. */
export function undo<T>(past: T[]): [T, T[]] | null {
  if (!past.length) return null;
  return [past[past.length - 1], past.slice(0, -1)];
}

// -- positions of a knob ----------------------------------------------------------------------------------------

/** Positions of oven function knobs the page knows by name (other stoves: "own position" with free text). */
export const KNOWN_MODES = [
  "off", "light", "top_bottom_heat", "top_heat", "bottom_heat", "fan", "fan_bottom_heat", "grill", "grill_fan",
  "pizza", "defrost", "eco", "steam", "keep_warm",
] as const;
export const MODE_DEFAULT = ["off", "top_bottom_heat", "fan", "grill", "grill_fan"];
export const TEMP_DEFAULT = ["0", "50", "100", "150", "200", "250", "max"];
export const plateLevels = (n: number) => Array.from({ length: n + 1 }, (_, i) => String(i));

/** `id` added at the end (or removed if it is in the list); the first one ("off") stays first. */
export function togglePosition(list: string[], id: string): string[] {
  if (list.includes(id)) return list.length > 2 && list[0] !== id ? list.filter((p) => p !== id) : list;
  return [...list, id];
}

/** A free-text position: trimmed, at most 24 characters, not empty and not in the list yet. */
export function cleanPosition(text: string, list: string[]): string | null {
  const v = text.trim().slice(0, 24);
  return v && !list.includes(v) ? v : null;
}

/** The item at `i` moved one place up (-1) or down (+1); the first one (off) never moves and nothing moves above
 * it. */
export function movePosition(list: string[], i: number, dir: -1 | 1): string[] {
  const j = i + dir;
  if (i <= 0 || j <= 0 || j >= list.length) return list;
  const out = [...list];
  [out[i], out[j]] = [out[j], out[i]];
  return out;
}

// -- taps on knobs ----------------------------------------------------------------------------------------------

/** What a tap at `p` does in the knobs step: grab a knob (inside its circle or within `touchPx` picture pixels of
 * its centre), select one it overlaps (closer than two radii: a mis-tap must not add a second knob on top), or add
 * a new one. */
export function tapKnob(p: Rel, knobs: SetupKnob[], size: [number, number], touchPx: number):
  { kind: "grab" | "select"; i: number } | { kind: "add" } {
  const [W, H] = size;
  let best = -1;
  let bestD = Infinity;
  knobs.forEach((k, i) => {
    const d = Math.hypot((k.center[0] - p[0]) * W, (k.center[1] - p[1]) * H);
    if (d < bestD) { best = i; bestD = d; }
  });
  if (best < 0) return { kind: "add" };
  const r = knobs[best].r * W;
  if (bestD <= Math.max(r * 1.2, touchPx)) return { kind: "grab", i: best };
  if (bestD < 2 * r) return { kind: "select", i: best };
  return { kind: "add" };
}

/** A circle on the picture: centre and radius (fraction of the picture width), e.g. a knob. */
type Circle = { center: Rel; r: number };

/** The point on a circle where its size is dragged (right side). */
export const radiusHandle = (k: Circle): Rel => [k.center[0] + k.r, k.center[1]]; // r: fraction of the width

/** The new radius (fraction of the picture width) when the size handle is dragged to `p`; never below `lo` or
 * above `hi` (knobs by default). */
export function radiusAt(k: Circle, p: Rel, size: [number, number], lo = 0.002, hi = 0.05): number {
  const [W, H] = size;
  const d = Math.hypot((p[0] - k.center[0]) * W, (p[1] - k.center[1]) * H) / W;
  return clamp(d, lo, hi);
}

// -- lamps ------------------------------------------------------------------------------------------------------

/** Radius of a lamp (fraction of the picture width) when the setup has none: 8 px of a 3840 px picture, as the
 * detection used before lamps had a size. Detection looks for the light inside this circle and compares it with a
 * ring around it (about 2 to 3 radii). */
export const LAMP_R = 8 / 3840;
/** Smallest and largest lamp radius: 2 picture pixels, and 1 % of the width (38 px at 3840). */
export const lampRadiusLimits = (width: number): [number, number] => [2 / width, 0.01];
export const lampR = (l: SetupLamp) => l.r ?? LAMP_R;
export const lampCircle = (l: SetupLamp): Circle => ({ center: l.pos, r: lampR(l) });

/** What a tap at `p` does in the lamps step (like knobs): grab a lamp (inside 1.5 radii or within `touchPx`
 * picture pixels), select one close by (within 3 radii, so a mis-tap does not add a second lamp on top), or add. */
export function tapLamp(p: Rel, lamps: SetupLamp[], size: [number, number], touchPx: number):
  { kind: "grab" | "select"; i: number } | { kind: "add" } {
  const [W, H] = size;
  let best = -1;
  let bestD = Infinity;
  lamps.forEach((l, i) => {
    const d = Math.hypot((l.pos[0] - p[0]) * W, (l.pos[1] - p[1]) * H);
    if (d < bestD) { best = i; bestD = d; }
  });
  if (best < 0) return { kind: "add" };
  const r = lampR(lamps[best]) * W;
  if (bestD <= Math.max(r * 1.5, touchPx)) return { kind: "grab", i: best };
  if (bestD < r * 3) return { kind: "select", i: best };
  return { kind: "add" };
}

// -- keyboard ---------------------------------------------------------------------------------------------------

export type KeyAction =
  | { kind: "cancel" | "delete" | "undo" | "redo" | "next" | "zoomIn" | "zoomOut" | "zoomReset" }
  | { kind: "arrow"; dx: number; dy: number; big: boolean };

type Key = { key: string; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean; altKey: boolean };

/** The setup action of a key press, null for keys the page leaves to the browser. Esc cancels, Delete/Backspace
 * removes, arrows move (Shift: ten times as far), + / - / 0 zoom, Ctrl/Cmd+Z undo, Ctrl/Cmd+Shift+Z or Ctrl+Y
 * redo, Enter goes to the next step. Ctrl/Cmd with + / - stay the browser's zoom. */
export function keyAction(e: Key): KeyAction | null {
  const mod = e.ctrlKey || e.metaKey;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (mod && !e.altKey) {
    if (k === "z") return { kind: e.shiftKey ? "redo" : "undo" };
    if (k === "y" && !e.shiftKey) return { kind: "redo" };
    return null;
  }
  if (e.altKey) return null;
  switch (k) {
    case "Escape": return { kind: "cancel" };
    case "Delete": case "Backspace": return { kind: "delete" };
    case "Enter": return { kind: "next" };
    case "+": case "=": return { kind: "zoomIn" };
    case "-": case "_": return { kind: "zoomOut" };
    case "0": return { kind: "zoomReset" };
    case "ArrowLeft": return { kind: "arrow", dx: -1, dy: 0, big: e.shiftKey };
    case "ArrowRight": return { kind: "arrow", dx: 1, dy: 0, big: e.shiftKey };
    case "ArrowUp": return { kind: "arrow", dx: 0, dy: -1, big: e.shiftKey };
    case "ArrowDown": return { kind: "arrow", dx: 0, dy: 1, big: e.shiftKey };
    default: return null;
  }
}

/** `p` moved by (dx, dy) picture pixels, inside `bounds`. */
export function nudge(p: Rel, dx: number, dy: number, size: [number, number], bounds: RelRect = [0, 0, 1, 1]): Rel {
  return [clamp(p[0] + dx / size[0], bounds[0], bounds[2]), clamp(p[1] + dy / size[1], bounds[1], bounds[3])];
}

// -- rectangles -------------------------------------------------------------------------------------------------

/** How far from an edge a touch still grabs it: the screen tolerance, but at most a third of the side, so the
 * middle of a small rectangle (e.g. a flat panel) still moves it. */
export function grabTolerance(tol: Rel, r: RelRect | null): Rel {
  if (!r) return tol;
  return [Math.min(tol[0], (r[2] - r[0]) / 3), Math.min(tol[1], (r[3] - r[1]) / 3)];
}

/** The handles of a rectangle (corners, then middles of the edges) in picture pixels that are in the shown part
 * `view`; one on the border of the view (e.g. a rectangle up to the edge of the picture) is moved inward so a square
 * of `s` pixels is not cut off. Handles of edges outside the view are left out (they could not be grabbed there). */
export function handlePoints(r: RelRect, view: RelRect, size: [number, number], s: number): Rel[] {
  const [W, H] = size;
  const [x0, y0, x1, y1] = [r[0] * W, r[1] * H, r[2] * W, r[3] * H];
  const [vx0, vy0, vx1, vy1] = [view[0] * W, view[1] * H, view[2] * W, view[3] * H];
  const pts: Rel[] = [[x0, y0], [x1, y0], [x0, y1], [x1, y1], [(x0 + x1) / 2, y0], [(x0 + x1) / 2, y1],
    [x0, (y0 + y1) / 2], [x1, (y0 + y1) / 2]];
  const into = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo + s / 2), Math.max(lo + s / 2, hi - s / 2));
  return pts
    .filter(([x, y]) => x >= vx0 - 1 && x <= vx1 + 1 && y >= vy0 - 1 && y <= vy1 + 1)
    .map(([x, y]) => [into(x, vx0, vx1), into(y, vy0, vy1)]);
}

// -- unfinished draft (kept in the browser) ---------------------------------------------------------------------

export type SavedDraft = { draft: StoveSetup; step: Step; saved: string };

export const draftKey = (setupId: number | null) => `stovewatch:setup-draft:${setupId ?? "new"}`;

/** A stored draft if it is one (anything else, e.g. from an older page: null). */
export function parseDraft(text: string | null): SavedDraft | null {
  if (!text) return null;
  try {
    const v = JSON.parse(text);
    if (!v || typeof v !== "object" || !v.draft || !Array.isArray(v.draft.knobs) || !Array.isArray(v.draft.lamps)) return null;
    if (!(STEPS as readonly string[]).includes(v.step)) v.step = "stove";
    return v as SavedDraft;
  } catch {
    return null;
  }
}

/** Two setups mark the same (ignoring names the API gives). */
export function sameSetup(a: StoveSetup, b: StoveSetup): boolean {
  const strip = (s: StoveSetup) => JSON.stringify({
    ...s, version: undefined,
    knobs: s.knobs.map((k) => ({ ...k, name: null })), lamps: s.lamps.map((l) => ({ ...l, name: null })),
  });
  return strip(a) === strip(b);
}
