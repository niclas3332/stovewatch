// Helpers for the ML parts of the UI: light buckets, where a knob reading comes from, whether a correction is
// possible right now, and the model state of one element in a few words. Same rules as the backend
// (learn.light_text, ml.knob_clear, ml.usable).
import type { KnobInfo, MlBucket, MlElement, ReadingRules } from "./api";

export const LIGHTS = ["dark", "medium", "bright", "very_bright"] as const;
export type Light = (typeof LIGHTS)[number];

/** Brightness of the panel in words (learn.light_text). */
export function lightBucket(panel: number | null | undefined): Light | null {
  if (panel == null) return null;
  return panel < 35 ? "dark" : panel < 65 ? "medium" : panel < 110 ? "bright" : "very_bright";
}

export type Source = "ml" | "line" | "unknown";

/** Picture modes in which the stove is read: colour and the camera's black-and-white night picture (IR); not the
 * almost black "dark" one (vision.READABLE_MODES). */
export function readable(mode: string | null | undefined): boolean {
  return mode === "color" || mode === "ir";
}

/** Where the level of a knob in this check comes from, and why there is none. */
export function readingSource(k: KnobInfo | undefined, mode: string | null | undefined): { source: Source; why?: string } {
  if (!k) return { source: "unknown", why: "missing" };
  if (k.level != null && k.level_by === "ml") return { source: "ml" };
  if (k.level != null) return { source: "line" };
  if (mode && !readable(mode)) return { source: "unknown", why: "not_color" };
  const blocked = correctable(k, mode);
  if (!blocked.ok) return { source: "unknown", why: blocked.why };
  if (k.too_dark) return { source: "unknown", why: "too_dark" };
  return { source: "unknown", why: "no_line" };
}

/** Can the live picture of this knob become a training picture? Mirrors ml.knob_clear (the backend refuses
 * otherwise): a readable picture (colour or IR), seen round, no person or hand over it, its row free. A reading is not needed: a knob
 * that is seen but too dark for the line is exactly what a correction teaches the model. */
export function correctable(k: KnobInfo | undefined, mode: string | null | undefined): { ok: boolean; why?: string } {
  if (!readable(mode)) return { ok: false, why: "not_color" };
  if (!k) return { ok: false, why: "missing" };
  if (k.person) return { ok: false, why: "person" };
  if (k.present === false || k.covered_by) return { ok: false, why: "covered" };
  if (k.row_covered) return { ok: false, why: "row_covered" };
  return { ok: true };
}

/** Why there are not enough pictures (ml.usable's English text) as an i18n key and its values. */
export function missingText(missing: string): { key: string; values: Record<string, string | number> } {
  let m = /^too few pictures \((\d+) of (\d+)\)$/.exec(missing);
  if (m) return { key: "fewPictures", values: { n: Number(m[1]), min: Number(m[2]) } };
  m = /^too few pictures of (.+) \(at least (\d+) each\)$/.exec(missing);
  if (m) return { key: "fewPerLabel", values: { labels: m[1], min: Number(m[2]) } };
  if (missing === "only one label") return { key: "onlyOneLabel", values: {} };
  return { key: "other", values: { text: missing } };
}

/** Why a new model was not used (ml.better: "worse: test accuracy 0.913 < 0.952") as an i18n key and values. */
export function guardText(reason: string): { key: string; values: Record<string, string | number> } {
  const m = /^worse: test accuracy ([\d.]+) < ([\d.]+)$/.exec(reason);
  if (m) return { key: "worse", values: { now: Math.round(Number(m[1]) * 100), before: Math.round(Number(m[2]) * 100) } };
  return { key: "other", values: { text: reason } };
}

/** The four lights in order with the test result there (null: no test pictures in this light), then other picture
 * modes the model was tested in (e.g. IR). */
export function bucketRows(buckets: Record<string, MlBucket> | undefined): [string, MlBucket | null][] {
  const b = buckets ?? {};
  const rows: [string, MlBucket | null][] = LIGHTS.map((l) => [l, b[l] ?? null]);
  for (const [k, v] of Object.entries(b)) if (!(LIGHTS as readonly string[]).includes(k) && k !== "unknown") rows.push([k, v]);
  return rows;
}

export type ElementUse =
  | { use: "used"; lights: string[] } // model active, readings count in these lights
  | { use: "untested" } // model active but no light reliable yet
  | { use: "missing"; missing: string } // not enough pictures
  | { use: "waiting" } // enough pictures, no model yet (training pending)
  | { use: "off" }; // ML switched off or the image model is not there

/** In one line: is the model of this element used, and where. */
export function elementUse(e: MlElement, loaded: string[], backboneReady: boolean): ElementUse {
  if (!backboneReady) return { use: "off" };
  if (e.active && loaded.includes(e.element)) {
    const lights = Object.entries(e.active.metrics.buckets ?? {}).filter(([, b]) => b.reliable).map(([l]) => l);
    return lights.length ? { use: "used", lights } : { use: "untested" };
  }
  if (e.missing) return { use: "missing", missing: e.missing };
  return { use: "waiting" };
}

/** Elements worth showing: knobs, lamps and the oven window of this setup; "covered" models only once they have
 * pictures (they are optional). */
export function shownElements(elements: MlElement[]): MlElement[] {
  const order = (e: MlElement) => (e.element.startsWith("knob:") ? 0 : e.element.startsWith("lamp:") ? 1 : e.element === "window" ? 2 : 3);
  return elements
    .filter((e) => e.in_setup || Object.keys(e.samples).length > 0)
    .filter((e) => !e.element.startsWith("covered:") || Object.keys(e.samples).length > 0 || e.active)
    .sort((a, b) => order(a) - order(b) || a.element.localeCompare(b.element));
}

/** How one knob was read in this check, for "how was it read" on the status page: the model and the line, each
 * with its value and whether it counts and why not (same order as analyze.use_ml: model first, then the line). */
export type ModelPart = { value: string; confidence: number; threshold: number | null; tested: number; counts: boolean; why?: string };
export type LinePart = { value: string | null; depth: number | null; counts: boolean; why?: string };
export function explainKnob(
  k: KnobInfo | undefined,
  rules: ReadingRules | undefined,
  light: number | null | undefined,
  mode: string | null | undefined,
): { value: string | null; by: "ml" | "line" | null; model: ModelPart | null; line: LinePart } {
  const value = k?.level ?? null;
  const by = value != null ? (k?.level_by ?? "line") : null;
  const ml = k?.ml;
  let model: ModelPart | null = null;
  if (ml && (ml.level ?? ml.label) != null) {
    const minTested = rules?.ml_min_tested ?? 10;
    const tested = ml.tested ?? 0;
    let why: string | undefined;
    if (k?.covered_by === "ml") why = "covered";
    else if (k?.overruled) why = k.overruled;
    else if (ml.why_not) why = ml.why_not; // the backend's own reason (no rounding in between)
    else if (!ml.light_ok) why = tested < minTested ? "few_tests" : ml.tested_kinds === 1 ? "one_position" : "light_failed";
    else if (ml.threshold == null || ml.confidence < ml.threshold) why = "low_confidence";
    model = {
      value: String(ml.level ?? ml.label),
      confidence: ml.confidence,
      threshold: ml.threshold ?? null,
      tested,
      counts: by === "ml",
      why: by === "ml" ? undefined : why ?? "other",
    };
  }
  const depth = k?.line_depth ?? k?.mark_depth ?? null;
  const lineValue = by === "line" ? value : (k?.line_level ?? null);
  let why: string | undefined;
  if (by !== "line") {
    if (mode && !readable(mode)) why = "not_color";
    else if (!k || k.present === false || k.covered_by) why = "covered";
    else if (k.person) why = "person";
    else if (k.row_covered) why = "row_covered";
    else if (by === "ml" && lineValue != null) why = "model_counts";
    else if (k.overruled) why = k.overruled;
    else if (k.disagree) why = "model_disagrees";
    else if (k.too_dark || (light != null && rules && light < rules.line_min_light)) why = "too_dark";
    else if (depth == null) why = "no_line";
    else if (rules && depth < rules.line_min_depth) why = "weak";
    else why = "other";
  }
  return { value, by, model, line: { value: lineValue, depth, counts: by === "line", why } };
}
