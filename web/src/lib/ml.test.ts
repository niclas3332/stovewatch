import { describe, expect, it } from "vitest";
import type { MlElement } from "./api";
import { bucketRows, correctable, elementUse, explainKnob, guardText, lightBucket, missingText, readingSource, shownElements } from "./ml";

const el = (over: Partial<MlElement>): MlElement => ({
  element: "knob:hob_1",
  in_setup: true,
  labels: ["0", "1"],
  samples: {},
  sources: {},
  missing: null,
  active: null,
  last: null,
  ...over,
});

describe("ml helpers", () => {
  it("lightBucket uses the backend limits", () => {
    expect(lightBucket(null)).toBeNull();
    expect(lightBucket(34.9)).toBe("dark");
    expect(lightBucket(35)).toBe("medium");
    expect(lightBucket(80)).toBe("bright");
    expect(lightBucket(110)).toBe("very_bright");
  });

  it("readingSource names the source or why there is none", () => {
    expect(readingSource({ state: "turned", level: "3", level_by: "ml" }, "color")).toEqual({ source: "ml" });
    expect(readingSource({ state: "turned", level: "3", level_by: "line" }, "color")).toEqual({ source: "line" });
    expect(readingSource({ state: "zero", too_dark: true, present: true }, "color")).toEqual({ source: "unknown", why: "too_dark" });
    expect(readingSource({ state: "unknown", present: false }, "color").why).toBe("covered");
    expect(readingSource({ state: "unknown" }, "dark").why).toBe("not_color");
    expect(readingSource({ state: "turned", level: "3", level_by: "line" }, "ir")).toEqual({ source: "line" }); // night picture
  });

  it("correctable mirrors knob_clear", () => {
    expect(correctable({ state: "zero", present: true }, "color")).toEqual({ ok: true });
    expect(correctable({ state: "zero", present: true }, "dark").why).toBe("not_color");
    expect(correctable({ state: "zero", present: true }, "ir")).toEqual({ ok: true }); // night picture
    expect(correctable({ state: "turned", present: true, person: true }, "color").why).toBe("person");
    expect(correctable({ state: "turned", present: true, row_covered: true }, "color").why).toBe("row_covered");
    expect(correctable({ state: "unknown", present: false }, "color").why).toBe("covered");
  });

  it("missingText parses the backend reasons", () => {
    expect(missingText("too few pictures (3 of 8)")).toEqual({ key: "fewPictures", values: { n: 3, min: 8 } });
    expect(missingText("too few pictures of on (at least 4 each)")).toEqual({ key: "fewPerLabel", values: { labels: "on", min: 4 } });
    expect(missingText("only one label").key).toBe("onlyOneLabel");
    expect(missingText("something new").values.text).toBe("something new");
  });

  it("guardText explains a model that was not used", () => {
    expect(guardText("worse: test accuracy 0.913 < 0.952")).toEqual({ key: "worse", values: { now: 91, before: 95 } });
    expect(guardText("odd").key).toBe("other");
  });

  it("bucketRows lists every light, untested ones as null", () => {
    const rows = bucketRows({ medium: { n: 30, accuracy: 0.99, threshold: 0.5, coverage: 1, reliable: true }, ir: { n: 3, accuracy: 1, threshold: null, coverage: 0, reliable: false } });
    expect(rows.map(([k]) => k)).toEqual(["dark", "medium", "bright", "very_bright", "ir"]);
    expect(rows[0][1]).toBeNull();
    expect(rows[1][1]?.reliable).toBe(true);
  });

  it("elementUse says whether and where a model is used", () => {
    const metrics = { n: 30, accuracy: 0.98, pm1: 1, optimistic: true, buckets: { medium: { n: 30, accuracy: 1, threshold: 0.5, coverage: 1, reliable: true } } };
    const active = { id: 1, created: "2026-12-20T20:00:00+01:00", samples: 30, metrics };
    expect(elementUse(el({ active }), ["knob:hob_1"], true)).toEqual({ use: "used", lights: ["medium"] });
    expect(elementUse(el({ active }), [], true)).toEqual({ use: "waiting" });
    expect(elementUse(el({ missing: "too few pictures (0 of 8)" }), [], true).use).toBe("missing");
    expect(elementUse(el({ active }), ["knob:hob_1"], false).use).toBe("off");
    const untested = { ...active, metrics: { ...metrics, buckets: {} } };
    expect(elementUse(el({ active: untested }), ["knob:hob_1"], true).use).toBe("untested");
  });

  it("shownElements hides empty covered models and sorts knobs first", () => {
    const list = shownElements([
      el({ element: "window" }),
      el({ element: "covered:hob_1" }),
      el({ element: "lamp:hob" }),
      el({ element: "knob:hob_2" }),
      el({ element: "covered:hob_2", samples: { yes: 3 } }),
    ]);
    expect(list.map((e) => e.element)).toEqual(["knob:hob_2", "lamp:hob", "window", "covered:hob_2"]);
  });
});

describe("explainKnob", () => {
  const rules = { line_min_light: 35, line_min_depth: 0.07, ml_min_tested: 10, ml_target: 0.98 };
  it("dim light: the model is sure but not tested enough here, the line is too dark", () => {
    const k = { state: "unknown", present: true, too_dark: true, line_level: "0", line_depth: 0.1,
      ml: { label: "0", level: "0", confidence: 0.99, reliable: false, light: "dark", tested: 2, light_ok: false, threshold: 0.5 } };
    const e = explainKnob(k, rules, 30, "color");
    expect(e.value).toBeNull();
    expect(e.model).toMatchObject({ value: "0", counts: false, why: "few_tests", tested: 2 });
    expect(e.line).toMatchObject({ value: "0", counts: false, why: "too_dark" });
  });
  it("model counts, the line reading is kept for comparison", () => {
    const k = { level: "3", level_by: "ml" as const, line_level: "4", line_depth: 0.2, present: true,
      ml: { label: "3", level: "3", confidence: 0.97, reliable: true, light: "medium", tested: 32, light_ok: true, threshold: 0.6 } };
    const e = explainKnob(k, rules, 50, "color");
    expect(e).toMatchObject({ value: "3", by: "ml" });
    expect(e.model?.counts).toBe(true);
    expect(e.line).toMatchObject({ value: "4", counts: false, why: "model_counts" });
  });
  it("line counts when the model is not confident enough; a faint line does not count", () => {
    const ml = { label: "2", level: "2", confidence: 0.4, reliable: false, light: "medium", tested: 32, light_ok: true, threshold: 0.6 };
    const e = explainKnob({ level: "2", level_by: "line", line_depth: 0.12, present: true, ml }, rules, 50, "color");
    expect(e.by).toBe("line");
    expect(e.model?.why).toBe("low_confidence");
    expect(explainKnob({ present: true, line_depth: 0.03 }, rules, 50, "color").line.why).toBe("weak");
    expect(explainKnob({ present: false }, rules, 50, "color").line.why).toBe("covered");
  });
  it("a light with only off pictures tested does not count, and says so", () => {
    const ml = { label: "0", level: "0", confidence: 0.99, reliable: false, light: "dark", tested: 20, tested_kinds: 1, light_ok: false, threshold: 0.5 };
    expect(explainKnob({ present: true, too_dark: true, ml }, rules, 20, "color").model?.why).toBe("one_position");
  });
});
