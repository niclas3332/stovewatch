import { describe, expect, it } from "vitest";
import type { MlElement } from "./api";
import { bucketRows, correctable, elementUse, guardText, lightBucket, missingText, readingSource, shownElements } from "./ml";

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
    expect(readingSource({ state: "unknown" }, "ir").why).toBe("not_color");
  });

  it("correctable mirrors knob_clear", () => {
    expect(correctable({ state: "zero", present: true }, "color")).toEqual({ ok: true });
    expect(correctable({ state: "zero", present: true }, "ir").why).toBe("not_color");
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
