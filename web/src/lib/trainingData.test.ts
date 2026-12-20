import { describe, expect, it } from "vitest";
import type { MlSample } from "./api";
import {
  NO_FILTERS,
  buildRows,
  bulkAction,
  cardsPerRow,
  expectOf,
  groupByElement,
  lampShortNames,
  sampleQuery,
  sortElements,
  toggled,
  totals,
} from "./trainingData";

const sample = (id: number, element: string, excluded = false): MlSample => ({
  id,
  element,
  label: "1",
  source: "learn",
  created: "2026-12-20T10:00:00+01:00",
  light: "medium",
  panel: 50,
  run: null,
  excluded,
  has_frame: false,
  image: `/api/ml/samples/${id}/image`,
  doubt: false,
  model: null,
});

describe("training data", () => {
  it("builds the query of the filters", () => {
    expect(sampleQuery(NO_FILTERS, 0, 120)).toBe("excluded=no&offset=0&limit=120");
    const q = new URLSearchParams(
      sampleQuery({ element: "knob:hob_1", label: "3", source: "confirmed", light: "dark", doubt: true, showExcluded: true }, 120, 60),
    );
    expect(Object.fromEntries(q)).toEqual({
      element: "knob:hob_1", label: "3", source: "confirmed", light: "dark", doubt: "true", excluded: "all", offset: "120", limit: "60",
    });
    // a value without an element means nothing
    expect(sampleQuery({ ...NO_FILTERS, label: "3" }, 0, 10)).not.toContain("label");
  });

  it("orders knobs, lamps, oven light, covered", () => {
    expect(sortElements(["covered:hob_1", "window", "lamp:lamp_2", "knob:hob_10", "knob:hob_2", "lamp:lamp_1"])).toEqual([
      "knob:hob_2", "knob:hob_10", "lamp:lamp_1", "lamp:lamp_2", "window", "covered:hob_1",
    ]);
  });

  it("groups by element and cuts rows for the virtual list", () => {
    const items = [sample(5, "lamp:l"), sample(4, "knob:hob_1"), sample(3, "knob:hob_1"), sample(2, "knob:hob_1")];
    const groups = groupByElement(items);
    expect(groups.map(([e, list]) => [e, list.map((s) => s.id)])).toEqual([["knob:hob_1", [4, 3, 2]], ["lamp:l", [5]]]);
    const rows = buildRows(groups, 2);
    expect(rows.map((r) => (r.kind === "head" ? `h:${r.element}` : r.items.map((s) => s.id).join(",")))).toEqual([
      "h:knob:hob_1", "4,3", "2", "h:lamp:l", "5",
    ]);
  });

  it("fits at least two cards on a phone", () => {
    expect(cardsPerRow(358)).toBe(2);
    expect(cardsPerRow(1000)).toBe(5);
    expect(cardsPerRow(4000)).toBe(8);
  });

  it("numbers lamps as the setup page", () => {
    expect(lampShortNames([
      { name: "lamp_1", pos: [0, 0], parts: ["hob"], shows: "on" },
      { name: null, pos: [0, 0], parts: ["oven"], shows: "on" },
      { name: "hob", pos: [0, 0], parts: ["hob"], shows: "always" },
    ])).toEqual({ lamp_1: 1, hob: 3 });
    expect(lampShortNames(undefined)).toEqual({});
  });

  it("counts per element", () => {
    expect(totals({ "knob:hob_1": { "0": 2, "3": 1 }, "lamp:l": { on: 4 } })).toEqual({ "knob:hob_1": 3, "lamp:l": 4 });
  });

  it("selects and picks the bulk action", () => {
    const items = [sample(1, "knob:a", true), sample(2, "knob:a", true), sample(3, "knob:a")];
    let sel = toggled(new Set(), 1);
    sel = toggled(sel, 2);
    expect([...sel]).toEqual([1, 2]);
    expect(bulkAction(items, sel)).toBe("restore");
    expect(bulkAction(items, toggled(sel, 3))).toBe("remove");
    expect([...toggled(sel, 1)]).toEqual([2]);
    expect(bulkAction(items, new Set())).toBe("remove");
  });

  it("sends back what the preview showed", () => {
    expect(expectOf([{ element: "knob:hob_1", label: "3" }, { element: "lamp:l", label: "on" }])).toEqual({
      "knob:hob_1": "3", "lamp:l": "on",
    });
  });
});
