import { describe, expect, it } from "vitest";
import type { SetupKnob, SetupLamp, StoveSetup } from "./api";
import {
  cleanPosition, defaultWindow, draftKey, grabTolerance, growStove, handlePoints, keyAction, LAMP_R, lampCircle,
  lampRadiusLimits, movePosition, nudge, parseDraft, problems, radiusAt, radiusHandle, remember, sameSetup, stepOf,
  tapKnob, tapLamp, togglePosition, undo, warnings,
} from "./setupRules";
import { hitRect } from "./setupView";

const SIZE: [number, number] = [3840, 2160];
const knob = (x: number, y: number, extra: Partial<SetupKnob> = {}): SetupKnob =>
  ({ name: null, type: "plate", positions: ["0", "1", "2"], plate: "front_left", center: [x, y], r: 0.01, ...extra });
const setup = (extra: Partial<StoveSetup> = {}): StoveSetup => ({
  stove: [0.5, 0.3, 0.98, 0.99], panel: [0.6, 0.6, 0.9, 0.65], knobs: [knob(0.65, 0.62)], lamps: [], oven_window: null,
  ...extra,
});

describe("errors lead to the step to fix", () => {
  it("maps API codes to steps", () => {
    expect(stepOf({ code: "no_stove", params: {} })).toBe("stove");
    expect(stepOf({ code: "panel_outside", params: {} })).toBe("panel");
    expect(stepOf({ code: "knob_positions", params: { n: 2 } })).toBe("knobs");
    expect(stepOf({ code: "lamp_shows", params: { n: 1 } })).toBe("lamps");
    expect(stepOf({ code: "bad_value", params: { part: "window" } })).toBe("window");
    expect(stepOf({ code: "dark_picture", params: {} })).toBe("stove");
  });
  it("finds the simple problems while marking", () => {
    expect(problems(setup())).toEqual([]);
    expect(problems(setup({ stove: null, panel: null, knobs: [] })).map((p) => p.code)).toEqual(["no_stove", "no_panel", "no_knobs"]);
    expect(problems(setup({ panel: [0.1, 0.1, 0.2, 0.2] }))[0].code).toBe("panel_outside");
    const two = setup({ knobs: [knob(0.6, 0.6, { type: "mode" }), knob(0.7, 0.6, { type: "mode" })] });
    expect(problems(two)).toEqual([{ code: "two_oven_knobs", params: { kind: "mode" } }]);
  });
  it("warns about a plate knob without plate and a stove without oven knob", () => {
    const w = warnings(setup({ knobs: [knob(0.6, 0.6, { plate: null })] }));
    expect(w.map((p) => p.code)).toEqual(["plate_missing", "no_oven_knob"]);
    expect(w[0].params).toEqual({ n: 1 });
  });
  it("grows the stove area just enough for the panel", () => {
    const g = growStove([0.5, 0.3, 0.8, 0.9], [0.6, 0.6, 0.9, 0.65]);
    expect(g[2]).toBeCloseTo(0.91, 6);
    expect(g.slice(0, 2)).toEqual([0.5, 0.3]);
    expect(growStove(null, [0, 0.5, 0.2, 0.6])[0]).toBe(0);
  });
  it("puts a default oven window below the panel, inside the stove area", () => {
    const w = defaultWindow([0.5, 0.3, 0.98, 0.99], [0.6, 0.6, 0.9, 0.65])!;
    expect(w[0]).toBe(0.6);
    expect(w[1]).toBeGreaterThan(0.65);
    expect(w[3]).toBeLessThanOrEqual(0.99);
    expect(defaultWindow(null, [0.6, 0.6, 0.9, 0.65])).toBeNull();
    expect(defaultWindow([0.5, 0.3, 0.98, 0.651], [0.6, 0.6, 0.9, 0.65])).toBeNull(); // no room below the panel
  });
});

describe("undo", () => {
  it("keeps at most 50 states and goes back one at a time", () => {
    let past: number[] = [];
    for (let i = 0; i < 60; i++) past = remember(past, i);
    expect(past.length).toBe(50);
    expect(past[0]).toBe(10);
    const [last, rest] = undo(past)!;
    expect(last).toBe(59);
    expect(rest.length).toBe(49);
    expect(undo([])).toBeNull();
  });
});

describe("knob positions", () => {
  it("adds, removes and orders; off stays first", () => {
    const l = ["off", "fan", "grill"];
    expect(togglePosition(l, "pizza")).toEqual(["off", "fan", "grill", "pizza"]);
    expect(togglePosition(l, "fan")).toEqual(["off", "grill"]);
    expect(togglePosition(l, "off")).toEqual(l);
    expect(togglePosition(["off", "fan"], "fan")).toEqual(["off", "fan"]); // at least two
    expect(movePosition(l, 2, -1)).toEqual(["off", "grill", "fan"]);
    expect(movePosition(l, 1, -1)).toEqual(l);
    expect(movePosition(l, 0, 1)).toEqual(l);
    expect(cleanPosition("  Dampf ", l)).toBe("Dampf");
    expect(cleanPosition("fan", l)).toBeNull();
    expect(cleanPosition("   ", l)).toBeNull();
  });
});

describe("taps on knobs", () => {
  const knobs = [knob(0.5, 0.5)]; // r = 38.4 px
  it("grabs a knob inside its circle or within the touch zone", () => {
    expect(tapKnob([0.505, 0.5], knobs, SIZE, 22)).toEqual({ kind: "grab", i: 0 });
    expect(tapKnob([0.5 + 60 / 3840, 0.5], knobs, SIZE, 80)).toEqual({ kind: "grab", i: 0 });
  });
  it("selects instead of adding a second knob on top", () => {
    expect(tapKnob([0.5 + 60 / 3840, 0.5], knobs, SIZE, 22)).toEqual({ kind: "select", i: 0 });
  });
  it("adds a knob further away", () => {
    expect(tapKnob([0.6, 0.5], knobs, SIZE, 22)).toEqual({ kind: "add" });
    expect(tapKnob([0.6, 0.5], [], SIZE, 22)).toEqual({ kind: "add" });
  });
  it("sets the size from the dragged handle", () => {
    expect(radiusAt(knobs[0], [0.52, 0.5], SIZE)).toBeCloseTo(0.02, 6);
    expect(radiusAt(knobs[0], [0.5, 0.5], SIZE)).toBe(0.002);
  });
});

describe("rectangles", () => {
  it("a flat panel can still be moved in its middle", () => {
    const panel: [number, number, number, number] = [0.6, 0.6, 0.9, 0.61]; // 21.6 px high
    const touch: [number, number] = [0.006, 0.0102]; // 22 screen px
    expect(hitRect(panel, [0.75, 0.605], touch)).not.toBe("move"); // without the limit every point is an edge
    expect(hitRect(panel, [0.75, 0.605], grabTolerance(touch, panel))).toBe("move");
    expect(hitRect(panel, [0.75, 0.6], grabTolerance(touch, panel))).toBe("n");
  });
  it("handles stay inside the shown part", () => {
    const pts = handlePoints([0.5, 0.5, 1, 1], [0, 0, 1, 1], SIZE, 20);
    for (const [x, y] of pts) {
      expect(x).toBeLessThanOrEqual(3840 - 10);
      expect(y).toBeLessThanOrEqual(2160 - 10);
    }
    expect(pts[0]).toEqual([1920, 1080]); // a corner inside stays where it is
    expect(pts.length).toBe(8);
  });
  it("handles of edges outside the shown part are left out", () => {
    const pts = handlePoints([0.1, 0.1, 0.9, 0.9], [0.4, 0.4, 0.6, 0.6], SIZE, 20);
    expect(pts).toEqual([]);
    expect(handlePoints([0.1, 0.1, 0.5, 0.9], [0.4, 0.4, 0.6, 0.6], SIZE, 20)).toEqual([[1920, 1080]]); // middle of the right edge
  });
});

describe("draft in the browser", () => {
  it("restores a stored draft and ignores anything else", () => {
    const saved = { draft: setup(), step: "knobs", saved: "2026-12-20T21:00:00" };
    expect(parseDraft(JSON.stringify(saved))?.step).toBe("knobs");
    expect(parseDraft(JSON.stringify({ ...saved, step: "picture" }))?.step).toBe("stove");
    expect(parseDraft("{bad")).toBeNull();
    expect(parseDraft(JSON.stringify({ draft: {} }))).toBeNull();
    expect(parseDraft(null)).toBeNull();
    expect(draftKey(null)).toBe("stovewatch:setup-draft:new");
    expect(draftKey(3)).toBe("stovewatch:setup-draft:3");
  });
  it("names do not make a draft different", () => {
    const a = setup();
    const b = setup({ knobs: [knob(0.65, 0.62, { name: "hob_1" })] });
    expect(sameSetup(a, b)).toBe(true);
    expect(sameSetup(a, setup({ panel: [0.6, 0.6, 0.9, 0.66] }))).toBe(false);
  });
});

describe("server errors", () => {
  it("are shown on the review step", () => {
    expect(stepOf({ code: "internal", params: { error: "boom" } })).toBe("review");
    expect(stepOf({ code: "not_writable", params: { path: "/x" } })).toBe("review");
  });
});

describe("lamps", () => {
  const lamp = (x: number, y: number, r?: number): SetupLamp => ({ name: null, pos: [x, y], parts: ["hob"], shows: "on", r });
  it("have the old fixed size when the setup has none", () => {
    expect(lampCircle(lamp(0.5, 0.5)).r).toBe(LAMP_R);
    expect(LAMP_R * 3840).toBeCloseTo(8, 9);
  });
  it("taps grab, select or add like knobs", () => {
    const lamps = [lamp(0.5, 0.5, 0.002)]; // 7.7 px at 3840
    expect(tapLamp([0.5 + 20 / 3840, 0.5], lamps, SIZE, 22)).toEqual({ kind: "grab", i: 0 });
    expect(tapLamp([0.5 + 20 / 3840, 0.5], lamps, SIZE, 6)).toEqual({ kind: "select", i: 0 });
    expect(tapLamp([0.6, 0.5], lamps, SIZE, 22)).toEqual({ kind: "add" });
    expect(tapLamp([0.6, 0.5], [], SIZE, 22)).toEqual({ kind: "add" });
  });
  it("size follows the handle within the lamp limits", () => {
    const [lo, hi] = lampRadiusLimits(3840);
    const c = lampCircle(lamp(0.5, 0.5, 0.002));
    expect(radiusHandle(c)).toEqual([0.502, 0.5]);
    expect(radiusAt(c, [0.5 + 12 / 3840, 0.5], SIZE, lo, hi)).toBeCloseTo(12 / 3840, 9);
    expect(radiusAt(c, [0.5, 0.5], SIZE, lo, hi)).toBe(lo);
    expect(radiusAt(c, [0.9, 0.5], SIZE, lo, hi)).toBe(hi);
  });
});

describe("keyboard", () => {
  const k = (key: string, mods: Partial<{ ctrlKey: boolean; metaKey: boolean; shiftKey: boolean; altKey: boolean }> = {}) =>
    keyAction({ key, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, ...mods });
  it("knows the usual editor keys", () => {
    expect(k("Escape")).toEqual({ kind: "cancel" });
    expect(k("Delete")).toEqual({ kind: "delete" });
    expect(k("Backspace")).toEqual({ kind: "delete" });
    expect(k("Enter")).toEqual({ kind: "next" });
    expect(k("+")).toEqual({ kind: "zoomIn" });
    expect(k("-")).toEqual({ kind: "zoomOut" });
    expect(k("0")).toEqual({ kind: "zoomReset" });
    expect(k("ArrowLeft")).toEqual({ kind: "arrow", dx: -1, dy: 0, big: false });
    expect(k("ArrowDown", { shiftKey: true })).toEqual({ kind: "arrow", dx: 0, dy: 1, big: true });
  });
  it("undo and redo with Ctrl or Cmd", () => {
    expect(k("z", { ctrlKey: true })).toEqual({ kind: "undo" });
    expect(k("z", { metaKey: true })).toEqual({ kind: "undo" });
    expect(k("Z", { metaKey: true, shiftKey: true })).toEqual({ kind: "redo" });
    expect(k("y", { ctrlKey: true })).toEqual({ kind: "redo" });
  });
  it("leaves browser shortcuts and other keys alone", () => {
    expect(k("+", { ctrlKey: true })).toBeNull();
    expect(k("-", { metaKey: true })).toBeNull();
    expect(k("c", { ctrlKey: true })).toBeNull();
    expect(k("a")).toBeNull();
    expect(k("ArrowLeft", { altKey: true })).toBeNull();
  });
  it("arrows move a point by picture pixels, inside the bounds", () => {
    const p = nudge([0.5, 0.5], 384, -216, SIZE);
    expect(p[0]).toBeCloseTo(0.6, 9);
    expect(p[1]).toBeCloseTo(0.4, 9);
    expect(nudge([0.99, 0.5], 384, 0, SIZE, [0, 0, 1, 1])[0]).toBe(1);
  });
});
