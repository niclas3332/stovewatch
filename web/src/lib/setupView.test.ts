import { describe, expect, it } from "vitest";
import type { RelRect } from "./api";
import { closer, fromCrop, inside, knobBand, pictureWidth, toCrop } from "./setupView";

const SIZE: [number, number] = [3840, 2160];
const STOVE: RelRect = [0.6, 0.3, 0.98, 0.99];
const PANEL: RelRect = [0.75, 0.643, 0.964, 0.717];

const near = (a: number[], b: number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 6));

describe("crop <-> picture", () => {
  it("a point of the shown part is the same point of the whole picture", () => {
    near(fromCrop([0, 0], STOVE), [0.6, 0.3]);
    near(fromCrop([1, 1], STOVE), [0.98, 0.99]);
    near(fromCrop([0.5, 0.5], STOVE), [0.79, 0.645]);
    near(toCrop(fromCrop([0.25, 0.8], STOVE), STOVE), [0.25, 0.8]);
  });
  it("taps beyond the edge stay on the edge", () => {
    near(fromCrop([-0.2, 1.3], STOVE), [0.6, 0.99]);
  });
});

describe("views", () => {
  it("the knob band is the stove width, about half as high, around the panel, inside the stove area", () => {
    const band = knobBand(STOVE, PANEL, SIZE);
    expect(inside(band, STOVE)).toBe(true);
    expect(inside(PANEL, band)).toBe(true);
    // only the panel and a small margin: the knobs fill the width of a phone screen
    expect(band[2] - band[0]).toBeCloseTo(Math.min(STOVE[2], PANEL[2] + 0.06 * (PANEL[2] - PANEL[0])) - (PANEL[0] - 0.06 * (PANEL[2] - PANEL[0])), 6);
    const wPx = (band[2] - band[0]) * SIZE[0];
    const hPx = (band[3] - band[1]) * SIZE[1];
    expect(wPx / hPx).toBeCloseTo(1 / 0.45, 1);
  });
  it("a flat stove area is shown in its full height", () => {
    const flat: RelRect = [0.6, 0.6, 0.98, 0.75];
    const band = knobBand(flat, PANEL, SIZE);
    near([band[1], band[3]], [flat[1], flat[3]]);
    expect(inside(band, flat)).toBe(true);
  });
  it("zooming stays inside the stove area", () => {
    const band = knobBand(STOVE, PANEL, SIZE);
    const z = closer(band, 3, [0.97, 0.7], STOVE);
    expect(inside(z, STOVE)).toBe(true);
    expect((z[2] - z[0]) * 3).toBeCloseTo(band[2] - band[0], 6);
    expect(closer(band, 1, [0.97, 0.7], STOVE)).toEqual(band);
  });
  it("asks for a sharp picture, but never more than the cut-out has", () => {
    expect(pictureWidth(900, 2, STOVE, SIZE)).toBe(1459); // the stove area is 1459 px wide in the picture
    expect(pictureWidth(300, 1, STOVE, SIZE)).toBe(400);
    expect(pictureWidth(700, 1, STOVE, SIZE)).toBe(800);
    expect(pictureWidth(5000, 3, [0, 0, 1, 1], SIZE)).toBe(3840);
  });
});
