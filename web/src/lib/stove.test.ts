import { describe, expect, it } from "vitest";
import type { Stove } from "./api";
import { plateGrid, plateKeys } from "./stove";

const stove = (plates: Stove["plates"]) => ({ plates }) as Stove;

describe("plateGrid", () => {
  it("draws the four-plate hob as before: back row first", () => {
    const four = stove({ hob_1: "front_left", hob_2: "back_left", hob_3: "back_right", hob_4: "front_right" });
    expect(plateGrid(four)).toEqual([["back_left", "back_right"], ["front_left", "front_right"]]);
    expect(plateKeys(four)).toEqual({ q: "back_left", w: "back_right", a: "front_left", s: "front_right" });
  });

  it("uses only the rows and columns the stove has", () => {
    expect(plateGrid(stove({ hob_1: "left", hob_2: "right" }))).toEqual([["left", "right"]]);
    expect(plateGrid(stove({ hob_1: "middle" }))).toEqual([["middle"]]);
    const five = stove({ a: "back_left", b: "back_right", c: "middle", d: "front_left", e: "front_right" });
    expect(plateGrid(five)).toEqual([
      ["back_left", null, "back_right"],
      [null, "middle", null],
      ["front_left", null, "front_right"],
    ]);
    expect(plateGrid(undefined)).toEqual([]);
  });
});
