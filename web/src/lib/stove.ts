import { useQuery } from "@tanstack/react-query";
import { api, type KnobType, type PlateName, type Stove } from "./api";

/** Where each plate place sits on the hob, seen from above while standing in front: [row, column], back row first. */
const PLACE_CELL: Record<PlateName, [number, number]> = {
  back_left: [0, 0], back: [0, 1], back_right: [0, 2],
  left: [1, 0], middle: [1, 1], right: [1, 2],
  front_left: [2, 0], front: [2, 1], front_right: [2, 2],
};

/** Keys that select a plate: they sit on the keyboard like the plates on the hob (Q W / A S on a 2×2 hob). */
const KEY_ROWS = ["qwe", "asf", "zxc"]; // "d" is taken (pot with lid)

/**
 * The plates of this stove as a grid (back row first), only the rows and columns it uses; null = no plate there.
 * A stove with the four corner plates gives the 2×2 grid [[back_left, back_right], [front_left, front_right]].
 */
export function plateGrid(stove: Stove | undefined): (PlateName | null)[][] {
  const places = new Set(Object.values(stove?.plates ?? {}));
  const rows = [0, 1, 2].filter((r) => [...places].some((p) => PLACE_CELL[p]?.[0] === r));
  const cols = [0, 1, 2].filter((c) => [...places].some((p) => PLACE_CELL[p]?.[1] === c));
  return rows.map((r) => cols.map((c) => [...places].find((p) => PLACE_CELL[p]?.[0] === r && PLACE_CELL[p]?.[1] === c) ?? null));
}

/** key -> plate for the keyboard shortcuts of the photo editors (see KEY_ROWS). */
export function plateKeys(stove: Stove | undefined): Record<string, PlateName> {
  const keys: Record<string, PlateName> = {};
  plateGrid(stove).forEach((row, r) => row.forEach((p, c) => { if (p) keys[KEY_ROWS[r][c]] = p; }));
  return keys;
}

export function useStove() {
  return useQuery({ queryKey: ["stove"], queryFn: () => api<Stove>("/api/stove"), staleTime: Infinity });
}

/** knob name -> plate, and the reverse. */
export function plateOf(stove: Stove | undefined, knob: string | undefined): PlateName | undefined {
  return knob ? stove?.plates[knob] : undefined;
}

export function knobOf(stove: Stove | undefined, plate: PlateName): string | undefined {
  return Object.entries(stove?.plates ?? {}).find(([, p]) => p === plate)?.[0];
}

export const capitalize = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** What a knob sets, from the setup (never from its name); unknown knobs count as plates. */
export function knobType(stove: Stove | undefined, knob: string): KnobType {
  return stove?.knobs?.[knob]?.type ?? "plate";
}

/** Off position of the oven knob for a setting (from the setup; undefined while loading or without such a knob). */
export function ovenOff(stove: Stove | undefined, setting: "oven_temp" | "oven_mode"): string | null | undefined {
  const knob = stove?.oven_knobs?.[setting];
  return knob ? stove?.knobs?.[knob]?.off : undefined;
}
