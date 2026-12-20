import { useQuery } from "@tanstack/react-query";
import { api, type PlateName, type Stove } from "./api";

/** Plates as seen from above, standing in front of the stove: back row first. */
export const PLATE_GRID: PlateName[][] = [
  ["back_left", "back_right"],
  ["front_left", "front_right"],
];

/** Q W / A S select the plates: the keys sit like the plates. */
export const PLATE_KEYS: Record<string, PlateName> = { q: "back_left", w: "back_right", a: "front_left", s: "front_right" };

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
