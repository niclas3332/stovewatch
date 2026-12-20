// Parts of the still picture shown on the setup page. Everything is in fractions of the whole picture
// (x of the width, y of the height), like the setup itself; a "view" is the part that is shown.
import type { Rel, RelRect } from "./api";

export const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

export const rectOf = (a: Rel, b: Rel): RelRect => [
  Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1]),
];

/** `inner` lies inside `outer` (a little tolerance for rounding). */
export function inside(inner: RelRect, outer: RelRect, tolerance = 0.002): boolean {
  return inner[0] >= outer[0] - tolerance && inner[1] >= outer[1] - tolerance
    && inner[2] <= outer[2] + tolerance && inner[3] <= outer[3] + tolerance;
}

/** A point of the shown part (fractions of the view, 0..1) as a point of the whole picture. */
export function fromCrop(p: Rel, view: RelRect): Rel {
  return [view[0] + clamp(p[0]) * (view[2] - view[0]), view[1] + clamp(p[1]) * (view[3] - view[1])];
}

/** A point of the whole picture as fractions of the shown part (outside the view: below 0 or above 1). */
export function toCrop(p: Rel, view: RelRect): Rel {
  return [(p[0] - view[0]) / (view[2] - view[0]), (p[1] - view[1]) / (view[3] - view[1])];
}

/** The part around the panel, for knobs and lamps: the panel's width plus a small margin and a bit more than half
 * as high (in pixels), so the knobs fill the screen width (on a phone too); never outside the stove area. */
export function knobBand(stove: RelRect, panel: RelRect, size: [number, number]): RelRect {
  const [W, H] = size;
  const margin = (panel[2] - panel[0]) * 0.06;
  const x0 = Math.max(stove[0], panel[0] - margin);
  const x1 = Math.min(stove[2], panel[2] + margin);
  const vw = (x1 - x0) * W;
  const sh = (stove[3] - stove[1]) * H;
  const ph = (panel[3] - panel[1]) * H;
  const vh = Math.min(sh, Math.max(vw * 0.45, ph * 2.5));
  const cy = ((panel[1] + panel[3]) / 2) * H;
  const top = clamp(cy - vh / 2, stove[1] * H, stove[3] * H - vh);
  return [x0, top / H, x1, (top + vh) / H];
}

/** `view` made `zoom` times closer around `focus`, staying inside `bounds` (the stove area). */
export function closer(view: RelRect, zoom: number, focus: Rel | null, bounds: RelRect = [0, 0, 1, 1]): RelRect {
  if (zoom <= 1) return view;
  const w = (view[2] - view[0]) / zoom;
  const h = (view[3] - view[1]) / zoom;
  const [cx, cy] = focus ?? [(view[0] + view[2]) / 2, (view[1] + view[3]) / 2];
  const x0 = clamp(cx - w / 2, bounds[0], bounds[2] - w);
  const y0 = clamp(cy - h / 2, bounds[1], bounds[3] - h);
  return [x0, y0, x0 + w, y0 + h];
}

/** Width in pixels to ask the server for: sharp on this screen (device pixels), in steps of 200 so a small resize
 * does not load the picture again, never more than the cut-out itself has. */
export function pictureWidth(shownPx: number, dpr: number, view: RelRect, size: [number, number]): number {
  const own = Math.max(1, Math.round((view[2] - view[0]) * size[0]));
  const wanted = Math.ceil((shownPx * Math.max(1, dpr)) / 200) * 200;
  return Math.max(Math.min(400, own), Math.min(own, 3840, wanted));
}
