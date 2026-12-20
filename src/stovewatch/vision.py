"""Image measurements: lighting mode, panel alignment, lamps, oven window, knob notch."""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from stovewatch.layout import Knob, Rect

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# Ring used to read a knob: between these fractions of the cap radius the notch is clearly visible.
RING_INNER, RING_OUTER = 0.85, 1.10
NOTCH_HALF_WIDTH_DEG = 12
# Painted line on the cap face (from the notch towards the centre). Read on a ring inside the cap edge,
# where the cap is bright in every direction, so the line stays visible at any knob position
# (the notch alone disappears in the shadow of the recess when the knob points left).
MARK_INNER, MARK_OUTER = 0.5, 0.85
MARK_SMOOTH_DEG = 15  # slow brightness change around the cap is removed with this window
MARK_CALIB_DEPTH = 0.1  # calibration (knob at 0): painted line 0.13-0.40
MARK_MIN_DEPTH = 0.07  # while turned the line is fainter on the shaded lower half (good reads: >= 0.08)


def to_gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def brightness(frame: np.ndarray) -> np.ndarray:
    """Per-pixel max of B, G, R (HSV 'V'). A red lamp is bright here, unlike in plain gray."""
    return frame.max(axis=2)


def lighting_mode(frame: np.ndarray, dark_below: float = 12.0, gray_below: float = 6.0) -> str:
    """'dark' (almost black), 'ir' (camera night mode, grayscale) or 'color'."""
    small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    if float(brightness(small).mean()) < dark_below:
        return "dark"
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    return "ir" if float(sat.mean()) < gray_below else "color"


def panel_template(frame: np.ndarray, panel: Rect) -> np.ndarray:
    x0, y0, x1, y1 = panel
    return _CLAHE.apply(to_gray(frame)[y0:y1, x0:x1])


def align_panel(
    frame: np.ndarray, panel: Rect, templates: list[np.ndarray], margin: int = 120
) -> tuple[int, int, float]:
    """Find the panel in `frame`. Returns (dx, dy, score) of the best matching template.

    score is the normalised cross-correlation (1.0 = identical). Low score = panel not in view.
    """
    x0, y0, x1, y1 = panel
    h, w = frame.shape[:2]
    sx0, sy0 = max(0, x0 - margin), max(0, y0 - margin)
    sx1, sy1 = min(w, x1 + margin), min(h, y1 + margin)
    search = _CLAHE.apply(to_gray(frame)[sy0:sy1, sx0:sx1])
    best = (0, 0, -1.0)
    for tpl in templates:
        if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
            continue
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score > best[2]:
            best = (loc[0] + sx0 - x0, loc[1] + sy0 - y0, float(score))
    return best


def lamp_contrast(frame: np.ndarray, x: int, y: int, search: int = 8, r: int = 8) -> tuple[float, float]:
    """Brightest spot within `search` px of (x, y) compared to the panel around the lamp (a ring from about 2 to 3
    lamp radii `r`; r = 8 gives the ring 15..25 px used before lamps had a size).

    Returns (peak, contrast). A lit lamp gives a high peak and a large positive contrast.
    """
    v = cv2.GaussianBlur(brightness(frame), (5, 5), 0).astype(np.float32)
    win = v[max(0, y - search) : y + search + 1, max(0, x - search) : x + search + 1]
    peak = float(win.max())
    inner, outer = max(3, round(r * 1.9)), max(5, round(r * 3.1))
    yy, xx = np.ogrid[-outer : outer + 1, -outer : outer + 1]
    dist = np.hypot(xx, yy)
    patch = v[max(0, y - outer) : y + outer + 1, max(0, x - outer) : x + outer + 1]
    mask = ((dist >= inner) & (dist <= outer))[: patch.shape[0], : patch.shape[1]]
    ring = patch[mask]
    return peak, peak - float(np.median(ring)) if ring.size else 0.0


def mean_brightness(frame: np.ndarray, rect: Rect, dx: int = 0, dy: int = 0) -> float:
    x0, y0, x1, y1 = rect
    return float(brightness(frame)[y0 + dy : y1 + dy, x0 + dx : x1 + dx].mean())


def ring_profile(gray: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    """Mean gray value per degree (0 = up, clockwise) on the knob ring."""
    angles = np.radians(np.arange(360))
    radii = np.linspace(RING_INNER, RING_OUTER, 8) * r
    xs = cx + np.outer(radii, np.sin(angles))
    ys = cy - np.outer(radii, np.cos(angles))
    vals = cv2.remap(gray.astype(np.float32), xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    return vals.mean(axis=0)


def _circular_window_mean(profile: np.ndarray, half: int) -> np.ndarray:
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    padded = np.concatenate([profile[-half:], profile, profile[:half]])
    return np.convolve(padded, kernel, mode="valid")


def notch_ratio(gray: np.ndarray, knob: Knob, dx: int = 0, dy: int = 0) -> float:
    """Brightness at the calibrated notch position relative to the rest of the cap.

    Knob at 0: the notch is there, ratio is low (~0.2-0.5). Knob turned: bright cap there, ratio ~1.
    """
    prof = ring_profile(gray, knob.cx + dx, knob.cy + dy, knob.r)
    a = round(knob.notch_deg or 0) % 360
    idx = [(a + i) % 360 for i in range(-NOTCH_HALF_WIDTH_DEG, NOTCH_HALF_WIDTH_DEG + 1)]
    rest = np.delete(prof, idx)
    return float(prof[idx].mean() / max(np.median(rest), 1.0))


def find_mark(
    gray: np.ndarray,
    knob: Knob,
    dx: int = 0,
    dy: int = 0,
    ring: tuple[float, float] = (MARK_INNER, MARK_OUTER),
    smooth: int = MARK_SMOOTH_DEG,
) -> tuple[float, float]:
    """Direction of the painted line (0 = up, clockwise) and its depth (relative darkness, ~0.2-0.5).

    The slow brightness change around the cap (light from above) is removed first, so only the
    narrow dark line is left.
    """
    angles = np.radians(np.arange(360))
    radii = np.linspace(ring[0], ring[1], 10) * knob.r
    xs = knob.cx + dx + np.outer(radii, np.sin(angles))
    ys = knob.cy + dy - np.outer(radii, np.cos(angles))
    blurred = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    prof = cv2.remap(blurred, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR).mean(axis=0)
    detail = _circular_window_mean(prof - _circular_window_mean(prof, smooth), 3)
    a = int(np.argmin(detail))
    return float(a), float(-detail[a] / max(float(np.median(prof)), 1.0))


def refine_knob(gray: np.ndarray, knob: Knob) -> Knob:
    """Find the exact centre and radius of the bright cap and the notch direction.

    Use only on a reference frame where every knob is at 0 and the kitchen light is on.
    """
    if not knob.refine:
        fixed = replace(knob)
        fixed.notch_deg = find_notch(gray, fixed)
        mark, depth = find_mark(gray, fixed)
        fixed.mark_deg = mark if depth >= MARK_CALIB_DEPTH else None
        return fixed
    h = int(knob.r * 1.6)
    x, y = round(knob.cx), round(knob.cy)
    patch = cv2.GaussianBlur(gray[y - h : y + h + 1, x - h : x + h + 1], (5, 5), 0)
    mask = np.zeros_like(patch)
    cv2.circle(mask, (h, h), int(knob.r * 1.15), 255, -1)
    vals = patch[mask > 0]
    thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cap = ((patch > thr) & (mask > 0)).astype(np.uint8)
    cap = cv2.morphologyEx(cap, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cap)
    if n < 2:
        raise ValueError(f"knob {knob.name}: cap not found")
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    contours, _ = cv2.findContours(
        (labels == biggest).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))  # convex hull closes the notch
    m = cv2.moments(hull)
    hx, hy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    radius = math.sqrt(m["m00"] / math.pi)  # radius of a circle with the hull's area
    refined = replace(knob, cx=x - h + hx, cy=y - h + hy, r=radius)
    moved = math.hypot(refined.cx - knob.cx, refined.cy - knob.cy)
    if radius < 0.75 * knob.r or moved > 0.5 * knob.r:
        # Segmentation caught only part of the cap (e.g. a highlight). Trust the hand-entered layout.
        refined = replace(knob)
    refined.notch_deg = find_notch(gray, refined)
    # Zero direction for reading the knob angle. With a painted line this is the line; on a bare cap
    # the inner end of the notch (it turns with the knob too, but hides in the shadow when turned left).
    mark, depth = find_mark(gray, refined)
    refined.mark_deg = mark if depth >= MARK_CALIB_DEPTH else None
    refined.scale = knob.scale
    return refined


def find_notch(gray: np.ndarray, knob: Knob, search_deg: int = 45) -> float:
    """Darkest direction on the ring within ±search_deg of 'up' (at 0 the notch points up)."""
    prof = _circular_window_mean(ring_profile(gray, knob.cx, knob.cy, knob.r), NOTCH_HALF_WIDTH_DEG)
    candidates = [a % 360 for a in range(-search_deg, search_deg + 1)]
    return float(candidates[int(np.argmin(prof[candidates]))])


KNOB_PATCH_FACTOR = 1.5  # knob reference patch: half size = factor * r
# A hand on or next to a knob: skin-coloured pixels on the knob and its recess (circle of SKIN_RADIUS * r).
# 2026-12-20, 435 colour frames of one day (daylight, kitchen light, overexposed): 2421 of 2494 knobs that
# passed circle and edge test had no skin pixel at all; every knob from 0.2 % up had a hand, finger or arm on or
# right next to it, among them hob_3 at 18:21:07 that was read as "9" by the edge of the hand.
SKIN_RADIUS = 1.3
SKIN_MAX_SHARE = 0.002


def skin_share(frame: np.ndarray, knob: Knob, dx: int = 0, dy: int = 0) -> float:
    """Share of skin-coloured pixels on the knob and its recess (0 on a free knob in any light)."""
    h = math.ceil(knob.r * SKIN_RADIUS)
    cx, cy = round(knob.cx) + dx, round(knob.cy) + dy
    patch = frame[max(cy - h, 0) : cy + h, max(cx - h, 0) : cx + h]
    if not patch.size:
        return 0.0
    ycc = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
    sat = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1]
    cr, cb = ycc[:, :, 1], ycc[:, :, 2]
    skin = (cr >= 138) & (cr <= 178) & (cb >= 77) & (cb <= 127) & (sat >= 40)
    ys, xs = np.mgrid[: patch.shape[0], : patch.shape[1]]
    inside = np.hypot(xs + max(cx - h, 0) - cx + 0.5, ys + max(cy - h, 0) - cy + 0.5) <= SKIN_RADIUS * knob.r
    return float(skin[inside].mean()) if inside.any() else 0.0


def edge_map(gray: np.ndarray) -> np.ndarray:
    """Gradient magnitude after local contrast equalisation: mostly independent of the lighting."""
    g = cv2.GaussianBlur(_CLAHE.apply(gray), (3, 3), 0)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def knob_patch(gray: np.ndarray, knob: Knob, dx: int = 0, dy: int = 0, extra: int = 0) -> np.ndarray:
    h = int(knob.r * KNOB_PATCH_FACTOR) + extra
    cx, cy = round(knob.cx) + dx, round(knob.cy) + dy
    return gray[cy - h : cy + h, cx - h : cx + h]


def knobs_present(
    frame: np.ndarray,
    knobs: list[Knob],
    references: dict[str, np.ndarray],
    dx: int = 0,
    dy: int = 0,
    slack: int = 10,
    min_edge_score: float = 0.3,
) -> list[tuple[bool, float, float]]:
    """Is each knob actually visible (not covered by a person)? Returns (present, edge score, skin share).

    Three tests must all pass:
    - a circle of the knob's size near the expected centre (a knob stays round in any light),
    - the edge pattern matches the knob in the reference frame (fabric folds can look round),
    - no hand on it: skin share below SKIN_MAX_SHARE (circle and edge pattern still pass with a hand on one side).
    Unreliable in IR mode (low contrast); there the panel template match is used instead.
    """
    gray = to_gray(frame)
    result = []
    for k in knobs:
        patch = knob_patch(gray, k, dx, dy, extra=slack)
        ref = references.get(k.name)
        score = -1.0
        if ref is not None and patch.shape[0] >= ref.shape[0] and patch.shape[1] >= ref.shape[1]:
            score = float(cv2.matchTemplate(edge_map(patch), edge_map(ref), cv2.TM_CCOEFF_NORMED).max())
        h = patch.shape[0] // 2
        circles = cv2.HoughCircles(
            _CLAHE.apply(cv2.GaussianBlur(patch, (5, 5), 0)),
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=h,
            param1=60,
            param2=18,
            minRadius=int(k.r * 0.75),
            maxRadius=int(k.r * 1.35),
        )
        round_found = circles is not None and any(
            math.hypot(x - h, y - h) <= 0.45 * k.r + slack for x, y, _ in circles[0]
        )
        skin = skin_share(frame, k, dx, dy)
        seen = round_found and score >= min_edge_score and skin < SKIN_MAX_SHARE
        result.append((bool(seen), round(score, 2), round(skin, 4)))
    return result


def knob_overlay(frame: np.ndarray, knob: Knob, dx: int = 0, dy: int = 0, color=(0, 255, 0)) -> None:
    cx, cy = knob.cx + dx, knob.cy + dy
    cv2.circle(frame, (round(cx), round(cy)), round(knob.r), color, 1)
    if knob.notch_deg is not None:
        t = math.radians(knob.notch_deg)
        tip = (round(cx + knob.r * math.sin(t)), round(cy - knob.r * math.cos(t)))
        cv2.line(frame, (round(cx), round(cy)), tip, color, 2)


def stove_rect(layout, shift: tuple[int, int], width: int, height: int) -> Rect:
    """The stove in the frame: the area marked on the setup page (layout.stove), moved with the camera; older layouts
    without it: from well above the hob (pots, steam) down to the oven window."""
    dx, dy = shift
    if getattr(layout, "stove", None):
        sx0, sy0, sx1, sy1 = layout.stove
        return (
            min(width, max(0, sx0 + dx)),
            min(height, max(0, sy0 + dy)),
            min(width, max(0, sx1 + dx)),
            min(height, max(0, sy1 + dy)),
        )
    x0, y0, x1, y1 = layout.panel
    _, _, wx1, wy1 = layout.oven_window or (x0, y0, x1, y1 + 400)  # no window: a bit below the panel
    left, right = max(0, x0 - 250 + dx), min(width, max(x1, wx1) + 150 + dx)
    top, bottom = max(0, y0 - 700 + dy), min(height, wy1 + 100 + dy)
    return left, top, right, bottom


BG_SCALE = 0.5  # background areas are matched at half resolution (faster, less noise)


def background_template(frame: np.ndarray, rect: Rect) -> np.ndarray:
    x0, y0, x1, y1 = rect
    return cv2.resize(
        to_gray(frame)[y0:y1, x0:x1], None, fx=BG_SCALE, fy=BG_SCALE, interpolation=cv2.INTER_AREA
    )


def match_background(
    frame: np.ndarray, rect: Rect, templates: list[np.ndarray], margin: int = 150
) -> tuple[float, int, int]:
    """Find a background area near its calibrated place. Returns (score, dx, dy) of the best template."""
    x0, y0, x1, y1 = rect
    h, w = frame.shape[:2]
    sx0, sy0, sx1, sy1 = max(0, x0 - margin), max(0, y0 - margin), min(w, x1 + margin), min(h, y1 + margin)
    search = edge_map(
        cv2.resize(
            to_gray(frame)[sy0:sy1, sx0:sx1], None, fx=BG_SCALE, fy=BG_SCALE, interpolation=cv2.INTER_AREA
        )
    )
    best = (-1.0, 0, 0)
    for tpl in templates:
        if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
            continue
        res = cv2.matchTemplate(search, edge_map(tpl), cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score > best[0]:
            best = (float(score), round(loc[0] / BG_SCALE) + sx0 - x0, round(loc[1] / BG_SCALE) + sy0 - y0)
    return best


def structure(frame: np.ndarray) -> float:
    """Mean edge strength of the whole (downscaled) frame. ~0 for a black or covered lens."""
    g = to_gray(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)).astype(np.float32)
    return float(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())
