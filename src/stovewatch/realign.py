"""The camera was moved (bumped, turned, put back after cleaning): find the stove again, without a new setup.

Two steps, both on contrast-equalised gray pictures, so colour, IR and black-and-white pictures work alike:

1. Whole picture: features (AKAZE) of the setup picture are matched with the current one and one camera move is
   fitted to them (RANSAC: rotation, scale and shift). Features that stay exactly in place are left out: they are an
   overlay of the camera (clock, name, logo), not the room - a moved camera moves everything real.
2. Stove: the camera was moved, not only turned, so near and far things shift a bit differently. The move is fitted
   again with the features of the stove area only, each one paired with a feature close to where step 1 expects it
   (identical knobs side by side would otherwise be mixed up).

Every position of the calibration moves along (stove area, panel, knobs with their line direction, lamps, oven
window; background areas with the move of the whole picture), every template is turned with the camera, so the
references of every light the old setup knew stay usable; the current picture adds one template for today's light.

The result counts only if a round knob is found at the new place of (nearly) every knob: that does not depend on
how the knobs look (light, markings stuck on later). Names stay the same, so learned position tables, training
pictures and models carry on. Nothing here is about one stove or camera: it works for any setup of the setup page.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stovewatch import vision
from stovewatch.calibrate import load_references
from stovewatch.layout import Calibration, Layout, Rect, scaled

FIND_WIDTH = 1920  # step 1 searches features on a copy of the picture this wide (faster, less noise)
RATIO = 0.8  # a feature match counts if it is clearly better than the second best (Lowe's ratio test)
MIN_INLIERS = 20  # matches that agree with the found move; fewer: no move found
MAX_ERROR = 3.0  # px at FIND_WIDTH: RANSAC tolerance (step 1)
STATIC = 2.0  # px at FIND_WIDTH: a match that moved less is an overlay of the camera (step 1)
GUIDE = (
    40  # px at REF_WIDTH: step 2 pairs a stove feature only within this distance of where step 1 expects it
)
STOVE_ERROR = 4  # px at REF_WIDTH: RANSAC tolerance (step 2)
SEARCH_PAD = 200  # px at REF_WIDTH: step 2 looks this far around the expected stove area
MAX_TURN_DEG = 20.0  # a larger turn is no "moved camera" any more but another view: make a new setup
MAX_SCALE = 1.25  # same for zoom (and 1 / MAX_SCALE)
KNOBS_FOUND = 0.8  # share of the knobs that must be round knobs at their new place (as knobs_visible_share)


class RealignError(Exception):
    """Why the stove could not be found again; `code` for the diagnostics and the logs."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Move:
    """Camera move from the setup picture to the current one: new point = matrix @ (x, y, 1)."""

    matrix: np.ndarray  # 2x3, full resolution
    inliers: int

    @property
    def scale(self) -> float:
        return float(math.hypot(self.matrix[0, 0], self.matrix[1, 0]))

    @property
    def turn(self) -> float:
        """Degrees, clockwise on the picture."""
        return float(math.degrees(math.atan2(self.matrix[1, 0], self.matrix[0, 0])))

    def point(self, x: float, y: float) -> tuple[float, float]:
        nx, ny = self.matrix @ np.array([x, y, 1.0])
        return float(nx), float(ny)

    def summary(self) -> dict:
        dx, dy = self.matrix[:, 2]
        return {
            "shift": [round(float(dx)), round(float(dy))],
            "turn": round(self.turn, 2),
            "scale": round(self.scale, 4),
            "inliers": self.inliers,
        }


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def _features(gray: np.ndarray, threshold: float = 0.001) -> tuple[np.ndarray, np.ndarray | None]:
    keys, desc = cv2.AKAZE_create(threshold=threshold).detectAndCompute(_CLAHE.apply(gray), None)
    return np.float32([k.pt for k in keys]).reshape(-1, 2), desc


def _check(m: np.ndarray | None, inl: np.ndarray | None, what: str) -> Move:
    if m is None or inl is None or int(inl.sum()) < MIN_INLIERS:
        raise RealignError("no_match", f"{what}: the matching features agree on no camera move")
    move = Move(m.astype(np.float64), int(inl.sum()))
    if abs(move.turn) > MAX_TURN_DEG or not 1 / MAX_SCALE <= move.scale <= MAX_SCALE:
        raise RealignError(
            "too_far",
            f"camera turned {move.turn:.1f}° / zoom {move.scale:.2f}: too far for finding the stove again",
        )
    return move


def find_move(reference: np.ndarray, frame: np.ndarray) -> Move:
    """Step 1: the camera move from `reference` (picture of the setup) to `frame`, from the whole picture.
    RealignError if no clear move is found."""
    if reference.shape[:2] != frame.shape[:2]:
        raise RealignError("other_size", "the camera picture has another size than the setup picture")
    f = min(1.0, FIND_WIDTH / frame.shape[1])

    def small(img: np.ndarray) -> np.ndarray:
        gray = vision.to_gray(img)
        return cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1.0 else gray

    pa, da = _features(small(reference))
    pb, db = _features(small(frame))
    if da is None or db is None or len(pa) < MIN_INLIERS or len(pb) < MIN_INLIERS:
        raise RealignError("no_features", "too little structure in the picture (dark?)")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    a = pa[[g.queryIdx for g in good]]
    b = pb[[g.trainIdx for g in good]]
    real = np.hypot(*(a - b).T) > STATIC if len(good) else np.zeros(0, bool)
    a, b = a[real], b[real]
    if len(a) < MIN_INLIERS:
        raise RealignError("no_match", f"only {len(a)} matching features that moved")
    m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=MAX_ERROR)
    move = _check(m, inl, "whole picture")
    move.matrix[:, 2] /= f  # shift back to full resolution (rotation and scale do not change)
    return move


def _clip(r: Rect, w: int, h: int) -> Rect:
    return (max(0, r[0]), max(0, r[1]), min(w, r[2]), min(h, r[3]))


def refine_move(reference: np.ndarray, frame: np.ndarray, coarse: Move, area: Rect) -> Move:
    """Step 2: the move again, from the features of `area` (the stove in the setup picture) only; each paired with a
    feature within GUIDE px of where `coarse` puts it. RealignError if too few agree."""
    h, w = frame.shape[:2]
    area = _clip(area, w, h)
    x0, y0, x1, y1 = area
    pad = scaled(SEARCH_PAD, w)
    corners = np.float32([[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
    moved = cv2.transform(corners[None], coarse.matrix)[0]
    bx0, by0 = (moved.min(axis=0) - pad).astype(int)
    bx1, by1 = (moved.max(axis=0) + pad).astype(int)
    bx0, by0, bx1, by1 = _clip((bx0, by0, bx1, by1), w, h)
    if x1 - x0 < 16 or y1 - y0 < 16 or bx1 - bx0 < 16 or by1 - by0 < 16:
        raise RealignError("out_of_view", "the stove is no longer in the picture")
    pa, da = _features(vision.to_gray(reference)[y0:y1, x0:x1], 0.0005)
    pb, db = _features(vision.to_gray(frame)[by0:by1, bx0:bx1], 0.0005)
    if da is None or db is None or len(pa) < MIN_INLIERS or len(pb) < MIN_INLIERS:
        raise RealignError("no_features", "too little structure at the stove")
    pa += (x0, y0)
    pb += (bx0, by0)
    expected = cv2.transform(pa[None], coarse.matrix)[0]
    near = scaled(GUIDE, w)
    a, b = [], []
    for candidates in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=3):
        for c in candidates:  # the best match that lies where the coarse move expects it
            if math.dist(pb[c.trainIdx], expected[c.queryIdx]) <= near:
                a.append(pa[c.queryIdx])
                b.append(pb[c.trainIdx])
                break
    if len(a) < MIN_INLIERS:
        raise RealignError("no_match", f"stove: only {len(a)} matching features")
    m, inl = cv2.estimateAffinePartial2D(
        np.float32(a), np.float32(b), method=cv2.RANSAC, ransacReprojThreshold=scaled(STOVE_ERROR, w)
    )
    return _check(m, inl, "stove")


def _rect(r: Rect, move: Move) -> Rect:
    """The rectangle at its new place: centre moved, size scaled (a slight turn keeps it upright; the templates
    are turned instead)."""
    x0, y0, x1, y1 = r
    cx, cy = move.point((x0 + x1) / 2, (y0 + y1) / 2)
    hw, hh = (x1 - x0) * move.scale / 2, (y1 - y0) * move.scale / 2
    return (round(cx - hw), round(cy - hh), round(cx + hw), round(cy + hh))


def _inside(r: Rect, w: int, h: int) -> bool:
    return r[0] >= 0 and r[1] >= 0 and r[2] <= w and r[3] <= h


def move_layout(lay: Layout, move: Move, size: tuple[int, int], room: Move | None = None) -> Layout:
    """Every position of the layout at its new place: the stove with `move`, the background areas (the room) with
    `room` (default: `move`). RealignError if a part of the stove left the picture. Background areas that left the
    picture are dropped (realign picks new ones if too few stay)."""
    w, h = size
    room = room or move
    knobs = []
    for k in lay.knobs:
        cx, cy = move.point(k.cx, k.cy)
        mark = None if k.mark_deg is None else round((k.mark_deg + move.turn) % 360, 1)
        knobs.append(
            replace(k, cx=round(cx, 1), cy=round(cy, 1), r=round(k.r * move.scale, 1), mark_deg=mark)
        )
    lamps = {}
    for name, lamp in lay.lamps.items():
        x, y = move.point(*lamp.pos)
        lamps[name] = replace(lamp, pos=(round(x), round(y)), r=max(2, round(lamp.r * move.scale)))
    new = Layout(
        panel=_rect(lay.panel, move),
        lamps=lamps,
        oven_window=_rect(lay.oven_window, move) if lay.oven_window else None,
        knobs=knobs,
        background={n: _rect(r, room) for n, r in lay.background.items()},
        scales=lay.scales,
        window_shows=lay.window_shows,
        stove=_clip(_rect(lay.stove, move), w, h) if lay.stove else None,
    )
    parts = [new.panel, *([new.oven_window] if new.oven_window else [])]
    parts += [(round(k.cx - k.r), round(k.cy - k.r), round(k.cx + k.r), round(k.cy + k.r)) for k in knobs]
    parts += [(x - r, y - r, x + r, y + r) for (x, y), r in ((lamp.pos, lamp.r) for lamp in lamps.values())]
    if not all(_inside(r, w, h) for r in parts):
        raise RealignError("out_of_view", "the stove is no longer fully in the picture")
    new.background = {n: r for n, r in new.background.items() if _inside(r, w, h)}
    return new


def turn_template(patch: np.ndarray, move: Move) -> np.ndarray:
    """A template turned and scaled like the camera moved (around its centre); corners without picture are filled
    from the border, so they do not add hard edges."""
    h, w = patch.shape[:2]
    nw, nh = max(1, round(w * move.scale)), max(1, round(h * move.scale))
    a = move.matrix[:, :2]
    t = np.array([nw / 2, nh / 2]) - a @ np.array([w / 2, h / 2])
    return cv2.warpAffine(
        patch, np.hstack([a, t[:, None]]), (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def reference_picture(calib: Calibration, calib_dir: Path) -> Path | None:
    """The full picture the active calibration was made on (next to its templates), None if there is none
    (calibrations made with `stovewatch calibrate` keep only the templates)."""
    if not calib.templates:
        return None
    path = calib_dir / Path(calib.templates[0]).parent / "reference.jpg"
    return path if path.is_file() else None


def knobs_found(frame: np.ndarray, lay: Layout) -> list[bool]:
    """Is there a round knob of the right size at the place of each knob? (No template: markings may have changed.)"""
    return [p for p, _, _ in vision.knobs_present(frame, lay.knobs, {}, min_edge_score=-1.0)]


def realign(
    calib: Calibration,
    calib_dir: Path,
    frame: np.ndarray,
    out_dir: Path,
    default_scales: dict[str, list] | None = None,
) -> tuple[Calibration, str, dict]:
    """New calibration for the moved camera, written to out_dir/realigned-<time>/ and made the active one of out_dir
    (same rules as the setup page: the old calibration.json is kept as a backup). calib_dir: folder of the active
    calibration (its files are read). default_scales: knob name -> its position table from the setup (not a learned
    one; learned tables are applied on top by name, as after a setup). Returns (calibration, reference picture
    relative to out_dir, report). RealignError if the stove cannot be found again for sure; then nothing is
    changed."""
    from stovewatch import stove  # stove imports a lot; only needed here

    ref_path = reference_picture(calib, calib_dir)
    if ref_path is None:
        raise RealignError("no_reference", "the active setup has no reference picture: make a setup once")
    reference = cv2.imread(str(ref_path))
    if reference is None:
        raise RealignError("no_reference", f"cannot read {ref_path}")
    room = find_move(reference, frame)
    # The knobs sit on the panel: measured there, other depths (hob, wall behind) do not pull them off when the
    # camera was shifted, not only turned (2026-12-21: stove area 8-13 px off, panel within 3 px). The whole stove
    # only if the panel has too little structure.
    try:
        move = refine_move(reference, frame, room, calib.layout.panel)
    except RealignError:
        move = refine_move(reference, frame, room, calib.layout.stove or stove.stove_area(calib.layout))
    h, w = frame.shape[:2]
    lay = move_layout(calib.layout, move, (w, h), room)
    found = knobs_found(frame, lay)
    report = {"room": room.summary(), "stove": move.summary(), "knobs_found": f"{sum(found)}/{len(found)}"}
    if sum(found) < max(1, math.ceil(KNOBS_FOUND * len(found))):
        raise RealignError(
            "not_found", f"camera move found, but only {sum(found)}/{len(found)} knobs at their place"
        )
    tables = {}
    for k in lay.knobs:  # every knob its own table under its name, as a setup writes it
        tables[k.name] = list((default_scales or {}).get(k.name) or lay.scales.get(k.scale or "", []))
        k.scale = k.name
    lay.scales = tables
    refs = load_references(calib, calib_dir)
    keep = {n for n in lay.background if n in refs.background}
    if len(keep) < 2:  # too few proven areas left in view: pick new ones from this picture
        lay.background = stove.pick_background(vision.to_gray(frame), stove.stove_area(lay))
        keep = set()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    sub = f"realigned-{stamp}"
    work = out_dir / sub
    n = 1
    while work.exists():
        n += 1
        sub = f"realigned-{stamp}-{n}"
        work = out_dir / sub
    work.mkdir(parents=True)
    try:

        def save(name: str, img: np.ndarray) -> str:
            if not cv2.imwrite(str(work / name), img):
                raise ValueError(f"cannot write {name}")
            return f"{sub}/{name}"

        save("reference.jpg", frame)
        panels = [turn_template(t, move) for t in refs.panels] + [vision.panel_template(frame, lay.panel)]
        templates = [save(f"panel_{i}.png", t) for i, t in enumerate(panels)]
        knob_templates = {
            name: save(f"knob_{name}.png", turn_template(patch, move)) for name, patch in refs.knobs.items()
        }
        background: dict[str, list[str]] = {}
        for area, rect in lay.background.items():
            old = [turn_template(t, room) for t in refs.background[area]] if area in keep else []
            now = vision.background_template(frame, rect)
            background[area] = [save(f"bg_{area}_{i}.png", t) for i, t in enumerate([*old, now])]
        new = Calibration(
            layout=lay,
            templates=templates,
            frame_size=(w, h),
            knob_templates=knob_templates,
            background_templates=background,
        )
        load_references(new, out_dir)  # every file is there
        check = frame.copy()
        for k in lay.knobs:
            vision.knob_overlay(check, k)
        cv2.imwrite(str(work / "calibration_check.jpg"), check)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    stove.install_calibration(new, out_dir, stamp)
    return new, f"{sub}/reference.jpg", report
