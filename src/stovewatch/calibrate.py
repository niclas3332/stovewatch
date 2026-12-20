"""Build config/calibration/ from the layout and reference frames (everything off)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from stovewatch import vision
from stovewatch.layout import Calibration, Layout


def _move(rect, dx: int, dy: int):
    x0, y0, x1, y1 = rect
    return (x0 + dx, y0 + dy, x1 + dx, y1 + dy)


def shift_layout(layout: Layout, dx: int, dy: int) -> Layout:
    return Layout(
        panel=_move(layout.panel, dx, dy),
        lamps={
            n: replace(lamp, pos=(lamp.pos[0] + dx, lamp.pos[1] + dy)) for n, lamp in layout.lamps.items()
        },
        oven_window=_move(layout.oven_window, dx, dy) if layout.oven_window else None,
        knobs=[replace(k, cx=k.cx + dx, cy=k.cy + dy) for k in layout.knobs],
        background={n: _move(r, dx, dy) for n, r in layout.background.items()},
        scales=layout.scales,
        window_shows=layout.window_shows,
        stove=_move(layout.stove, dx, dy) if layout.stove else None,
    )


def previous_shift(layout: Layout, frame: np.ndarray, out_dir: Path) -> tuple[int, int]:
    """Camera shift of `frame` against layout.toml, measured via the previous calibration in out_dir."""
    path = out_dir / "calibration.json"
    if not path.exists():
        return (0, 0)
    old = Calibration.load(path)
    try:
        templates = [_read_gray(out_dir / n) for n in old.templates]
    except ValueError:
        return (0, 0)
    ox, oy = old.layout_shift
    dx, dy, score = vision.align_panel(frame, _move(layout.panel, ox, oy), templates)
    if score < 0.6:
        raise ValueError(
            f"reference does not match the previous calibration (score {score:.2f}); fix layout.toml"
        )
    return (ox + dx, oy + dy)


def calibrate(layout: Layout, references: list[Path], out_dir: Path) -> Calibration:
    """Refine knob geometry on the first reference; store a panel template for every reference.

    First reference: kitchen light on, colour mode, all knobs at 0.
    Further references (e.g. the same scene in IR mode) only add panel templates, so the
    "stove in view" check also works at night.
    """
    if not references:
        raise ValueError("need at least one reference image")
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = [cv2.imread(str(p)) for p in references]
    for path, frame in zip(references, frames, strict=True):
        if frame is None:
            raise ValueError(f"cannot read {path}")

    # The camera may have slipped since layout.toml was written. The previous calibration knows where
    # its panel was; the new reference is aligned to it and the whole layout moves along.
    shift = previous_shift(layout, frames[0], out_dir)
    if shift != (0, 0):
        layout = shift_layout(layout, *shift)
    gray = vision.to_gray(frames[0])
    knobs = [vision.refine_knob(gray, k) for k in layout.knobs]
    refined = Layout(
        panel=layout.panel,
        lamps=layout.lamps,
        oven_window=layout.oven_window,
        knobs=knobs,
        background=layout.background,
        scales=layout.scales,
        window_shows=layout.window_shows,
        stove=layout.stove,
    )

    # Further references may come from an older camera position: cut their templates where their
    # panel actually is (aligned to the first reference).
    first = vision.panel_template(frames[0], layout.panel)
    offsets = [(0, 0)]
    for frame in frames[1:]:
        dx, dy, _ = vision.align_panel(frame, layout.panel, [first])
        offsets.append((dx, dy))

    templates = []
    for i, (frame, (dx, dy)) in enumerate(zip(frames, offsets, strict=True)):
        name = f"panel_{i}.png"
        cv2.imwrite(str(out_dir / name), vision.panel_template(frame, _move(layout.panel, dx, dy)))
        templates.append(name)

    knob_templates = {}
    for k in knobs:
        name = f"knob_{k.name}.png"
        cv2.imwrite(str(out_dir / name), vision.knob_patch(gray, k))
        knob_templates[k.name] = name

    background_templates: dict[str, list[str]] = {}
    for area, rect in layout.background.items():
        background_templates[area] = []
        for i, (frame, (dx, dy)) in enumerate(zip(frames, offsets, strict=True)):
            name = f"bg_{area}_{i}.png"
            cv2.imwrite(str(out_dir / name), vision.background_template(frame, _move(rect, dx, dy)))
            background_templates[area].append(name)

    h, w = frames[0].shape[:2]
    calib = Calibration(
        layout=refined,
        templates=templates,
        frame_size=(w, h),
        knob_templates=knob_templates,
        background_templates=background_templates,
        layout_shift=shift,
    )
    calib.save(out_dir / "calibration.json")

    check = frames[0].copy()
    for k in knobs:
        vision.knob_overlay(check, k)
    for lamp in layout.lamps.values():
        cv2.circle(check, lamp.pos, 10, (0, 0, 255), 1)
    if layout.oven_window:
        x0, y0, x1, y1 = layout.oven_window
        cv2.rectangle(check, (x0, y0), (x1, y1), (255, 0, 0), 2)
    x0, y0, x1, y1 = layout.panel
    cv2.rectangle(check, (x0, y0), (x1, y1), (0, 255, 255), 2)
    cv2.imwrite(str(out_dir / "calibration_check.jpg"), check)
    return calib


@dataclass
class References:
    panels: list[np.ndarray]  # one panel template per reference frame (colour, IR, ...)
    knobs: dict[str, np.ndarray]  # knob name -> gray patch from the first reference
    background: dict[str, list[np.ndarray]]  # area name -> one gray template per reference frame


def _read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"missing calibration file {path}")
    return img


def load_references(calib: Calibration, calib_dir: Path) -> References:
    return References(
        panels=[_read_gray(calib_dir / name) for name in calib.templates],
        knobs={k: _read_gray(calib_dir / name) for k, name in calib.knob_templates.items()},
        background={
            area: [_read_gray(calib_dir / n) for n in names]
            for area, names in calib.background_templates.items()
        },
    )
