"""Turn one frame into a status: hob on, oven on, stove in view."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from stovewatch import vision
from stovewatch.calibrate import References
from stovewatch.layout import Calibration


@dataclass
class Thresholds:
    panel_visible: float = 0.6  # template score at/above this: stove in view (normal ~0.9, IR ~0.96)
    knobs_visible_min: int = 5  # below panel_visible: at least this many knobs must be found
    fallback_margin: int = 20  # shift search radius (px) when the template score is low
    knob_edge_min: float = 0.3  # knob edge pattern vs reference; covered knobs score lower
    lamp_contrast: float = 60.0  # lamp peak minus surrounding panel (off: <15, on: >200)
    hidden_lamp_peak: float = 200.0  # stove hidden: a lamp only counts if it is this bright ...
    hidden_lamp_contrast: float = 100.0  # ... and stands out this much
    hidden_lamp_search: int = 14  # stove hidden: search radius (px) around the last known lamp position
    lamp_peak_dark: float = 80.0  # dark mode: absolute peak brightness of a lit lamp
    knob_turned: float = 0.65  # notch ratio above this: knob is not at 0
    window_lit_ratio: float = 0.8  # colour mode: oven window brightness / panel brightness
    window_lit_ratio_ir: float = 1.6  # IR mode: the glass reflects the IR light, unlit is already ~1.1
    window_lit_dark: float = 30.0  # dark mode: absolute window brightness


@dataclass
class Status:
    time: str
    mode: str  # color / ir / dark
    stove_visible: bool | None
    panel_score: float | None
    shift: tuple[int, int]
    hob_on: bool | None
    oven_on: bool | None
    lamps: dict = field(default_factory=dict)
    oven_window: dict = field(default_factory=dict)
    knobs: dict = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)


def analyze(
    frame: np.ndarray,
    calib: Calibration,
    refs: References,
    th: Thresholds | None = None,
    last_shift: tuple[int, int] = (0, 0),
) -> Status:
    """last_shift: panel shift of the last frame where the stove was visible (used while it is hidden)."""
    th = th or Thresholds()
    lay = calib.layout
    now = datetime.now().isoformat(timespec="seconds")
    mode = vision.lighting_mode(frame)

    if mode == "dark":
        # Black frame: only light sources are visible. No alignment possible, use calibrated positions.
        lamps = {}
        for name, (x, y) in lay.lamps.items():
            peak, contrast = vision.lamp_contrast(frame, x, y)
            lamps[name] = {"on": peak >= th.lamp_peak_dark, "peak": round(peak), "contrast": round(contrast)}
        win = vision.mean_brightness(frame, lay.oven_window)
        window = {"lit": win >= th.window_lit_dark, "brightness": round(win, 1)}
        knobs = {k.name: {"state": "unknown"} for k in lay.knobs}
        return Status(
            time=now,
            mode=mode,
            stove_visible=None,
            panel_score=None,
            shift=(0, 0),
            hob_on=lamps["hob"]["on"],
            oven_on=lamps["oven"]["on"] or window["lit"],
            lamps=lamps,
            oven_window=window,
            knobs=knobs,
            issues=["too_dark_for_knobs"],
        )

    dx, dy, score = vision.align_panel(frame, lay.panel, refs.panels)
    issues: list[str] = []
    present = None
    if score < th.panel_visible:
        # Template match fails under unusual lighting (e.g. only the under-cabinet light on).
        # Second opinion: are the knobs where they should be? Search the shift only nearby.
        dx, dy, _ = vision.align_panel(frame, lay.panel, refs.panels, margin=th.fallback_margin)
        present = vision.knobs_present(frame, lay.knobs, refs.knobs, dx, dy, min_edge_score=th.knob_edge_min)
        if sum(p for p, _ in present) < th.knobs_visible_min:
            # Stove (mostly) hidden. A lamp that is still seen glowing counts anyway: the lamps are the
            # most important signal. Stricter limits here, because whatever covers the panel is unknown.
            lamps = {}
            for name, (x, y) in lay.lamps.items():
                lx, ly = x + last_shift[0], y + last_shift[1]
                peak, contrast = vision.lamp_contrast(frame, lx, ly, search=th.hidden_lamp_search)
                on = peak >= th.hidden_lamp_peak and contrast >= th.hidden_lamp_contrast
                lamps[name] = {"on": on, "peak": round(peak), "contrast": round(contrast)}
            return Status(
                time=now,
                mode=mode,
                stove_visible=False,
                panel_score=round(score, 2),
                shift=(dx, dy),
                hob_on=True if lamps["hob"]["on"] else None,
                oven_on=True if lamps["oven"]["on"] else None,
                lamps=lamps,
                knobs={
                    k.name: {"state": "unknown", "present": p, "edge": e}
                    for k, (p, e) in zip(lay.knobs, present, strict=True)
                },
                issues=["stove_not_visible"],
            )
        issues.append("unusual_lighting")

    lamps = {}
    for name, (x, y) in lay.lamps.items():
        peak, contrast = vision.lamp_contrast(frame, x + dx, y + dy)
        lamps[name] = {"on": contrast >= th.lamp_contrast, "peak": round(peak), "contrast": round(contrast)}

    win = vision.mean_brightness(frame, lay.oven_window, dx, dy)
    panel = max(vision.mean_brightness(frame, lay.panel, dx, dy), 1.0)
    lit_ratio = th.window_lit_ratio_ir if mode == "ir" else th.window_lit_ratio
    window = {"lit": win / panel >= lit_ratio, "brightness": round(win, 1), "ratio": round(win / panel, 2)}

    gray = vision.to_gray(frame)
    # A knob is only read if it is actually seen as a round knob (a person may cover some of them).
    # In IR mode the circle search is unreliable, but the knobs are not read there anyway.
    if mode == "ir":
        present = [(None, None)] * len(lay.knobs)
    elif present is None:
        present = vision.knobs_present(frame, lay.knobs, refs.knobs, dx, dy, min_edge_score=th.knob_edge_min)
    knobs = {}
    for k, (seen, edge) in zip(lay.knobs, present, strict=True):
        ratio = vision.notch_ratio(gray, k, dx, dy)
        if mode == "ir":
            state = "unknown"  # the notch has no contrast under IR light; ratio is kept for data collection
        elif not seen:
            state = "unknown"  # covered
        else:
            state = "turned" if ratio > th.knob_turned else "zero"
        knobs[k.name] = {"state": state, "ratio": round(ratio, 2), "present": seen, "edge": edge}
    if any(p is False for p, _ in present):
        issues.append("knobs_covered")

    def any_turned(kind: str) -> bool:
        return any(knobs[k.name]["state"] == "turned" for k in lay.knobs if k.kind == kind)

    return Status(
        time=now,
        mode=mode,
        stove_visible=True,
        panel_score=round(score, 2),
        shift=(dx, dy),
        hob_on=lamps["hob"]["on"] or any_turned("hob"),
        oven_on=lamps["oven"]["on"] or window["lit"] or any_turned("oven"),
        lamps=lamps,
        oven_window=window,
        knobs=knobs,
        issues=issues,
    )
