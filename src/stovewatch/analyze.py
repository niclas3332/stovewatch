"""Turn one frame into a status: hob on, oven on, stove in view."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from stovewatch import vision
from stovewatch.calibrate import References
from stovewatch.layout import (
    Calibration,
    Layout,
    knob_of_type,
    knob_positions,
    knob_switches,
    off_label,
    scaled,
)
from stovewatch.person import Person, covers


@dataclass
class Thresholds:
    """Pixel values are given for a picture REF_WIDTH (3840) wide and scaled to the real width (layout.scaled)."""

    panel_visible: float = 0.6  # template score at/above this: stove in view (normal ~0.9, IR ~0.96)
    knobs_visible_share: float = 0.8  # below panel_visible: at least this share of the knobs must be found
    fallback_margin: int = 20  # px: shift search radius when the template score is low
    knob_edge_min: float = 0.3  # knob edge pattern vs reference; covered knobs score lower
    lamp_contrast: float = 60.0  # lamp peak minus surrounding panel (off: <15, on: >200)
    hidden_lamp_peak: float = 200.0  # stove hidden: a lamp only counts if it is this bright ...
    hidden_lamp_contrast: float = 100.0  # ... and stands out this much
    hidden_lamp_search: int = 14  # px: stove hidden: search radius around the last known lamp position
    lamp_peak_dark: float = 80.0  # dark mode: absolute peak brightness of a lit lamp
    # colour mode: oven window brightness / panel brightness. Oven light on: ~2.2; unlit at night ~0.4,
    # daylight up to 0.84 (2026-12-20: 0.8 gave dozens of false "oven on" while nobody was there).
    window_lit_ratio: float = 1.4
    window_lit_ratio_ir: float = 1.6  # IR mode: the glass reflects the IR light, unlit is already ~1.1
    window_lit_dark: float = 30.0  # dark mode: absolute window brightness
    no_picture_structure: float = 4.0  # mean edge strength below this: black or covered (scenes: >= 10)
    background_score: float = 0.35  # background area recognised (same place: >= 0.46, moved: <= 0.16)
    background_max_shift: int = 20  # px; a recognised area further away than this counts as moved
    # One area recognised at its own place: the camera has not moved (a moved camera moves every area away). More
    # were asked for before 2026-12-21: with only two areas, one of them misread in daylight was "moved" all day.
    background_min_areas: int = 1
    # Panel brightness below this: the painted line is not read any more (too dim to tell the line from noise);
    # only a knob model that was tested in this light (ml.py) or the lamps decide. Evening kitchen light ~45.
    line_min_light: float = 35.0


# a lamp counts as clearly off / on (a confirmation, a light that overrules the knobs) only this far from the detection
# threshold (contrast). 2026-12: a lit hob lamp never below 63, a dark one below 30 in 90 % of the checks.
LAMP_SURE_OFF, LAMP_SURE_ON = 0.5, 2.0


def lamp_block(info: dict | None, th: Thresholds) -> str | None:
    """Why a lamp's on/off of this check is not certain enough to confirm (None: it is): unread (person in front),
    contrast near the threshold, or the lamp model and the brightness rule disagree."""
    if not info or info.get("on") is None:
        return "person" if info else "missing"
    contrast = info.get("contrast")
    if contrast is None:
        return "unsure"
    if contrast <= th.lamp_contrast * LAMP_SURE_OFF:
        seen = False
    elif contrast >= th.lamp_contrast * LAMP_SURE_ON:
        seen = True
    else:
        return "unsure"
    return None if seen == info["on"] else "disagree"


# the oven light counts as clearly off / on in a confirmation only this far from the detection threshold (ratio of
# window to panel brightness)
WINDOW_SURE_OFF, WINDOW_SURE_ON = 0.7, 1.4


def window_block(info: dict | None, th: Thresholds, mode: str | None = "color") -> str | None:
    """Why the oven light of this check is not certain enough to confirm (None: it is), like lamp_block. mode: the
    picture mode of the check (the night picture has its own threshold)."""
    if not info or info.get("lit") is None:
        return "person" if info else "missing"
    lit_ratio = th.window_lit_ratio_ir if mode == "ir" else th.window_lit_ratio
    ratio = info.get("ratio")
    if ratio is None:
        return "unsure"
    if ratio <= lit_ratio * WINDOW_SURE_OFF:
        seen = False
    elif ratio >= lit_ratio * WINDOW_SURE_ON:
        seen = True
    else:
        return "unsure"
    return None if seen == info["lit"] else "disagree"


# A model reading of another position from this confidence on: the painted line does not count against it (the
# model may not be tested in this light yet, but the line may be the wrong one: a new marking on the knob).
LINE_VETO_CONF = 0.5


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
    camera: str = "in_place"  # in_place / moved / no_picture (black or covered: decide with HA context) / unknown (dark)
    background: dict = field(default_factory=dict)
    hob_level: str | None = None  # highest level of the hob knobs that could be read
    oven_temp: str | None = None  # oven temperature knob position ("0", "50", ... "max")
    oven_mode: str | None = None  # oven function knob position
    person: bool | None = None  # None: person detection did not run
    people: list = field(default_factory=list)  # [{"box": [x0, y0, x1, y1], "score": ...}]
    why: dict = field(default_factory=dict)  # part -> signals behind hob_on / oven_on (see `why`)
    light: float | None = None  # mean brightness of the panel (learn.light_text: dark < 35 < medium < 65 ...)


def why(part: str, on: bool | None, calib: Calibration, lamps: dict, window: dict, knobs: dict) -> list[str]:
    """The signals behind an on/off decision, for the UI and the events:

    on:  "lamp", "window" (oven light), "knob:<name>:<level>" (knob read away from its off position)
    off: "lamp_off", "window_dark", "knobs_zero"
    """
    if on is None:
        return []
    lay = calib.layout
    mine = [(name, lamp) for name, lamp in lay.lamps.items() if part in lamp.parts]
    lit = window.get("lit") if part == "oven" and lay.oven_window is not None else None
    switch = [k for k in lay.knobs if k.kind == part and knob_switches(k)]
    if on:
        lamp_lit = any((lamps.get(name) or {}).get("on") for name, _ in mine)
        out = ["lamp"] * lamp_lit + ["window"] * bool(lit)
        for k in switch:
            knob = knobs.get(k.name) or {}
            # a knob is a reason only with its reading (log lines of older versions may say "turned" without one)
            if knob.get("state") == "turned" and knob.get("level") not in (None, off_label(k, lay)):
                out.append(f"knob:{k.name}:{knob['level']}")
        return out
    # off: only lights that are lit the whole time the part is on ("heating" lamps go out when hot)
    lamp_dark = any(lamp.shows == "on" and (lamps.get(name) or {}).get("on") is False for name, lamp in mine)
    out = ["lamp_off"] * lamp_dark + ["window_dark"] * (lit is False and lay.window_shows == "on")
    if switch and all((knobs.get(k.name) or {}).get("state") == "zero" for k in switch):
        out.append("knobs_zero")
    return out


def _rank(level: str, positions: list[str]) -> int:
    """Order of a level: its place in the knob's positions (a knob without positions: the number itself)."""
    if level in positions:
        return positions.index(level)
    return int(level) if level.isdigit() else -1


def nearest_label(scale: list[tuple[float, str]], angle: float) -> str:
    """Table entry with the smallest circular distance to the measured angle."""
    return min(scale, key=lambda e: abs((angle - e[0] + 180) % 360 - 180))[1]


def light_signals(
    part: str, lay: Layout, lamps: dict, window_lit: bool | None, others_off=lambda part: False
) -> tuple[list[bool | None], list[bool | None]]:
    """Readings of the lights for one part: (lit, dark).

    lit: readings that show the part on when lit. A lamp shared by hob and oven only counts for this part if
    every other part of it is known to be off (others_off). dark: readings that show the part off when dark
    (only lights with shows = "on"; a "heating" lamp goes out once the oven is hot).
    """
    lit: list[bool | None] = []
    dark: list[bool | None] = []
    for name, lamp in lay.lamps.items():
        if part not in lamp.parts:
            continue
        seen = lamps.get(name, {}).get("on")
        if all(p == part or others_off(p) for p in lamp.parts):
            lit.append(seen)
        if lamp.shows == "on":
            dark.append(seen)
    if part == "oven" and lay.oven_window is not None:
        lit.append(window_lit)
        if lay.window_shows == "on":
            dark.append(window_lit)
    return lit, dark


def lights_only(part: str, lay: Layout, lamps: dict, window_lit: bool | None, allow_off: bool) -> bool | None:
    """Part state from the lights alone (no knobs readable): on if one is lit, off only if allow_off and every
    light that shows "off" is dark."""
    lit, dark = light_signals(part, lay, lamps, window_lit)
    if any(lit):
        return True
    if allow_off and dark and all(v is False for v in dark):
        return False
    return None


def knobs_off(lay: Layout, knobs: dict, part: str) -> bool:
    """Every knob that switches this part on is read and clearly at 0 (False if the part has no knobs)."""
    switch = [k for k in lay.knobs if k.kind == part and knob_switches(k)] or [
        k for k in lay.knobs if k.kind == part
    ]
    return bool(switch) and all(
        knobs[k.name]["state"] == "zero" and knobs[k.name].get("level") in (None, off_label(k, lay))
        for k in switch
    )


def lights_say_off(
    part: str, lay: Layout, lamps: dict, window: dict, th: Thresholds, mode: str = "color"
) -> str | None:
    """Do the lights that are lit the whole time this part is on (lamps and oven light that show "on") say it is
    off? "sure": every one of them seen and clearly dark (lamp_block / window_block); "unsure": all dark, but one
    near its threshold; None: there are none, one is not seen, or one is lit."""
    infos: list[tuple[dict | None, str | None]] = [
        (lamps.get(name), lamp_block(lamps.get(name), th))
        for name, lamp in lay.lamps.items()
        if part in lamp.parts and lamp.shows == "on"
    ]
    if part == "oven" and lay.oven_window is not None and lay.window_shows == "on":
        infos.append(({"on": window.get("lit")} if window else None, window_block(window or None, th, mode)))
    if not infos or any((info or {}).get("on") is not False for info, _ in infos):
        return None
    return "sure" if all(block is None for _, block in infos) else "unsure"


def part_on(
    part: str,
    lay: Layout,
    lamps: dict,
    window_lit: bool | None,
    knobs: dict,
    issues: list[str],
    lights_off: str | None = None,
) -> bool | None:
    """On if a light or a switching knob says so. Off if every light that shows "off" was seen dark, or every
    switching knob is seen at 0 (oven: the function knob). Otherwise (something hidden): unknown.

    A light seen while every knob of this part is clearly at 0: one of the two readings is wrong. That is
    reported as an issue and the state stays unknown, so the tracker keeps what it saw before.

    The other way round, a knob read away from 0 while every light that is lit the whole time the part is on is
    dark (lights_off, from lights_say_off): reported as an issue too. Clearly dark lights win: a lamp cannot look
    dark while it is lit, a knob reading can be wrong (a new marking, a model that never saw it). The knobs of the
    part lose their level ("overruled") and the part is off. Lights only near their threshold: unknown.
    """
    row = [k for k in lay.knobs if k.kind == part]
    # Only knobs that switch the part on count (oven: the function knob, not the temperature).
    switch = [k for k in row if knob_switches(k)] or row
    states = [knobs[k.name]["state"] for k in switch]
    # One knob of the row hidden (an arm or body passing close to the camera) blurs its neighbours too:
    # then "turned" of this row does not count, the lights decide.
    trusted = bool(row) and all(knobs[k.name]["state"] != "unknown" for k in row)
    lit, dark = light_signals(part, lay, lamps, window_lit, lambda other: knobs_off(lay, knobs, other))
    if any(lit) and knobs_off(lay, knobs, part):
        issues.append(f"{part}_light_knobs_off")
        return None
    if any(lit):
        return True
    if "turned" in states and trusted:
        if lights_off is None:
            return True
        issues.append(f"{part}_knobs_on_light_off")
        if lights_off != "sure":
            return None
        for k in row:
            knob = knobs[k.name]
            if knob["state"] == "turned":
                knob["state"] = "unknown"
                knob["overruled"] = "light_off"
                if knob.get("level_by") == "line":
                    knob["line_level"] = knob["level"]
                knob.pop("level", None)
                knob.pop("level_by", None)
        return False
    # off from the knobs only if the whole row is readable (a hidden knob next to it: rather unknown)
    if (dark and all(v is False for v in dark)) or (trusted and all(st == "zero" for st in states)):
        return False
    return None


def use_ml(
    lay: Layout,
    knobs: dict,
    lamps: dict,
    window: dict,
    found: dict,
    light: float | None,
    th: Thresholds,
    mode: str = "color",
) -> None:
    """Final readings from the classic detection and the trained models (ml.py), in place:

    - a knob model reading counts if it is reliable (tested in this light, confident): level and zero/turned come
      from it ("level_by": "ml"; the line reading stays as "line_level" / "line_state");
    - else the line on the knob, if the panel is bright enough (line_min_light);
    - else no level and the knob is unknown (darkness: only lights decide).
    A model reading of another position (confidence >= LINE_VETO_CONF, even if not tested in this light) keeps the
    line from counting: the knob is unknown ("disagree"). A reliable "covered" model that sees the knob covered makes
    it unreadable. Lamp and oven window models replace
    the brightness rule where they are reliable. Every model reading is kept as "ml" for the UI and the logs.
    """
    by_name = {k.name: k for k in lay.knobs}
    for name, r in (found.get("knobs") or {}).items():
        knob = knobs.get(name)
        if knob is None or name not in by_name:
            continue
        knob["ml"] = r
        covered = r.get("covered") or {}
        if covered.get("reliable") and covered.get("label") == "yes":
            knob["line_state"] = knob["state"]
            knob["state"] = "unknown"
            if knob.get("level") is not None:
                knob["line_level"] = knob.pop("level")
            knob["covered_by"] = "ml"
            continue
        if r.get("reliable") and r.get("level") is not None:
            if knob.get("level") is not None:
                knob["line_level"] = knob["level"]
            knob["level"] = r["level"]
            knob["level_by"] = "ml"
            knob["line_state"] = knob["state"]
            knob["state"] = "zero" if r["level"] == off_label(by_name[name], lay) else "turned"
        elif (
            r.get("level") is not None
            and (r.get("confidence") or 0) >= LINE_VETO_CONF
            and knob.get("level") is not None
            and str(r["level"]) != str(knob["level"])
        ):
            # model and line see different positions: neither counts, the lights decide (2026-12-21: tape on the
            # knobs beside the old printed line; the line read every knob one step too far, the model was right)
            knob["line_level"] = knob.pop("level")
            knob["line_state"] = knob["state"]
            knob["state"] = "unknown"
            knob["disagree"] = True
    for knob in knobs.values():
        if knob.get("level") is None or knob.get("level_by"):
            continue
        # line_min_light is about a dim colour picture; the night picture (IR) has its own exposure, there only the
        # contrast of the line counts (vision.MARK_MIN_DEPTH)
        if mode == "color" and light is not None and light < th.line_min_light:
            knob["line_level"] = knob.pop("level")
            knob["line_state"] = knob["state"]
            knob["state"] = "unknown"
            knob["too_dark"] = True
        else:
            knob["level_by"] = "line"
    for name, r in (found.get("lamps") or {}).items():
        if name in lamps:
            lamps[name]["ml"] = r
            if r.get("reliable"):
                lamps[name]["classic"] = lamps[name]["on"]
                lamps[name]["on"] = r["label"] == "on"
    r = found.get("window")
    if r and window:
        window["ml"] = r
        if r.get("reliable"):
            window["classic"] = window["lit"]
            window["lit"] = r["label"] == "on"


def camera_position(
    frame: np.ndarray, calib: Calibration, refs: References, th: Thresholds, mode: str
) -> tuple[str, dict]:
    """Has the camera moved? Checks areas away from the stove, so a person in front does not count.
    "unknown" in a dark picture: only lights are seen there, no area can be recognised."""
    structure = vision.structure(frame)
    if structure < th.no_picture_structure:
        return "no_picture", {"structure": round(structure, 1)}
    if mode == "dark":
        return "unknown", {"structure": round(structure, 1)}
    areas = {}
    in_place = 0
    for name, rect in calib.layout.background.items():
        score, dx, dy = vision.match_background(frame, rect, refs.background.get(name, []))
        limit = scaled(th.background_max_shift, frame.shape[1])
        ok = score >= th.background_score and max(abs(dx), abs(dy)) <= limit
        in_place += ok
        areas[name] = {"score": round(score, 2), "shift": (dx, dy), "in_place": ok}
    position = "in_place" if in_place >= th.background_min_areas else "moved"
    return position, {"structure": round(structure, 1), "areas": areas}


# ml(frame, layout, knobs, mode, shift, light) -> {"knobs": {name: {...}}, "lamps": {...}, "window": {...}}
MlReader = Callable[..., dict]


def analyze(
    frame: np.ndarray,
    calib: Calibration,
    refs: References,
    th: Thresholds | None = None,
    last_shift: tuple[int, int] = (0, 0),
    people: list[Person] | None = None,
    ml: MlReader | None = None,
) -> Status:
    """Status of one frame, with the signals behind the on/off decisions (Status.why).
    ml: trained models (ml.Reader.read); their reliable readings replace the classic ones (see use_ml)."""
    s = _analyze(frame, calib, refs, th, last_shift, people, ml)
    s.why = {
        part: why(part, getattr(s, f"{part}_on"), calib, s.lamps, s.oven_window, s.knobs)
        for part in ("hob", "oven")
    }
    return s


def _analyze(
    frame: np.ndarray,
    calib: Calibration,
    refs: References,
    th: Thresholds | None = None,
    last_shift: tuple[int, int] = (0, 0),
    people: list[Person] | None = None,
    ml: MlReader | None = None,
) -> Status:
    """last_shift: panel shift of the last frame where the stove was visible (used while it is hidden).
    people: result of the person detection, None if it did not run.
    """
    th = th or Thresholds()
    lay = calib.layout
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    mode = vision.lighting_mode(frame)
    camera, background = camera_position(frame, calib, refs, th, mode)
    cam_issues = {"moved": ["camera_moved"], "no_picture": ["no_picture"]}.get(camera, [])
    person_info = {
        "person": None if people is None else bool(people),
        "people": [{"box": list(p.box), "score": p.score} for p in people or []],
    }

    if mode == "dark":
        # Black frame: only light sources are visible. No alignment possible, use calibrated positions.
        lamps = {}
        for name, lamp in lay.lamps.items():
            peak, contrast = vision.lamp_contrast(frame, *lamp.pos, search=lamp.r, r=lamp.r)
            lamps[name] = {"on": peak >= th.lamp_peak_dark, "peak": round(peak), "contrast": round(contrast)}
        window = {}
        if lay.oven_window:
            win = vision.mean_brightness(frame, lay.oven_window)
            window = {"lit": win >= th.window_lit_dark, "brightness": round(win, 1)}
        knobs = {k.name: {"state": "unknown"} for k in lay.knobs}
        return Status(
            time=now,
            mode=mode,
            stove_visible=None,
            panel_score=None,
            shift=(0, 0),
            hob_on=lights_only("hob", lay, lamps, window.get("lit"), allow_off=True),
            oven_on=lights_only("oven", lay, lamps, window.get("lit"), allow_off=True),
            lamps=lamps,
            oven_window=window,
            knobs=knobs,
            issues=["too_dark_for_knobs", *cam_issues],
            camera=camera,
            background=background,
            **person_info,
        )

    dx, dy, score = vision.align_panel(frame, lay.panel, refs.panels)
    issues: list[str] = list(cam_issues)
    present = None
    if score < th.panel_visible:
        # Template match fails under unusual lighting (e.g. only the under-cabinet light on).
        # Second opinion: are the knobs where they should be? Search the shift only nearby.
        margin = scaled(th.fallback_margin, frame.shape[1])
        dx, dy, _ = vision.align_panel(frame, lay.panel, refs.panels, margin=margin)
        present = vision.knobs_present(frame, lay.knobs, refs.knobs, dx, dy, min_edge_score=th.knob_edge_min)
        if sum(p for p, _, _ in present) < math.ceil(th.knobs_visible_share * len(lay.knobs)):
            # Stove (mostly) hidden. A lamp that is still seen glowing counts anyway: the lamps are the
            # most important signal. Stricter limits here, because whatever covers the panel is unknown.
            lamps = {}
            for name, lamp in lay.lamps.items():
                lx, ly = lamp.pos[0] + last_shift[0], lamp.pos[1] + last_shift[1]
                search = max(scaled(th.hidden_lamp_search, frame.shape[1]), lamp.r)
                peak, contrast = vision.lamp_contrast(frame, lx, ly, search=search, r=lamp.r)
                on = peak >= th.hidden_lamp_peak and contrast >= th.hidden_lamp_contrast
                lamps[name] = {"on": on, "peak": round(peak), "contrast": round(contrast)}
            return Status(
                time=now,
                mode=mode,
                stove_visible=False,
                panel_score=round(score, 2),
                shift=(dx, dy),
                hob_on=lights_only("hob", lay, lamps, None, allow_off=False),
                oven_on=lights_only("oven", lay, lamps, None, allow_off=False),
                lamps=lamps,
                knobs={
                    k.name: {"state": "unknown", "present": p, "edge": e, "skin": sk}
                    for k, (p, e, sk) in zip(lay.knobs, present, strict=True)
                },
                # Camera in place but stove not visible: something (someone) stands in front of it.
                issues=[
                    "stove_not_visible",
                    *(["stove_covered"] if camera == "in_place" else []),
                    *cam_issues,
                ],
                camera=camera,
                background=background,
                **person_info,
            )
        issues.append("unusual_lighting")

    def behind_person(x: float, y: float) -> bool:
        return any(covers(p.box, x, y) for p in people or [])

    # Something behind a person can still be seen glowing, but "not glowing" means nothing there.
    lamps = {}
    for name, lamp in lay.lamps.items():
        x, y = lamp.pos
        peak, contrast = vision.lamp_contrast(frame, x + dx, y + dy, search=lamp.r, r=lamp.r)
        on: bool | None = contrast >= th.lamp_contrast
        if not on and behind_person(x + dx, y + dy):
            on = None
        lamps[name] = {"on": on, "peak": round(peak), "contrast": round(contrast)}

    light = vision.mean_brightness(frame, lay.panel, dx, dy)
    window: dict = {}
    if lay.oven_window:
        win = vision.mean_brightness(frame, lay.oven_window, dx, dy)
        panel = max(light, 1.0)
        lit_ratio = th.window_lit_ratio_ir if mode == "ir" else th.window_lit_ratio
        lit: bool | None = win / panel >= lit_ratio
        wx0, wy0, wx1, wy1 = lay.oven_window
        if not lit and behind_person((wx0 + wx1) / 2 + dx, (wy0 + wy1) / 2 + dy):
            lit = None
        window = {"lit": lit, "brightness": round(win, 1), "ratio": round(win / panel, 2)}

    gray = vision.to_gray(frame)
    # A knob is only read if it is actually seen as a round knob (a person may cover some of them).
    if present is None:
        present = vision.knobs_present(frame, lay.knobs, refs.knobs, dx, dy, min_edge_score=th.knob_edge_min)
    knobs = {}
    for k, (seen, edge, skin) in zip(lay.knobs, present, strict=True):
        # A knob inside a person's box is not read: fabric or a hand can look like a knob line.
        by_person = behind_person(k.cx + dx, k.cy + dy)
        # zero / turned only from a reading of the knob position (the line here, the trained model in use_ml);
        # without one the knob is unknown and the lights decide
        knobs[k.name] = {
            "state": "unknown",
            "present": seen,
            "edge": edge,
            "skin": skin,
            "person": by_person,
        }
        if k.mark_deg is not None and mode in vision.READABLE_MODES and seen and not by_person:
            # Knob position from the painted line: clockwise angle from 0, then the nearest table entry.
            mark, depth = vision.find_mark(gray, k, dx, dy)
            knobs[k.name]["line_depth"] = round(depth, 3)  # contrast of the line, also when too weak to count
            if depth >= vision.MARK_MIN_DEPTH:
                angle = (mark - k.mark_deg) % 360
                knobs[k.name]["angle"] = round(angle)
                knobs[k.name]["mark_depth"] = round(depth, 2)
                if k.scale in lay.scales:
                    level = nearest_label(lay.scales[k.scale], angle)
                    knobs[k.name]["level"] = level
                    knobs[k.name]["state"] = "zero" if level == off_label(k, lay) else "turned"
    if any(p is False for p, _, _ in present):
        issues.append("knobs_covered")
    # A hand reaching for one knob passes over its neighbours: one knob of a row covered means something is in
    # front of that row, so no level is read from it (part_on does the same for the on/off decision).
    # 2026-12-20 18:21:06-07: hob_1 and hob_2 covered by a hand, hob_3 (at 0) read "9" twice from the hand's edge.
    for kind in {k.kind for k in lay.knobs}:
        row = [k for k in lay.knobs if k.kind == kind]
        if any(knobs[k.name]["present"] is False for k in row):
            for k in row:
                if knobs[k.name].pop("level", None) is not None:
                    knobs[k.name]["row_covered"] = True
                    knobs[k.name]["state"] = "unknown"
    if any(v["person"] for v in knobs.values()):
        issues.append("person_in_front")
    found = ml(frame, lay, knobs, mode, (dx, dy), light) if ml else {}
    use_ml(lay, knobs, lamps, window, found, light, th, mode)
    # before the levels: clearly dark lights take the level of knobs that read "on" (part_on)
    hob_on, oven_on = (
        part_on(
            p, lay, lamps, window.get("lit"), knobs, issues, lights_say_off(p, lay, lamps, window, th, mode)
        )
        for p in ("hob", "oven")
    )

    # highest hob level: by its place in the knob's positions (labels need not be numbers, e.g. a boost "P")
    hob_levels = [
        (_rank(lv, knob_positions(k, lay)), lv)
        for k in lay.knobs
        if k.kind == "hob" and (lv := knobs[k.name].get("level")) is not None
    ]
    temp_knob, mode_knob = knob_of_type(lay, "temperature"), knob_of_type(lay, "mode")
    return Status(
        time=now,
        mode=mode,
        stove_visible=True,
        hob_level=max(hob_levels)[1] if hob_levels else None,
        oven_temp=knobs[temp_knob.name].get("level") if temp_knob else None,
        oven_mode=knobs[mode_knob.name].get("level") if mode_knob else None,
        panel_score=round(score, 2),
        shift=(dx, dy),
        hob_on=hob_on,
        oven_on=oven_on,
        lamps=lamps,
        oven_window=window,
        knobs=knobs,
        issues=issues,
        camera=camera,
        background=background,
        light=round(light, 1),
        **person_info,
    )
