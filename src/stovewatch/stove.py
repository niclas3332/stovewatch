"""Description of one stove as seen by one camera (the "setup"), made in the web UI by marking the parts on a still.

A setup is plain JSON. Positions are fractions of the picture (x of the width, y of the height, radius of the
width), so it does not depend on the stream resolution:

    {
      "version": 1,
      "stove": [x0, y0, x1, y1],                 # the whole stove: hob with what stands on it, panel, oven (cooking
                                                 # photos, stove photo); the setup page shows only this part
      "panel": [x0, y0, x1, y1],                 # control panel incl. knobs and lamps (alignment, "stove in view")
      "knobs": [{"name": "hob_1", "type": "plate", "positions": ["0", ..., "9"], "plate": "front_left",
                 "center": [x, y], "r": r}, ...],
      "lamps": [{"name": "hob", "pos": [x, y], "parts": ["hob"], "shows": "on"}, ...],
      "oven_window": {"rect": [x0, y0, x1, y1], "shows": "on"} | null,
    }

Knob types: "plate" (a hob plate, positions "0".."n"), "temperature" and "mode" (oven). Lamp "shows":
"on" (lit exactly while the part is on), "heating" (lit only while heating), "always" (power lamp, lit whenever the
stove has power: no signal, kept only so the marking is not lost). The oven window may be missing.

Knob names stay the same across setups: a knob marked where a knob of the previous setup was takes over its name,
so its learned table, learning runs, training pictures and history carry on (`carry_names`).
"""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stovewatch import vision
from stovewatch.calibrate import calibrate, load_references
from stovewatch.layout import (
    KNOB_TYPES,
    LAMP_R,
    PARTS,
    REF_WIDTH,
    Calibration,
    Knob,
    Lamp,
    Layout,
    Rect,
    knob_positions,
    knob_type,
)

VERSION = 1
LAMP_SHOWS = ("on", "heating", "always")
WINDOW_SHOWS = ("on", "heating")
PLATE_PLACES = (
    "front_left",
    "back_left",
    "back_right",
    "front_right",
    "middle",
    "front",
    "back",
    "left",
    "right",
)
# Names given to oven knobs marked without a name (ids only: what a knob does comes from its type, never its name).
OVEN_NAMES = {"temperature": "oven_temp", "mode": "oven_function"}
SCALE = 10000  # relative positions are stored with 4 decimals


class SetupError(ValueError):
    """A setup that cannot be used. The message (English) is for logs and the API; `code` and `params` let the setup
    page show it in the user's language and lead to the step to fix (see web/src/lib/setupRules.ts).
    status: HTTP status of the answer (400 wrong setup, 409 not possible right now)."""

    def __init__(self, code: str, message: str, status: int = 400, **params):
        super().__init__(message)
        self.code = code
        self.params = params
        self.status = status


def _num(v, where: str, part: str = "value") -> float:
    if not isinstance(v, int | float) or isinstance(v, bool) or not 0 <= v <= 1:
        raise SetupError("bad_value", f"{where}: must be a number between 0 and 1", part=part)
    return float(v)


def _rect(v, where: str, part: str = "value") -> list[float]:
    if not isinstance(v, list | tuple) or len(v) != 4:
        raise SetupError("bad_value", f"{where}: must be [x0, y0, x1, y1]", part=part)
    r = [_num(x, where, part) for x in v]
    if r[2] <= r[0] or r[3] <= r[1]:
        raise SetupError("bad_value", f"{where}: x1/y1 must be right of/below x0/y0", part=part)
    return r


def _point(v, where: str, part: str = "value") -> list[float]:
    if not isinstance(v, list | tuple) or len(v) != 2:
        raise SetupError("bad_value", f"{where}: must be [x, y]", part=part)
    return [_num(x, where, part) for x in v]


def check_setup(
    data: dict, reserved: set[str] | frozenset[str] = frozenset(), require_stove: bool = False
) -> dict:
    """The setup cleaned up; SetupError (a ValueError: code, params, readable message) if something is missing or
    wrong.

    reserved: names a new plate knob must not get (knobs of earlier setups with learned data: a new knob at
    another spot must not inherit their tables and pictures). require_stove: the stove area must be marked (setup
    page); without it (older setups) "stove" is None and the stove crop is worked out from panel and oven window."""
    if not isinstance(data, dict):
        raise SetupError("bad_value", "setup must be an object", part="setup")
    out: dict = {"version": VERSION}
    if data.get("stove") is not None or require_stove:
        if data.get("stove") is None:
            raise SetupError("no_stove", "stove area: mark the whole stove first")
        out["stove"] = _rect(data.get("stove"), "stove area", "stove")
    else:
        out["stove"] = None
    if data.get("panel") is None:
        raise SetupError("no_panel", "panel: mark the control panel")
    out["panel"] = _rect(data.get("panel"), "panel", "panel")
    if out["stove"] and not _inside(out["panel"], out["stove"]):
        raise SetupError(
            "panel_outside",
            "panel: must lie inside the stove area (mark the stove area larger or the panel again)",
        )
    knobs = data.get("knobs") or []
    if not isinstance(knobs, list) or not knobs:
        raise SetupError("no_knobs", "mark at least one knob")
    names: set[str] = set()
    out["knobs"] = []
    for i, k in enumerate(knobs):
        where = f"knob {i + 1}"
        if not isinstance(k, dict):
            raise SetupError("bad_value", f"{where}: must be an object", part="knob", n=i + 1)
        kind = k.get("type")
        if kind not in KNOB_TYPES:
            raise SetupError("knob_type", f"{where}: type must be one of {', '.join(KNOB_TYPES)}", n=i + 1)
        positions = k.get("positions")
        if (
            not isinstance(positions, list)
            or len(positions) < 2
            or len({str(p) for p in positions}) != len(positions)
        ):
            raise SetupError(
                "knob_positions", f"{where}: needs at least two different positions, off first", n=i + 1
            )
        r = _num(k.get("r"), f"{where} radius", "knob")
        if r <= 0:
            raise SetupError("knob_radius", f"{where}: radius must be above 0", n=i + 1)
        name = k.get("name")
        if name is not None and (not isinstance(name, str) or not name.replace("_", "").isalnum()):
            raise SetupError(
                "bad_value", f"{where}: name may only contain letters, digits and _", part="knob"
            )
        if name in names:
            raise SetupError("bad_value", f"{where}: name {name} used twice", part="knob")
        if name:
            names.add(name)
        plate = k.get("plate")
        if kind == "plate" and plate is not None and plate not in PLATE_PLACES:
            raise SetupError(
                "knob_plate", f"{where}: plate must be one of {', '.join(PLATE_PLACES)}", n=i + 1
            )
        out["knobs"].append(
            {
                "name": name,
                "type": kind,
                "positions": [str(p) for p in positions],
                "plate": plate if kind == "plate" else None,
                "center": _point(k.get("center"), f"{where} centre", "knob"),
                "r": r,
            }
        )
    for kind in ("temperature", "mode"):
        if sum(k["type"] == kind for k in out["knobs"]) > 1:
            raise SetupError("two_oven_knobs", f"only one {kind} knob is supported", kind=kind)
    out["lamps"] = []
    lamp_names: set[str] = set()
    for i, lamp in enumerate(data.get("lamps") or []):
        where = f"lamp {i + 1}"
        parts = lamp.get("parts") if isinstance(lamp, dict) else None
        if not isinstance(parts, list) or not parts or set(parts) - set(PARTS):
            raise SetupError("lamp_parts", f"{where}: parts must be a list of {', '.join(PARTS)}", n=i + 1)
        if lamp.get("shows") not in LAMP_SHOWS:
            raise SetupError("lamp_shows", f"{where}: shows must be one of {', '.join(LAMP_SHOWS)}", n=i + 1)
        name = lamp.get("name") or f"lamp_{i + 1}"
        if not isinstance(name, str) or not name.replace("_", "").isalnum() or name in lamp_names:
            raise SetupError(
                "bad_value", f"{where}: name must be unique and only letters, digits and _", part="lamp"
            )
        lamp_names.add(name)
        out["lamps"].append(
            {
                "name": name,
                "pos": _point(lamp.get("pos"), where, "lamp"),
                "parts": list(parts),
                "shows": lamp["shows"],
                # radius (fraction of the picture width); setups from before lamps had a size: LAMP_R
                "r": _num(lamp.get("r", LAMP_R / REF_WIDTH), f"{where} size", "lamp"),
            }
        )
    window = data.get("oven_window")
    if window:
        if window.get("shows", "on") not in WINDOW_SHOWS:
            raise SetupError(
                "bad_value", f"oven window: shows must be one of {', '.join(WINDOW_SHOWS)}", part="window"
            )
        out["oven_window"] = {
            "rect": _rect(window.get("rect"), "oven window", "window"),
            "shows": window.get("shows", "on"),
        }
    else:
        out["oven_window"] = None
    give_names(out, reserved)
    return out


def _inside(inner: list[float], outer: list[float], tolerance: float = 0.002) -> bool:
    return (
        inner[0] >= outer[0] - tolerance
        and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance
        and inner[3] <= outer[3] + tolerance
    )


def give_names(setup: dict, reserved: set[str] | frozenset[str] = frozenset()) -> None:
    """Knobs without a name: plates hob_1, hob_2, ... (the next free number, not a reserved one), oven knobs
    oven_temp/oven_function (fixed names: there is only one of each)."""
    used = {k["name"] for k in setup["knobs"] if k["name"]} | set(reserved)
    n = 0
    for k in setup["knobs"]:
        if k["name"]:
            continue
        if k["type"] in OVEN_NAMES and OVEN_NAMES[k["type"]] not in used:
            k["name"] = OVEN_NAMES[k["type"]]
        else:
            while True:
                n += 1
                candidate = f"hob_{n}" if k["type"] == "plate" else f"{OVEN_NAMES[k['type']]}_{n}"
                if candidate not in used:
                    break
            k["name"] = candidate
        used.add(k["name"])


def _abs_rect(r: list[float], w: int, h: int) -> Rect:
    return (round(r[0] * w), round(r[1] * h), round(r[2] * w), round(r[3] * h))


def _rel(v: float, size: int) -> float:
    return round(v / size * SCALE) / SCALE


def to_layout(setup: dict, size: tuple[int, int], scales: dict | None = None) -> Layout:
    """Layout in pixels of a picture of `size` (width, height). Lamps that are always lit are no signal and left out.

    scales: position tables per knob name ([(angle, label), ...]) to keep, e.g. the ones of the previous layout;
    knobs without one get an even spread over 270 degrees (replaced by learning the knob).
    """
    w, h = size
    scales = scales or {}
    knobs = []
    out_scales = {}
    for k in setup["knobs"]:
        name = k["name"]
        table = scales.get(name)
        if not table or [label for _, label in table] != k["positions"]:
            n = len(k["positions"])
            table = [(round(270 * i / (n - 1), 1), p) for i, p in enumerate(k["positions"])]
        out_scales[name] = list(table)
        knobs.append(
            Knob(
                name=name,
                kind="hob" if k["type"] == "plate" else "oven",
                cx=round(k["center"][0] * w, 1),
                cy=round(k["center"][1] * h, 1),
                r=round(k["r"] * w, 1),
                scale=name,
                refine=False,  # the user marked centre and radius on this very picture
                type=k["type"],
                positions=list(k["positions"]),
                plate=k.get("plate"),
            )
        )
    lamps = {
        lamp["name"]: Lamp(
            pos=(round(lamp["pos"][0] * w), round(lamp["pos"][1] * h)),
            parts=lamp["parts"],
            shows=lamp["shows"],
            r=max(2, round(lamp.get("r", LAMP_R / REF_WIDTH) * w)),
        )
        for lamp in setup["lamps"]
        if lamp["shows"] != "always"
    }
    window = setup.get("oven_window")
    return Layout(
        stove=_abs_rect(setup["stove"], w, h) if setup.get("stove") else None,
        panel=_abs_rect(setup["panel"], w, h),
        lamps=lamps,
        oven_window=_abs_rect(window["rect"], w, h) if window else None,
        window_shows=window["shows"] if window else "on",
        knobs=knobs,
        scales=out_scales,
    )


def from_calibration(calib: Calibration) -> dict:
    """Setup of an installation made before setups existed (layout.toml + calibration), same names."""
    lay = calib.layout
    w, h = calib.frame_size
    knobs = []
    for k in lay.knobs:
        kind = knob_type(k)
        knobs.append(
            {
                "name": k.name,
                "type": kind,
                "positions": knob_positions(k, lay),
                "plate": k.plate if kind == "plate" else None,
                "center": [_rel(k.cx, w), _rel(k.cy, h)],
                "r": _rel(k.r, w),
            }
        )
    x0, y0, x1, y1 = lay.panel
    win = lay.oven_window
    return check_setup(
        {
            "stove": stove_rel(lay, (w, h)),
            "panel": [_rel(x0, w), _rel(y0, h), _rel(x1, w), _rel(y1, h)],
            "knobs": knobs,
            "lamps": [
                {
                    "name": n,
                    "pos": [_rel(lamp.pos[0], w), _rel(lamp.pos[1], h)],
                    "parts": lamp.parts,
                    "shows": lamp.shows,
                    "r": _rel(lamp.r, w),
                }
                for n, lamp in lay.lamps.items()
            ],
            "oven_window": {
                "rect": [_rel(win[0], w), _rel(win[1], h), _rel(win[2], w), _rel(win[3], h)],
                "shows": lay.window_shows,
            }
            if win
            else None,
        }
    )


def stove_rel(lay: Layout, size: tuple[int, int]) -> list[float]:
    """The stove area of a layout as fractions of the picture: the marked one, else today's crop (panel and oven
    window), always with the panel inside."""
    w, h = size
    sx0, sy0, sx1, sy1 = vision.stove_rect(lay, (0, 0), w, h)
    x0, y0, x1, y1 = lay.panel
    sx0, sy0, sx1, sy1 = min(sx0, x0), min(sy0, y0), max(sx1, x1), max(sy1, y1)
    return [_rel(sx0, w), _rel(sy0, h), _rel(sx1, w), _rel(sy1, h)]


def carry_names(setup: dict, old: dict | None) -> dict[str, str]:
    """Give every newly marked knob the name of the knob of the previous setup at the same spot (same type and
    positions; centres closer than the larger radius). Returns {new name: old name} for the carried ones.
    Lamps at the same spot keep their name too. Run before check_setup names the rest."""
    if not old:
        return {}
    carried: dict[str, str] = {}
    taken: set[str] = set()
    matched: list[dict] = []
    for k in setup["knobs"]:
        best, dist = None, math.inf
        for o in old["knobs"]:
            if (
                o["name"] in taken
                or o["type"] != k.get("type")
                or o["positions"] != [str(p) for p in k["positions"]]
            ):
                continue
            d = math.hypot(o["center"][0] - k["center"][0], o["center"][1] - k["center"][1])
            if d <= max(o["r"], k["r"]) and d < dist:
                best, dist = o, d
        if best:
            carried[best["name"]] = best["name"]
            taken.add(best["name"])
            matched.append(k)
            k["name"] = best["name"]
            if k.get("type") == "plate" and not k.get("plate"):
                k["plate"] = best.get("plate")
    lamp_taken: set[str] = set()
    for lamp in setup.get("lamps") or []:
        for o in old.get("lamps") or []:
            near = math.hypot(o["pos"][0] - lamp["pos"][0], o["pos"][1] - lamp["pos"][1]) <= 0.01
            if near and o["name"] not in lamp_taken:
                lamp["name"] = o["name"]
                lamp_taken.add(o["name"])
                break
    # a new knob must not take a name that a carried knob now uses
    for k in setup["knobs"]:
        if k.get("name") in taken and not any(k is m for m in matched):
            k["name"] = None
    return carried


def pick_background(gray: np.ndarray, avoid: Rect, n: int = 4) -> dict[str, Rect]:
    """Areas away from the stove with much structure (cupboard edges, tiles), to tell a moved camera from a person
    in front. Spread over the picture: at most one per cell of a 3x3 grid."""
    h, w = gray.shape[:2]
    size = max(64, round(min(w, h) * 0.12))
    small = cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    edges = cv2.magnitude(cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1))
    ax0, ay0, ax1, ay1 = avoid
    pad = size // 2
    candidates = []
    step = size // 2
    for y in range(0, h - size, step):
        for x in range(0, w - size, step):
            if x < ax1 + pad and x + size > ax0 - pad and y < ay1 + pad and y + size > ay0 - pad:
                continue
            e = edges[y // 4 : (y + size) // 4, x // 4 : (x + size) // 4]
            candidates.append((float(e.mean()), x, y))
    candidates.sort(reverse=True)
    out: dict[str, Rect] = {}
    cells: set[tuple[int, int]] = set()
    for score, x, y in candidates:
        cell = (3 * (x + size // 2) // w, 3 * (y + size // 2) // h)
        if cell in cells or score <= 0:
            continue
        cells.add(cell)
        out[f"area_{len(out) + 1}"] = (x, y, x + size, y + size)
        if len(out) == n:
            break
    return out


def stove_area(layout: Layout) -> Rect:
    """Everything that belongs to the stove (panel, lamps, knobs, oven window), to keep background areas away."""
    xs = [layout.panel[0], layout.panel[2]]
    ys = [layout.panel[1], layout.panel[3]]
    if layout.oven_window:
        xs += [layout.oven_window[0], layout.oven_window[2]]
        ys += [layout.oven_window[1], layout.oven_window[3]]
    for k in layout.knobs:
        xs += [k.cx - k.r, k.cx + k.r]
        ys += [k.cy - k.r, k.cy + k.r]
    w = max(xs) - min(xs)
    # the hob (pots, steam, the cook) is above the panel
    area = (
        round(min(xs) - 0.2 * w),
        round(min(ys) - 1.5 * w),
        round(max(xs) + 0.2 * w),
        round(max(ys) + 0.3 * w),
    )
    if layout.stove:  # the marked stove area belongs to it too
        area = (
            min(area[0], layout.stove[0]),
            min(area[1], layout.stove[1]),
            max(area[2], layout.stove[2]),
            max(area[3], layout.stove[3]),
        )
    return area


def placeholder_calibration() -> Calibration:
    """Stand-in for a new installation without calibration.json: no knobs, no lamps. The watch loop only keeps the
    camera picture fresh for the setup page until a setup is applied."""
    return Calibration(
        layout=Layout(panel=(0, 0, 1, 1), lamps={}, oven_window=None, knobs=[]), frame_size=(0, 0)
    )


def is_placeholder(calib: Calibration) -> bool:
    return not calib.layout.knobs


# new installation: nothing marked yet (the setup page draws stove area and panel first)
EMPTY_SETUP = {
    "version": VERSION,
    "stove": None,
    "panel": None,
    "knobs": [],
    "lamps": [],
    "oven_window": None,
}


SETUP_CALIBRATION = "calibration"  # folder in the state dir that "apply" on the setup page writes


def setup_calibration_dir(state_dir: Path) -> Path:
    """Where the setup page writes calibrations: inside the state dir, which is always writable (the configured
    calibration folder may be read-only, e.g. a container mount)."""
    return state_dir / SETUP_CALIBRATION


def calibration_dir(config_dir: Path, state_dir: Path | None) -> Path:
    """The folder of the active calibration: the one written by the setup page if there is one, else the
    configured one (made with `stovewatch calibrate`)."""
    if state_dir is not None and (setup_calibration_dir(state_dir) / "calibration.json").exists():
        return setup_calibration_dir(state_dir)
    return config_dir


def reference_path(calib_dir: Path) -> Path:
    return calib_dir / "reference.jpg"


def swap_in(target: Calibration, new: Calibration) -> None:
    """Make `target` the new calibration in place: everything holding the object (watch loop, web UI, learning)
    sees the new one."""
    for f in fields(Calibration):
        setattr(target, f.name, getattr(new, f.name))


# The night (IR) panel templates of the previous calibration are kept if the panel was marked within this share of
# the picture width of its old place (at 3840 px: 8 px): a template cut elsewhere would report a false camera shift.
NIGHT_KEEP_SHARE = 0.002


def carry_night_templates(
    old: Calibration | None, new: Calibration, calib_dir: Path, work: Path, sub: str
) -> dict:
    """Copy the extra panel and background templates of `old` (references 2.. of `stovewatch calibrate`, e.g. the
    stove in IR mode at night) into the new setup folder and add them to `new`: the setup page only takes a colour
    picture, so without them the panel is found less well at night. Only when the picture has the same size and the
    panel is marked at (almost) the same place; background templates only for areas kept at the same place.

    Returns {"kept": number of panel templates kept, "dropped": why none were kept (None if kept or none there)}.
    """
    extra = list(old.templates[1:]) if old else []
    if not extra:
        return {"kept": 0, "dropped": None}
    w, h = new.frame_size
    if tuple(old.frame_size) != (w, h):
        return {"kept": 0, "dropped": f"other picture size ({old.frame_size[0]}x{old.frame_size[1]})"}
    moved = max(abs(a - b) for a, b in zip(old.layout.panel, new.layout.panel, strict=True))
    limit = max(2, round(NIGHT_KEEP_SHARE * w))
    if moved > limit:
        return {"kept": 0, "dropped": f"panel marked {moved} px away from its old place (limit {limit} px)"}

    def copy(name: str, target: str) -> str | None:
        src = calib_dir / name
        if not src.is_file():
            return None
        shutil.copy2(src, work / target)
        return f"{sub}/{target}"

    kept = [c for i, n in enumerate(extra) if (c := copy(n, f"panel_night_{i}.png"))]
    if not kept:
        return {"kept": 0, "dropped": "the template files of the old calibration are missing"}
    new.templates += kept
    for area, rect in new.layout.background.items():
        if tuple(old.layout.background.get(area, ())) != tuple(rect):
            continue
        for i, n in enumerate(old.background_templates.get(area, [])[1:]):
            if c := copy(n, f"bg_{area}_night_{i}.png"):
                new.background_templates.setdefault(area, []).append(c)
    return {"kept": len(kept), "dropped": None}


def _overlaps(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def apply_setup(
    setup: dict,
    frame: np.ndarray,
    calib_dir: Path,
    old: Calibration | None,
    default_scales: dict,
    old_dir: Path | None = None,
) -> tuple[Calibration, str, dict]:
    """Calibration for a checked setup marked on `frame`; becomes the active calibration of calib_dir.

    Returns (calibration, reference picture path relative to calib_dir, night templates: see
    carry_night_templates). Everything new goes into a new folder
    calib_dir/setup-<time>/; only calibration.json in calib_dir is replaced (atomically, the old one is kept as
    calibration.json.bak-<time>). calib_dir may be a mount point (Docker), so it is never renamed. On any error the
    old calibration stays as it was.

    default_scales: knob name -> position table to use until the knob is learned (the tables of the previous layout
    for carried knobs; learned tables in knob_tables.json are applied on top, by name).
    """
    if frame is None or frame.size == 0:
        raise SetupError("no_picture", "no picture: take a new picture first")
    if vision.lighting_mode(frame) != "color":
        raise SetupError(
            "dark_picture",
            "the picture is too dark or in night mode: switch the kitchen light on and take a new one",
        )
    h, w = frame.shape[:2]
    layout = to_layout(setup, (w, h), default_scales)
    area = stove_area(layout)
    # Background areas (camera moved?): the previous ones if the picture is the same size and they stay clear of
    # the stove (they are proven); otherwise areas with much structure picked from this picture.
    kept = {
        n: r
        for n, r in (old.layout.background.items() if old and tuple(old.frame_size) == (w, h) else [])
        if not _overlaps(r, area)
    }
    layout.background = kept if len(kept) >= 2 else pick_background(vision.to_gray(frame), area)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    sub = f"setup-{stamp}"
    work = calib_dir / sub
    n = 1
    while work.exists():
        n += 1
        sub = f"setup-{stamp}-{n}"
        work = calib_dir / sub
    try:
        work.mkdir(parents=True)
    except OSError as e:
        raise SetupError(
            "not_writable",
            f"cannot write the new calibration to {calib_dir}: {e.strerror or e}",
            status=500,
            path=str(calib_dir),
        ) from None
    try:
        ref = work / "reference.jpg"
        if not cv2.imwrite(str(ref), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise ValueError("cannot write the reference picture")
        calib = calibrate(layout, [ref], work)  # empty folder: no shift against an older calibration
        # file names relative to calib_dir
        calib.templates = [f"{sub}/{t}" for t in calib.templates]
        calib.knob_templates = {k: f"{sub}/{t}" for k, t in calib.knob_templates.items()}
        calib.background_templates = {
            a: [f"{sub}/{t}" for t in ts] for a, ts in calib.background_templates.items()
        }
        night = carry_night_templates(old, calib, old_dir or calib_dir, work, sub)
        load_references(calib, calib_dir)  # every file is there
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    install_calibration(calib, calib_dir, stamp)
    return calib, f"{sub}/reference.jpg", night


def install_calibration(calib: Calibration, calib_dir: Path, stamp: str) -> None:
    """Make `calib` the active calibration of calib_dir: calibration.json is replaced atomically, the old one is kept
    as calibration.json.bak-<stamp>."""
    current = calib_dir / "calibration.json"
    if current.exists():
        shutil.copy2(current, calib_dir / f"calibration.json.bak-{stamp}")
    tmp = calib_dir / "calibration.json.tmp"
    calib.save(tmp)
    os.replace(tmp, current)
