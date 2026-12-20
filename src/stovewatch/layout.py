"""Hand-entered layout (rough positions) and the generated calibration."""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

Rect = tuple[int, int, int, int]  # x0, y0, x1, y1 in full-resolution pixels

# Pixel sizes in the code (search radii, tolerances, drawing) are given for a picture of this width and scale with
# the real width of the camera picture (`scaled`), so a 1080p camera behaves like a 4K one.
REF_WIDTH = 3840


def scaled(px: float, width: int) -> int:
    """A pixel size given for REF_WIDTH, for a picture `width` pixels wide (at least 1)."""
    return max(1, round(px * width / REF_WIDTH))


def plates(lay: Layout) -> dict[str, str]:
    """Plate knob name -> cooking zone it switches (marked on the setup page; a knob without one: its own name)."""
    return {k.name: k.plate or k.name for k in lay.knobs if knob_type(k) == "plate"}


def knob_switches(k: Knob) -> bool:
    """Turning it switches its part on: plates and the oven function do, the oven temperature alone does not."""
    return knob_type(k) != "temperature"


def knob_of_type(lay: Layout, kind: str) -> Knob | None:
    """The knob of this type (the setup allows one temperature and one mode knob), None if the stove has none."""
    return next((k for k in lay.knobs if knob_type(k) == kind), None)


def off_label(k: Knob, lay: Layout) -> str | None:
    """The off position of a knob: its first position (a plate without positions: "0", its levels start there)."""
    positions = knob_positions(k, lay)
    if positions:
        return positions[0]
    return "0" if knob_type(k) == "plate" else None


PLATE_NAMES = {  # plate -> (english, german)
    "front_left": ("front left", "vorne links"),
    "back_left": ("back left", "hinten links"),
    "back_right": ("back right", "hinten rechts"),
    "front_right": ("front right", "vorne rechts"),
    "middle": ("middle", "Mitte"),
    "front": ("front", "vorne"),
    "back": ("back", "hinten"),
    "left": ("left", "links"),
    "right": ("right", "rechts"),
}


# What a knob sets: a hob plate (levels 0..steps), the oven temperature or the oven function (mode).
KNOB_TYPES = ("plate", "temperature", "mode")


@dataclass
class Knob:
    name: str
    kind: str  # "hob" or "oven"
    cx: float
    cy: float
    r: float
    mark_deg: float | None = None  # direction of the painted line on the cap at 0 (None: no line found)
    scale: str | None = None  # name of the position table in Layout.scales
    refine: bool = True  # False: keep the hand-set centre and radius from layout.toml
    type: str | None = None  # see KNOB_TYPES; None (files without types): see knob_type
    positions: list[str] | None = None  # every position from off to the last one; None: from the table
    plate: str | None = None  # plate knobs: which cooking zone it switches (front_left, ...); None: not set


def knob_type(k: Knob) -> str:
    """The type of a knob. Files without types (layout.toml or calibration.json without "type"): a hob knob is a
    plate, an oven knob counts as the function knob (it switches the oven); set "type" to tell a temperature knob."""
    if k.type:
        return k.type
    return "plate" if k.kind == "hob" else "mode"


def knob_positions(k: Knob, lay: Layout) -> list[str]:
    """Labels of every position of the knob, off first."""
    if k.positions:
        return list(k.positions)
    return [label for _, label in lay.scales.get(k.scale or "", [])]


PARTS = ("hob", "oven")
# What a light tells: "on" = lit exactly while its part is on (dark means off); "heating" = lit only while it heats,
# e.g. the oven thermostat lamp (lit means on, dark says nothing).
SHOWS = ("on", "heating")


LAMP_R = 8  # px at REF_WIDTH: default lamp radius (lamps from before the setup page could set it)


@dataclass
class Lamp:
    pos: tuple[int, int]
    parts: list[str]  # ["hob"], ["oven"] or ["hob", "oven"] (one lamp for the whole stove)
    shows: str = "on"
    r: int = LAMP_R  # px: radius of the lamp; the brightest spot is searched within it, the panel around it


def check_light(where: str, parts: list[str], shows: str) -> None:
    if not parts or set(parts) - set(PARTS):
        raise ValueError(f"{where}: parts must be a list of {', '.join(PARTS)}")
    if shows not in SHOWS:
        raise ValueError(f"{where}: shows must be one of {', '.join(SHOWS)}")


@dataclass
class Layout:
    panel: Rect
    lamps: dict[str, Lamp]  # indicator lamps on the panel, any number (none is fine)
    oven_window: Rect | None  # oven light seen through the glass; None: not used
    knobs: list[Knob]
    background: dict[str, Rect] = field(default_factory=dict)  # areas away from the stove
    # scale name -> [(clockwise angle from 0, label), ...]
    scales: dict[str, list[tuple[float, str]]] = field(default_factory=dict)
    window_shows: str = "on"  # what the oven light tells (see SHOWS)
    # the whole stove as marked on the setup page (hob with what stands on it, panel, oven): cooking photos, the
    # stove photo and the gallery crop; None (older files): worked out from the panel and the oven window
    stove: Rect | None = None


@dataclass
class Calibration:
    layout: Layout
    # panel template files, relative to the calibration dir
    templates: list[str] = field(default_factory=list)
    frame_size: tuple[int, int] = (3840, 2160)
    knob_templates: dict[str, str] = field(default_factory=dict)  # knob name -> gray patch file (reference)
    # background area name -> one template file per reference frame
    background_templates: dict[str, list[str]] = field(default_factory=dict)
    layout_shift: tuple[int, int] = (0, 0)  # camera shift against layout.toml at calibration time

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> Calibration:
        data = json.loads(path.read_text())
        lay = data["layout"]
        lamp_r = scaled(LAMP_R, data["frame_size"][0]) if data.get("frame_size") else LAMP_R
        layout = Layout(
            panel=tuple(lay["panel"]),
            lamps={k: _lamp(k, v, lamp_r) for k, v in lay.get("lamps", {}).items()},
            oven_window=tuple(lay["oven_window"]) if lay.get("oven_window") else None,
            knobs=[_saved_knob(k) for k in lay["knobs"]],
            background={k: tuple(v) for k, v in lay.get("background", {}).items()},
            scales={k: [tuple(p) for p in v] for k, v in lay.get("scales", {}).items()},
            window_shows=lay.get("window_shows", "on"),
            stove=tuple(lay["stove"]) if lay.get("stove") else None,
        )
        return cls(
            layout=layout,
            templates=data["templates"],
            frame_size=tuple(data["frame_size"]),
            knob_templates=data.get("knob_templates", {}),
            background_templates=data.get("background_templates", {}),
            layout_shift=tuple(data.get("layout_shift", (0, 0))),
        )


def _saved_knob(k: dict) -> Knob:
    """Knob from calibration.json. Older versions also wrote "notch_deg" (a rule that only fitted one stove model,
    removed): ignored."""
    return Knob(**{f: v for f, v in k.items() if f != "notch_deg"})


def _lamp(name: str, v: list | dict, default_r: int = LAMP_R) -> Lamp:
    """Lamp from calibration.json; older files only have the position (no size: default_r, LAMP_R scaled to the
    picture) and are named after their part."""
    if isinstance(v, dict):
        return Lamp(
            pos=tuple(v["pos"]),
            parts=list(v["parts"]),
            shows=v.get("shows", "on"),
            r=int(v.get("r", default_r)),
        )
    return Lamp(pos=tuple(v), parts=[name] if name in PARTS else list(PARTS), r=default_r)


def _knob(k: dict) -> Knob:
    """One [[knob]] of layout.toml. type = "plate" needs steps (levels 1..steps, 0 = off); "temperature" and "mode"
    need positions (labels from off to the last position)."""
    kind_type = k.get("type")
    if kind_type is not None and kind_type not in KNOB_TYPES:
        raise ValueError(f"knob {k['name']}: type must be one of {', '.join(KNOB_TYPES)}")
    positions = None
    if kind_type == "plate":
        steps = k.get("steps")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError(f"knob {k['name']}: plate knobs need steps = number of levels (e.g. 9)")
        positions = [str(i) for i in range(steps + 1)]
    elif kind_type is not None:
        positions = k.get("positions")
        if not positions or len(positions) < 2:
            raise ValueError(f"knob {k['name']}: {kind_type} knobs need positions = [off, ..., last]")
        positions = [str(p) for p in positions]
    kind = k.get("kind") or ("hob" if kind_type == "plate" else "oven")
    plate = k.get("plate")
    if plate is not None and plate not in PLATE_NAMES:
        raise ValueError(f"knob {k['name']}: plate must be one of {', '.join(PLATE_NAMES)}")
    return Knob(
        name=k["name"],
        kind=kind,
        cx=k["pos"][0],
        cy=k["pos"][1],
        r=k["r"],
        scale=k.get("scale"),
        refine=k.get("refine", True),
        type=kind_type,
        positions=positions,
        plate=plate,
    )


def load_layout(path: Path) -> Layout:
    data = tomllib.loads(path.read_text())
    lamps = {}
    for v in data.get("lamp", []):
        check_light(f"lamp {v['name']}", v["parts"], v.get("shows", "on"))
        lamps[v["name"]] = Lamp(pos=tuple(v["pos"]), parts=list(v["parts"]), shows=v.get("shows", "on"))
    window = data.get("oven_window")
    if window:
        check_light("oven_window", ["oven"], window.get("shows", "on"))
    return Layout(
        panel=tuple(data["panel"]["rect"]),
        lamps=lamps,
        oven_window=tuple(window["rect"]) if window else None,
        window_shows=window.get("shows", "on") if window else "on",
        knobs=[_knob(k) for k in data["knob"]],
        background={name: tuple(rect) for name, rect in data.get("background", {}).items()},
        scales={
            name: list(zip(t["angles"], t["labels"], strict=True))
            for name, t in data.get("scales", {}).items()
        },
    )
