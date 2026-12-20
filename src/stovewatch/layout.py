"""Hand-entered layout (rough positions) and the generated calibration."""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

Rect = tuple[int, int, int, int]  # x0, y0, x1, y1 in full-resolution pixels

# Which cooking zone each hob knob switches (symbols on the panel, told by the user 2026-12-20).
# Positions as seen standing in front of the stove.
PLATES = {"hob_1": "front_left", "hob_2": "back_left", "hob_3": "back_right", "hob_4": "front_right"}
# The knob that switches a part on. The oven only heats (and lights up) with a function chosen; turning the
# temperature knob alone does nothing (user 2026-12-20). Not listed: every knob of the part switches it.
SWITCH_KNOB = {"oven": "oven_function"}


def switches(name: str, kind: str) -> bool:
    """Does turning this knob switch its part on?"""
    return SWITCH_KNOB.get(kind, name) == name


PLATE_NAMES = {  # plate -> (english, german)
    "front_left": ("front left", "vorne links"),
    "back_left": ("back left", "hinten links"),
    "back_right": ("back right", "hinten rechts"),
    "front_right": ("front right", "vorne rechts"),
}


@dataclass
class Knob:
    name: str
    kind: str  # "hob" or "oven"
    cx: float
    cy: float
    r: float
    notch_deg: float | None = None  # direction of the notch when the knob is at 0 (0 = up, clockwise)
    mark_deg: float | None = None  # direction of the painted line on the cap at 0 (None: no line found)
    scale: str | None = None  # name of the position table in Layout.scales
    refine: bool = True  # False: keep the hand-set centre and radius from layout.toml


@dataclass
class Layout:
    panel: Rect
    lamps: dict[str, tuple[int, int]]  # "hob" / "oven" -> lamp centre
    oven_window: Rect
    knobs: list[Knob]
    background: dict[str, Rect] = field(default_factory=dict)  # areas away from the stove
    # scale name -> [(clockwise angle from 0, label), ...]
    scales: dict[str, list[tuple[float, str]]] = field(default_factory=dict)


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
        layout = Layout(
            panel=tuple(lay["panel"]),
            lamps={k: tuple(v) for k, v in lay["lamps"].items()},
            oven_window=tuple(lay["oven_window"]),
            knobs=[Knob(**k) for k in lay["knobs"]],
            background={k: tuple(v) for k, v in lay.get("background", {}).items()},
            scales={k: [tuple(p) for p in v] for k, v in lay.get("scales", {}).items()},
        )
        return cls(
            layout=layout,
            templates=data["templates"],
            frame_size=tuple(data["frame_size"]),
            knob_templates=data.get("knob_templates", {}),
            background_templates=data.get("background_templates", {}),
            layout_shift=tuple(data.get("layout_shift", (0, 0))),
        )


def load_layout(path: Path) -> Layout:
    data = tomllib.loads(path.read_text())
    return Layout(
        panel=tuple(data["panel"]["rect"]),
        lamps={name: tuple(v["pos"]) for name, v in data["lamps"].items()},
        oven_window=tuple(data["oven_window"]["rect"]),
        knobs=[
            Knob(
                name=k["name"],
                kind=k["kind"],
                cx=k["pos"][0],
                cy=k["pos"][1],
                r=k["r"],
                scale=k.get("scale"),
                refine=k.get("refine", True),
            )
            for k in data["knob"]
        ],
        background={name: tuple(rect) for name, rect in data.get("background", {}).items()},
        scales={
            name: list(zip(t["angles"], t["labels"], strict=True))
            for name, t in data.get("scales", {}).items()
        },
    )
