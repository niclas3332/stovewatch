"""Hand-entered layout (rough positions) and the generated calibration."""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

Rect = tuple[int, int, int, int]  # x0, y0, x1, y1 in full-resolution pixels


@dataclass
class Knob:
    name: str
    kind: str  # "hob" or "oven"
    cx: float
    cy: float
    r: float
    notch_deg: float | None = None  # direction of the notch when the knob is at 0 (0 = up, clockwise)


@dataclass
class Layout:
    panel: Rect
    lamps: dict[str, tuple[int, int]]  # "hob" / "oven" -> lamp centre
    oven_window: Rect
    knobs: list[Knob]
    background: dict[str, Rect] = field(default_factory=dict)  # areas away from the stove


@dataclass
class Calibration:
    layout: Layout
    # panel template files, relative to the calibration dir
    templates: list[str] = field(default_factory=list)
    frame_size: tuple[int, int] = (3840, 2160)
    knob_templates: dict[str, str] = field(default_factory=dict)  # knob name -> gray patch file (reference)
    # background area name -> one template file per reference frame
    background_templates: dict[str, list[str]] = field(default_factory=dict)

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
        )
        return cls(
            layout=layout,
            templates=data["templates"],
            frame_size=tuple(data["frame_size"]),
            knob_templates=data.get("knob_templates", {}),
            background_templates=data.get("background_templates", {}),
        )


def load_layout(path: Path) -> Layout:
    data = tomllib.loads(path.read_text())
    return Layout(
        panel=tuple(data["panel"]["rect"]),
        lamps={name: tuple(v["pos"]) for name, v in data["lamps"].items()},
        oven_window=tuple(data["oven_window"]["rect"]),
        knobs=[
            Knob(name=k["name"], kind=k["kind"], cx=k["pos"][0], cy=k["pos"][1], r=k["r"])
            for k in data["knob"]
        ],
        background={name: tuple(rect) for name, rect in data.get("background", {}).items()},
    )
