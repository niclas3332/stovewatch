"""Learning phase: the user turns one knob a step at a time, from off to the last position.

The order is known, so every step has its true position without trusting the detection. Each step is taken once
the knob is seen clearly (nobody in front, painted line found) and holds still for HOLD_READS checks, at least
MIN_STEP_DEG away from the step before.

Result: an angle table for this knob (data/state/knob_tables.json, replaces the table from layout.toml) and knob
crops with sure labels for training (captures/learn/<run>/<step>_<label>/<time>.png).
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stovewatch.layout import Calibration, Knob, knob_positions, knob_type

HOLD_READS = 3  # clear readings in a row that agree (fast mode: one every 1-2 s)
HOLD_SPREAD_DEG = 5.0  # ... within this many degrees
MIN_STEP_DEG = 8.0  # a new position must be this far from the one before
TABLES_FILE = "knob_tables.json"
PICTURE_PX = 360  # live picture of the knob in the UI


def circ_diff(a: float, b: float) -> float:
    """Signed smallest difference a - b in degrees (-180..180)."""
    return (a - b + 180) % 360 - 180


def circ_median(angles: list[float]) -> float:
    ref = angles[0]
    return (ref + statistics.median(circ_diff(a, ref) for a in angles)) % 360


def read_tables(state_dir: Path) -> dict[str, dict]:
    path = state_dir / TABLES_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def write_tables(state_dir: Path, tables: dict[str, dict]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    tmp = state_dir / (TABLES_FILE + ".tmp")
    tmp.write_text(json.dumps(tables, indent=1, sort_keys=True))
    tmp.replace(state_dir / TABLES_FILE)


def use_tables(calib: Calibration, tables: dict[str, dict], defaults: dict[str, str | None]) -> None:
    """Point every knob with a learned table at it; the others back at their table from layout.toml."""
    lay = calib.layout
    for k in lay.knobs:
        t = tables.get(k.name)
        if t and len(t["angles"]) == len(t["labels"]):
            name = f"learned:{k.name}"
            lay.scales[name] = list(zip(t["angles"], t["labels"], strict=True))
            k.scale = name
        else:
            k.scale = defaults.get(k.name)


def check_table(angles: list[float | None]) -> list[str]:
    """Problems of a learned table: missing steps, steps out of order or too close together."""
    problems = []
    if any(a is None for a in angles):
        problems.append("missing")
    known = [a for a in angles if a is not None]
    if len(known) >= 2:
        rel = [(a - known[0]) % 360 for a in known]
        if rel[1] > 180:  # turning anticlockwise
            rel = [(360 - r) % 360 for r in rel]
        steps = [b - a for a, b in itertools.pairwise(rel)]
        if any(s <= 0 for s in steps):
            problems.append("order")
        elif any(s < MIN_STEP_DEG for s in steps):
            problems.append("close")
    return problems


def knob_picture(frame: np.ndarray, k: Knob, shift: tuple[int, int], angle: float | None, size: int) -> bytes:
    """JPEG of the knob for the UI: circle and the detected line drawn in."""
    dx, dy = shift
    h = round(k.r * 2.2)
    cx, cy = round(k.cx + dx), round(k.cy + dy)
    y0, x0 = max(0, cy - h), max(0, cx - h)
    crop = frame[y0 : cy + h, x0 : cx + h]
    if crop.size == 0:
        return b""
    scale = size / crop.shape[1]
    img = cv2.resize(crop, (size, round(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    c = ((cx - x0) * scale, (cy - y0) * scale)
    cv2.circle(img, (round(c[0]), round(c[1])), round(k.r * scale), (200, 200, 200), 1, cv2.LINE_AA)
    if angle is not None and k.mark_deg is not None:
        t = math.radians((angle + k.mark_deg) % 360)
        tip = (round(c[0] + 1.35 * k.r * scale * math.sin(t)), round(c[1] - 1.35 * k.r * scale * math.cos(t)))
        cv2.line(img, (round(c[0]), round(c[1])), tip, (255, 0, 255), 3, cv2.LINE_AA)
    ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpeg.tobytes() if ok else b""


def knob_crop(frame: np.ndarray, k: Knob, shift: tuple[int, int]) -> np.ndarray:
    """Same cut as the knob crops of the normal captures (training data)."""
    dx, dy = shift
    h = round(k.r * 1.6)
    cx, cy = round(k.cx + dx), round(k.cy + dy)
    return frame[max(0, cy - h) : cy + h, max(0, cx - h) : cx + h]


def why_unclear(status, reading: dict) -> str | None:
    """Reason the knob cannot be read on this check, None if it can."""
    issues = set(status.issues)
    if status.mode != "color":
        return "dark"
    if not status.stove_visible:
        return "hidden"
    if "camera_moved" in issues:
        return "moved"
    if reading.get("person") or "person_in_front" in issues:
        return "person"
    if reading.get("state", "unknown") == "unknown" or reading.get("present") is False:
        return "covered"
    if reading.get("angle") is None:
        return "no_line"
    return None


@dataclass
class Learning:
    """State of the learning phase, shared by the watch loop (feed) and the web thread (everything else)."""

    calib: Calibration
    state_dir: Path
    captures: Path | None
    lock: threading.Lock = field(default_factory=threading.Lock)
    run: dict | None = None
    live: dict = field(default_factory=dict)
    picture: bytes = b""
    reads: list = field(default_factory=list)  # [(angle, crop)] of the step being held
    defaults: dict = field(default_factory=dict)  # knob -> table name from layout.toml
    wake: Callable[[], None] | None = None  # makes the watch loop check at once

    def __post_init__(self) -> None:
        self.defaults = {k.name: k.scale for k in self.calib.layout.knobs}
        use_tables(self.calib, read_tables(self.state_dir), self.defaults)

    @property
    def active(self) -> bool:
        return self.run is not None and not self.run["done"]

    def _knob(self, name: str) -> Knob:
        for k in self.calib.layout.knobs:
            if k.name == name:
                return k
        raise KeyError(name)

    # -- web side ------------------------------------------------------------------------------------------

    def knobs(self) -> list[dict]:
        tables = read_tables(self.state_dir)
        lay = self.calib.layout
        out = []
        for k in lay.knobs:
            table = lay.scales.get(k.scale or "", [])
            out.append(
                {
                    "name": k.name,
                    "type": knob_type(k),
                    "positions": knob_positions(k, lay),
                    "angles": [a for a, _ in table],
                    "learned": tables.get(k.name, {}).get("time"),
                    "readable": k.mark_deg is not None,
                }
            )
        return out

    def start(self, name: str) -> None:
        k = self._knob(name)
        if k.mark_deg is None:
            raise ValueError(f"{name}: no painted line found at calibration, the angle cannot be read")
        positions = knob_positions(k, self.calib.layout)
        if len(positions) < 2:
            raise ValueError(f"{name}: no positions configured (layout.toml: steps or positions)")
        table = dict((label, a) for a, label in self.calib.layout.scales.get(k.scale or "", []))
        now = datetime.now().astimezone()
        with self.lock:
            self.run = {
                "id": f"{now.strftime('%Y%m%d-%H%M%S')}_{name}",
                "knob": name,
                "positions": positions,
                "old": [table.get(p) for p in positions],
                "angles": [None] * len(positions),
                "skipped": [False] * len(positions),
                "index": 0,
                "started": now.isoformat(timespec="seconds"),
                "done": False,
            }
            self.reads = []
            self.live = {}
        if self.wake:
            self.wake()

    def back(self) -> None:
        with self.lock:
            if not self.run:
                return
            r = self.run
            r["index"] = max(0, r["index"] - (0 if r["done"] else 1))
            r["angles"][r["index"]] = None
            r["skipped"][r["index"]] = False
            r["done"] = False
            self.reads = []

    def skip(self) -> None:
        with self.lock:
            if not self.active:
                return
            r = self.run
            r["skipped"][r["index"]] = True
            self._advance()

    def cancel(self) -> None:
        with self.lock:
            self.run = None
            self.reads = []

    def result(self) -> dict | None:
        """Angles of the finished run; skipped steps keep their old angle."""
        r = self.run
        if not r:
            return None
        angles = [
            a if a is not None else (old if skip else None)
            for a, old, skip in zip(r["angles"], r["old"], r["skipped"], strict=True)
        ]
        return {"angles": angles, "problems": check_table(angles)}

    def apply(self) -> dict:
        with self.lock:
            r = self.run
            if not r or not r["done"]:
                raise ValueError("the learning phase is not finished")
            res = self.result()
            assert res is not None
            if "missing" in res["problems"] or "order" in res["problems"]:
                raise ValueError("the table is incomplete or out of order: " + ", ".join(res["problems"]))
            tables = read_tables(self.state_dir)
            tables[r["knob"]] = {
                "angles": [round(a, 1) for a in res["angles"]],
                "labels": r["positions"],
                "time": datetime.now().astimezone().isoformat(timespec="seconds"),
                "run": r["id"],
            }
            write_tables(self.state_dir, tables)
            use_tables(self.calib, tables, self.defaults)
            self.run = None
            return tables[r["knob"]]

    def reset(self, name: str) -> None:
        """Drop the learned table of a knob: back to the one from layout.toml."""
        self._knob(name)
        tables = read_tables(self.state_dir)
        tables.pop(name, None)
        write_tables(self.state_dir, tables)
        use_tables(self.calib, tables, self.defaults)

    def snapshot(self) -> dict:
        with self.lock:
            run = None
            if self.run:
                run = dict(self.run) | {"result": self.result() if self.run["done"] else None}
            return {
                "run": run,
                "live": dict(self.live),
                "hold": {"reads": len(self.reads), "needed": HOLD_READS},
            }

    # -- watch loop ----------------------------------------------------------------------------------------

    def _advance(self) -> None:
        r = self.run
        assert r is not None
        r["index"] += 1
        self.reads = []
        if r["index"] >= len(r["positions"]):
            r["index"] = len(r["positions"]) - 1
            r["done"] = True

    def _save(self, step: int, label: str) -> None:
        if not self.captures or not self.run:
            return
        d = self.captures / "learn" / self.run["id"] / f"{step:02d}_{label}"
        d.mkdir(parents=True, exist_ok=True)
        for i, (_, crop) in enumerate(self.reads):
            if crop.size:
                cv2.imwrite(str(d / f"{datetime.now().strftime('%H%M%S')}_{i}.png"), crop)

    def feed(self, status, frame: np.ndarray) -> None:
        """One check of the watch loop: update the live picture and take the step once the knob holds still."""
        with self.lock:
            if not self.active:
                return
            r = self.run
            k = self._knob(r["knob"])
            reading = status.knobs.get(k.name, {})
            angle = reading.get("angle")
            reason = why_unclear(status, reading)
            self.picture = knob_picture(frame, k, status.shift, None if reason else angle, PICTURE_PX)
            previous = next((a for a in reversed(r["angles"][: r["index"]]) if a is not None), None)
            moved = reason is None and (previous is None or abs(circ_diff(angle, previous)) >= MIN_STEP_DEG)
            self.live = {
                "time": status.time,
                "angle": angle,
                "level": reading.get("level"),
                "reason": reason or (None if moved else "not_moved"),
            }
            if reason or not moved:
                self.reads = []
                return
            self.reads.append((float(angle), knob_crop(frame, k, status.shift).copy()))
            self.reads = self.reads[-HOLD_READS:]
            angles = [a for a, _ in self.reads]
            spread = max(abs(circ_diff(a, angles[0])) for a in angles)
            if len(self.reads) < HOLD_READS or spread > HOLD_SPREAD_DEG:
                if spread > HOLD_SPREAD_DEG:
                    self.reads = self.reads[-1:]  # still turning: start counting again
                return
            r["angles"][r["index"]] = round(circ_median(angles), 1)
            self._save(r["index"], r["positions"][r["index"]])
            self._advance()
