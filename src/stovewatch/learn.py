"""Learning phase: the user turns one knob a step at a time, from off to the last position.

The order is known, so every step has its true position without trusting the detection. Each step is taken once
the knob is seen clearly (nobody in front, painted line found) and holds still for HOLD_READS checks, at least
MIN_STEP_DEG away from the step before.

Result: an angle table for this knob (data/state/knob_tables.json, replaces the table from layout.toml) and knob
crops with sure labels for training (captures/learn/<run>/<step>_<label>/<time>.png, plus run.json with the angles
and the light of every step: picture mode, brightness of the panel, IR mode of the camera if ONVIF is set up).

A knob can be learned several times, e.g. in different light: every applied run is kept, the table is the mean per
position over all of them (positions a run skipped: the other runs; none: the table from layout.toml). A single run
can be removed again.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import statistics
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stovewatch import vision
from stovewatch.layout import Calibration, Knob, knob_positions, knob_type
from stovewatch.store import Store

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


def circ_mean(angles: list[float]) -> float:
    ref = angles[0]
    return (ref + statistics.fmean(circ_diff(a, ref) for a in angles)) % 360


def read_tables(state_dir: Path) -> dict[str, dict]:
    """knob -> {"labels", "angles" (the table in use), "runs": [{"run", "time", "angles", "light"}], "time"}."""
    path = state_dir / TABLES_FILE
    tables = json.loads(path.read_text()) if path.exists() else {}
    for t in tables.values():
        if "runs" not in t:  # first version: one run, its angles only
            t["runs"] = [{"run": t.get("run"), "time": t.get("time"), "angles": t["angles"], "light": None}]
    return tables


def combine(runs: list[list[float | None]], fallback: list[float | None]) -> tuple[list, list]:
    """Per position the mean of the runs that took it (none: fallback) and the spread: largest distance of one run
    from that mean (None with fewer than two runs)."""
    angles, spread = [], []
    for i, old in enumerate(fallback):
        seen = [r[i] for r in runs if r[i] is not None]
        mean = round(circ_mean(seen), 1) if seen else old
        angles.append(mean)
        spread.append(round(max(abs(circ_diff(a, mean)) for a in seen), 1) if len(seen) >= 2 else None)
    return angles, spread


def light_text(panel: float | None) -> str | None:
    """Brightness of the panel in words (2026-12-20: evening kitchen light ~45, daylight ~80, overexposed ~180)."""
    if panel is None:
        return None
    return "dark" if panel < 35 else "medium" if panel < 65 else "bright" if panel < 110 else "very_bright"


def light_summary(steps: list[dict | None]) -> dict | None:
    seen = [s for s in steps if s]
    if not seen:
        return None
    panels = [s["panel"] for s in seen if s.get("panel") is not None]
    panel = round(statistics.median(panels), 1) if panels else None
    modes = sorted({s["mode"] for s in seen})
    irs = sorted({s["ir"] for s in seen if s.get("ir")})
    return {"panel": panel, "text": light_text(panel), "modes": modes, "ir": irs}


RUN_RE = re.compile(r"^\d{8}-\d{6}_[a-z0-9_]+$")  # captures/learn/<run>
STEP_RE = re.compile(r"^(\d{2})_([A-Za-z0-9_]+)$")  # <run>/<step>_<label>
CROP_RE = re.compile(r"^\d{6}_\d+\.png$")  # <step>/<time>_<n>.png


def _run_knob(run_id: str, saved: dict | None, name: str) -> bool:
    """Is this run directory a run of knob `name`? run.json knows it; older runs only by their name."""
    if saved:
        return saved.get("knob") == name
    rest = run_id.split("_", 1)[1] if "_" in run_id else ""
    return rest == name or re.fullmatch(re.escape(name) + r"_\d+", rest) is not None


def _run_time(run_id: str) -> str | None:
    try:
        return datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S").astimezone().isoformat(timespec="seconds")
    except ValueError:
        return None


def learned_data(
    captures: Path | None, state_dir: Path, name: str, positions: list[str], table: list
) -> dict:
    """Everything learned for one knob, newest run first: per run its steps with the saved angle, the light and the
    crop pictures (captures/learn/<run>/<step>_<label>/*.png), applied or discarded, and whether the table in use
    contains it. Runs without run.json (older ones) are listed from their step folders, angles from the table file.
    """
    t = read_tables(state_dir).get(name) or {}
    in_table = {r["run"]: r for r in t.get("runs", []) if r.get("run")}
    root = captures / "learn" if captures else None
    runs = []
    for d in sorted(root.iterdir(), reverse=True) if root and root.is_dir() else []:
        if not d.is_dir() or not RUN_RE.match(d.name):
            continue
        saved = None
        if (d / "run.json").is_file():
            try:
                saved = json.loads((d / "run.json").read_text())
            except ValueError:
                saved = None
        if not _run_knob(d.name, saved, name):
            continue
        dirs = {}
        for step in d.iterdir():
            m = STEP_RE.match(step.name)
            if step.is_dir() and m:
                dirs[int(m.group(1))] = step
        table_run = in_table.get(d.name)
        if saved:
            labels = saved.get("positions") or []
            angles = saved.get("angles") or [None] * len(labels)
            skipped = saved.get("skipped") or [False] * len(labels)
            lights = saved.get("light") or [None] * len(labels)
        else:
            labels = [STEP_RE.match(dirs[i].name).group(2) for i in sorted(dirs)]  # type: ignore[union-attr]
            same = t.get("labels") == labels
            angles = list(table_run["angles"]) if table_run and same else [None] * len(labels)
            skipped = [False] * len(labels)
            lights = [None] * len(labels)
        steps = []
        for i, label in enumerate(labels):
            folder = dirs.get(i) if saved else dirs[sorted(dirs)[i]]
            steps.append(
                {
                    "index": i,
                    "label": label,
                    "angle": angles[i] if i < len(angles) else None,
                    "skipped": bool(skipped[i]) if i < len(skipped) else False,
                    "light": lights[i] if i < len(lights) else None,
                    "step": folder.name if folder else None,
                    "images": sorted(f.name for f in folder.iterdir() if CROP_RE.match(f.name))
                    if folder
                    else [],
                }
            )
        runs.append(
            {
                "run": d.name,
                "time": (saved or {}).get("started") or (table_run or {}).get("time") or _run_time(d.name),
                "applied": saved.get("applied") if saved else (True if table_run else None),
                "in_table": table_run is not None,
                "light": light_summary(lights) or (table_run or {}).get("light"),
                "fits": labels == positions,  # positions changed in layout.toml since: not comparable
                "steps": steps,
            }
        )
    return {"knob": name, "positions": positions, "table": table, "runs": runs}


def learned_counts(captures: Path | None, names: list[str]) -> dict[str, int]:
    """Number of saved runs (folders under captures/learn, also discarded ones) per knob."""
    root = captures / "learn" if captures else None
    counts = dict.fromkeys(names, 0)
    for d in root.iterdir() if root and root.is_dir() else []:
        if d.is_dir() and RUN_RE.match(d.name):
            for name in names:
                if _run_knob(d.name, None, name):
                    counts[name] += 1
    return counts


def learned_image(captures: Path | None, run: str, step: str, file: str) -> Path | None:
    """Path of one crop picture of a learning run, None if the name is not one or it is not there."""
    if not captures or not (RUN_RE.match(run) and STEP_RE.match(step) and CROP_RE.match(file)):
        return None
    root = (captures / "learn").resolve()
    path = (root / run / step / file).resolve()
    return path if root in path.parents and path.is_file() else None


def import_learn_runs(store: Store, captures: Path) -> int:
    """Crops of every learning run on disk as training samples (once; known pictures are skipped). The label of a
    learning crop is sure: the user turned the knob to exactly that position. A step taken again after "back" has
    more than one set of crops in its folder: only the newest set counts. Returns the number of new samples."""
    root = captures / "learn"
    added = 0
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if not d.is_dir() or not RUN_RE.match(d.name):
            continue
        saved = {}
        if (d / "run.json").is_file():
            try:
                saved = json.loads((d / "run.json").read_text())
            except ValueError:
                saved = {}
        knob = saved.get("knob") or d.name.split("_", 1)[1]
        for step in sorted(d.iterdir()):
            m = STEP_RE.match(step.name)
            if not (step.is_dir() and m):
                continue
            index, label = int(m.group(1)), m.group(2)
            crops = sorted(f for f in step.iterdir() if CROP_RE.match(f.name))
            newest = crops[-1].name.split("_")[0] if crops else None
            lights = saved.get("light") or []
            angles = saved.get("angles") or []
            for f in crops:
                if f.name.split("_")[0] != newest:
                    continue
                added += (
                    store.add_sample(
                        f"knob:{knob}",
                        label,
                        "learn",
                        str(f.relative_to(captures)),
                        light=lights[index] if index < len(lights) else None,
                        run=d.name,
                        angle=angles[index] if index < len(angles) else None,
                    )
                    is not None
                )
    return added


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
    if status.mode not in vision.READABLE_MODES:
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
    store: Store | None = None  # every saved crop becomes a training sample

    def __post_init__(self) -> None:
        self.defaults = {k.name: k.scale for k in self.calib.layout.knobs}
        use_tables(self.calib, read_tables(self.state_dir), self.defaults)

    def relayout(self) -> None:
        """The calibration got a new layout (setup): default tables from it, learned tables on top again."""
        with self.lock:
            self.defaults = {k.name: k.scale for k in self.calib.layout.knobs}
            use_tables(self.calib, read_tables(self.state_dir), self.defaults)

    def default_scales(self) -> dict[str, list]:
        """Knob name -> its table from the layout (not the learned one), for building a new layout."""
        lay = self.calib.layout
        return {
            k.name: list(lay.scales[self.defaults[k.name]])
            for k in lay.knobs
            if self.defaults.get(k.name) in lay.scales
        }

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
            t = tables.get(k.name, {})
            out.append(
                {
                    "name": k.name,
                    "type": knob_type(k),
                    "positions": knob_positions(k, lay),
                    "angles": [a for a, _ in table],
                    "learned": t.get("time"),
                    "runs": [
                        {"run": r["run"], "time": r["time"], "light": r.get("light")}
                        for r in t.get("runs", [])
                    ],
                    "readable": k.mark_deg is not None,
                }
            )
        return out

    def data(self, name: str, captures: Path | None) -> dict:
        """Learned runs of one knob with their pictures (see learned_data)."""
        k = self._knob(name)
        lay = self.calib.layout
        table = dict((label, a) for a, label in lay.scales.get(k.scale or "", []))
        positions = knob_positions(k, lay)
        return learned_data(captures, self.state_dir, name, positions, [table.get(p) for p in positions])

    def _layout_table(self, name: str, positions: list[str]) -> list[float | None]:
        """Angles of the table from layout.toml (what the knob falls back to without learned runs)."""
        table = {label: a for a, label in self.calib.layout.scales.get(self.defaults.get(name) or "", [])}
        return [table.get(p) for p in positions]

    def start(self, name: str) -> None:
        k = self._knob(name)
        if k.mark_deg is None:
            raise ValueError(f"{name}: no painted line found at calibration, the angle cannot be read")
        positions = knob_positions(k, self.calib.layout)
        if len(positions) < 2:
            raise ValueError(f"{name}: no positions configured (layout.toml: steps or positions)")
        table = dict((label, a) for a, label in self.calib.layout.scales.get(k.scale or "", []))
        now = datetime.now().astimezone()
        run_id = f"{now.strftime('%Y%m%d-%H%M%S')}_{name}"
        taken = {x["run"] for t in read_tables(self.state_dir).values() for x in t["runs"]}
        n = 2
        while run_id in taken or (self.captures and (self.captures / "learn" / run_id).exists()):
            run_id = f"{now.strftime('%Y%m%d-%H%M%S')}_{name}_{n}"
            n += 1
        with self.lock:
            self.run = {
                "id": run_id,
                "knob": name,
                "positions": positions,
                "old": [table.get(p) for p in positions],
                "angles": [None] * len(positions),
                "skipped": [False] * len(positions),
                "light": [None] * len(positions),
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
            if self.store and r["angles"][r["index"]] is not None:
                # the user takes this step back: its pictures are no training data
                self.store.exclude_run_step(r["id"], f"knob:{r['knob']}", r["positions"][r["index"]])
            r["angles"][r["index"]] = None
            r["skipped"][r["index"]] = False
            r["light"][r["index"]] = None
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

    def _earlier_runs(self, name: str, positions: list[str]) -> list[list[float | None]]:
        t = read_tables(self.state_dir).get(name)
        if not t or t["labels"] != positions:  # positions changed in layout.toml: the old runs do not fit
            return []
        return [r["angles"] for r in t["runs"]]

    def result(self) -> dict | None:
        """The finished run against the table so far: "angles" = new table with this run (mean over all runs),
        "this" = angles of this run (skipped: None), "spread" per position between the runs, "problems" of the new
        table."""
        r = self.run
        if not r:
            return None
        this = [a if not skip else None for a, skip in zip(r["angles"], r["skipped"], strict=True)]
        runs = [*self._earlier_runs(r["knob"], r["positions"]), this]
        combined, spread = combine(runs, self._layout_table(r["knob"], r["positions"]))
        return {
            "angles": combined,
            "this": this,
            "spread": spread,
            "runs": len(runs),
            "light": light_summary(r["light"]),
            "problems": check_table(combined),
        }

    def _store(self, name: str, positions: list[str], runs: list[dict], tables: dict) -> None:
        if runs:
            combined, _ = combine([x["angles"] for x in runs], self._layout_table(name, positions))
            tables[name] = {"labels": positions, "angles": combined, "runs": runs, "time": runs[-1]["time"]}
        else:
            tables.pop(name, None)
        write_tables(self.state_dir, tables)
        use_tables(self.calib, tables, self.defaults)

    def apply(self) -> dict:
        """Add the finished run to the knob's runs; the table becomes the mean over all of them."""
        with self.lock:
            r = self.run
            if not r or not r["done"]:
                raise ValueError("the learning phase is not finished")
            res = self.result()
            assert res is not None
            if "missing" in res["problems"] or "order" in res["problems"]:
                raise ValueError("the table is incomplete or out of order: " + ", ".join(res["problems"]))
            tables = read_tables(self.state_dir)
            t = tables.get(r["knob"])
            runs = t["runs"] if t and t["labels"] == r["positions"] else []
            now = datetime.now().astimezone().isoformat(timespec="seconds")
            runs.append({"run": r["id"], "time": now, "angles": res["this"], "light": res["light"]})
            self._store(r["knob"], r["positions"], runs, tables)
            self._write_run(applied=True)
            self.run = None
            return tables[r["knob"]]

    def drop(self, name: str, run_id: str) -> None:
        """Remove one applied run of a knob (e.g. learned in bad light); the table is the mean of the others."""
        self._knob(name)
        tables = read_tables(self.state_dir)
        t = tables.get(name)
        if not t or not any(x["run"] == run_id for x in t["runs"]):
            raise KeyError(run_id)
        self._store(name, t["labels"], [x for x in t["runs"] if x["run"] != run_id], tables)

    def reset(self, name: str) -> None:
        """Drop every learned run of a knob: back to the table from layout.toml."""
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
        for i, (angle, crop) in enumerate(self.reads):
            if crop.size:
                path = d / f"{datetime.now().strftime('%H%M%S')}_{i}.png"
                cv2.imwrite(str(path), crop)
                if self.store:
                    self.store.add_sample(
                        f"knob:{self.run['knob']}",
                        label,
                        "learn",
                        str(path.relative_to(self.captures)),
                        light=self.run["light"][step],
                        run=self.run["id"],
                        angle=angle,
                    )
        self._write_run(applied=False)

    def _write_run(self, applied: bool) -> None:
        """captures/learn/<run>/run.json: the labels of the crops, with the light of every step (training data)."""
        r = self.run
        if not self.captures or not r:
            return
        d = self.captures / "learn" / r["id"]
        if not d.is_dir():
            return
        keep = ("id", "knob", "positions", "angles", "skipped", "light", "started")
        (d / "run.json").write_text(json.dumps({k: r[k] for k in keep} | {"applied": applied}, indent=1))

    def _light(self, status, frame: np.ndarray, ir: str | None) -> dict:
        lay = self.calib.layout
        dx, dy = status.shift
        panel = round(vision.mean_brightness(frame, lay.panel, dx, dy), 1) if status.stove_visible else None
        return {"mode": status.mode, "panel": panel, "text": light_text(panel), "ir": ir}

    def feed(self, status, frame: np.ndarray, ir: str | None = None) -> None:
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
            light = self._light(status, frame, ir)
            self.live = {
                "time": status.time,
                "angle": angle,
                "level": reading.get("level"),
                "reason": reason or (None if moved else "not_moved"),
                "light": light,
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
            r["light"][r["index"]] = light
            self._save(r["index"], r["positions"][r["index"]])
            self._advance()
