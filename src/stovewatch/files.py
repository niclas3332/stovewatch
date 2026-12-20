"""Index of every file in the captures dir, for the gallery ("Aufnahmen") and the storage numbers (diagnostics).

One walk (os.scandir) serves both, so the gallery and the diagnostics always count the same files. A directory
whose modification time did not change since the last walk is not listed again (adding or removing a file changes
it), so a refresh of ~100k files mostly costs one stat per directory.

Kinds (nothing is left out: whatever matches no rule is "other"):
- frame:  <day>/<stamp>.jpg             full frame saved on a state change
- panel:  <day>/<stamp>_panel.jpg       its control panel with the detection drawn in
- stove:  cooking/<day>/<stamp>.jpg     cooking photo (stove crop) while the stove is on
- knob:   knobs/<knob>/<stamp>_<mode>_<state>.png   knob crop of a check (training data)
- learn:  learn/<run>/<NN>_<label>/<hhmmss>_<n>.png  knob crop of a learning run (sure label)
- sample: corrections/<day>/<stamp>_<element>.png (correction by the user) and import/<kind>/[<name>/]<file>
          (pictures of other stoves, `stovewatch import-samples`): training pictures with a known label
- data:   .json / .jsonl / .txt / .csv  logs and labels
- other:  anything else
"""

from __future__ import annotations

import contextlib
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

KINDS = ("frame", "stove", "panel", "knob", "learn", "sample", "data", "other")
REFRESH_S = 60.0

DAY_RE = re.compile(r"^\d{8}$")
STAMP = r"\d{8}-\d{6}"
FRAME_RE = re.compile(rf"^({STAMP})\.jpg$")
PANEL_RE = re.compile(rf"^({STAMP})_panel\.jpg$")
KNOB_RE = re.compile(rf"^({STAMP})_([a-z]+)_([a-z_]+)\.png$")
RUN_RE = re.compile(rf"^({STAMP})_([A-Za-z0-9_]+)$")
STEP_RE = re.compile(r"^(\d{2})_([A-Za-z0-9_]+)$")
CROP_RE = re.compile(r"^(\d{6})_(\d+)\.png$")
CORRECTION_RE = re.compile(rf"^({STAMP})_([a-z]+)(?:_([A-Za-z0-9_]+))?\.png$")
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
DATA_EXT = {".json", ".jsonl", ".txt", ".csv", ".log"}
# a path the API accepts: plain names separated by "/", no "..", no hidden files
PATH_RE = re.compile(r"^(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*[A-Za-z0-9_][A-Za-z0-9_.-]*$")


@dataclass
class Entry:
    path: str  # relative to the captures dir, "/" separated
    kind: str
    time: str  # local time "YYYY-MM-DDTHH:MM:SS" (from the name, else the file's modification time)
    day: str  # YYYYMMDD
    size: int
    info: dict = field(default_factory=dict)  # knob/mode/state, run/step/label, stamp

    def json(self) -> dict:
        return {
            "path": self.path,
            "kind": self.kind,
            "time": self.time,
            "day": self.day,
            "size": self.size,
        } | self.info


def _stamp_time(stamp: str) -> str:
    return datetime.strptime(stamp, "%Y%m%d-%H%M%S").isoformat()


def classify(rel: str, size: int, mtime: float) -> Entry:
    """Kind, time and details of one file from its path (relative to the captures dir)."""
    parts = rel.split("/")
    name = parts[-1]
    kind, stamp, info = "other", None, {}
    if len(parts) == 2 and DAY_RE.match(parts[0]) and (m := FRAME_RE.match(name)):
        kind, stamp = "frame", m.group(1)
    elif len(parts) == 2 and DAY_RE.match(parts[0]) and (m := PANEL_RE.match(name)):
        kind, stamp = "panel", m.group(1)
    elif len(parts) == 3 and parts[0] == "cooking" and DAY_RE.match(parts[1]) and (m := FRAME_RE.match(name)):
        kind, stamp = "stove", m.group(1)
    elif len(parts) == 3 and parts[0] == "knobs" and (m := KNOB_RE.match(name)):
        kind, stamp = "knob", m.group(1)
        info = {"knob": parts[1], "mode": m.group(2), "state": m.group(3)}
    elif (
        len(parts) == 4
        and parts[0] == "learn"
        and (run := RUN_RE.match(parts[1]))
        and (step := STEP_RE.match(parts[2]))
        and (m := CROP_RE.match(name))
    ):
        kind = "learn"
        stamp = f"{run.group(1)[:8]}-{m.group(1)}"
        info = {"run": parts[1], "step": int(step.group(1)), "label": step.group(2)}
    elif (
        len(parts) == 3
        and parts[0] == "corrections"
        and DAY_RE.match(parts[1])
        and (m := CORRECTION_RE.match(name))
    ):
        kind, stamp = "sample", m.group(1)
        element = f"{m.group(2)}:{m.group(3)}" if m.group(3) else m.group(2)
        info = {"source": "correction", "element": element}
    elif 3 <= len(parts) <= 4 and parts[0] == "import" and os.path.splitext(name)[1].lower() in IMAGE_EXT:
        kind = "sample"
        info = {"source": "import", "element": ":".join(parts[1:-1])}
    elif os.path.splitext(name)[1].lower() in DATA_EXT:
        kind = "data"
    if kind in ("frame", "panel", "stove", "knob"):
        info = info | {"stamp": stamp}
    t = None
    if stamp:
        try:
            t = _stamp_time(stamp)
        except ValueError:
            t = None
    if t is None:
        t = datetime.fromtimestamp(mtime).replace(microsecond=0).isoformat()
    return Entry(path=rel, kind=kind, time=t, day=t[:10].replace("-", ""), size=size, info=info)


class FileIndex:
    """Every file under `captures`, newest first; refreshed at most every `refresh_s` seconds."""

    def __init__(self, captures: Path, refresh_s: float = REFRESH_S):
        self.captures = captures
        self.refresh_s = refresh_s
        self.lock = threading.Lock()
        self._dirs: dict[
            str, tuple[int, list[Entry], list[str]]
        ] = {}  # rel dir -> (mtime_ns, files, subdirs)
        self._entries: list[Entry] = []
        self._at = 0.0
        self.measured: str | None = None

    def entries(self, force: bool = False) -> list[Entry]:
        with self.lock:
            if force or not self._at or time.monotonic() - self._at >= self.refresh_s:
                self._refresh()
            return self._entries

    def _refresh(self) -> None:
        seen: dict[str, tuple[int, list[Entry], list[str]]] = {}
        out: list[Entry] = []
        stack = [""]
        while stack:
            rel = stack.pop()
            path = self.captures / rel if rel else self.captures
            try:
                mtime_ns = path.stat().st_mtime_ns
            except OSError:
                continue
            cached = self._dirs.get(rel)
            if cached and cached[0] == mtime_ns:
                files, subdirs = cached[1], cached[2]
                for e in files:  # logs grow without changing their directory
                    if e.kind == "data":
                        with contextlib.suppress(OSError):
                            e.size = (self.captures / e.path).stat().st_size
            else:
                files, subdirs = [], []
                try:
                    with os.scandir(path) as it:
                        for e in it:
                            child = f"{rel}/{e.name}" if rel else e.name
                            try:
                                if e.is_dir(follow_symlinks=False):
                                    subdirs.append(child)
                                elif e.is_file(follow_symlinks=False):
                                    st = e.stat(follow_symlinks=False)
                                    files.append(classify(child, st.st_size, st.st_mtime))
                            except OSError:
                                continue
                except OSError:
                    continue
            seen[rel] = (mtime_ns, files, subdirs)
            out.extend(files)
            stack.extend(subdirs)
        out.sort(key=lambda e: (e.time, e.path), reverse=True)
        self._dirs = seen
        self._entries = out
        self._at = time.monotonic()
        self.measured = datetime.now().astimezone().isoformat(timespec="seconds")


def summary(entries: list[Entry]) -> dict:
    """Counts for the gallery filters: per kind, per day (with kinds), per knob / mode / state of knob crops."""
    kinds = dict.fromkeys(KINDS, 0)
    days: dict[str, dict] = {}
    knobs: dict[str, int] = {}
    modes: dict[str, int] = {}
    states: dict[str, int] = {}
    size = 0
    for e in entries:
        kinds[e.kind] += 1
        size += e.size
        d = days.setdefault(e.day, {"day": e.day, "count": 0, "kinds": dict.fromkeys(KINDS, 0)})
        d["count"] += 1
        d["kinds"][e.kind] += 1
        if e.kind == "knob":
            knobs[e.info["knob"]] = knobs.get(e.info["knob"], 0) + 1
            modes[e.info["mode"]] = modes.get(e.info["mode"], 0) + 1
            states[e.info["state"]] = states.get(e.info["state"], 0) + 1
    return {
        "total": len(entries),
        "bytes": size,
        "kinds": kinds,
        "days": sorted(days.values(), key=lambda d: d["day"], reverse=True),
        "knobs": dict(sorted(knobs.items())),
        "modes": dict(sorted(modes.items())),
        "states": dict(sorted(states.items())),
    }


def select(
    entries: list[Entry],
    kind: str | None = None,
    day: str | None = None,
    knob: str | None = None,
    mode: str | None = None,
    state: str | None = None,
    cursor: str | None = None,
    limit: int = 200,
    where=None,
) -> tuple[list[Entry], str | None]:
    """One page of the (newest first) entries matching the filters, and the cursor of the next page (None: end).
    The cursor is the sort key "time|path" of the last entry, so new files arriving meanwhile do not shift pages."""
    after = tuple(cursor.split("|", 1)) if cursor and "|" in cursor else None
    page: list[Entry] = []
    for e in entries:
        if after and (e.time, e.path) >= after:
            continue
        if kind and e.kind != kind:
            continue
        if day and e.day != day:
            continue
        if knob and e.info.get("knob") != knob:
            continue
        if mode and e.info.get("mode") != mode:
            continue
        if state and e.info.get("state") != state:
            continue
        if where and not where(e):
            continue
        page.append(e)
        if len(page) > limit:
            break
    more = len(page) > limit
    page = page[:limit]
    return page, (f"{page[-1].time}|{page[-1].path}" if more and page else None)


def resolve(captures: Path, rel: str) -> Path | None:
    """The file `rel` inside the captures dir; None for anything else (other paths, "..", hidden, missing)."""
    if not PATH_RE.match(rel) or any(p in ("", ".", "..") for p in rel.split("/")):
        return None
    root = captures.resolve()
    path = (root / rel).resolve()
    if root not in path.parents or not path.is_file():
        return None
    return path
