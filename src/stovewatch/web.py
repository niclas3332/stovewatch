"""Web UI: JSON API + the built React app (web/dist). Runs in a thread inside `watch`.

Login with the camera user and password (USERNAME_CAM / PASSWORD_CAM). After a login the browser gets a signed
session cookie (HMAC, secret in <state>/web_secret). Everything under /api except login needs that cookie.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import math
import re
import secrets
import shutil
import sys
import threading
import time
import traceback
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from stovewatch import ml as mlmod
from stovewatch import stove as setups
from stovewatch import vision
from stovewatch.analyze import Thresholds, why
from stovewatch.camera import CameraConfig, audio_cmd
from stovewatch.files import KINDS, FileIndex, select, summary
from stovewatch.files import resolve as files_resolve
from stovewatch.layout import (
    REF_WIDTH,
    Calibration,
    Layout,
    Rect,
    knob_of_type,
    knob_positions,
    knob_switches,
    knob_type,
    off_label,
    plates,
    scaled,
)
from stovewatch.learn import Learning, learned_counts, learned_image, light_text, read_tables
from stovewatch.store import Store

COOKIE = "stovewatch_session"
SESSION_DAYS = 30
LABELS = ("ok", "smoke", "burnt", "boiling_over")  # state of the whole photo, or of one plate
# what is on a plate: none = empty, other = other cookware, object = no cookware (sponge, foil, packaging ...)
VESSELS = ("none", "pot", "pot_lid", "pan", "other", "object")
DAY_RE = re.compile(r"^\d{8}$")
FILE_RE = re.compile(r"^\d{8}-\d{6}\.jpg$")
MAX_FAILURES = 5  # failed logins per client before a pause
LOCKOUT_S = 60


@dataclass
class LiveState:
    """What the watch loop knows right now; written by the loop, read by the web thread."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    out: dict | None = None  # last full result (status + sessions)
    photo: bytes = b""  # last stove photo (JPEG)
    frame: np.ndarray | None = None  # last frame, for the diagnostics overlay
    started: float = field(default_factory=time.time)
    # set by the web UI after a new setup was applied; the watch loop then loads the new calibration
    reload: threading.Event = field(default_factory=threading.Event)

    def update(self, out: dict | None = None, photo: bytes | None = None, frame: np.ndarray | None = None):
        with self.lock:
            if out is not None:
                self.out = out
            if photo:
                self.photo = photo
            if frame is not None:
                self.frame = frame


# -- sessions ------------------------------------------------------------------------------------------------


def _secret(state_dir: Path) -> bytes:
    path = state_dir / "web_secret"
    if path.exists():
        return bytes.fromhex(path.read_text().strip())
    state_dir.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    path.write_text(key.hex())
    path.chmod(0o600)
    return key


def make_token(secret: bytes, user: str, now: float | None = None) -> str:
    payload = json.dumps({"u": user, "exp": int((now or time.time()) + SESSION_DAYS * 86400)}).encode()
    sig = hmac.new(secret, payload, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(payload).decode() + "." + base64.urlsafe_b64encode(sig).decode()


def check_token(secret: bytes, token: str | None, now: float | None = None) -> str | None:
    """User name if the token is valid and not expired."""
    if not token or "." not in token:
        return None
    try:
        p, s = token.split(".", 1)
        payload, sig = base64.urlsafe_b64decode(p), base64.urlsafe_b64decode(s)
    except ValueError:
        return None
    if not hmac.compare_digest(sig, hmac.new(secret, payload, hashlib.sha256).digest()):
        return None
    data = json.loads(payload)
    return data["u"] if data.get("exp", 0) > (now or time.time()) else None


# -- history -------------------------------------------------------------------------------------------------


def read_events(state_dir: Path) -> list[dict]:
    path = state_dir / "events.jsonl"
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def event_key(e: dict) -> str:
    """Stable id of an event (time, kind and knob) for marking it as wrong."""
    return f"{e['time']}|{e['event']}|{e.get('knob') or ''}"


def read_wrong(state_dir: Path) -> set[str]:
    """Events the user marked as wrong (state/wrong_events.json, list of event keys)."""
    path = state_dir / "wrong_events.json"
    return set(json.loads(path.read_text())) if path.exists() else set()


def set_wrong(state_dir: Path, keys: list[str], wrong: bool) -> set[str]:
    marked = read_wrong(state_dir)
    marked = marked | set(keys) if wrong else marked - set(keys)
    state_dir.mkdir(parents=True, exist_ok=True)
    tmp = state_dir / "wrong_events.json.tmp"
    tmp.write_text(json.dumps(sorted(marked), indent=1))
    tmp.replace(state_dir / "wrong_events.json")
    return marked


def sessions(events: list[dict], now: str | None = None) -> list[dict]:
    """Hob and oven sessions from the events: start, end (None = still on), minutes, level changes."""
    out: list[dict] = []
    open_: dict[str, dict] = {}
    for e in events:
        kind = e["event"]
        if kind in ("hob_on", "oven_on"):
            part = kind.split("_")[0]
            open_[part] = {"part": part, "start": e["time"], "end": None, "minutes": None, "changes": []}
            out.append(open_[part])
        elif kind in ("hob_off", "oven_off"):
            part = kind.split("_")[0]
            s = open_.pop(part, None)
            if s is None:  # session started before the log
                s = {"part": part, "start": e.get("since"), "end": None, "minutes": None, "changes": []}
                out.append(s)
            s["end"], s["minutes"] = e["time"], e.get("minutes")
        else:
            part = "hob" if kind == "level" else "oven"
            if part in open_:
                open_[part]["changes"].append(e)
    if now:
        for s in open_.values():
            s["minutes"] = int(
                (datetime.fromisoformat(now) - datetime.fromisoformat(s["start"])).total_seconds() // 60
            )
    return out


def runs(sess: list[dict]) -> list[dict]:
    """Overlapping hob and oven sessions joined: from the first on until everything is off. Oldest first.

    Each run: start / end (datetime, end None = still on) and its sessions.
    """
    out: list[dict] = []
    for s in sorted((s for s in sess if s["start"]), key=lambda s: _t(s["start"])):
        end = _t(s["end"]) if s["end"] else None
        cur = out[-1] if out else None
        if cur and (cur["end"] is None or _t(s["start"]) <= cur["end"]):
            cur["end"] = None if end is None or cur["end"] is None else max(cur["end"], end)
            cur["sessions"].append(s)
        else:
            out.append({"start": _t(s["start"]), "end": end, "sessions": [s]})
    return out


def current_run(
    events: list[dict],
    now: str,
    captures: Path | None = None,
    cache: dict | None = None,
    switching: dict[str, tuple[str, str | None]] | None = None,
) -> dict | None:
    """The latest run: hob and oven sessions that overlap, from the first on until everything is off.

    active = something is still on (end None). events = every change inside the run, oldest first.
    With captures: false detections (see mark_doubtful, switching: see there) are left out.
    """
    sess = sessions(events)
    if captures is not None:
        sess = mark_doubtful(sess, captures, cache, switching=switching or {})
        events = [e for e in mark_doubtful_events(events, sess) if not e.pop("doubtful")]
        sess = [s for s in sess if not s["doubtful"]]
    found = runs(sess)
    if not found:
        return None
    start, end = found[-1]["start"], found[-1]["end"]
    stop = end or _t(now)
    return {
        "active": end is None,
        "start": start.isoformat(),
        "end": end.isoformat() if end else None,
        "minutes": int((stop - start).total_seconds() // 60),
        "events": [e for e in events if start <= _t(e["time"]) and (end is None or _t(e["time"]) <= end)],
    }


def _t(iso: str) -> datetime:
    return datetime.fromisoformat(iso)


# -- false detections ----------------------------------------------------------------------------------------


def switching_knobs(lay: Layout) -> dict[str, tuple[str, str | None]]:
    """Knob name -> (part it switches on, its off position) for the knobs that switch their part on (plates, the
    oven function; not the oven temperature)."""
    return {k.name: (k.kind, off_label(k, lay)) for k in lay.knobs if knob_switches(k)}


def _turned(knob: dict, off: str | None) -> bool | None:
    """Knob seen turned (True), seen at its off position (False) or not readable (None)."""
    if knob.get("state") not in ("zero", "turned"):
        return None
    return knob["state"] == "turned" or knob.get("level") not in (None, off)


def _knob_lines(
    path: Path, switching: dict[str, tuple[str, str | None]]
) -> list[tuple[datetime, dict[str, bool]]]:
    """Per status line of captures/<day>/log.jsonl: time and, per part whose switching knobs were all readable,
    whether any of them was turned. switching: see switching_knobs (knobs of other setups are not looked at)."""
    out = []
    for r in _read_jsonl(path):
        if r.get("mode") != "color" or not r.get("stove_visible") or not r.get("time"):
            continue
        parts: dict[str, list] = {}
        for name, k in (r.get("knobs") or {}).items():
            if name in switching:
                part, off = switching[name]
                parts.setdefault(part, []).append(_turned(k, off))
        out.append((_t(r["time"]), {p: any(v) for p, v in parts.items() if None not in v}))
    return out


def mark_doubtful(
    sess: list[dict],
    captures: Path,
    cache: dict | None = None,
    *,
    switching: dict[str, tuple[str, str | None]],
) -> list[dict]:
    """Sets s["doubtful"]: a finished session is a false detection if the switching knobs of its part were read
    during it and stood at 0 / off every time (lamp or oven window seemed lit with nothing switched on: daylight
    on the glass, reflections; or only the oven temperature turned). Sessions without a readable knob (dark, IR,
    covered) and running ones stay real.

    cache: results of sessions that ended a while ago (they do not change any more).
    switching: the knobs that switch a part on (switching_knobs of the layout).
    """
    cache = {} if cache is None else cache
    todo = []
    for s in sess:
        s["doubtful"] = False
        if s["start"] and s["end"]:
            key = (s["part"], s["start"], s["end"])
            if key in cache:
                s["doubtful"] = cache[key]
            else:
                todo.append((s, key))
    if not todo:
        return sess
    days = sorted({_t(x).strftime("%Y%m%d") for s, _ in todo for x in (s["start"], s["end"])})
    lines = [line for d in days for line in _knob_lines(captures / d / "log.jsonl", switching)]
    now = datetime.now().astimezone()
    for s, key in todo:
        a, b = _t(s["start"]), _t(s["end"])
        seen = [parts[s["part"]] for t, parts in lines if a <= t <= b and s["part"] in parts]
        s["doubtful"] = bool(seen) and not any(seen)
        if (now - b).total_seconds() > 120:  # the log line of the last check is written by then
            cache[key] = s["doubtful"]
    return sess


def _event_part(e: dict) -> str:
    return "hob" if e["event"] in ("hob_on", "hob_off", "level") else "oven"


def mark_doubtful_events(events: list[dict], sess: list[dict]) -> list[dict]:
    """Copies of the events with "doubtful": True for the on/off events of a false session. Setting changes
    inside it (level, oven temperature/mode) stay: the knobs really were turned."""
    spans = [(s["part"], _t(s["start"]), _t(s["end"])) for s in sess if s.get("doubtful")]
    return [
        e
        | {
            "doubtful": e["event"].endswith(("_on", "_off"))
            and any(p == _event_part(e) and a <= _t(e["time"]) <= b for p, a, b in spans)
        }
        for e in events
    ]


# -- cooking photos ------------------------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _labels(day_dir: Path) -> dict[str, dict]:
    """file -> {"label": photo label, "plates": {plate: {"vessel": ..., "state": ...}}}.

    Older files stored only the photo label as a string.
    """
    path = day_dir / "labels.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    return {f: {"label": v} if isinstance(v, str) else v for f, v in data.items()}


def _save_labels(day_dir: Path, labels: dict[str, dict]) -> None:
    labels = {f: e for f, e in labels.items() if e.get("label") or e.get("plates") or e.get("fix")}
    tmp = day_dir / "labels.json.tmp"
    tmp.write_text(json.dumps(labels, indent=1, sort_keys=True))
    tmp.replace(day_dir / "labels.json")


def dials(calib: Calibration) -> dict[str, list[tuple[float, str]]]:
    """Knob positions as (clockwise angle from 0, label) per setting (hob, oven_temp, oven_mode): the table of the
    knob of that type (hob: the plate knob with the most positions); settings the stove has no knob for are left
    out."""
    lay = calib.layout
    scales = lay.scales
    out: dict[str, list[tuple[float, str]]] = {}
    by_type = {"hob": "plate", "oven_temp": "temperature", "oven_mode": "mode"}
    for setting, kind in by_type.items():
        knobs = [k for k in lay.knobs if knob_type(k) == kind]
        if not knobs:
            continue
        k = max(knobs, key=lambda k: len(knob_positions(k, lay)))
        positions = knob_positions(k, lay)
        table = scales.get(k.scale or "")
        if not table or [label for _, label in table] != positions:
            n = len(positions)
            table = [(round(270 * i / max(n - 1, 1), 1), p) for i, p in enumerate(positions)]
        out[setting] = [(a, label) for a, label in table]
    return out


def settings_choices(calib: Calibration) -> dict[str, list[str]]:
    """Possible knob positions (labels only) for corrections."""
    return {k: [label for _, label in v] for k, v in dials(calib).items()}


def check_fix(fix: object, choices: dict[str, list[str]], places: set[str]) -> dict:
    """Validated correction of the detected settings; raises ValueError with a readable reason.
    places: plate places of the stove (layout.plates)."""
    if not isinstance(fix, dict):
        raise ValueError("fix must be an object")
    if set(fix) - {"levels", "oven_temp", "oven_mode"}:
        raise ValueError("fix may only contain levels, oven_temp, oven_mode")
    out: dict = {}
    levels = fix.get("levels") or {}
    if not isinstance(levels, dict):
        raise ValueError("levels must be an object")
    for plate, level in levels.items():
        if plate not in places:
            raise ValueError(f"unknown plate {plate!r}")
        if level not in choices.get("hob", []):
            raise ValueError(f"{plate}: level must be one of {', '.join(choices.get('hob', []))}")
    if levels:
        out["levels"] = levels
    for key in ("oven_temp", "oven_mode"):
        if fix.get(key) is not None:
            if fix[key] not in choices.get(key, []):
                raise ValueError(f"{key} must be one of {', '.join(choices.get(key, []))}")
            out[key] = fix[key]
    return out


def check_plates(plates: object, places: set[str]) -> dict[str, dict]:
    """Validated plate entries; raises ValueError with a readable reason. places: as in check_fix."""
    if not isinstance(plates, dict):
        raise ValueError("plates must be an object")
    out = {}
    for plate, entry in plates.items():
        if plate not in places:
            raise ValueError(f"unknown plate {plate!r}")
        if not isinstance(entry, dict) or set(entry) - {"vessel", "state"}:
            raise ValueError(f"{plate}: only vessel and state are allowed")
        vessel, state = entry.get("vessel"), entry.get("state")
        if vessel is not None and vessel not in VESSELS:
            raise ValueError(f"{plate}: vessel must be one of {', '.join(VESSELS)}")
        if state is not None and state not in LABELS:
            raise ValueError(f"{plate}: state must be one of {', '.join(LABELS)}")
        clean = {k: v for k, v in (("vessel", vessel), ("state", state)) if v is not None}
        if clean:
            out[plate] = clean
    return out


def frame_times(captures: Path, day: str) -> list[tuple[datetime, str]]:
    """Full frames saved on every state change (captures/<YYYYMMDD>/<stamp>.jpg), oldest first."""
    d = captures / day.replace("-", "")
    if not d.is_dir():
        return []
    out = []
    for f in d.iterdir():
        if FILE_RE.match(f.name):
            out.append((datetime.strptime(f.name[:15], "%Y%m%d-%H%M%S"), f.name))
    return sorted(out)


def photo_at(frames: list[tuple[datetime, str]], time: str | None, window: float = 20.0) -> str | None:
    """The frame saved right after `time` (the check that saw the change), if there is one."""
    if not time:
        return None
    t = datetime.fromisoformat(time).replace(tzinfo=None)  # file names are local time
    # The frame is written about one second after the camera picture was taken (= event time).
    best = min(frames, key=lambda f: abs((f[0] - t).total_seconds() - 1), default=None)
    if best and -2 <= (best[0] - t).total_seconds() <= window:
        return best[1]
    return None


def attach_why(events: list[dict], rows: dict[str, dict], calib: Calibration) -> list[dict]:
    """on/off events from before 2026-12-20 have no "why": take it from the log line of the check that saw them
    (rows: time -> line of captures/<day>/log.jsonl)."""
    for e in events:
        if "why" in e or not e["event"].endswith(("_on", "_off")):
            continue
        r = rows.get(e["time"])
        if r:
            part = e["event"].split("_")[0]
            e["why"] = why(
                part,
                e["event"].endswith("_on"),
                calib,
                r.get("lamps") or {},
                r.get("oven_window") or {},
                r.get("knobs") or {},
            )
    return events


def attach_photos(events: list[dict], frames: list[tuple[datetime, str]]) -> list[dict]:
    return [e | {"photo": photo_at(frames, e["time"])} for e in events]


# A decoded 4K frame takes ~25 MB. A page full of thumbnails sends dozens of requests at once; decoding them all
# in parallel ran the container out of memory (OOM kill 2026-12-20). So: at most two at a time, at reduced size.
SCALING = threading.BoundedSemaphore(2)
REDUCED = {
    8: cv2.IMREAD_REDUCED_COLOR_8,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    2: cv2.IMREAD_REDUCED_COLOR_2,
    1: cv2.IMREAD_COLOR,
}
SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from the JPEG header, without decoding the picture."""
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 <= len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker in SOF:
            return int.from_bytes(data[i + 7 : i + 9], "big"), int.from_bytes(data[i + 5 : i + 7], "big")
        i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
    return None


def jpeg_response(path: Path, w: int | None, crop: Rect | None = None) -> Response:
    """The file as it is, or scaled to width w (thumbnails), optionally only the part `crop` (full-size px)."""
    if not w and not crop:
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})
    data = path.read_bytes()
    if not data:
        raise HTTPException(404, "picture is empty")
    width = (jpeg_size(data) or (0, 0))[0]
    part = (crop[2] - crop[0]) if crop else width
    w = max(64, min(w or part, part or w or 64))
    factor = next(f for f in (8, 4, 2, 1) if f == 1 or part // f >= w)  # decode no larger than needed
    with SCALING:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), REDUCED[factor])
        if img is None:
            raise HTTPException(404, "picture unreadable")
        if crop:
            x0, y0, x1, y1 = (round(v / factor) for v in crop)
            img = img[y0:y1, x0:x1]
        if img.shape[1] != w:
            img = cv2.resize(img, (w, round(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
        _, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(jpeg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


def frame_days(captures: Path) -> list[dict]:
    """Days with saved full frames (captures/<YYYYMMDD>/), newest first."""
    if not captures.exists():
        return []
    days = []
    for d in sorted((p for p in captures.iterdir() if p.is_dir() and DAY_RE.match(p.name)), reverse=True):
        count = sum(1 for f in d.iterdir() if FILE_RE.match(f.name))
        if count:
            days.append({"day": d.name, "count": count})
    return days


def frame_day(captures: Path, day: str) -> list[dict]:
    """Every full frame of a day, oldest first, with what the check saw (from <day>/log.jsonl)."""
    d = captures / day
    seen = {r["stamp"]: r for r in _read_jsonl(d / "log.jsonl") if r.get("full_frame") and r.get("stamp")}
    rows = []
    for t, name in frame_times(captures, day):
        if (d / name).stat().st_size == 0:  # left empty when the NAS froze while writing
            continue
        r = seen.get(name[:15], {})
        rows.append(
            {
                "file": name,
                "time": r.get("time") or t.isoformat(),
                "mode": r.get("mode"),
                "camera": r.get("camera"),
                "hob_on": r.get("hob_on"),
                "oven_on": r.get("oven_on"),
                "levels": {k: v.get("level") for k, v in (r.get("knobs") or {}).items()},
                "oven_temp": r.get("oven_temp"),
                "oven_mode": r.get("oven_mode"),
                "person": r.get("person"),
                "issues": r.get("issues") or [],
                "lamps": {name: v.get("on") for name, v in (r.get("lamps") or {}).items()},
                "oven_window": {k: r["oven_window"].get(k) for k in ("lit", "ratio")}
                if r.get("oven_window")
                else None,
            }
        )
    return rows


def cooking_days(captures: Path) -> list[dict]:
    root = captures / "cooking"
    if not root.exists():
        return []
    days = []
    for d in sorted((p for p in root.iterdir() if p.is_dir() and DAY_RE.match(p.name)), reverse=True):
        count = sum(1 for f in d.iterdir() if FILE_RE.match(f.name))
        days.append({"day": d.name, "count": count, "labeled": len(_labels(d))})  # entries are never empty
    return days


PICTURE_KEYS = ("hob_on", "hob_levels", "oven_on", "oven_temp", "oven_mode")


def picture_values(row: dict, lay: Layout | None) -> dict | None:
    """What was read in this very picture. The tracker values of a log line lag behind the picture: a change counts
    only once the next check confirms it, and a knob that cannot be read keeps its last value (2026-12-20 23:48:20:
    the picture shows the temperature knob at 0, the line said 100). Photos from before "read" was logged: the levels
    from their knob details; older ones have nothing per picture (None)."""
    if isinstance(row.get("read"), dict):
        return {k: v for k, v in row["read"].items() if k in PICTURE_KEYS}
    knobs = row.get("knobs")
    if not knobs or lay is None:
        return None
    out: dict = {"hob_levels": {n: (knobs.get(n) or {}).get("level") for n in (row.get("hob_levels") or {})}}
    for key, kind in (("oven_temp", "temperature"), ("oven_mode", "mode")):
        k = knob_of_type(lay, kind)
        out[key] = (knobs.get(k.name) or {}).get("level") if k else None
    return out


def cooking_day(
    captures: Path, day: str, moments: list[dict] | None = None, lay: Layout | None = None
) -> list[dict]:
    """Photos of a day with their labels; values labelled in the history fill in (from_history: True). The values
    of a photo are the ones read in that picture (values: "picture"); the tracker's are kept as "tracked". Photos
    without values per picture keep the tracker's (values: "history": they can differ from the picture)."""
    d = captures / "cooking" / day
    labels = _labels(d)
    rows = [r for r in _read_jsonl(d / "log.jsonl") if (d / r.get("file", "")).exists()]
    for r in rows:
        pic = picture_values(r, lay)
        r["tracked"] = {k: r.get(k) for k in PICTURE_KEYS}
        r["values"] = "history" if pic is None else "picture"
        if pic is not None:
            r.update(pic)
        entry = labels.get(r["file"], {})
        r["label"] = entry.get("label")
        r["plates"] = entry.get("plates", {})
        r["fix"] = entry.get("fix", {})  # corrected settings (detected values stay in the row)
        m = moment_at(moments, _photo_time(r)) if moments else None
        if m:
            apply_moment(r, m)
    return rows


PHOTO_GAP_S = 300  # photos outside a recorded run: a longer break starts a new group


def _photo_time(photo: dict) -> datetime:
    """Time of a cooking photo; older lines without one: from the file name (local time)."""
    if photo.get("time"):
        return _t(photo["time"])
    return datetime.strptime(photo["file"][:15], "%Y%m%d-%H%M%S").astimezone()


def photo_sessions(photos: list[dict], all_runs: list[dict]) -> list[dict]:
    """Cooking photos grouped by run (overlapping hob/oven sessions), newest run first, photos oldest first.

    Each group: start, end, parts (hob / oven), doubtful (every session of the run is a false detection),
    files. Photos outside any recorded run are grouped by breaks of more than PHOTO_GAP_S.
    """
    groups: list[dict] = []
    by_run: dict[int, dict] = {}
    loose: dict | None = None
    timed = [(_photo_time(p), p) for p in photos]
    for t, p in sorted(timed, key=lambda x: x[0]):
        i = next(
            (
                i
                for i, r in enumerate(all_runs)
                if (r["start"] - t).total_seconds() <= 5
                and (r["end"] is None or (t - r["end"]).total_seconds() <= 30)
            ),
            None,
        )
        if i is not None:
            if i not in by_run:
                r = all_runs[i]
                real = [s for s in r["sessions"] if not s.get("doubtful")]
                by_run[i] = {
                    "start": r["start"].isoformat(),
                    "end": r["end"].isoformat() if r["end"] else None,
                    "parts": sorted({s["part"] for s in real or r["sessions"]}),
                    "doubtful": not real,
                    "files": [],
                }
                groups.append(by_run[i])
            by_run[i]["files"].append(p["file"])
            continue
        if loose is None or (t - _t(loose["end"])).total_seconds() > PHOTO_GAP_S:
            loose = {
                "start": t.isoformat(),
                "end": t.isoformat(),
                "parts": [],
                "doubtful": False,
                "files": [],
            }
            groups.append(loose)
        loose["end"] = t.isoformat()
        loose["files"].append(p["file"])
        for part in ("hob", "oven"):
            if p.get(f"{part}_on") and part not in loose["parts"]:
                loose["parts"].append(part)
    return sorted(groups, key=lambda g: _t(g["start"]), reverse=True)


def set_label(captures: Path, day: str, file: str, label: str | None) -> None:
    d = captures / "cooking" / day
    labels = _labels(d)
    labels.setdefault(file, {})["label"] = label
    _save_labels(d, labels)


def set_fix(captures: Path, day: str, file: str, fix: dict) -> None:
    d = captures / "cooking" / day
    labels = _labels(d)
    labels.setdefault(file, {})["fix"] = fix
    _save_labels(d, labels)


def set_plates(captures: Path, day: str, files: list[str], plates: dict[str, dict]) -> None:
    """Same plates (vessels and states) for several photos, e.g. a whole stretch of one cooking session."""
    d = captures / "cooking" / day
    labels = _labels(d)
    for f in files:
        labels.setdefault(f, {})["plates"] = plates
    _save_labels(d, labels)


# -- history moments -----------------------------------------------------------------------------------------
# A moment = the events of one check (within MOMENT_GAP_S). Each moment of the history shows the stove as it was
# afterwards, the best picture taken after it (nobody in front) and can be labelled: corrected settings and what
# stands on the plates. Labels: captures/cooking/moments.json {"<moment start>": {"fix": {...}, "plates": {...}}}.
# A corrected setting holds until the next moment; plates (vessel, state) carry on to later moments until they get
# their own entry or hob and oven are both off. Cooking photos in that time get these values (photo entries win).

MOMENT_GAP_S = 2
MAX_LISTENERS = 3  # /api/audio streams at the same time
MAX_LISTEN_S = 3600  # a stream ends after this (a connection a proxy forgot to close must not run for ever)
PHOTO_WINDOW_S = 600  # look for a clear picture this long after a moment (at most until the next one)
SHAKY = {"person_in_front", "knobs_covered", "camera_moved", "stove_not_visible", "stove_covered"}


def read_moment_labels(captures: Path) -> dict[str, dict]:
    path = captures / "cooking" / "moments.json"
    return json.loads(path.read_text()) if path.exists() else {}


def set_moment_label(captures: Path, start: str, fix: dict, plates: dict) -> None:
    """Empty fix and plates remove the label."""
    labels = read_moment_labels(captures)
    if fix or plates:
        labels[start] = {"fix": fix, "plates": plates}
    else:
        labels.pop(start, None)
    d = captures / "cooking"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "moments.json.tmp"
    tmp.write_text(json.dumps(labels, indent=1, sort_keys=True))
    tmp.replace(d / "moments.json")


def hidden_events(events: list[dict], wrong: set[str], sess: list[dict]) -> set[str]:
    """Keys of events that do not count: marked wrong, or on/off of a false session (see mark_doubtful)."""
    flagged = mark_doubtful_events(events, sess)
    return wrong | {event_key(e) for e in flagged if e["doubtful"]}


def build_moments(events: list[dict], hidden: set[str], labels: dict[str, dict]) -> list[dict]:
    """All moments, oldest first: start, end (next counting moment), events, state afterwards, own label, plates.

    state: what the stove was set to after the moment (hidden events do not change it): hob_on, oven_on,
    levels (knob -> level), oven_temp, oven_mode.
    """

    def what(e: dict) -> str:  # what an event sets: on and off of one part never share a moment
        kind = e["event"]
        return kind.split("_")[0] if kind.endswith(("_on", "_off")) else f"{kind}:{e.get('knob', '')}"

    groups: list[list[dict]] = []
    for e in sorted(events, key=lambda e: _t(e["time"])):
        if (
            groups
            and (_t(e["time"]) - _t(groups[-1][0]["time"])).total_seconds() <= MOMENT_GAP_S
            and what(e) not in {what(x) for x in groups[-1]}
        ):
            groups[-1].append(e)
        else:
            groups.append([e])
    state: dict = {"hob_on": None, "oven_on": None, "levels": {}, "oven_temp": None, "oven_mode": None}
    plates: dict = {}
    out: list[dict] = []
    for g in groups:
        counting = [e for e in g if event_key(e) not in hidden]
        for e in counting:
            kind = e["event"]
            if kind in ("hob_on", "hob_off", "oven_on", "oven_off"):
                state[f"{kind.split('_')[0]}_on"] = kind.endswith("_on")
            elif kind == "level":
                state["levels"] = state["levels"] | {e["knob"]: e["to"]}
            elif kind in ("oven_temp", "oven_mode"):
                state[kind] = e["to"]
        if state["hob_on"] is False and state["oven_on"] is not True:
            plates = {}  # everything off: no vessels from before
        start = g[0]["time"]
        own = labels.get(start)
        plates = plates | (own or {}).get("plates", {})
        out.append(
            {
                "start": start,
                "end": None,
                "events": [e | {"hidden": event_key(e) in hidden} for e in g],
                "counts": bool(counting),
                "state": {**state, "levels": dict(state["levels"])},
                "label": own,
                "plates": {p: v for p, v in plates.items() if v},
            }
        )
    nxt = None
    for m in reversed(out):  # end = start of the next moment that counts
        m["end"] = nxt
        if m["counts"]:
            nxt = m["start"]
    return out


def moment_at(moments: list[dict], t: datetime) -> dict | None:
    """The counting moment whose time span holds t."""
    found = None
    for m in moments:
        if m["counts"] and _t(m["start"]) <= t:
            found = m
        elif _t(m["start"]) > t:
            break
    return found if found and (not found["end"] or t < _t(found["end"])) else None


def apply_moment(row: dict, m: dict) -> None:
    """Moment values under the photo's own entries: per plate and per setting the photo wins."""
    own_fix = (m["label"] or {}).get("fix", {})
    if not own_fix and not m["plates"]:
        return
    row["from_history"] = True
    row["plates"] = m["plates"] | row["plates"]
    fix = {k: v for k, v in own_fix.items() if k != "levels"} | {
        k: v for k, v in row["fix"].items() if k != "levels"
    }
    levels = own_fix.get("levels", {}) | row["fix"].get("levels", {})
    if levels:
        fix["levels"] = levels
    row["fix"] = fix


def picture_candidates(captures: Path, day: str) -> list[dict]:
    """Pictures of a day for the history: cooking photos (stove crop, every few seconds while on) and the full
    frames saved on every state change. clear = nobody in front and nothing covering the panel."""
    out = []
    d = captures / "cooking" / day
    for r in _read_jsonl(d / "log.jsonl"):
        if r.get("file") and (d / r["file"]).exists():
            out.append(
                {
                    "kind": "cooking",
                    "day": day,
                    "file": r["file"],
                    "time": _photo_time(r),
                    "person": r.get("person"),
                    "clear": r.get("person") is False and not SHAKY & set(r.get("issues") or []),
                }
            )
    for r in frame_day(captures, day):
        out.append(
            {
                "kind": "frame",
                "day": day,
                "file": r["file"],
                "time": _t(r["time"]).astimezone(),  # frames without a log line: local time from the name
                "person": r["person"],
                "clear": r["person"] is False and r["camera"] == "in_place" and not SHAKY & set(r["issues"]),
            }
        )
    return sorted(out, key=lambda c: (c["time"], c["kind"] != "cooking"))


def best_picture(candidates: list[dict], start: datetime, end: datetime | None) -> dict | None:
    """A picture of this moment only (up to the next moment, at most PHOTO_WINDOW_S): the first clear one; else the
    first without a person; else the first one (the check itself, hand in front and all). Never one after the next
    moment: that shows a later state than the moment says (2026-12-20 "hob_3 0 -> 9" showed hob_3 at 5)."""
    stop = start + timedelta(seconds=PHOTO_WINDOW_S)
    near = min(stop, end) if end else stop
    inside = [c for c in candidates if start - timedelta(seconds=1) <= c["time"] < near]
    pick = next((c for c in inside if c["clear"]), None) or next(
        (c for c in inside if c["person"] is False), None
    )
    pick = pick or (inside[0] if inside else None)
    if not pick:
        return None
    return {k: v for k, v in pick.items() if k != "time"} | {"time": pick["time"].isoformat()}


def confirmed_frame(events: list[dict]) -> tuple[str, str] | None:
    """(day, file) of the full frame saved of the check that confirmed these events (tracker: "frame")."""
    rel = next((e["frame"] for e in events if e.get("frame")), None)
    day, _, file = (rel or "").partition("/")
    return (day, file) if DAY_RE.match(day) and FILE_RE.match(file) else None


def confirm_picture(candidates: list[dict], events: list[dict], captures: Path) -> dict | None:
    """The picture of a moment: the frame of the check that confirmed it, the very picture the decision was made on
    (its knobs were seen clearly, see tracker and analyze). None for events from before it was saved."""
    found = confirmed_frame(events)
    if not found or not (captures / found[0] / found[1]).is_file():
        return None
    day, file = found
    c = next((c for c in candidates if c["kind"] == "frame" and c["day"] == day and c["file"] == file), None)
    c = c or {
        "kind": "frame",
        "day": day,
        "file": file,
        "time": datetime.strptime(file[:15], "%Y%m%d-%H%M%S").astimezone(),
        "person": None,
        "clear": False,
    }
    return {k: v for k, v in c.items() if k != "time"} | {"time": c["time"].isoformat(), "confirm": True}


def log_row(captures: Path, day: str, stamp: str) -> dict | None:
    """The status line of the check that saved this full frame."""
    return next(
        (
            r
            for r in _read_jsonl(captures / day / "log.jsonl")
            if r.get("stamp") == stamp and r.get("full_frame")
        ),
        None,
    )


def fix_knobs(lay: Layout, fix: dict, plate_map: dict[str, str]) -> dict[str, str]:
    """Knob name -> position from a correction of the settings (levels per plate, oven temperature and mode)."""
    by_place = {place: name for name, place in plate_map.items()}
    out = {by_place[place]: level for place, level in (fix.get("levels") or {}).items() if place in by_place}
    for key, kind in (("oven_temp", "temperature"), ("oven_mode", "mode")):
        k = next((k for k in lay.knobs if knob_type(k) == kind), None)
        if k and fix.get(key) is not None:
            out[k.name] = fix[key]
    return out


def frame_light(row: dict, frame: np.ndarray, lay: Layout) -> dict:
    """Light of a saved check (older log lines have no panel brightness: measured on the frame)."""
    panel = row.get("light")
    if panel is None:
        dx, dy = row.get("shift") or (0, 0)
        panel = round(vision.mean_brightness(frame, lay.panel, dx, dy), 1)
    return {"mode": row.get("mode"), "panel": panel, "text": light_text(panel), "ir": row.get("ir_mode")}


def corrections_from_frame(
    store: Store,
    captures: Path,
    lay: Layout,
    rel: str,
    wanted: dict[str, str],
    since: str | None,
    source: str = "correction",
) -> dict:
    """Training pictures from a corrected (or confirmed) history moment: the crop of every corrected knob in the
    frame of that check, if the knob was seen clearly there (no hand, no person, row free) in a colour picture.
    Corrections: knobs no longer in the correction lose their picture of this frame. since: time of the active setup
    (older frames: other positions, not cut). source: "correction" or "confirmed" (the moment was read right)."""
    day, _, file = rel.partition("/")
    row = log_row(captures, day, file[:15])
    out: dict = {"frame": rel, "added": [], "skipped": {}}
    if row is None:
        out["skipped"] = dict.fromkeys(wanted, "no_log")
        return out
    taken = _t(row["time"]) if row.get("time") else datetime.strptime(file[:15], "%Y%m%d-%H%M%S").astimezone()
    if since and taken < _t(since):
        out["skipped"] = dict.fromkeys(wanted, "older_setup")
        return out
    frame = cv2.imread(str(captures / rel))
    if frame is None or row.get("mode") != "color":
        out["skipped"] = dict.fromkeys(wanted, "no_colour_picture")
        return out
    light = frame_light(row, frame, lay)
    shift = tuple(row.get("shift") or (0, 0))
    kept = set()
    for name, label in wanted.items():
        k = mlmod.find_knob(lay, name)
        info = (row.get("knobs") or {}).get(name) or {}
        if k is None or label not in knob_positions(k, lay):
            out["skipped"][name] = "unknown"
        elif not mlmod.knob_clear(info):
            out["skipped"][name] = "not_clear"
        else:
            element = f"knob:{name}"
            mlmod.save_correction(
                store, captures, frame, lay, element, label, shift, light, rel, file[:15], source
            )
            kept.add(element)
            out["added"].append(name)
    if source != "correction":
        return out
    for old in store.corrections(rel):
        if old["element"].startswith("knob:") and old["element"] not in kept and not old["excluded"]:
            store.exclude(old["id"])
    return out


def photo_knobs(lay: Layout, photo: dict, plate_map: dict[str, str]) -> dict[str, str]:
    """Knob name -> position shown for a cooking photo: its own correction first, else what was detected."""
    out = {n: str(v) for n, v in (photo.get("hob_levels") or {}).items() if v is not None}
    for key, kind in (("oven_temp", "temperature"), ("oven_mode", "mode")):
        k = next((k for k in lay.knobs if knob_type(k) == kind), None)
        if k and photo.get(key) is not None:
            out[k.name] = str(photo[key])
    out.update(fix_knobs(lay, photo.get("fix") or {}, plate_map))
    return {n: v for n, v in out.items() if mlmod.find_knob(lay, n) is not None}


def training_from_cooking_photo(
    store: Store,
    captures: Path,
    lay: Layout,
    frame_size: tuple[int, int],
    day: str,
    photo: dict,
    wanted: dict[str, str],
    since: str | None,
    source: str,
) -> dict:
    """Training pictures from a cooking photo (a full-resolution crop of the stove): every knob in `wanted` that was
    seen clearly when the photo was taken. Where the crop lies in the frame and the knob details come from the photo's
    log line; photos from before that was logged use the status line of the same check, if there is one."""
    file = photo["file"]
    out: dict = {"frame": f"cooking/{day}/{file}", "added": [], "skipped": {}}
    row = photo if photo.get("knobs") and photo.get("crop") else None
    if row is None:
        status = next(
            (r for r in _read_jsonl(captures / day / "log.jsonl") if r.get("time") == photo.get("time")), None
        )
        if status is not None:
            w, h = frame_size
            shift = tuple(status.get("shift") or (0, 0))
            row = {**status, "crop": list(vision.stove_rect(lay, shift, w, h))}
    if row is None:
        out["skipped"] = dict.fromkeys(wanted, "no_log")
        return out
    if since and photo.get("time") and _t(photo["time"]) < _t(since):
        out["skipped"] = dict.fromkeys(wanted, "older_setup")
        return out
    crop = cv2.imread(str(captures / "cooking" / day / file))
    x0, y0, x1, y1 = row["crop"]
    if row.get("mode") != "color" or crop is None:
        out["skipped"] = dict.fromkeys(wanted, "no_colour_picture")
        return out
    if crop.shape[:2] != (y1 - y0, x1 - x0):
        out["skipped"] = dict.fromkeys(wanted, "no_crop")
        return out
    w, h = frame_size
    frame = np.zeros(
        (h, w, 3), np.uint8
    )  # the crop back at its place, so the knobs are cut like from a frame
    frame[y0:y1, x0:x1] = crop
    light = frame_light(row, frame, lay)
    shift = tuple(row.get("shift") or (0, 0))
    for name, label in wanted.items():
        k = mlmod.find_knob(lay, name)
        info = (row.get("knobs") or {}).get(name) or {}
        if k is None or label not in knob_positions(k, lay):
            out["skipped"][name] = "unknown"
        elif not mlmod.knob_clear(info):
            out["skipped"][name] = "not_clear"
        elif (
            mlmod.save_correction(
                store,
                captures,
                frame,
                lay,
                f"knob:{name}",
                label,
                shift,
                light,
                out["frame"],
                file[:15],
                source,
            )
            is None
        ):
            out["skipped"][name] = "no_crop"
        else:
            out["added"].append(name)
    return out


def moment_knobs(lay: Layout, m: dict, plate_map: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Knob name -> position after a history moment (its own correction first, else what was detected), and the
    knobs without a value (why). A plate knob never seen turned while the hob is off stands at its first position."""
    state = m["state"]
    fix = (m.get("label") or {}).get("fix") or {}
    found = dict(state.get("levels") or {})
    for key, kind in (("oven_temp", "temperature"), ("oven_mode", "mode")):
        k = next((k for k in lay.knobs if knob_type(k) == kind), None)
        if k and state.get(key) is not None:
            found[k.name] = state[key]
    found |= fix_knobs(lay, fix, plate_map)
    wanted, skipped = {}, {}
    for k in lay.knobs:
        label = found.get(k.name)
        if label is None and knob_type(k) == "plate" and state.get("hob_on") is False:
            label = (knob_positions(k, lay) or [None])[0]
        if label is None:
            skipped[k.name] = "no_value"
        else:
            wanted[k.name] = str(label)
    return wanted, skipped


def knob_block(info: dict | None) -> str | None:
    """Why the live picture of a knob cannot become a training picture (None: it can). Same rules as ml.knob_clear,
    with the reason the status page shows (web/src/lib/ml.ts correctable)."""
    if not info:
        return "missing"
    if info.get("person"):
        return "person"
    if info.get("present") is False or info.get("covered_by"):
        return "covered"
    if info.get("row_covered"):
        return "row_covered"
    if not mlmod.knob_clear(info):
        return "covered"
    return None


# a lamp counts as clearly off / on in a confirmation only this far from the detection threshold (contrast)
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


def window_block(info: dict | None, th: Thresholds) -> str | None:
    """Why the oven light of this check is not certain enough to confirm (None: it is), like lamp_block."""
    if not info or info.get("lit") is None:
        return "person" if info else "missing"
    ratio = info.get("ratio")
    if ratio is None:
        return "unsure"
    if ratio <= th.window_lit_ratio * WINDOW_SURE_OFF:
        seen = False
    elif ratio >= th.window_lit_ratio * WINDOW_SURE_ON:
        seen = True
    else:
        return "unsure"
    return None if seen == info["lit"] else "disagree"


def confirm_plan(out: dict, lay: Layout, th: Thresholds | None = None) -> dict:
    """What "✓ correct" saves from the live check: {"save": {element: label}, "skipped": {element: {"why", "label"}},
    "by_model": [element, ...]}. Knobs seen clearly with a reading, lamps whose on/off is certain; only in a colour
    picture with the stove in view. A knob without a counted reading (dim light: the line is not read, the model not
    tested there yet) takes the model's value: the person confirms it by looking, and that is how the model learns
    this light."""
    th = th or Thresholds()
    save: dict[str, str] = {}
    skipped: dict[str, dict] = {}
    by_model: list[str] = []
    color = out.get("mode") == "color"
    for k in lay.knobs:
        element = f"knob:{k.name}"
        info = (out.get("knobs") or {}).get(k.name)
        level = (info or {}).get("level")
        why_not = "not_color" if not color else knob_block(info)
        if why_not is None and level is None and ((info or {}).get("ml") or {}).get("level") is not None:
            level = info["ml"]["level"]
            by_model.append(element)
        if (
            why_not is None and level is None
        ):  # seen, but nothing read (too dark for the line, model not sure yet)
            why_not = "too_dark" if (info or {}).get("too_dark") else "no_reading"
        elif why_not is None and str(level) not in knob_positions(k, lay):
            why_not = "unknown"
        if why_not:
            skipped[element] = {"why": why_not, "label": level}
        else:
            save[element] = str(level)
    for name in lay.lamps:
        element = f"lamp:{name}"
        info = (out.get("lamps") or {}).get(name)
        on = (info or {}).get("on")
        label = None if on is None else "on" if on else "off"
        if not color:
            why_not = "not_color"
        elif out.get("stove_visible") is False:
            why_not = "hidden"
        else:
            why_not = lamp_block(info, th)
        if why_not:
            skipped[element] = {"why": why_not, "label": label}
        else:
            save[element] = str(label)
    if lay.oven_window is not None:
        info = out.get("oven_window") or None
        lit = (info or {}).get("lit")
        label = None if lit is None else "on" if lit else "off"
        if not color:
            why_not = "not_color"
        elif out.get("stove_visible") is False:
            why_not = "hidden"
        else:
            why_not = window_block(info, th)
        if why_not:
            skipped["window"] = {"why": why_not, "label": label}
        else:
            save["window"] = str(label)
    plan = {"save": save, "skipped": skipped}
    if any(e in save for e in by_model):
        plan["by_model"] = [e for e in by_model if e in save]
    return plan


def save_live_pictures(
    store, captures: Path, frame: np.ndarray, lay: Layout, out: dict, save: dict[str, str], source: str
) -> tuple[list[dict], list[dict]]:
    """The elements of a live check as training pictures with these labels (the full frame is kept next to them):
    (saved [{element, label, sample}], skipped [{element, label, why}])."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    d = captures / mlmod.CORRECTIONS / stamp[:8]
    d.mkdir(parents=True, exist_ok=True)
    full = d / f"{stamp}.jpg"
    if full.exists() and source == AUTO_OFF:
        # someone confirmed or corrected in this very second: same file names, their labels stay
        return [], [{"element": e, "label": lab, "why": "same_second"} for e, lab in save.items()]
    if not full.exists():
        cv2.imwrite(str(full), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    panel = out.get("light")
    light = {"mode": out.get("mode"), "panel": panel, "text": light_text(panel), "ir": out.get("ir_mode")}
    saved, skipped = [], []
    for element, label in save.items():
        sid = mlmod.save_correction(
            store,
            captures,
            frame,
            lay,
            element,
            label,
            tuple(out.get("shift") or (0, 0)),
            light,
            str(full.relative_to(captures)),
            stamp,
            source,
        )
        if sid is None:
            skipped.append({"element": element, "label": label, "why": "no_crop"})
        else:
            saved.append({"element": element, "label": label, "sample": sid})
    return saved, skipped


# -- knob pictures without anyone: the stove is certainly off -----------------------------------------------

AUTO_OFF = "auto_off"  # source of these training pictures
AUTO_OFF_AFTER_S = 10 * 60  # everything off at least this long: every knob stands at its off position
AUTO_OFF_EVERY_S = 30 * 60  # at most one picture per half hour: other light, other time of day
AUTO_OFF_PER_LIGHT = 20  # per knob and light: then that light has enough off pictures
AUTO_OFF_TRAIN_EVERY = 4  # training after every 4th picture (it slows the live check down while it runs)
AUTO_OFF_GAP_S = 5 * 60  # no check this long (camera offline, restart): "off since" starts again
AUTO_OFF_VETO_CONF = 0.5  # a model reading of another position from this confidence on: not certainly off


def stove_parts(lay: Layout) -> list[str]:
    """Parts this stove has: a knob, a lamp or the oven light for it (a hob without an oven, an oven alone)."""
    parts = {k.kind for k in lay.knobs} | {p for lamp in lay.lamps.values() for p in lamp.parts}
    if lay.oven_window is not None:
        parts.add("oven")
    return [p for p in ("hob", "oven") if p in parts]


def auto_off_plan(out: dict, lay: Layout, th: Thresholds | None = None) -> tuple[dict[str, str], str | None]:
    """Knob pictures that need no person: when this check says every part of the stove is off (from lights that
    show "off" when dark, or knobs read at 0), the tracker agrees without holding an older state, no lamp is lit or
    unsure, and no reading of a knob points at another position, every switching knob seen clearly stands at its
    off position, in whatever light the kitchen has. That is how the model gets pictures in dim light without anyone
    confirming them. ({knob element: off label}, None) or ({}, why not).

    Not labelled: the oven temperature (it may stay at 180 while the function knob switches the oven off). A setup
    without lamps never gets these pictures: nothing but the knobs themselves would prove it is off."""
    th = th or Thresholds()
    if out.get("mode") != "color":
        return {}, "not_color"
    if out.get("stove_visible") is not True or out.get("camera") != "in_place":
        return {}, "hidden"
    if out.get("person") is not False:
        return {}, "person"
    if not lay.lamps:
        return {}, "no_lamps"
    for part in stove_parts(lay):
        tracked = out.get(part) or {}
        # this check itself says off (not only the tracker keeping its last state), and the tracker agrees
        if out.get(f"{part}_on") is not False or tracked.get("on") is not False or tracked.get("held"):
            return {}, "on"
    for name, lamp in lay.lamps.items():
        info = (out.get("lamps") or {}).get(name)
        if (info or {}).get("on") is not False:
            return {}, "lamp"
        if lamp.shows == "on" and lamp_block(info, th):
            return (
                {},
                "lamp",
            )  # near its threshold (a "heating" lamp is dark while the oven holds its heat anyway)
    if lay.oven_window is not None:
        info = out.get("oven_window") or None
        if window_block(info, th) or (info or {}).get("lit") is not False:
            return {}, "window"
    save: dict[str, str] = {}
    for k in lay.knobs:
        info = (out.get("knobs") or {}).get(k.name) or {}
        off = off_label(k, lay)
        if not knob_switches(k) or off is None:
            continue  # oven temperature: its position says nothing about on or off
        # any reading of another position, also one that does not count (line too dark, model not tested here)
        model = info.get("ml") or {}
        readings = [info.get("level"), info.get("line_level")]
        if (model.get("confidence") or 0) >= AUTO_OFF_VETO_CONF:
            readings.append(model.get("level", model.get("label")))
        if any(r is not None and str(r) != off for r in readings):
            return {}, "knob_turned"
        if knob_block(info or None) is None:
            save[f"knob:{k.name}"] = off
    return (save, None) if save else ({}, "no_knob_clear")


class AutoOff:
    """Feeds auto_off_plan with every check of the watch loop: after AUTO_OFF_AFTER_S of "certainly off" one picture
    per AUTO_OFF_EVERY_S, only for knobs with fewer than AUTO_OFF_PER_LIGHT such pictures in this light."""

    def __init__(self, store, captures: Path, trainer, clock: Callable[[], float] = time.monotonic):
        self.store = store
        self.captures = captures
        self.trainer = trainer
        self.clock = clock
        self.off_since: float | None = None
        self.last: float | None = None
        self.fed: float | None = None  # time of the last check fed
        self.since_training = 0

    def feed(self, out: dict, frame: np.ndarray, lay: Layout) -> list[dict]:
        """The pictures saved in this check (mostly none)."""
        now = self.clock()
        save, why = auto_off_plan(out, lay)
        gap = self.fed is not None and now - self.fed > AUTO_OFF_GAP_S
        self.fed = now
        if why or gap:  # a gap: what happened in between is unknown, "off" has to be seen anew
            self.off_since = None
        if why:
            return []
        if self.off_since is None:
            self.off_since = now
        if now - self.off_since < AUTO_OFF_AFTER_S or (
            self.last is not None and now - self.last < AUTO_OFF_EVERY_S
        ):
            return []
        text = light_text(out.get("light"))
        have = defaultdict(int)
        for s in self.store.samples():
            if s.get("source") == AUTO_OFF and (s.get("light") or {}).get("text") == text:
                have[s["element"]] += 1
        save = {e: lab for e, lab in save.items() if have[e] < AUTO_OFF_PER_LIGHT}
        self.last = now
        if not save:
            return []
        saved, _ = save_live_pictures(self.store, self.captures, frame, lay, out, save, AUTO_OFF)
        if saved:
            self.since_training += 1
            if self.since_training >= AUTO_OFF_TRAIN_EVERY:
                self.since_training = 0
                self.trainer.request(AUTO_OFF)
        return saved


# -- diagnostics ---------------------------------------------------------------------------------------------


class StorageCache:
    """Storage numbers of the captures dir, from the same file index as the gallery (so both count the same files)."""

    def __init__(self, captures: Path, index: FileIndex | None = None):
        self.captures = captures
        self.index = index or FileIndex(captures)

    def get(self) -> dict:
        entries = self.index.entries() if self.captures.exists() else []
        parts: dict[str, int] = defaultdict(int)
        for e in entries:
            parts[e.kind] += e.size
        disk = shutil.disk_usage(self.captures if self.captures.exists() else "/")
        return {
            "captures_bytes": sum(e.size for e in entries),
            "captures_files": len(entries),
            "by_kind": dict(parts),
            "disk_free_bytes": disk.free,
            "disk_total_bytes": disk.total,
            "measured": self.index.measured or datetime.now().astimezone().isoformat(timespec="seconds"),
        }


def frame_info(captures: Path, cache: dict, day: str) -> dict[str, dict]:
    """What the check saw for each full frame of a day (from <day>/log.jsonl), by stamp; cached per log version."""
    log = captures / day / "log.jsonl"
    try:
        version = log.stat().st_mtime_ns
    except OSError:
        return {}
    hit = cache.get(day)
    if hit and hit[0] == version:
        return hit[1]
    rows = {}
    for r in _read_jsonl(log):
        if not (r.get("full_frame") and r.get("stamp")):
            continue
        try:
            rows[r["stamp"]] = {
                "mode": r.get("mode"),
                "camera": r.get("camera"),
                "hob_on": r.get("hob_on"),
                "oven_on": r.get("oven_on"),
                "levels": {k: v.get("level") for k, v in (r.get("knobs") or {}).items()},
                "oven_temp": r.get("oven_temp"),
                "oven_mode": r.get("oven_mode"),
                "person": r.get("person"),
                "issues": r.get("issues") or [],
                "lamps": {name: v.get("on") for name, v in (r.get("lamps") or {}).items()},
                "oven_window": {k: r["oven_window"].get(k) for k in ("lit", "ratio")}
                if r.get("oven_window")
                else None,
            }
        except (AttributeError, TypeError):  # a broken log line must not break the whole gallery
            continue
    cache[day] = (version, rows)
    return rows


CHECK_FILTERS = {
    "on": lambda c: bool(c.get("hob_on") or c.get("oven_on")),
    "person": lambda c: bool(c.get("person")),
    "issues": lambda c: any(i != "person_in_front" for i in c.get("issues") or []),
}
TEXT_TYPES = {
    ".json": "application/json",
    ".jsonl": "text/plain",
    ".txt": "text/plain",
    ".csv": "text/plain",
    ".log": "text/plain",
}
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def overlay_jpeg(frame: np.ndarray, calib: Calibration, out: dict) -> bytes:
    """Panel area of the last frame with what the analysis found: knob circles, painted-line direction, lamps."""
    img = frame.copy()
    dx, dy = out.get("shift") or (0, 0)
    knobs = out.get("knobs") or {}

    def px(v: float) -> int:  # sizes given for REF_WIDTH
        return scaled(v, img.shape[1])

    for k in calib.layout.knobs:
        info = knobs.get(k.name, {})
        state = info.get("state", "unknown")
        color = {"zero": (0, 200, 0), "turned": (0, 0, 255)}.get(state, (0, 200, 255))
        vision.knob_overlay(img, k, dx, dy, color)
        if info.get("angle") is not None and k.mark_deg is not None:
            t = math.radians((info["angle"] + k.mark_deg) % 360)
            cx, cy = k.cx + dx, k.cy + dy
            tip = (round(cx + 1.4 * k.r * math.sin(t)), round(cy - 1.4 * k.r * math.cos(t)))
            cv2.line(img, (round(cx), round(cy)), tip, (255, 0, 255), px(2))
            cv2.putText(
                img,
                str(info.get("level")),
                (round(cx - px(8)), round(cy + k.r + px(22))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7 * img.shape[1] / REF_WIDTH,
                (255, 0, 255),
                px(2),
            )
    for name, lamp in calib.layout.lamps.items():
        on = (out.get("lamps") or {}).get(name, {}).get("on")
        x, y = lamp.pos
        cv2.circle(img, (x + dx, y + dy), round(1.75 * lamp.r), (0, 0, 255) if on else (160, 160, 160), px(2))
    x0, y0, x1, y1 = calib.layout.panel
    h, w = img.shape[:2]
    m = px(60)
    crop = img[max(0, y0 + dy - m) : min(h, y1 + dy + m), max(0, x0 + dx - m) : min(w, x1 + dx + m)]
    ok, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return jpeg.tobytes() if ok else b""


# -- app -----------------------------------------------------------------------------------------------------


def create_app(
    live: LiveState,
    calib: Calibration,
    user: str,
    password: str,
    state_dir: Path,
    captures: Path,
    web_dir: Path | None,
    camera: CameraConfig | None = None,
    learning: Learning | None = None,
    store: Store | None = None,
    calib_dir: Path | None = None,
    plugins=None,
    ml: mlmod.Ml | None = None,
) -> FastAPI:
    """camera: for the live sound (/api/audio); None: no sound. store + calib_dir: setup page (/api/setup).
    plugins: stovewatch.plugins.Plugins, for /api/plugins (None: no plugins). ml: models (/api/ml, corrections)."""
    app = FastAPI(title="stovewatch", docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(setups.SetupError)
    async def setup_error(request: Request, exc: setups.SetupError):
        # detail: English text (as every other error); code + params: the setup page shows it in the user's language
        return JSONResponse(
            {"detail": str(exc), "code": exc.code, "params": exc.params}, status_code=exc.status
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        # never a bare "Internal Server Error": the page shows what went wrong, the log has the traceback
        traceback.print_exception(exc, file=sys.stderr)
        return JSONResponse(
            {
                "detail": f"{type(exc).__name__}: {exc}",
                "code": "internal",
                "params": {"error": str(exc)[:300]},
            },
            status_code=500,
        )

    listeners = [0]  # open /api/audio streams (each one is an RTSP connection to the camera)
    learning = learning or Learning(calib, state_dir, None)
    secret = _secret(state_dir)
    failures: dict[str, list[float]] = defaultdict(list)
    file_index = FileIndex(captures)
    storage = StorageCache(captures, file_index)
    frame_infos: dict = {}
    doubt: dict = {}  # finished session -> false detection (mark_doubtful)

    def stove_rect() -> tuple[int, int, int, int]:
        """The stove in the active calibration (a new setup or a camera found again changes it)."""
        return vision.stove_rect(calib.layout, (0, 0), *calib.frame_size)

    def plate_map() -> dict[str, str]:
        """knob -> plate place (of the active setup)."""
        return plates(calib.layout)

    def places() -> set[str]:
        return set(plate_map().values())

    def history_state(events: list[dict], wrong: set[str], now: str) -> tuple[list[dict], list[dict]]:
        """Sessions (marked doubtful or not, without events marked wrong) and all history moments."""
        all_sessions = mark_doubtful(
            sessions([e for e in events if event_key(e) not in wrong], now),
            captures,
            doubt,
            switching=switching_knobs(calib.layout),
        )
        hidden = hidden_events(events, wrong, all_sessions)
        return all_sessions, build_moments(events, hidden, read_moment_labels(captures))

    def client(request: Request) -> str:
        # Behind NPM the peer is the proxy; it passes the real address.
        return request.headers.get("x-real-ip") or (request.client.host if request.client else "?")

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        path = request.url.path
        protected = path.startswith("/api/") and path not in ("/api/login", "/api/logout")
        if protected and not check_token(secret, request.cookies.get(COOKIE)):
            return JSONResponse({"error": "login required"}, status_code=401)
        return await call_next(request)

    @app.post("/api/login")
    async def login(request: Request):
        ip = client(request)
        now = time.time()
        failures[ip] = [t for t in failures[ip] if now - t < LOCKOUT_S]
        if len(failures[ip]) >= MAX_FAILURES:
            raise HTTPException(429, "too many attempts, wait a minute")
        body = await request.json()
        ok_user = hmac.compare_digest(str(body.get("username", "")).encode(), user.encode())
        ok_pw = hmac.compare_digest(str(body.get("password", "")).encode(), password.encode())
        if not (ok_user and ok_pw):
            failures[ip].append(now)
            raise HTTPException(401, "wrong user or password")
        failures.pop(ip, None)
        resp = JSONResponse({"user": user})
        https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        resp.set_cookie(
            COOKIE,
            make_token(secret, user),
            max_age=SESSION_DAYS * 86400,
            httponly=True,
            samesite="strict",
            secure=https,
        )
        return resp

    @app.post("/api/logout")
    async def logout():
        resp = JSONResponse({})
        resp.delete_cookie(COOKIE)
        return resp

    @app.get("/api/session")
    def session(request: Request):
        return {"user": check_token(secret, request.cookies.get(COOKIE))}

    @app.get("/api/status")
    def status():
        with live.lock:
            out = live.out
        if out is None:
            return JSONResponse({"error": "no check yet"}, status_code=503)
        # the rules behind the readings, for "how was it read" on the status page
        return out | {
            "rules": {
                "line_min_light": Thresholds().line_min_light,
                "line_min_depth": vision.MARK_MIN_DEPTH,
                "ml_min_tested": mlmod.MIN_BUCKET_N,
                "ml_target": mlmod.TARGET_ACCURACY,
            }
        }

    @app.get("/api/photo")
    def photo():
        with live.lock:
            data = live.photo
        if not data:
            raise HTTPException(503, "no photo yet")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/audio")
    async def audio():
        """Live sound of the kitchen as MP3, as long as the browser keeps the connection open."""
        if camera is None:
            raise HTTPException(404, "no camera sound")
        if listeners[0] >= MAX_LISTENERS:
            raise HTTPException(429, "too many listeners")
        proc = await asyncio.create_subprocess_exec(
            *audio_cmd(camera), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        listeners[0] += 1

        async def chunks():
            try:
                assert proc.stdout is not None
                stop = time.monotonic() + MAX_LISTEN_S
                while time.monotonic() < stop and (chunk := await proc.stdout.read(4096)):
                    yield chunk
            finally:  # browser gone (task cancelled) or ffmpeg ended
                listeners[0] -= 1
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

        return StreamingResponse(chunks(), media_type="audio/mpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/history")
    def history(day: str | None = None):
        events = read_events(state_dir)
        wrong = read_wrong(state_dir)
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        days = sorted({e["time"][:10] for e in events}, reverse=True)
        if day:
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", day):
                raise HTTPException(400, "day must be YYYY-MM-DD")
            all_sessions, moments = history_state(events, wrong, now)
            day_sessions = [
                s for s in all_sessions if (s["start"] or "")[:10] == day or (s["end"] or "")[:10] == day
            ]
            frames = frame_times(captures, day)
            day_events = [
                e | {"wrong": event_key(e) in wrong}
                for e in mark_doubtful_events([e for e in events if e["time"][:10] == day], day_sessions)
            ]
            pictures = picture_candidates(captures, day.replace("-", ""))
            compact = day.replace("-", "")
            log_rows = {r["time"]: r for r in _read_jsonl(captures / compact / "log.jsonl") if r.get("time")}

            def moment_frame(m: dict) -> str | None:
                """Full frame for the detection crop: of the confirming check, else of the first sighting."""
                found = confirmed_frame(m["events"])
                if found and found[0] == compact and (captures / found[0] / found[1]).is_file():
                    return found[1]
                return photo_at(frames, m["start"])

            day_moments = [
                m
                | {
                    "events": attach_why(
                        [e | {"wrong": event_key(e) in wrong} for e in m["events"]], log_rows, calib
                    ),
                    # the picture the change was decided on; older events: the best one of the moment
                    "picture": confirm_picture(pictures, m["events"], captures)
                    or best_picture(pictures, _t(m["start"]), _t(m["end"]) if m["end"] else None),
                    "frame": moment_frame(m),
                }
                for m in moments
                if m["start"][:10] == day
            ]
            return {
                "day": day,
                "days": days,
                "sessions": [
                    s
                    | {
                        "changes": attach_photos(s["changes"], frames),
                        "start_photo": photo_at(frames, s["start"]),
                        "end_photo": photo_at(frames, s["end"]),
                    }
                    for s in day_sessions
                ],
                "events": attach_photos(day_events, frames),
                "moments": day_moments[::-1],  # newest first
            }
        return {"days": days}

    @app.put("/api/events/wrong")
    async def events_wrong(request: Request):
        """Mark events as wrong (or not): {"events": [{"time", "event", "knob"?}], "wrong": true/false}."""
        body = await request.json()
        items, wrong = body.get("events"), body.get("wrong")
        if not isinstance(items, list) or not items or not isinstance(wrong, bool):
            raise HTTPException(400, "events must be a non-empty list and wrong true or false")
        known = {event_key(e) for e in read_events(state_dir)}
        try:
            keys = [event_key(e) for e in items]
        except (KeyError, TypeError):
            raise HTTPException(400, "each event needs time and event") from None
        missing = [k for k in keys if k not in known]
        if missing:
            raise HTTPException(404, f"no such event: {missing[0]}")
        set_wrong(state_dir, keys, wrong)
        return {"events": keys, "wrong": wrong}

    @app.put("/api/history/label")
    async def moment_label(request: Request):
        """Label one moment of the history: {"start": <its first event time>, "fix": {levels, oven_temp,
        oven_mode}, "plates": {plate: {vessel, state}}}. Empty fix and plates remove the label."""
        body = await request.json()
        start = body.get("start")
        if start not in {e["time"] for e in read_events(state_dir)}:
            raise HTTPException(404, "no event at this time")
        try:
            fix = check_fix(body.get("fix") or {}, settings_choices(calib), places())
            plates = check_plates(body.get("plates") or {}, places())
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        set_moment_label(captures, start, fix, plates)
        learned = None
        if ml and store:
            # the corrected knob positions become training pictures, cut from the check's frame
            rel = moment_frame_rel(start)
            if rel:
                active = store.active_setup()
                learned = corrections_from_frame(
                    store,
                    captures,
                    calib.layout,
                    rel,
                    fix_knobs(calib.layout, fix, plate_map()),
                    active["created"] if active else None,
                )
                if learned["added"] or fix == {}:
                    ml.trainer.request("correction")
        return {"start": start, "fix": fix, "plates": plates, "learned": learned}

    def moment_frame_rel(start: str) -> str | None:
        """captures-relative full frame of a moment: of the check that confirmed it, else the one saved right after."""
        found = confirmed_frame([e for e in read_events(state_dir) if e["time"] == start])
        if not found:
            day = _t(start).strftime("%Y%m%d")
            name = photo_at(frame_times(captures, day), start)
            found = (day, name) if name else None
        return f"{found[0]}/{found[1]}" if found else None

    @app.post("/api/history/confirm")
    async def moment_confirm(request: Request):
        """The moment was read right: {"start": <its first event time>}. The knob positions after it (its own
        correction first) become training pictures (source "confirmed"), cut from the frame of its check; knobs
        not seen clearly there are skipped. Answer: saved [{element, label}], skipped [{element, label, why}]."""
        if ml is None or store is None:
            raise HTTPException(404, "ML is switched off")
        body = await request.json()
        start = body.get("start") if isinstance(body, dict) else None
        if not isinstance(start, str) or start not in {e["time"] for e in read_events(state_dir)}:
            raise HTTPException(404, "no event at this time")
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        _, moments = history_state(read_events(state_dir), read_wrong(state_dir), now)
        m = next((m for m in moments if m["start"] == start), None)
        if m is None:
            raise HTTPException(404, "no such moment")
        wanted, no_value = moment_knobs(calib.layout, m, plate_map())
        skipped = [{"element": f"knob:{n}", "label": None, "why": w} for n, w in no_value.items()]
        rel = moment_frame_rel(start)
        if not rel:
            skipped += [
                {"element": f"knob:{n}", "label": lab, "why": "no_frame"} for n, lab in wanted.items()
            ]
            return {"start": start, "frame": None, "saved": [], "skipped": skipped, "training": None}
        active = store.active_setup()
        done = corrections_from_frame(
            store, captures, calib.layout, rel, wanted, active["created"] if active else None, "confirmed"
        )
        saved = [{"element": f"knob:{n}", "label": wanted[n]} for n in done["added"]]
        skipped += [
            {"element": f"knob:{n}", "label": wanted[n], "why": w} for n, w in done["skipped"].items()
        ]
        if saved:
            ml.trainer.request("confirm")
        return {
            "start": start,
            "frame": rel,
            "saved": saved,
            "skipped": skipped,
            "training": ml.trainer.state(),
        }

    @app.get("/api/run")
    def run():
        """Current (or last) run of the stove with every change, for the log on the status page."""
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        wrong = read_wrong(state_dir)
        events = [e for e in read_events(state_dir) if event_key(e) not in wrong]
        return current_run(events, now, captures, doubt, switching_knobs(calib.layout))

    @app.get("/api/stove")
    def stove():
        """Fixed facts about the stove for the UI: knob -> plate, what each knob is (type, off position: the UI never
        guesses from names or labels), and the choices for the photo labels."""
        lay = calib.layout
        oven = {
            s: knob_of_type(lay, kind) for s, kind in (("oven_temp", "temperature"), ("oven_mode", "mode"))
        }
        return {
            "plates": plate_map(),
            "knobs": {k.name: {"type": knob_type(k), "off": off_label(k, lay)} for k in lay.knobs},
            # knob name of each oven setting (oven_temp, oven_mode); missing: the stove has no such knob
            "oven_knobs": {s: k.name for s, k in oven.items() if k},
            "vessels": VESSELS,
            "labels": LABELS,
            "settings": settings_choices(calib),
            "dials": dials(calib),
            # lights the stove has, for the panel drawing
            "lamps": {
                n: {"parts": lamp.parts, "shows": lamp.shows} for n, lamp in calib.layout.lamps.items()
            },
            "oven_window": None if calib.layout.oven_window is None else {"shows": calib.layout.window_shows},
        }

    @app.get("/api/cooking")
    def cooking():
        return {"days": cooking_days(captures), "labels": LABELS}

    def _day_dir(day: str) -> Path:
        if not DAY_RE.match(day):
            raise HTTPException(400, "bad day")
        d = captures / "cooking" / day
        if not d.is_dir():
            raise HTTPException(404, "no pictures for this day")
        return d

    @app.get("/api/cooking/{day}")
    def cooking_list(day: str):
        _day_dir(day)
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        wrong = read_wrong(state_dir)
        all_sessions, moments = history_state(read_events(state_dir), wrong, now)
        photos = cooking_day(captures, day, moments, calib.layout)
        all_runs = runs(all_sessions)
        return {"day": day, "photos": photos, "sessions": photo_sessions(photos, all_runs), "labels": LABELS}

    @app.get("/api/cooking/{day}/{file}")
    def cooking_photo(day: str, file: str, w: int | None = None):
        d = _day_dir(day)
        if not FILE_RE.match(file) or not (d / file).exists():
            raise HTTPException(404, "no such picture")
        return jpeg_response(d / file, w)

    @app.get("/api/frames")
    def frames_days():
        return frame_days(captures)

    @app.get("/api/frames/{day}")
    def frames_list(day: str):
        """All full frames of one day: the pictures saved whenever the state changed."""
        if not DAY_RE.match(day):
            raise HTTPException(400, "day must be YYYYMMDD")
        return frame_day(captures, day)

    @app.get("/api/frames/{day}/{file}")
    def frame_photo(day: str, file: str, w: int | None = None, panel: bool = False, stove: bool = False):
        """Full frame saved at a state change; panel=1: the knob/lamp crop with the detection drawn in;
        stove=1: only the stove (same part as the cooking photos)."""
        if not DAY_RE.match(day) or not FILE_RE.match(file):
            raise HTTPException(400, "bad name")
        path = captures / day / (file.replace(".jpg", "_panel.jpg") if panel else file)
        if not path.exists():
            raise HTTPException(404, "no such picture")
        return jpeg_response(path, w, None if panel or not stove else stove_rect())

    # -- gallery: every file of the captures dir (files.py) ------------------------------------------------------

    @app.get("/api/files/summary")
    def files_summary():
        return summary(file_index.entries()) | {"measured": file_index.measured}

    @app.get("/api/files")
    def files_list(
        kind: str | None = None,
        day: str | None = None,
        knob: str | None = None,
        mode: str | None = None,
        state: str | None = None,
        check: str | None = None,
        cursor: str | None = None,
        limit: int = 200,
    ):
        """One page of files, newest first. Full frames and their panel crops carry what the check saw.
        check = on / person / issues: only frames (and panel crops) whose check saw the stove on, a person, issues."""
        if kind and kind not in KINDS:
            raise HTTPException(400, f"kind must be one of {', '.join(KINDS)}")
        if day and not DAY_RE.match(day):
            raise HTTPException(400, "day must be YYYYMMDD")
        if check and check not in CHECK_FILTERS:
            raise HTTPException(400, f"check must be one of {', '.join(CHECK_FILTERS)}")

        def where(e) -> bool:
            info = (
                frame_info(captures, frame_infos, e.day).get(e.info.get("stamp", ""))
                if e.kind in ("frame", "panel")
                else None
            )
            return bool(info) and CHECK_FILTERS[check](info)

        page, nxt = select(
            file_index.entries(),
            kind,
            day,
            knob,
            mode,
            state,
            cursor,
            max(1, min(limit, 500)),
            where if check else None,
        )
        items = []
        for e in page:
            item = e.json()
            if e.kind in ("frame", "panel"):
                info = frame_info(captures, frame_infos, e.day).get(e.info["stamp"])
                if info:
                    item["check"] = info
            items.append(item)
        return {"items": items, "next": nxt}

    @app.get("/api/files/thumb/{rel:path}")
    def files_thumb(rel: str, w: int = 320):
        path = files_resolve(captures, rel)
        suffix = path.suffix.lower() if path else ""
        if not path or suffix not in IMAGE_TYPES:
            raise HTTPException(404, "no such picture")
        w = max(64, min(w, 3840))
        if suffix == ".png":
            if path.stat().st_size <= 300_000:  # knob crops: small, sent as they are
                return FileResponse(path, media_type="image/png", headers={"Cache-Control": "max-age=86400"})
            with SCALING:
                img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
                if img is None:
                    raise HTTPException(404, "picture unreadable")
                if img.shape[1] > w:
                    img = cv2.resize(
                        img, (w, round(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA
                    )
                _, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return Response(
                jpeg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"}
            )
        return jpeg_response(path, w)

    @app.get("/api/files/raw/{rel:path}")
    def files_raw(rel: str, head: int | None = None):
        """The file as it is; head=n: only the first n bytes of a text file (big logs in the viewer)."""
        path = files_resolve(captures, rel)
        if not path:
            raise HTTPException(404, "no such file")
        suffix = path.suffix.lower()
        if head and suffix in TEXT_TYPES:
            with path.open("rb") as f:
                data = f.read(max(1, min(head, 5_000_000)))
            return Response(
                data, media_type=f"{TEXT_TYPES[suffix]}; charset=utf-8", headers={"Cache-Control": "no-store"}
            )
        media = IMAGE_TYPES.get(suffix) or TEXT_TYPES.get(suffix) or "application/octet-stream"
        if suffix in TEXT_TYPES:
            media += "; charset=utf-8"
        return FileResponse(
            path,
            media_type=media,
            headers={"Cache-Control": "no-store" if suffix in TEXT_TYPES else "max-age=86400"},
        )

    @app.put("/api/cooking/{day}/{file}/label")
    async def cooking_label(day: str, file: str, request: Request):
        d = _day_dir(day)
        if not FILE_RE.match(file) or not (d / file).exists():
            raise HTTPException(404, "no such picture")
        label = (await request.json()).get("label")
        if label is not None and label not in LABELS:
            raise HTTPException(400, f"label must be one of {', '.join(LABELS)} or null")
        set_label(captures, day, file, label)
        return {"file": file, "label": label}

    @app.put("/api/cooking/{day}/{file}/fix")
    async def cooking_fix(day: str, file: str, request: Request):
        """Correct what the camera read for this photo (hob levels per plate, oven temperature and mode)."""
        d = _day_dir(day)
        if not FILE_RE.match(file) or not (d / file).exists():
            raise HTTPException(404, "no such picture")
        try:
            fix = check_fix((await request.json()).get("fix"), settings_choices(calib), places())
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        set_fix(captures, day, file, fix)
        return {"file": file, "fix": fix}

    @app.post("/api/cooking/{day}/{file}/train")
    async def cooking_train(day: str, file: str, request: Request):
        """A cooking photo as training pictures: {"source": "confirmed"} (the values shown are right) or
        {"source": "correction", "fix": {levels, oven_temp, oven_mode}} (saved as the photo's correction first).
        Answer like /api/history/confirm: saved [{element, label}], skipped [{element, label, why}]."""
        if ml is None or store is None:
            raise HTTPException(404, "ML is switched off")
        d = _day_dir(day)
        if not FILE_RE.match(file) or not (d / file).exists():
            raise HTTPException(404, "no such picture")
        body = await request.json()
        source = body.get("source") if isinstance(body, dict) else None
        if source not in ("confirmed", "correction"):
            raise HTTPException(400, "source must be confirmed or correction")
        if source == "correction":
            try:
                fix = check_fix(body.get("fix"), settings_choices(calib), places())
            except ValueError as e:
                raise HTTPException(400, str(e)) from None
            set_fix(captures, day, file, fix)
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        _, moments = history_state(read_events(state_dir), read_wrong(state_dir), now)
        # the values the page shows for this photo (labels of its history moment fill in, as in /api/cooking/{day})
        photo = next(
            (p for p in cooking_day(captures, day, moments, calib.layout) if p.get("file") == file), None
        )
        if photo is None:
            raise HTTPException(404, "no log line for this picture")
        wanted = photo_knobs(calib.layout, photo, plate_map())
        active = store.active_setup()
        done = training_from_cooking_photo(
            store,
            captures,
            calib.layout,
            calib.frame_size,
            day,
            photo,
            wanted,
            active["created"] if active else None,
            source,
        )
        saved = [{"element": f"knob:{n}", "label": wanted[n]} for n in done["added"]]
        skipped = [{"element": f"knob:{n}", "label": wanted[n], "why": w} for n, w in done["skipped"].items()]
        skipped += [
            {"element": f"knob:{k.name}", "label": None, "why": "no_value"}
            for k in calib.layout.knobs
            if k.name not in wanted
        ]
        if saved:
            ml.trainer.request(source)
        return {
            "file": file,
            "frame": done["frame"],
            "saved": saved,
            "skipped": skipped,
            "training": ml.trainer.state(),
        }

    @app.put("/api/cooking/{day}/plates")
    async def cooking_plates(day: str, request: Request):
        d = _day_dir(day)
        body = await request.json()
        files = body.get("files")
        if (
            not isinstance(files, list)
            or not files
            or not all(isinstance(f, str) and FILE_RE.match(f) for f in files)
        ):
            raise HTTPException(400, "files must be a list of photo names")
        missing = [f for f in files if not (d / f).exists()]
        if missing:
            raise HTTPException(404, f"no such picture: {missing[0]}")
        try:
            plates = check_plates(body.get("plates"), places())
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        set_plates(captures, day, files, plates)
        return {"files": files, "plates": plates}

    # -- ML models (ml.py) -------------------------------------------------------------------------------------

    @app.get("/api/ml")
    def ml_state():
        """Backbone, training, and per element the pictures, the active model with its test results per light."""
        if ml is None:
            return {"enabled": False}
        return {"enabled": True} | ml.status(calib.layout)

    @app.post("/api/ml/train")
    def ml_train():
        """Train now (elements with new pictures)."""
        if ml is None:
            raise HTTPException(404, "ML is switched off")
        ml.trainer.request("manual", delay=0)
        return ml.trainer.state()

    @app.post("/api/ml/correct")
    async def ml_correct(request: Request):
        """The live picture is read wrong: {"element": "knob:hob_1" | "lamp:<name>" | "window" | "covered:<knob>",
        "label": the true value}. Its crop of the current frame becomes a training picture; training follows."""
        if ml is None or store is None:
            raise HTTPException(404, "ML is switched off")
        body = await request.json()
        element, label = str(body.get("element") or ""), str(body.get("label") or "")
        spec = mlmod.element_spec(calib.layout, element)
        if spec is None:
            raise HTTPException(404, "no such element in this setup")
        if label not in spec["labels"]:
            raise HTTPException(400, f"label must be one of {', '.join(spec['labels'])}")
        with live.lock:
            frame = None if live.frame is None else live.frame.copy()
            out = dict(live.out or {})
        if frame is None or not out:
            raise HTTPException(409, "no picture from the camera yet")
        if out.get("mode") != "color":
            raise HTTPException(409, "corrections need a colour picture (not IR or dark)")
        kind, _, name = element.partition(":")
        if kind == "knob" and not mlmod.knob_clear((out.get("knobs") or {}).get(name) or {}):
            raise HTTPException(409, "the knob is not seen right now (hand, person or covered)")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        d = captures / mlmod.CORRECTIONS / stamp[:8]
        d.mkdir(parents=True, exist_ok=True)
        full = d / f"{stamp}.jpg"
        if not full.exists():
            cv2.imwrite(str(full), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        panel = out.get("light")
        light = {"mode": out.get("mode"), "panel": panel, "text": light_text(panel), "ir": out.get("ir_mode")}
        sample = mlmod.save_correction(
            store,
            captures,
            frame,
            calib.layout,
            element,
            label,
            tuple(out.get("shift") or (0, 0)),
            light,
            str(full.relative_to(captures)),
            stamp,
        )
        ml.trainer.request("correction")
        return {"sample": sample, "element": element, "label": label, "training": ml.trainer.state()}

    @app.post("/api/ml/confirm")
    async def ml_confirm(request: Request):
        """The live picture is read right: {"source": "now", "dry_run"?: bool, "expect"?: {element: label}}. Every
        knob seen clearly and every lamp whose on/off is certain becomes a training picture with the current reading
        (source "confirmed"); training follows. dry_run: only say what would be saved. expect: what the page showed;
        an element whose reading changed since then is skipped ("changed"). Answer: saved [{element, label}],
        skipped [{element, label, why}]."""
        if ml is None or store is None:
            raise HTTPException(404, "ML is switched off")
        body = await request.json()
        if not isinstance(body, dict) or body.get("source", "now") != "now":
            raise HTTPException(400, 'source must be "now"')
        expect = body.get("expect")
        if expect is not None and not (
            isinstance(expect, dict) and all(isinstance(v, str) for v in expect.values())
        ):
            raise HTTPException(400, "expect must be an object element -> label")
        with live.lock:
            frame = None if live.frame is None else live.frame.copy()
            out = dict(live.out or {})
        if frame is None or not out:
            raise HTTPException(409, "no picture from the camera yet")
        plan = confirm_plan(out, calib.layout)
        save = plan["save"]
        skipped = [{"element": e, **v} for e, v in plan["skipped"].items()]
        if expect is not None:
            changed = {e for e, lab in save.items() if expect.get(e) != lab}
            skipped += [{"element": e, "label": save[e], "why": "changed"} for e in sorted(changed)]
            save = {e: lab for e, lab in save.items() if e not in changed}
        if body.get("dry_run") or not save:
            return {
                "dry_run": bool(body.get("dry_run")),
                "saved": [
                    {"element": e, "label": lab}
                    | ({"by_model": True} if e in plan.get("by_model", ()) else {})
                    for e, lab in save.items()
                ],
                "skipped": skipped,
                "training": ml.trainer.state(),
                "light": light_text(out.get("light")),
            }
        saved, not_cut = save_live_pictures(store, captures, frame, calib.layout, out, save, "confirmed")
        skipped += not_cut
        if saved:
            ml.trainer.request("confirm")
        return {
            "dry_run": False,
            "saved": saved,
            "skipped": skipped,
            "training": ml.trainer.state(),
            "light": light_text(out.get("light")),
        }

    # -- training data: every sample, to check and take out wrong ones ----------------------------------------

    def sample_item(s: dict, doubt: dict[str, dict]) -> dict:
        light = s.get("light") or {}
        return {
            "id": s["id"],
            "element": s["element"],
            "label": s["label"],
            "source": s["source"],
            "created": s["created"],
            "light": mlmod.sample_light(s) or "unknown",
            "panel": light.get("panel"),
            "run": s.get("run"),
            "excluded": s["excluded"],
            "has_frame": bool(s.get("frame")),
            "image": f"/api/ml/samples/{s['id']}/image",
            # the active model's test read something else on this picture; model: [label, confidence] if stored
            "doubt": s["id"] in doubt.get(s["element"], {}),
            "model": doubt.get(s["element"], {}).get(s["id"]),
        }

    def doubts() -> dict[str, dict[int, list | None]]:
        """element -> sample id -> what the active model's test read there (None: wrong, reading not stored)."""
        out: dict[str, dict[int, list | None]] = {}
        for element, m in store.active_models().items() if store else []:
            metrics = m["metrics"] or {}
            preds = metrics.get("wrong_pred") or {}
            out[element] = {int(i): None for i in metrics.get("wrong") or []} | {
                int(i): p for i, p in preds.items()
            }
        return out

    SAMPLE_EXCLUDED = {"no": False, "yes": True, "all": None}

    @app.get("/api/ml/samples")
    def ml_samples(
        element: str | None = None,
        label: str | None = None,
        source: str | None = None,
        light: str | None = None,
        excluded: str = "no",
        doubt: bool = False,
        offset: int = 0,
        limit: int = 120,
    ):
        """Training pictures, newest first, one page (offset, limit). Filters: element, label, source, light (dark /
        medium / bright / very_bright / ir / unknown), excluded (no / yes / all), doubt (only pictures the active
        model's test read wrong). counts: element -> label -> pictures with every filter but element and label.
        elements: element -> its labels (empty: not part of this setup) for changing a label."""
        if store is None:
            raise HTTPException(404, "no database")
        if excluded not in SAMPLE_EXCLUDED:
            raise HTTPException(400, "excluded must be no, yes or all")
        want = SAMPLE_EXCLUDED[excluded]
        doubt_ids = doubts()
        rows = []
        for s in store.samples(include_excluded=True):
            if want is not None and s["excluded"] != want:
                continue
            if source and s["source"] != source:
                continue
            if light and (mlmod.sample_light(s) or "unknown") != light:
                continue
            if doubt and s["id"] not in doubt_ids.get(s["element"], {}):
                continue
            rows.append(s)
        counts: dict[str, dict[str, int]] = {}
        for s in rows:
            per = counts.setdefault(s["element"], {})
            per[s["label"]] = per.get(s["label"], 0) + 1
        rows = [
            s for s in rows if (not element or s["element"] == element) and (not label or s["label"] == label)
        ]
        rows.sort(key=lambda s: (s["created"] or "", s["id"]), reverse=True)
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        page = rows[offset : offset + limit]
        names = set(counts) | set(mlmod.elements_of(calib.layout))
        elements = {}
        for e in sorted(names):
            spec = mlmod.element_spec(calib.layout, e)
            elements[e] = {"labels": spec["labels"] if spec else [], "in_setup": spec is not None}
        return {
            "items": [sample_item(s, doubt_ids) for s in page],
            "total": len(rows),
            "next": offset + limit if offset + limit < len(rows) else None,
            "counts": counts,
            "elements": elements,
            "sources": sorted({s["source"] for s in store.samples(include_excluded=True)}),
        }

    @app.get("/api/ml/samples/{sample_id}/image")
    def ml_sample_image(sample_id: int, full: bool = False, w: int = 1600):
        """The training picture (the crop the model sees); full=1: the whole frame it was cut from, if kept (else
        the crop), scaled to width w."""
        s = store.sample(sample_id) if store else None
        if s is None:
            raise HTTPException(404, "no such sample")
        rel = s["frame"] if full and s.get("frame") else s["image"]
        path = files_resolve(captures, rel)
        suffix = path.suffix.lower() if path else ""
        if not path or suffix not in IMAGE_TYPES:
            raise HTTPException(404, "picture missing")
        if suffix in (".jpg", ".jpeg") and rel != s["image"]:
            return jpeg_response(path, max(64, min(w, 3840)))
        return FileResponse(path, media_type=IMAGE_TYPES[suffix], headers={"Cache-Control": "max-age=86400"})

    def change_samples(ids: list[int], body: dict) -> dict:
        if store is None:
            raise HTTPException(404, "no database")
        excluded, label = body.get("excluded"), body.get("label")
        if excluded is None and label is None:
            raise HTTPException(400, "nothing to change: excluded and/or label")
        if excluded is not None and not isinstance(excluded, bool):
            raise HTTPException(400, "excluded must be true or false")
        found = store.samples_by_id(ids)
        missing = sorted(set(ids) - {s["id"] for s in found})
        if missing:
            raise HTTPException(404, f"no such sample: {missing[0]}")
        if label is not None:
            label = str(label)
            for s in found:
                spec = mlmod.element_spec(calib.layout, s["element"])
                if spec is None:
                    raise HTTPException(400, f"{s['element']} is not part of this setup")
                if label not in spec["labels"]:
                    raise HTTPException(400, f"label must be one of {', '.join(spec['labels'])}")
        for s in found:
            if label is not None and label != s["label"]:
                store.relabel(s["id"], label)
            if excluded is not None and excluded != s["excluded"]:
                store.exclude(s["id"], excluded)
        if ml:
            ml.trainer.request("edit")  # pictures out, back in or relabelled: the models are out of date
        doubt_ids = doubts()
        return {
            "items": [sample_item(s, doubt_ids) for s in store.samples_by_id(ids)],
            "training": ml.trainer.state() if ml else None,
        }

    @app.patch("/api/ml/samples/{sample_id}")
    async def ml_sample_change(sample_id: int, request: Request):
        """Take a picture out of the training ({"excluded": true}, the file stays), back in (false), or give it
        another label ({"label": ...}, one of the element's positions)."""
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(400, "body must be an object")
        return change_samples([sample_id], body)

    @app.patch("/api/ml/samples")
    async def ml_samples_change(request: Request):
        """The same for several pictures: {"ids": [...], "excluded"?: bool, "label"?: str}."""
        body = await request.json()
        ids = body.get("ids") if isinstance(body, dict) else None
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(i, int) for i in ids)
            or len(ids) > 2000
        ):
            raise HTTPException(400, "ids must be a list of sample ids (at most 2000)")
        return change_samples(list(dict.fromkeys(ids)), body)

    @app.get("/api/plugins")
    def plugin_list():
        """Optional add-ons: name, enabled, ok and a short text (state or what is missing)."""
        return {"plugins": plugins.info() if plugins else []}

    @app.get("/api/diagnostics")
    def diagnostics():
        with live.lock:
            out = dict(live.out or {})
        return {
            "uptime_s": int(time.time() - live.started),
            "check": {
                k: out.get(k)
                for k in (
                    "time",
                    "mode",
                    "camera",
                    "camera_offline",
                    "stove_visible",
                    "panel_score",
                    "shift",
                    "issues",
                    "lamps",
                    "oven_window",
                    "knobs",
                    "person",
                    "fast",
                    "failures",
                    "error",
                )
            },
            "calibration": {
                "layout_shift": list(calib.layout_shift),
                "knobs": [
                    {"name": k.name, "kind": k.kind, "mark_deg": k.mark_deg} for k in calib.layout.knobs
                ],
            },
            "storage": storage.get(),
        }

    @app.get("/api/diagnostics/overlay")
    def diagnostics_overlay():
        with live.lock:
            frame, out = live.frame, dict(live.out or {})
        if frame is None:
            raise HTTPException(503, "no frame yet")
        return Response(
            overlay_jpeg(frame, calib, out), media_type="image/jpeg", headers={"Cache-Control": "no-store"}
        )

    # -- setup: mark the parts of the stove on a still picture (see stove.py) ---------------------------------

    pending: dict = {}  # the still picture the user marks on (full resolution), taken on request

    def take_picture() -> dict:
        with live.lock:
            frame = None if live.frame is None else live.frame.copy()
        if frame is None:
            raise setups.SetupError("no_camera_picture", "no picture from the camera yet", status=409)
        h, w = frame.shape[:2]
        pending.clear()
        pending.update(
            frame=frame,
            time=datetime.now().astimezone().isoformat(timespec="seconds"),
            size=[w, h],
            mode=vision.lighting_mode(frame),
        )
        return {k: v for k, v in pending.items() if k != "frame"}

    def active_data() -> dict | None:
        active = store.active_setup() if store else None
        return active["data"] if active else None

    def knob_data() -> dict[str, dict]:
        """Knob name -> learned table / number of training pictures (kept by a knob marked at the same spot)."""
        tables = read_tables(state_dir)
        counts = store.counts() if store else {}
        names = set(tables) | {e.split(":", 1)[1] for e in counts if e.startswith("knob:")}
        return {
            n: {"learned": n in tables, "samples": sum(counts.get(f"knob:{n}", {}).values())}
            for n in sorted(names)
        }

    def checked(body: object) -> tuple[dict, dict]:
        """(cleaned setup, report). Names come from the spot only: a knob marked where a knob of the active setup
        is (same type and positions) keeps its name and so its learned data; every other one is new and gets a
        name no knob had before."""
        if not isinstance(body, dict) or not isinstance(body.get("setup"), dict):
            raise HTTPException(400, 'body must be {"setup": {...}}')
        data = json.loads(json.dumps(body["setup"]))  # own copy
        for k in data.get("knobs") or []:
            if isinstance(k, dict):
                k["name"] = None
        for lamp in data.get("lamps") or []:
            if isinstance(lamp, dict):
                lamp["name"] = None
        old = active_data()
        known = knob_data()
        try:
            carried = setups.carry_names(data, old) if old else {}
            reserved = {k["name"] for k in (old or {}).get("knobs", [])} | set(known)
            clean = setups.check_setup(data, reserved - set(carried), require_stove=True)
        except setups.SetupError:
            raise
        except (ValueError, TypeError, KeyError) as e:
            raise setups.SetupError("bad_value", str(e), part="setup") from None
        report = {
            "knobs": [
                {
                    "name": k["name"],
                    "carried": k["name"] in carried,
                    "learned": known.get(k["name"], {}).get("learned", False),
                    "samples": known.get(k["name"], {}).get("samples", 0),
                }
                for k in clean["knobs"]
            ],
            "dropped": sorted({k["name"] for k in (old or {}).get("knobs", [])} - set(carried)),
        }
        return clean, report

    @app.get("/api/setup")
    def setup_state():
        active = store.active_setup() if store else None
        if setups.is_placeholder(calib):
            data = active_data() or dict(setups.EMPTY_SETUP)  # new installation: nothing marked yet
        else:
            data = active_data() or setups.from_calibration(calib)
            if not data.get("stove"):  # setup from before the stove area: today's stove crop
                data = data | {"stove": setups.stove_rel(calib.layout, calib.frame_size)}
        return {
            "setup": data,
            # which setup the page edits (None: new installation), e.g. to keep an unfinished draft per setup
            "setup_id": active["id"] if active else None,
            "frame_size": list(calib.frame_size),
            "knobs": knob_data(),
            "learning": learning.active,
            "picture": {k: v for k, v in pending.items() if k != "frame"} or None,
            "choices": {
                "knob_types": ["plate", "temperature", "mode"],
                "plates": list(setups.PLATE_PLACES),
                "lamp_shows": list(setups.LAMP_SHOWS),
                "window_shows": list(setups.WINDOW_SHOWS),
                "parts": ["hob", "oven"],
            },
            "can_apply": store is not None and calib_dir is not None,
        }

    @app.post("/api/setup/picture")
    def setup_new_picture():
        """Take the current camera picture as the still to mark on (button "new picture")."""
        return take_picture()

    @app.get("/api/setup/picture")
    def setup_picture(rect: str | None = None, w: int = 1600):
        """The still as JPEG; rect = "x0,y0,x1,y1" (fractions of the picture) cuts a part of it in full
        resolution (zoom on the knobs), w = width of the answer (at most the cut's own width)."""
        if "frame" not in pending:
            take_picture()
        frame = pending["frame"]
        h, fw = frame.shape[:2]
        if rect:
            try:
                x0, y0, x1, y1 = (float(v) for v in rect.split(","))
            except ValueError:
                raise HTTPException(400, "rect must be x0,y0,x1,y1") from None
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise HTTPException(400, "rect must be fractions 0..1 with x0 < x1, y0 < y1")
            frame = frame[
                round(y0 * h) : max(round(y1 * h), round(y0 * h) + 1),
                round(x0 * fw) : max(round(x1 * fw), round(x0 * fw) + 1),
            ]
        w = max(64, min(w, 3840, frame.shape[1]))
        if frame.shape[1] != w:
            frame = cv2.resize(
                frame, (w, max(1, round(frame.shape[0] * w / frame.shape[1]))), interpolation=cv2.INTER_AREA
            )
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise HTTPException(500, "cannot encode the picture")
        return Response(jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/setup/check")
    async def setup_check(request: Request):
        """Dry run: the cleaned setup and which knobs keep their learned data; 400 with the reason if wrong."""
        clean, report = checked(await request.json())
        return {"setup": clean, **report}

    @app.post("/api/setup/apply")
    async def setup_apply(request: Request):
        """Make the marked setup the active one: new calibration from the still, then the watch loop reloads."""
        if store is None or calib_dir is None:
            raise HTTPException(400, "setup cannot be changed here (no database or calibration folder)")
        if learning.active:
            raise setups.SetupError(
                "learning_running", "a learning run is going on: finish or cancel it first", status=409
            )
        clean, report = checked(await request.json())
        if "frame" not in pending:
            take_picture()
        try:
            # written into the state dir (always writable); the configured folder may be read-only
            _, reference, night = setups.apply_setup(
                clean,
                pending["frame"],
                setups.setup_calibration_dir(state_dir),
                None if setups.is_placeholder(calib) else calib,
                learning.default_scales(),
                old_dir=setups.calibration_dir(calib_dir, state_dir),
            )
        except setups.SetupError:
            raise
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        store.add_setup(clean, reference)
        live.reload.set()
        # night: {"kept": n, "dropped": why} - the IR panel templates of the old calibration (see stove.py)
        return {"setup": clean, "reference": reference, "night": night, **report}

    # -- learning phase (see learn.py) ------------------------------------------------------------------------

    def learn_state() -> dict:
        knobs = learning.knobs()
        saved = learned_counts(captures, [k["name"] for k in knobs])
        return learning.snapshot() | {
            "knobs": [k | {"saved_runs": saved[k["name"]]} for k in knobs],
            "plates": plate_map(),
        }

    @app.get("/api/learn")
    def learn():
        return learn_state()

    @app.post("/api/learn/{action}")
    async def learn_action(action: str, request: Request):
        """start {"knob"}, back, skip, cancel, apply, reset {"knob"}, drop {"knob", "run"} (one applied run)."""
        body = await request.json() if action in ("start", "reset", "drop") else {}
        try:
            if action == "start":
                learning.start(str(body.get("knob")))
            elif action == "reset":
                learning.reset(str(body.get("knob")))
            elif action == "drop":
                learning.drop(str(body.get("knob")), str(body.get("run")))
            elif action in ("back", "skip", "cancel", "apply"):
                getattr(learning, action)()
                if action == "apply" and ml:
                    ml.trainer.request("learning")  # the new pictures of this run
            else:
                raise HTTPException(404, "unknown action")
        except KeyError:
            raise HTTPException(404, "no such knob") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return learn_state()

    @app.get("/api/learn/data")
    def learn_data(knob: str):
        """Learned runs of a knob: per step the saved angle, the light and the crop pictures."""
        try:
            return learning.data(knob, captures)
        except KeyError:
            raise HTTPException(404, "no such knob") from None

    @app.get("/api/learn/image/{run}/{step}/{file}")
    def learn_image(run: str, step: str, file: str):
        path = learned_image(captures, run, step, file)
        if not path:
            raise HTTPException(404, "no such picture")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/learn/picture")
    def learn_picture():
        with learning.lock:
            picture = learning.picture
        if not picture:
            raise HTTPException(404, "no picture yet")
        return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # The React app: files from web/dist, every other path gets index.html (client-side routes).
    if web_dir and (web_dir / "index.html").exists():
        if (web_dir / "assets").exists():
            app.mount("/assets", StaticFiles(directory=web_dir / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            target = (web_dir / path).resolve()
            if path and target.is_file() and web_dir.resolve() in target.parents:
                return FileResponse(target)
            return FileResponse(web_dir / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def start(app: FastAPI, port: int) -> threading.Thread:
    """Serve in a daemon thread (uvicorn skips signal handlers outside the main thread)."""
    server = uvicorn.Server(
        uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning", access_log=False)
    )
    thread = threading.Thread(target=server.run, name="web", daemon=True)
    thread.start()
    return thread
