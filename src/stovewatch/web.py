"""Web UI: JSON API + the built React app (web/dist). Runs in a thread inside `watch`.

Login with the camera user and password (USERNAME_CAM / PASSWORD_CAM). After a login the browser gets a signed
session cookie (HMAC, secret in <state>/web_secret). Everything under /api except login needs that cookie.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shutil
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from stovewatch import vision
from stovewatch.layout import PLATES, Calibration, switches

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
    events: list[dict], now: str, captures: Path | None = None, cache: dict | None = None
) -> dict | None:
    """The latest run: hob and oven sessions that overlap, from the first on until everything is off.

    active = something is still on (end None). events = every change inside the run, oldest first.
    With captures: false detections (see mark_doubtful) are left out.
    """
    sess = sessions(events)
    if captures is not None:
        sess = mark_doubtful(sess, captures, cache)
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


def _turned(knob: dict) -> bool | None:
    """Knob seen turned (True), seen at 0 (False) or not readable (None)."""
    if knob.get("state") not in ("zero", "turned"):
        return None
    return knob["state"] == "turned" or knob.get("level") not in (None, "0", "off")


def _knob_lines(path: Path) -> list[tuple[datetime, dict[str, bool]]]:
    """Per status line of captures/<day>/log.jsonl: time and, per part whose switching knobs were all readable,
    whether any of them was turned (oven: only the function knob; the temperature alone does not switch it on)."""
    out = []
    for r in _read_jsonl(path):
        if r.get("mode") != "color" or not r.get("stove_visible") or not r.get("time"):
            continue
        parts: dict[str, list] = {}
        for name, k in (r.get("knobs") or {}).items():
            part = name.split("_")[0]  # hob_1 -> hob, oven_temp -> oven
            if switches(name, part):
                parts.setdefault(part, []).append(_turned(k))
        out.append((_t(r["time"]), {p: any(v) for p, v in parts.items() if None not in v}))
    return out


def mark_doubtful(sess: list[dict], captures: Path, cache: dict | None = None) -> list[dict]:
    """Sets s["doubtful"]: a finished session is a false detection if the switching knobs of its part were read
    during it and stood at 0 / off every time (lamp or oven window seemed lit with nothing switched on: daylight
    on the glass, reflections; or only the oven temperature turned). Sessions without a readable knob (dark, IR,
    covered) and running ones stay real.

    cache: results of sessions that ended a while ago (they do not change any more).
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
    lines = [line for d in days for line in _knob_lines(captures / d / "log.jsonl")]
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


SCALE_NAMES = {"hob": "hob", "oven_temp": "oven_temp", "oven_mode": "oven_function"}  # setting -> table


def dials(calib: Calibration) -> dict[str, list[tuple[float, str]]]:
    """Knob positions as (clockwise angle from 0, label), from the tables in layout.toml."""
    scales = calib.layout.scales
    return {k: [(a, label) for a, label in scales[s]] for k, s in SCALE_NAMES.items() if s in scales}


def settings_choices(calib: Calibration) -> dict[str, list[str]]:
    """Possible knob positions (labels only) for corrections."""
    return {k: [label for _, label in v] for k, v in dials(calib).items()}


def check_fix(fix: object, choices: dict[str, list[str]]) -> dict:
    """Validated correction of the detected settings; raises ValueError with a readable reason."""
    if not isinstance(fix, dict):
        raise ValueError("fix must be an object")
    if set(fix) - {"levels", "oven_temp", "oven_mode"}:
        raise ValueError("fix may only contain levels, oven_temp, oven_mode")
    out: dict = {}
    levels = fix.get("levels") or {}
    if not isinstance(levels, dict):
        raise ValueError("levels must be an object")
    for plate, level in levels.items():
        if plate not in PLATES.values():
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


def check_plates(plates: object) -> dict[str, dict]:
    """Validated plate entries; raises ValueError with a readable reason."""
    if not isinstance(plates, dict):
        raise ValueError("plates must be an object")
    out = {}
    for plate, entry in plates.items():
        if plate not in PLATES.values():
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


def jpeg_response(path: Path, w: int | None) -> Response:
    """The file as it is, or scaled to width w (thumbnails)."""
    if not w:
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})
    data = path.read_bytes()
    if not data:
        raise HTTPException(404, "picture is empty")
    width = (jpeg_size(data) or (0, 0))[0]
    w = max(64, min(w, width or w))
    factor = next(f for f in (8, 4, 2, 1) if f == 1 or width // f >= w)  # decode no larger than needed
    with SCALING:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), REDUCED[factor])
        if img is None:
            raise HTTPException(404, "picture unreadable")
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


def cooking_day(captures: Path, day: str) -> list[dict]:
    """Photos of a day with their labels; values labelled for the whole run fill in (from_run: True)."""
    d = captures / "cooking" / day
    labels = _labels(d)
    run_labels = read_run_labels(captures)
    rows = [r for r in _read_jsonl(d / "log.jsonl") if (d / r.get("file", "")).exists()]
    for r in rows:
        entry = labels.get(r["file"], {})
        r["label"] = entry.get("label")
        r["plates"] = entry.get("plates", {})
        r["fix"] = entry.get("fix", {})  # corrected settings (detected values stay in the row)
        run = run_label_at(run_labels, _photo_time(r))
        if run:
            apply_run_label(r, run)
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


def day_runs(sess: list[dict], run_labels: list[dict], photos: list[dict]) -> list[dict]:
    """Runs for the history page: time, parts, the stored label (if one overlaps) and how many cooking photos
    it covers."""
    out = []
    for r in runs(sess):
        start, end = r["start"], r["end"]
        label = next((e for e in run_labels if _overlaps(e, start, end)), None)
        count = sum(
            1
            for p in photos
            if (start - _photo_time(p)).total_seconds() <= 5
            and (end is None or (_photo_time(p) - end).total_seconds() <= 30)
        )
        out.append(
            {
                "start": start.isoformat(),
                "end": end.isoformat() if end else None,
                "parts": sorted({s["part"] for s in r["sessions"]}),
                "label": label,
                "photos": count,
            }
        )
    return out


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


# A whole run labelled at once from the history page ("front left stood on 5 the whole time, pot with lid").
# captures/cooking/runs.json: [{"start", "end" (None = open), "fix": {...}, "plates": {...}}]. Applies to every
# cooking photo in that time; an entry on the photo itself wins (per plate / per setting).


def read_run_labels(captures: Path) -> list[dict]:
    path = captures / "cooking" / "runs.json"
    return json.loads(path.read_text()) if path.exists() else []


def _overlaps(entry: dict, start: datetime, end: datetime | None) -> bool:
    e_start, e_end = _t(entry["start"]), _t(entry["end"]) if entry.get("end") else None
    return (end is None or e_start <= end) and (e_end is None or e_end >= start)


def set_run_label(captures: Path, start: str, end: str | None, fix: dict, plates: dict) -> list[dict]:
    """Replace the labels of every stored run that overlaps start..end; empty fix and plates remove it."""
    a, b = _t(start), _t(end) if end else None
    entries = [e for e in read_run_labels(captures) if not _overlaps(e, a, b)]
    if fix or plates:
        entries.append({"start": start, "end": end, "fix": fix, "plates": plates})
    entries.sort(key=lambda e: _t(e["start"]))
    d = captures / "cooking"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "runs.json.tmp"
    tmp.write_text(json.dumps(entries, indent=1))
    tmp.replace(d / "runs.json")
    return entries


def run_label_at(entries: list[dict], t: datetime) -> dict | None:
    for e in entries:
        if _t(e["start"]) - timedelta(seconds=5) <= t and (
            not e.get("end") or t <= _t(e["end"]) + timedelta(seconds=30)
        ):
            return e
    return None


def apply_run_label(row: dict, entry: dict) -> None:
    """Run values under the photo's own entries: per plate and per setting the photo wins."""
    row["from_run"] = True
    row["plates"] = entry.get("plates", {}) | row["plates"]
    run_fix, own = entry.get("fix", {}), row["fix"]
    fix = {k: v for k, v in run_fix.items() if k != "levels"} | {
        k: v for k, v in own.items() if k != "levels"
    }
    levels = run_fix.get("levels", {}) | own.get("levels", {})
    if levels:
        fix["levels"] = levels
    row["fix"] = fix


# -- diagnostics ---------------------------------------------------------------------------------------------


class StorageCache:
    """Walking all captures takes a while; refresh at most every 10 minutes."""

    def __init__(self, captures: Path):
        self.captures = captures
        self.value: dict | None = None
        self.at = 0.0
        self.lock = threading.Lock()

    def get(self) -> dict:
        with self.lock:
            if self.value is None or time.time() - self.at > 600:
                files, size = 0, 0
                parts: dict[str, int] = defaultdict(int)
                if self.captures.exists():
                    for root, _, names in os.walk(self.captures):
                        top = Path(root).relative_to(self.captures).parts[:1]
                        group = top[0] if top else "."
                        group = "cooking" if group == "cooking" else "knobs" if group == "knobs" else "frames"
                        for n in names:
                            try:
                                s = (Path(root) / n).stat().st_size
                            except OSError:
                                continue
                            files += 1
                            size += s
                            parts[group] += s
                disk = shutil.disk_usage(self.captures if self.captures.exists() else "/")
                self.value = {
                    "captures_bytes": size,
                    "captures_files": files,
                    "by_kind": dict(parts),
                    "disk_free_bytes": disk.free,
                    "disk_total_bytes": disk.total,
                    "measured": datetime.now().astimezone().isoformat(timespec="seconds"),
                }
                self.at = time.time()
            return self.value


def overlay_jpeg(frame: np.ndarray, calib: Calibration, out: dict) -> bytes:
    """Panel area of the last frame with what the analysis found: knob circles, painted-line direction, lamps."""
    img = frame.copy()
    dx, dy = out.get("shift") or (0, 0)
    knobs = out.get("knobs") or {}
    for k in calib.layout.knobs:
        info = knobs.get(k.name, {})
        state = info.get("state", "unknown")
        color = {"zero": (0, 200, 0), "turned": (0, 0, 255)}.get(state, (0, 200, 255))
        vision.knob_overlay(img, k, dx, dy, color)
        if info.get("angle") is not None and k.mark_deg is not None:
            t = math.radians((info["angle"] + k.mark_deg) % 360)
            cx, cy = k.cx + dx, k.cy + dy
            tip = (round(cx + 1.4 * k.r * math.sin(t)), round(cy - 1.4 * k.r * math.cos(t)))
            cv2.line(img, (round(cx), round(cy)), tip, (255, 0, 255), 2)
            cv2.putText(
                img,
                str(info.get("level")),
                (round(cx - 8), round(cy + k.r + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 255),
                2,
            )
    for name, (x, y) in calib.layout.lamps.items():
        on = (out.get("lamps") or {}).get(name, {}).get("on")
        cv2.circle(img, (x + dx, y + dy), 14, (0, 0, 255) if on else (160, 160, 160), 2)
    x0, y0, x1, y1 = calib.layout.panel
    h, w = img.shape[:2]
    crop = img[max(0, y0 + dy - 60) : min(h, y1 + dy + 60), max(0, x0 + dx - 60) : min(w, x1 + dx + 60)]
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
) -> FastAPI:
    app = FastAPI(title="stovewatch", docs_url=None, redoc_url=None, openapi_url=None)
    secret = _secret(state_dir)
    failures: dict[str, list[float]] = defaultdict(list)
    storage = StorageCache(captures)
    doubt: dict = {}  # finished session -> false detection (mark_doubtful)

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
        return out

    @app.get("/api/photo")
    def photo():
        with live.lock:
            data = live.photo
        if not data:
            raise HTTPException(503, "no photo yet")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/history")
    def history(day: str | None = None):
        events = read_events(state_dir)
        wrong = read_wrong(state_dir)
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        days = sorted({e["time"][:10] for e in events}, reverse=True)
        if day:
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", day):
                raise HTTPException(400, "day must be YYYY-MM-DD")
            # events marked wrong do not make sessions; they are still listed (flag "wrong")
            all_sessions = sessions([e for e in events if event_key(e) not in wrong], now)
            day_sessions = mark_doubtful(
                [s for s in all_sessions if (s["start"] or "")[:10] == day or (s["end"] or "")[:10] == day],
                captures,
                doubt,
            )
            frames = frame_times(captures, day)
            day_events = [
                e | {"wrong": event_key(e) in wrong}
                for e in mark_doubtful_events([e for e in events if e["time"][:10] == day], day_sessions)
            ]
            photos = (
                cooking_day(captures, day.replace("-", ""))
                if (captures / "cooking" / day.replace("-", "")).is_dir()
                else []
            )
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
                "runs": day_runs(
                    [s for s in day_sessions if not s["doubtful"]], read_run_labels(captures), photos
                ),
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

    @app.put("/api/runs/label")
    async def run_label(request: Request):
        """Label a whole run: {"start", "end", "fix": {levels, oven_temp, oven_mode}, "plates": {...}}."""
        body = await request.json()
        start, end = body.get("start"), body.get("end")
        try:
            _t(start)
            if end is not None:
                _t(end)
            fix = check_fix(body.get("fix") or {}, settings_choices(calib))
            plates = check_plates(body.get("plates") or {})
        except (TypeError, ValueError) as e:
            raise HTTPException(400, str(e)) from None
        set_run_label(captures, start, end, fix, plates)
        return {"start": start, "end": end, "fix": fix, "plates": plates}

    @app.get("/api/run")
    def run():
        """Current (or last) run of the stove with every change, for the log on the status page."""
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        wrong = read_wrong(state_dir)
        events = [e for e in read_events(state_dir) if event_key(e) not in wrong]
        return current_run(events, now, captures, doubt)

    @app.get("/api/stove")
    def stove():
        """Fixed facts about the stove for the UI: knob -> plate, and the choices for the photo labels."""
        return {
            "plates": PLATES,
            "vessels": VESSELS,
            "labels": LABELS,
            "settings": settings_choices(calib),
            "dials": dials(calib),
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
        photos = cooking_day(captures, day)
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        wrong = read_wrong(state_dir)
        events = [e for e in read_events(state_dir) if event_key(e) not in wrong]
        all_runs = runs(mark_doubtful(sessions(events, now), captures, doubt))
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
    def frame_photo(day: str, file: str, w: int | None = None, panel: bool = False):
        """Full frame saved at a state change; panel=1: the knob/lamp crop with the detection drawn in."""
        if not DAY_RE.match(day) or not FILE_RE.match(file):
            raise HTTPException(400, "bad name")
        path = captures / day / (file.replace(".jpg", "_panel.jpg") if panel else file)
        if not path.exists():
            raise HTTPException(404, "no such picture")
        return jpeg_response(path, w)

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
            fix = check_fix((await request.json()).get("fix"), settings_choices(calib))
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        set_fix(captures, day, file, fix)
        return {"file": file, "fix": fix}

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
            plates = check_plates(body.get("plates"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        set_plates(captures, day, files, plates)
        return {"files": files, "plates": plates}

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
