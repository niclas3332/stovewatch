"""Hob and oven sessions across many checks.

One check alone often cannot tell (person in front, camera offline, broken frame). The tracker keeps the
last state that was actually seen and only changes it on a new clear observation:

- "on" starts a session at the first check that sees it on (`since`),
- "off" ends it only when the stove is seen off,
- in between, unknown checks keep the session (`held: true`),

so "hob on 5 -> someone stands in front -> walks away -> still on 5" stays one session with one start time.
Every change is returned as an event and appended to events.jsonl. The state survives a restart.

A change seen only on a shaky check (someone in front, knobs partly covered, stove hidden, panel position unsure)
counts once the next check that can tell shows the same value; it then gets the time of the first sighting.
Changes on clear checks count at once. (2026-12-20: single frames with a person in front read hob 5 as 6 and 7
and the oven temperature as max.)
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from stovewatch.analyze import Status

HOB_KNOBS = ("hob_1", "hob_2", "hob_3", "hob_4")
SHAKY = {"person_in_front", "knobs_covered", "camera_moved", "stove_not_visible", "stove_covered"}


def _empty_part() -> dict:
    return {"on": None, "since": None, "last_seen": None, "held": True}


class Tracker:
    def __init__(self, state_dir: Path | None):
        self.state_dir = state_dir
        self.state = {
            "hob": _empty_part() | {"levels": dict.fromkeys(HOB_KNOBS), "level_since": {}},
            "oven": _empty_part() | {"temp": None, "mode": None, "temp_since": None, "mode_since": None},
        }
        self.pending: dict[str, tuple[object, str]] = {}  # key -> (value, time) seen once on a shaky check
        self._saved: str | None = None  # last written state without last_seen
        self._saved_at = 0.0
        path = state_dir / "tracker.json" if state_dir else None
        if path and path.exists():
            try:
                saved = json.loads(path.read_text())
            except ValueError:
                # e.g. empty after a power loss: keep it for a look, start without a session
                broken = path.with_name(f"tracker.json.broken-{datetime.now():%Y%m%d-%H%M%S}")
                path.replace(broken)
                print(f"warning: {path} unreadable, moved to {broken.name}; starting fresh", file=sys.stderr)
                saved = {}
            for part in ("hob", "oven"):
                self.state[part].update(saved.get(part, {}))

    # -- observation -------------------------------------------------------------------------------------

    def update(self, status: Status | None, now: str | None = None) -> tuple[dict, list[dict]]:
        """Feed one check (None: camera offline). Returns the summary for publishing and new events."""
        now = now or (status.time if status else datetime.now().astimezone().isoformat(timespec="seconds"))
        events: list[dict] = []
        hob, oven = self.state["hob"], self.state["oven"]
        shaky = status is not None and (not status.stove_visible or bool(SHAKY & set(status.issues)))

        self._onoff("hob", status.hob_on if status else None, now, events, shaky)
        self._onoff("oven", status.oven_on if status else None, now, events, shaky)

        knobs = status.knobs if status else {}
        for name in HOB_KNOBS:
            level = knobs.get(name, {}).get("level")
            old = hob["levels"].get(name)
            at = self._change(f"level:{name}", old, level, now, shaky)
            if at:
                hob["levels"][name] = level
                hob["level_since"][name] = at
                if old is not None:
                    events.append({"time": at, "event": "level", "knob": name, "from": old, "to": level})
        for key, knob in (("temp", "oven_temp"), ("mode", "oven_function")):
            value = knobs.get(knob, {}).get("level")
            old = oven[key]
            at = self._change(f"oven:{key}", old, value, now, shaky)
            if at:
                oven[key] = value
                oven[f"{key}_since"] = at
                if old is not None:
                    events.append({"time": at, "event": f"oven_{key}", "from": old, "to": value})

        self._save(events)
        return self.summary(now), events

    def _change(self, key: str, old, value, now: str, shaky: bool) -> str | None:
        """Time of the change if `value` (a new reading) counts now, else None.

        Not readable (None): nothing changes, a pending reading waits. Same as before: a pending reading was wrong.
        """
        if value is None:
            return None
        if value == old:
            self.pending.pop(key, None)
            return None
        first = self.pending.pop(key, None)
        if first and first[0] == value:
            return first[1]
        if shaky:
            self.pending[key] = (value, now)
            return None
        return now

    def _onoff(self, part: str, seen: bool | None, now: str, events: list[dict], shaky: bool = False) -> None:
        s = self.state[part]
        if seen is None:
            s["held"] = True
            return
        at = self._change(part, s["on"], seen, now, shaky)
        if seen != s["on"] and not at:
            s["held"] = True  # seen once on a shaky check: wait for the next one
            return
        s["held"] = False
        s["last_seen"] = now
        if not at:
            return
        if seen and s["on"] is not True:
            s["since"] = at
            events.append({"time": at, "event": f"{part}_on"})
        elif not seen and s["on"] is True:
            events.append(
                {
                    "time": at,
                    "event": f"{part}_off",
                    "since": s["since"],
                    "minutes": _minutes(s["since"], at),
                }
            )
            s["since"] = None
        s["on"] = seen

    # -- output ------------------------------------------------------------------------------------------

    def summary(self, now: str) -> dict:
        hob, oven = self.state["hob"], self.state["oven"]
        numeric = [int(v) for v in hob["levels"].values() if v is not None and v.isdigit()]
        return {
            "hob": {
                "on": hob["on"],
                "since": hob["since"],
                "minutes": _minutes(hob["since"], now) if hob["on"] else None,
                "held": hob["held"],
                "last_seen": hob["last_seen"],
                "level": str(max(numeric)) if numeric else None,
                "levels": dict(hob["levels"]),
                "level_since": dict(hob["level_since"]),
            },
            "oven": {
                "on": oven["on"],
                "since": oven["since"],
                "minutes": _minutes(oven["since"], now) if oven["on"] else None,
                "held": oven["held"],
                "last_seen": oven["last_seen"],
                "temp": oven["temp"],
                "mode": oven["mode"],
                "temp_since": oven["temp_since"],
                "mode_since": oven["mode_since"],
            },
        }

    def _save(self, events: list[dict]) -> None:
        if not self.state_dir:
            return
        # In fast mode this runs every second: write only on a change (last_seen alone does not count)
        # or once a minute.
        key = json.dumps({p: {k: v for k, v in s.items() if k != "last_seen"} for p, s in self.state.items()})
        if events or key != self._saved or time.monotonic() - self._saved_at >= 60:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_dir / "tracker.json.tmp"
            with tmp.open("w") as f:
                f.write(json.dumps(self.state, indent=1))
                f.flush()
                os.fsync(f.fileno())  # data on disk before the rename, so a power loss cannot leave it empty
            tmp.replace(self.state_dir / "tracker.json")
            self._saved, self._saved_at = key, time.monotonic()
        if events:
            with (self.state_dir / "events.jsonl").open("a") as log:
                for e in events:
                    log.write(json.dumps(e) + "\n")
                log.flush()
                os.fsync(log.fileno())


def _minutes(since: str | None, now: str) -> int | None:
    if not since:
        return None
    return int((datetime.fromisoformat(now) - datetime.fromisoformat(since)).total_seconds() // 60)
