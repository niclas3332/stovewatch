"""Optional add-ons around the core (detection, tracker, web UI, history).

The core runs without any plugin. A plugin switches itself on from the settings (settings file or environment):

- mqtt:   MQTT_HOST (+ MQTT_PORT, MQTT_USER, MQTT_PASSWORD, MQTT_LANG): status, events and photo to MQTT with
          Home Assistant discovery.
- motion: MQTT_HOST + MQTT_MOTION_TOPIC: a motion sensor ("occupancy" in its JSON) makes the next check run at once
          and keeps the fast checks going for --fast-after-motion minutes.
- onvif:  ONVIF_USER + ONVIF_PASSWORD (+ ONVIF_PORT, IR_MODE): reads the camera's IR mode, keeps it with IR_MODE.

Hooks, called by the watch loop: start(), values() (extra fields for this check's status), status(out) on every
report, photo(jpeg), events(events) and stop(). A plugin that fails sets `error`; the loop goes on.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

from stovewatch.layout import Layout


class Plugin:
    name = "plugin"

    def __init__(self) -> None:
        self.error: str | None = None

    def start(self) -> None: ...

    def values(self) -> dict:
        """Extra fields for the status of this check (e.g. {"ir_mode": "OFF"})."""
        return {}

    def status(self, out: dict) -> None: ...

    def photo(self, jpeg: bytes) -> None: ...

    def events(self, events: list[dict]) -> None: ...

    def relayout(self, layout: Layout) -> None: ...  # a new setup was applied

    def stop(self) -> None: ...

    def info(self) -> dict:
        """For the diagnostics page: name, enabled, ok and a short text (what it does / what went wrong)."""
        return {
            "name": self.name,
            "enabled": True,
            "ok": self.error is None,
            "text": self.error or self.text(),
        }

    def text(self) -> str:
        return ""


class Motion:
    """Motion in the kitchen, from any plugin: wakes the watch loop and keeps it in fast mode for a while."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.occupied = False
        self.last: float | None = None  # time.monotonic() of the last motion

    def seen(self, occupied: bool) -> None:
        self.occupied = occupied
        if occupied:
            self.last = time.monotonic()
            self.event.set()

    def wake(self) -> None:
        """Check at once (no motion: e.g. a learning phase was started)."""
        self.event.set()

    def wait(self, seconds: float) -> bool:
        """Sleep up to `seconds`; True if woken early."""
        woken = self.event.wait(seconds)
        self.event.clear()
        return woken


class Plugins:
    def __init__(self, plugins: list[Plugin], disabled: list[dict] | None = None):
        self.plugins = plugins
        self.disabled = disabled or []  # {"name", "enabled": False, "ok": True, "text": why}
        self.motion = Motion()
        for p in plugins:
            if hasattr(p, "motion"):
                p.motion = self.motion

    def _each(self, hook: str, *args) -> None:
        for p in self.plugins:
            try:
                getattr(p, hook)(*args)
            except Exception as exc:  # a plugin must never stop the watch loop
                p.error = f"{hook}: {exc}"
                print(f"plugin {p.name}: {p.error}", file=sys.stderr, flush=True)

    def start(self) -> None:
        self._each("start")

    def values(self) -> dict:
        out: dict = {}
        for p in self.plugins:
            try:
                out |= p.values()
            except Exception as exc:
                p.error = f"values: {exc}"
        return out

    def status(self, out: dict) -> None:
        self._each("status", out)

    def photo(self, jpeg: bytes) -> None:
        self._each("photo", jpeg)

    def events(self, events: list[dict]) -> None:
        if events:
            self._each("events", events)

    def relayout(self, layout: Layout) -> None:
        self._each("relayout", layout)

    def stop(self) -> None:
        self._each("stop")

    def info(self) -> list[dict]:
        return [p.info() for p in self.plugins] + self.disabled


def load_plugins(
    settings: dict[str, str], env: Path | None, layout: Layout | None, no_mqtt: bool = False
) -> Plugins:
    """The plugins whose settings are there; the others are listed as disabled with the reason."""
    from stovewatch.camera import load_onvif_config
    from stovewatch.mqtt import mqtt_config
    from stovewatch.plugins.motion import MotionPlugin
    from stovewatch.plugins.mqtt import MqttPlugin
    from stovewatch.plugins.onvif import OnvifPlugin

    active: list[Plugin] = []
    off: list[dict] = []
    cfg = None if no_mqtt else mqtt_config(settings)
    why_no_mqtt = "switched off (--no-mqtt)" if no_mqtt else "MQTT_HOST not set"
    if cfg:
        active.append(MqttPlugin(cfg, layout))
    else:
        off.append({"name": "mqtt", "enabled": False, "ok": True, "text": why_no_mqtt})
    if cfg and cfg.motion_topic:
        active.append(MotionPlugin(cfg))
    else:
        off.append(
            {
                "name": "motion",
                "enabled": False,
                "ok": True,
                "text": why_no_mqtt if not cfg else "MQTT_MOTION_TOPIC not set",
            }
        )
    onvif = load_onvif_config(env)
    if onvif:
        active.append(OnvifPlugin(onvif))
    else:
        off.append(
            {"name": "onvif", "enabled": False, "ok": True, "text": "ONVIF_USER / ONVIF_PASSWORD not set"}
        )
    return Plugins(active, off)
