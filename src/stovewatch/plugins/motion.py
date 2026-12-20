"""Plugin motion: a motion sensor on MQTT (MQTT_MOTION_TOPIC, JSON with "occupancy") wakes the watch loop."""

from __future__ import annotations

from stovewatch.mqtt import MotionListener, MqttConfig
from stovewatch.plugins import Motion, Plugin


class MotionPlugin(Plugin):
    name = "motion"

    def __init__(self, cfg: MqttConfig):
        super().__init__()
        self.motion: Motion | None = None  # set by Plugins
        self.listener = MotionListener(cfg, self._seen)

    def _seen(self, occupied: bool) -> None:
        if self.motion:
            self.motion.seen(occupied)

    def start(self) -> None:
        self.listener.start()

    def stop(self) -> None:
        self.listener.stop()

    def info(self) -> dict:
        error = self.error or self.listener.error
        return {"name": self.name, "enabled": True, "ok": error is None, "text": error or self.text()}

    def text(self) -> str:
        state = "listening on" if self.listener.connected else "connecting for"
        return f"{state} {self.listener.cfg.motion_topic}"
