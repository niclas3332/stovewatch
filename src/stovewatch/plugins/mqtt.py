"""Plugin mqtt: status, events and the stove photo to MQTT, Home Assistant discovery (topics: see stovewatch.mqtt)."""

from __future__ import annotations

from stovewatch.layout import Layout
from stovewatch.mqtt import MqttConfig, Publisher
from stovewatch.plugins import Plugin


class MqttPlugin(Plugin):
    name = "mqtt"

    def __init__(self, cfg: MqttConfig, layout: Layout | None):
        super().__init__()
        self.publisher = Publisher(cfg, layout)

    def start(self) -> None:
        self.publisher.start()

    def status(self, out: dict) -> None:
        self.publisher.publish(out)

    def photo(self, jpeg: bytes) -> None:
        self.publisher.publish_photo(jpeg)

    def events(self, events: list[dict]) -> None:
        for event in events:
            self.publisher.publish_event(event)

    def relayout(self, layout: Layout | None) -> None:
        self.publisher.relayout(layout)

    def stop(self) -> None:
        self.publisher.stop()

    def info(self) -> dict:
        error = self.error or self.publisher.error
        return {"name": self.name, "enabled": True, "ok": error is None, "text": error or self.text()}

    def text(self) -> str:
        state = "connected" if self.publisher.connected else "connecting"
        return f"{state} to {self.publisher.cfg.host}:{self.publisher.cfg.port}"
