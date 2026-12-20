"""Publish the status to MQTT with Home Assistant discovery; optionally listen to a motion sensor."""

from __future__ import annotations

import json
import sys
import threading
import time
from dataclasses import dataclass

import paho.mqtt.client as mqtt

from stovewatch.layout import PLATE_NAMES, PLATES

BASE = "stovewatch"
STATE_TOPIC = f"{BASE}/state"
EVENT_TOPIC = f"{BASE}/event"
PHOTO_TOPIC = f"{BASE}/photo"  # JPEG of the stove area (raw bytes, retained)
AVAILABILITY_TOPIC = f"{BASE}/status"
DISCOVERY_TOPIC = "homeassistant/device/stovewatch/config"


@dataclass(frozen=True)
class MqttConfig:
    host: str
    port: int = 1883
    user: str | None = None
    password: str | None = None
    motion_topic: str | None = None  # e.g. zigbee2mqtt/<sensor>; JSON with "occupancy"
    lang: str = "en"  # entity names in Home Assistant: en / de


def mqtt_config(settings: dict[str, str]) -> MqttConfig | None:
    if not settings.get("MQTT_HOST"):
        return None
    return MqttConfig(
        host=settings["MQTT_HOST"],
        port=int(settings.get("MQTT_PORT") or 1883),
        user=settings.get("MQTT_USER") or None,
        password=settings.get("MQTT_PASSWORD") or None,
        motion_topic=settings.get("MQTT_MOTION_TOPIC") or None,
        lang=settings.get("MQTT_LANG") or "en",
    )


def _tri(expr: str) -> str:
    """Template for a value that may be true / false / null (null -> unknown in HA)."""
    return f"{{% if {expr} is none %}}None{{% elif {expr} %}}ON{{% else %}}OFF{{% endif %}}"


def _value(expr: str) -> str:
    """Template for a value that may be null (null -> unknown in HA)."""
    return f"{{{{ 'None' if {expr} is none else {expr} }}}}"


# component id -> (platform, english name, german name, extra options)
# hob / oven values come from the tracker: they stay while the stove is hidden and change only when seen.
ENTITIES: dict[str, tuple[str, str, str, dict]] = {
    "hob": (
        "binary_sensor",
        "Hob on",
        "Kochfeld an",
        {
            "dev_cla": "heat",
            "val_tpl": _tri("value_json.hob.on"),
            "json_attr_t": STATE_TOPIC,
            "json_attr_tpl": "{{ value_json.hob | tojson }}",
        },
    ),
    "hob_since": (
        "sensor",
        "Hob on since",
        "Kochfeld an seit",
        {"dev_cla": "timestamp", "val_tpl": _value("value_json.hob.since")},
    ),
    "hob_level": (
        "sensor",
        "Hob highest level",
        "Kochfeld höchste Stufe",
        {"val_tpl": _value("value_json.hob.level")},
    ),
    # ids stay hob_<n>_level (entity ids in HA hang on them); the names say which plate the knob switches
    **{
        f"{knob}_level": (
            "sensor",
            f"Hob {PLATE_NAMES[plate][0]} level",
            f"Kochfeld {PLATE_NAMES[plate][1]} Stufe",
            {"val_tpl": _value(f"value_json.hob.levels.{knob}")},
        )
        for knob, plate in PLATES.items()
    },
    "oven": (
        "binary_sensor",
        "Oven on",
        "Backofen an",
        {
            "dev_cla": "heat",
            "val_tpl": _tri("value_json.oven.on"),
            "json_attr_t": STATE_TOPIC,
            "json_attr_tpl": "{{ value_json.oven | tojson }}",
        },
    ),
    "oven_since": (
        "sensor",
        "Oven on since",
        "Backofen an seit",
        {"dev_cla": "timestamp", "val_tpl": _value("value_json.oven.since")},
    ),
    "oven_temp": (
        "sensor",
        "Oven temperature knob",
        "Backofen Temperatur",
        {"val_tpl": _value("value_json.oven.temp")},
    ),
    "oven_mode": (
        "sensor",
        "Oven mode",
        "Backofen Modus",
        {
            "dev_cla": "enum",
            "ops": ["off", "top_bottom_heat", "fan", "grill", "grill_fan"],
            "val_tpl": _value("value_json.oven.mode"),
        },
    ),
    "held": (
        "binary_sensor",
        "Stove state only held (not seen now)",
        "Herdzustand nur gehalten (gerade nicht sichtbar)",
        {
            "val_tpl": "{{ 'ON' if value_json.hob.held or value_json.oven.held else 'OFF' }}",
            "ent_cat": "diagnostic",
        },
    ),
    "person": (
        "binary_sensor",
        "Person in view",
        "Person im Bild",
        {"dev_cla": "occupancy", "val_tpl": _tri("value_json.person")},
    ),
    "stove_visible": (
        "binary_sensor",
        "Stove visible",
        "Herd sichtbar",
        {"val_tpl": _tri("value_json.stove_visible"), "ent_cat": "diagnostic"},
    ),
    "camera_moved": (
        "binary_sensor",
        "Camera moved",
        "Kamera verrutscht",
        {"dev_cla": "problem", "val_tpl": "{{ 'ON' if value_json.camera == 'moved' else 'OFF' }}"},
    ),
    "no_picture": (
        "binary_sensor",
        "No picture (black or covered)",
        "Kein Bild (schwarz oder verdeckt)",
        {"dev_cla": "problem", "val_tpl": "{{ 'ON' if value_json.camera == 'no_picture' else 'OFF' }}"},
    ),
    "light_knobs_off": (
        "binary_sensor",
        "Light on but all knobs off (detection error)",
        "Licht an, aber alle Knöpfe aus (Erkennungsfehler)",
        {
            "dev_cla": "problem",
            "val_tpl": "{{ 'ON' if 'oven_light_knobs_off' in value_json.issues"
            " or 'hob_light_knobs_off' in value_json.issues else 'OFF' }}",
            "json_attr_t": STATE_TOPIC,
            "json_attr_tpl": "{{ {'parts': value_json.issues | select('search', '_light_knobs_off')"
            " | map('replace', '_light_knobs_off', '') | list} | tojson }}",
        },
    ),
    "camera_online": (
        "binary_sensor",
        "Camera",
        "Kamera",
        {"dev_cla": "connectivity", "val_tpl": "{{ 'OFF' if value_json.camera_offline else 'ON' }}"},
    ),
    "mode": (
        "sensor",
        "Picture mode",
        "Bildmodus",
        {
            "dev_cla": "enum",
            "ops": ["color", "ir", "dark"],
            "val_tpl": "{{ value_json.mode if value_json.mode else 'None' }}",
            "ent_cat": "diagnostic",
        },
    ),
    "issues": (
        "sensor",
        "Issues",
        "Hinweise",
        {"val_tpl": "{{ value_json.issues | join(', ') }}", "ent_cat": "diagnostic"},
    ),
    "photo": ("camera", "Stove", "Herd", {"t": PHOTO_TOPIC}),
    "last_check": (
        "sensor",
        "Last check",
        "Letzte Prüfung",
        {"dev_cla": "timestamp", "val_tpl": "{{ value_json.time }}", "ent_cat": "diagnostic"},
    ),
}


def discovery_payload(lang: str) -> dict:
    cmps = {}
    for cid, (platform, en, de, extra) in ENTITIES.items():
        cmps[cid] = {
            "p": platform,
            "name": de if lang == "de" else en,
            "uniq_id": f"stovewatch_{cid}",
        } | extra
    return {
        "dev": {
            "ids": "stovewatch",
            "name": "Herdwächter" if lang == "de" else "Stove watch",
            "mdl": "stovewatch",
        },
        "o": {"name": "stovewatch", "url": "https://github.com/niclas3332/stovewatch"},
        "avty_t": AVAILABILITY_TOPIC,
        "stat_t": STATE_TOPIC,
        "cmps": cmps,
    }


class Publisher:
    """Keeps one MQTT connection. Reconnects on its own (paho network thread)."""

    def __init__(self, cfg: MqttConfig):
        self.cfg = cfg
        self.motion = threading.Event()  # set when the motion sensor reports occupancy
        self.last_motion: float | None = None  # time.monotonic() of the last occupancy=true
        self.occupied = False
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="stovewatch")
        if cfg.user:
            self.client.username_pw_set(cfg.user, cfg.password)
        self.client.will_set(AVAILABILITY_TOPIC, "offline", qos=1, retain=True)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=60)

    def start(self) -> None:
        self.client.connect_async(self.cfg.host, self.cfg.port, keepalive=60)
        self.client.loop_start()

    def stop(self) -> None:
        self.client.publish(AVAILABILITY_TOPIC, "offline", qos=1, retain=True).wait_for_publish(5)
        self.client.loop_stop()
        self.client.disconnect()

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code.is_failure:
            print(f"mqtt: connect to {self.cfg.host} failed: {reason_code}", file=sys.stderr, flush=True)
            return
        client.publish(DISCOVERY_TOPIC, json.dumps(discovery_payload(self.cfg.lang)), qos=1, retain=True)
        client.publish(AVAILABILITY_TOPIC, "online", qos=1, retain=True)
        if self.cfg.motion_topic:
            client.subscribe(self.cfg.motion_topic)

    def _on_message(self, client, userdata, msg) -> None:
        try:
            occupied = json.loads(msg.payload).get("occupancy")
        except (ValueError, AttributeError):
            return
        if occupied is None:
            return
        self.occupied = bool(occupied)
        if occupied:
            self.last_motion = time.monotonic()
            self.motion.set()

    def publish(self, state: dict) -> None:
        self.client.publish(STATE_TOPIC, json.dumps(state), qos=1, retain=True)

    def publish_photo(self, jpeg: bytes) -> None:
        self.client.publish(PHOTO_TOPIC, jpeg, qos=0, retain=True)

    def publish_event(self, event: dict) -> None:
        """hob_on / hob_off / level / oven_on / oven_off / oven_temp / oven_mode (not retained)."""
        self.client.publish(EVENT_TOPIC, json.dumps(event), qos=1, retain=False)
