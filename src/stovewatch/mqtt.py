"""MQTT: status with Home Assistant discovery, and a motion sensor listener (used by the plugins mqtt and motion)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import paho.mqtt.client as mqtt

from stovewatch.layout import PLATE_NAMES, PLATES, Layout, knob_positions, knob_type, plates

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


def _entity_list(layout: Layout | None) -> list[tuple[str, tuple[str, str, str, dict]]]:
    """(component id, (platform, english name, german name, extra options)) for the stove of `layout`.

    hob / oven values come from the tracker: they stay while the stove is hidden and change only when seen.
    Hob and oven entities only exist if the stove has something to tell them (knobs, lamps, oven light);
    level sensors: one per plate knob, id <knob>_level (entity ids in HA hang on it), named by its plate.
    """
    plate_map = plates(layout) if layout else dict(PLATES)
    kinds = {knob_type(k): k for k in layout.knobs} if layout else {}
    lamp_parts = {p for lamp in layout.lamps.values() for p in lamp.parts} if layout else {"hob", "oven"}
    has_hob = bool(plate_map) or "hob" in lamp_parts
    has_oven = (
        (not layout)
        or bool({"temperature", "mode"} & set(kinds))
        or "oven" in lamp_parts
        or bool(layout.oven_window)
    )
    mode_knob = kinds.get("mode")
    modes = (
        knob_positions(mode_knob, layout)
        if mode_knob
        else ["off", "top_bottom_heat", "fan", "grill", "grill_fan"]
    )
    out: list[tuple[str, tuple[str, str, str, dict]]] = []
    if has_hob:
        out += [
            (
                "hob",
                (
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
            ),
            (
                "hob_since",
                (
                    "sensor",
                    "Hob on since",
                    "Kochfeld an seit",
                    {"dev_cla": "timestamp", "val_tpl": _value("value_json.hob.since")},
                ),
            ),
            (
                "hob_level",
                (
                    "sensor",
                    "Hob highest level",
                    "Kochfeld höchste Stufe",
                    {"val_tpl": _value("value_json.hob.level")},
                ),
            ),
        ]
        for knob, plate in plate_map.items():
            en, de = PLATE_NAMES.get(plate, (plate.replace("_", " "), plate.replace("_", " ")))
            out.append(
                (
                    f"{knob}_level",
                    (
                        "sensor",
                        f"Hob {en} level",
                        f"Kochfeld {de} Stufe",
                        {"val_tpl": _value(f"value_json.hob.levels.{knob}")},
                    ),
                )
            )
    if has_oven:
        out += [
            (
                "oven",
                (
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
            ),
            (
                "oven_since",
                (
                    "sensor",
                    "Oven on since",
                    "Backofen an seit",
                    {"dev_cla": "timestamp", "val_tpl": _value("value_json.oven.since")},
                ),
            ),
        ]
        if not layout or "temperature" in kinds:
            out.append(
                (
                    "oven_temp",
                    (
                        "sensor",
                        "Oven temperature knob",
                        "Backofen Temperatur",
                        {"val_tpl": _value("value_json.oven.temp")},
                    ),
                )
            )
        if not layout or mode_knob:
            out.append(
                (
                    "oven_mode",
                    (
                        "sensor",
                        "Oven mode",
                        "Backofen Modus",
                        {"dev_cla": "enum", "ops": modes, "val_tpl": _value("value_json.oven.mode")},
                    ),
                )
            )
    return out + COMMON


# entities every stove has: camera, picture and detection state
COMMON: list[tuple[str, tuple[str, str, str, dict]]] = [
    (
        "held",
        (
            "binary_sensor",
            "Stove state only held (not seen now)",
            "Herdzustand nur gehalten (gerade nicht sichtbar)",
            {
                "val_tpl": "{{ 'ON' if value_json.hob.held or value_json.oven.held else 'OFF' }}",
                "ent_cat": "diagnostic",
            },
        ),
    ),
    (
        "person",
        (
            "binary_sensor",
            "Person in view",
            "Person im Bild",
            {"dev_cla": "occupancy", "val_tpl": _tri("value_json.person")},
        ),
    ),
    (
        "stove_visible",
        (
            "binary_sensor",
            "Stove visible",
            "Herd sichtbar",
            {"val_tpl": _tri("value_json.stove_visible"), "ent_cat": "diagnostic"},
        ),
    ),
    (
        "camera_moved",
        (
            "binary_sensor",
            "Camera moved",
            "Kamera verrutscht",
            {"dev_cla": "problem", "val_tpl": "{{ 'ON' if value_json.camera == 'moved' else 'OFF' }}"},
        ),
    ),
    (
        "no_picture",
        (
            "binary_sensor",
            "No picture (black or covered)",
            "Kein Bild (schwarz oder verdeckt)",
            {"dev_cla": "problem", "val_tpl": "{{ 'ON' if value_json.camera == 'no_picture' else 'OFF' }}"},
        ),
    ),
    (
        "light_knobs_off",
        (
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
    ),
    (
        "camera_online",
        (
            "binary_sensor",
            "Camera",
            "Kamera",
            {"dev_cla": "connectivity", "val_tpl": "{{ 'OFF' if value_json.camera_offline else 'ON' }}"},
        ),
    ),
    (
        "mode",
        (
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
    ),
    (
        "issues",
        (
            "sensor",
            "Issues",
            "Hinweise",
            {"val_tpl": "{{ value_json.issues | join(', ') }}", "ent_cat": "diagnostic"},
        ),
    ),
    ("photo", ("camera", "Stove", "Herd", {"t": PHOTO_TOPIC})),
    (
        "last_check",
        (
            "sensor",
            "Last check",
            "Letzte Prüfung",
            {"dev_cla": "timestamp", "val_tpl": "{{ value_json.time }}", "ent_cat": "diagnostic"},
        ),
    ),
]


def entities(layout: Layout | None = None) -> dict[str, tuple[str, str, str, dict]]:
    return dict(_entity_list(layout))


def discovery_payload(lang: str, layout: Layout | None = None) -> dict:
    cmps = {}
    for cid, (platform, en, de, extra) in _entity_list(layout):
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


def client(cfg: MqttConfig, client_id: str, will: bool) -> mqtt.Client:
    """paho client with login and automatic reconnect; will: mark stovewatch offline when the link breaks."""
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    if cfg.user:
        c.username_pw_set(cfg.user, cfg.password)
    if will:
        c.will_set(AVAILABILITY_TOPIC, "offline", qos=1, retain=True)
    c.reconnect_delay_set(min_delay=1, max_delay=60)
    return c


class Publisher:
    """Keeps one MQTT connection (state, events, photo, Home Assistant discovery). Reconnects on its own."""

    def __init__(self, cfg: MqttConfig, layout: Layout | None = None):
        self.cfg = cfg
        self.layout = layout
        self.connected = False
        self.error: str | None = None
        self.client = client(cfg, "stovewatch", will=True)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect

    def start(self) -> None:
        self.client.connect_async(self.cfg.host, self.cfg.port, keepalive=60)
        self.client.loop_start()

    def stop(self) -> None:
        self.client.publish(AVAILABILITY_TOPIC, "offline", qos=1, retain=True).wait_for_publish(5)
        self.client.loop_stop()
        self.client.disconnect()

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code.is_failure:
            self.connected, self.error = False, f"connect to {self.cfg.host} failed: {reason_code}"
            print(f"mqtt: {self.error}", file=sys.stderr, flush=True)
            return
        self.connected, self.error = True, None
        payload = discovery_payload(self.cfg.lang, self.layout)
        client.publish(DISCOVERY_TOPIC, json.dumps(payload), qos=1, retain=True)
        client.publish(AVAILABILITY_TOPIC, "online", qos=1, retain=True)

    def relayout(self, layout: Layout | None) -> None:
        """New setup: announce the entities of the new stove (e.g. another number of plates)."""
        self.layout = layout
        if self.connected:
            payload = discovery_payload(self.cfg.lang, self.layout)
            self.client.publish(DISCOVERY_TOPIC, json.dumps(payload), qos=1, retain=True)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties) -> None:
        self.connected = False
        if reason_code.is_failure:
            self.error = f"connection lost: {reason_code}"

    def publish(self, state: dict) -> None:
        self.client.publish(STATE_TOPIC, json.dumps(state), qos=1, retain=True)

    def publish_photo(self, jpeg: bytes) -> None:
        self.client.publish(PHOTO_TOPIC, jpeg, qos=0, retain=True)

    def publish_event(self, event: dict) -> None:
        """hob_on / hob_off / level / oven_on / oven_off / oven_temp / oven_mode (not retained)."""
        self.client.publish(EVENT_TOPIC, json.dumps(event), qos=1, retain=False)


class MotionListener:
    """Subscribes to a motion sensor (JSON with "occupancy", e.g. zigbee2mqtt) on its own connection."""

    def __init__(self, cfg: MqttConfig, on_motion):
        self.cfg = cfg
        self.on_motion = on_motion  # called with True / False
        self.connected = False
        self.error: str | None = None
        self.client = client(cfg, "stovewatch-motion", will=False)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def start(self) -> None:
        self.client.connect_async(self.cfg.host, self.cfg.port, keepalive=60)
        self.client.loop_start()

    def stop(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code.is_failure:
            self.connected, self.error = False, f"connect to {self.cfg.host} failed: {reason_code}"
            return
        self.connected, self.error = True, None
        client.subscribe(self.cfg.motion_topic)

    def _on_message(self, client, userdata, msg) -> None:
        occupied = occupancy(msg.payload)
        if occupied is not None:
            self.on_motion(occupied)


def occupancy(payload: bytes) -> bool | None:
    try:
        value = json.loads(payload).get("occupancy")
    except (ValueError, AttributeError):
        return None
    return None if value is None else bool(value)
