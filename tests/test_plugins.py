"""Plugins (mqtt, motion, onvif) and Home Assistant entities built from the stove layout."""

from pathlib import Path

from stovewatch import stove
from stovewatch.camera import OnvifConfig
from stovewatch.layout import Calibration
from stovewatch.mqtt import discovery_payload, occupancy
from stovewatch.plugins import Plugin, Plugins, load_plugins
from stovewatch.plugins.onvif import OnvifPlugin

ROOT = Path(__file__).resolve().parents[1]

# entity ids of the installation before plugins: Home Assistant entity ids hang on them
OLD_IDS = [
    "hob", "hob_since", "hob_level", "hob_1_level", "hob_2_level", "hob_3_level", "hob_4_level",
    "oven", "oven_since", "oven_temp", "oven_mode", "held", "person", "stove_visible", "camera_moved",
    "no_picture", "light_knobs_off", "camera_online", "mode", "issues", "photo", "last_check",
]  # fmt: skip


def user_layout():
    return Calibration.load(ROOT / "config" / "calibration" / "calibration.json").layout


def test_users_stove_keeps_every_entity_and_name():
    for layout in (user_layout(), None):
        cmps = discovery_payload("de", layout)["cmps"]
        assert list(cmps) == OLD_IDS
        assert cmps["hob_3_level"]["name"] == "Kochfeld hinten rechts Stufe"
        assert cmps["hob_1_level"]["uniq_id"] == "stovewatch_hob_1_level"
        assert cmps["oven_mode"]["ops"] == ["off", "top_bottom_heat", "fan", "grill", "grill_fan"]
    assert discovery_payload("en", user_layout())["cmps"]["hob_4_level"]["name"] == "Hob front right level"


def two_plate_hob():
    """A small hob with two plates (left, right), one lamp, no oven."""
    setup = stove.check_setup(
        {
            "panel": [0.4, 0.6, 0.6, 0.7],
            "knobs": [
                {
                    "type": "plate",
                    "positions": [str(i) for i in range(7)],
                    "plate": "left",
                    "center": [0.45, 0.65],
                    "r": 0.01,
                },
                {
                    "type": "plate",
                    "positions": [str(i) for i in range(7)],
                    "plate": "right",
                    "center": [0.55, 0.65],
                    "r": 0.01,
                },
            ],
            "lamps": [{"pos": [0.5, 0.62], "parts": ["hob"], "shows": "on"}],
        }
    )
    return stove.to_layout(setup, (1920, 1080))


def test_two_plate_hob_without_oven():
    cmps = discovery_payload("en", two_plate_hob())["cmps"]
    assert cmps["hob_1_level"]["name"] == "Hob left level"
    assert cmps["hob_2_level"]["name"] == "Hob right level"
    assert "hob_3_level" not in cmps
    assert not {"oven", "oven_since", "oven_temp", "oven_mode"} & set(cmps)
    assert {"hob", "camera_online", "photo"} <= set(cmps)


def test_plugins_switch_on_from_their_settings(tmp_path):
    env = tmp_path / ".env"
    env.write_text("IP_ADDR=10.0.0.2\n")
    none = load_plugins({}, env, None)
    assert none.plugins == []
    assert {p["name"]: p["enabled"] for p in none.info()} == {"mqtt": False, "motion": False, "onvif": False}

    mqtt_only = load_plugins({"MQTT_HOST": "broker"}, env, user_layout())
    assert [p.name for p in mqtt_only.plugins] == ["mqtt"]
    assert next(p for p in mqtt_only.info() if p["name"] == "motion")["text"] == "MQTT_MOTION_TOPIC not set"

    both = load_plugins({"MQTT_HOST": "broker", "MQTT_MOTION_TOPIC": "zigbee2mqtt/kitchen"}, env, None)
    assert [p.name for p in both.plugins] == ["mqtt", "motion"]
    assert [p.name for p in load_plugins({"MQTT_HOST": "broker"}, env, None, no_mqtt=True).plugins] == []

    env.write_text("IP_ADDR=10.0.0.2\nONVIF_USER=u\nONVIF_PASSWORD=p\nIR_MODE=off\n")
    onvif = load_plugins({}, env, None)
    assert [p.name for p in onvif.plugins] == ["onvif"]


class Broken(Plugin):
    name = "broken"

    def status(self, out):
        raise RuntimeError("broker gone")

    def values(self):
        raise RuntimeError("no answer")


def test_a_failing_plugin_does_not_stop_the_loop():
    plugins = Plugins([Broken()])
    plugins.status({"hob": {}})
    assert plugins.info()[0] == {
        "name": "broken",
        "enabled": True,
        "ok": False,
        "text": "status: broker gone",
    }
    assert plugins.values() == {}
    assert plugins.info()[0]["text"] == "values: no answer"


def test_core_without_plugins():
    plugins = Plugins([])
    plugins.start()
    plugins.status({})
    plugins.photo(b"jpeg")
    plugins.events([{"event": "hob_on"}])
    plugins.stop()
    assert plugins.values() == {} and plugins.info() == []
    assert plugins.motion.wait(0) is False
    plugins.motion.seen(True)
    assert plugins.motion.wait(0) is True and plugins.motion.occupied and plugins.motion.last is not None


class FakeKeeper:
    mode, error = "OFF", None

    def check(self):
        return self.mode


def test_onvif_plugin_adds_the_ir_mode():
    plugin = OnvifPlugin(OnvifConfig("10.0.0.2", "u", "p", 8000, "OFF"), keeper=FakeKeeper())
    assert Plugins([plugin]).values() == {"ir_mode": "OFF"}
    assert plugin.info()["text"] == "IR mode OFF, kept at OFF"


def test_motion_payload():
    assert occupancy(b'{"occupancy": true, "illuminance": 3}') is True
    assert occupancy(b'{"occupancy": false}') is False
    assert occupancy(b'{"battery": 90}') is None
    assert occupancy(b"not json") is None


def test_plugin_list_in_the_web_api(tmp_path):
    from fastapi.testclient import TestClient

    from stovewatch.web import LiveState, create_app

    calib = Calibration.load(ROOT / "config" / "calibration" / "calibration.json")
    app = create_app(
        LiveState(),
        calib,
        "u",
        "p",
        tmp_path / "s",
        tmp_path / "c",
        None,
        plugins=load_plugins({}, None, None),
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"username": "u", "password": "p"}).status_code == 200
    names = [p["name"] for p in client.get("/api/plugins").json()["plugins"]]
    assert names == ["mqtt", "motion", "onvif"]
    plain = TestClient(create_app(LiveState(), calib, "u", "p", tmp_path / "s2", tmp_path / "c", None))
    plain.post("/api/login", json={"username": "u", "password": "p"})
    assert plain.get("/api/plugins").json() == {"plugins": []}
    # plates of the user's stove (layout before setups): the four of then
    assert plain.get("/api/stove").json()["plates"] == {
        "hob_1": "front_left", "hob_2": "back_left", "hob_3": "back_right", "hob_4": "front_right",
    }  # fmt: skip


def test_new_setup_announces_the_new_entities():
    """After a setup with other plates the mqtt plugin sends the discovery of the new stove at once."""
    from stovewatch.mqtt import Publisher

    sent = []

    class FakeClient:
        def publish(self, topic, payload, qos=0, retain=False):
            sent.append((topic, payload))

    pub = Publisher.__new__(Publisher)
    pub.cfg = type("Cfg", (), {"lang": "en"})()
    pub.client, pub.connected, pub.layout = FakeClient(), True, None
    pub.relayout(None)
    assert len(sent) == 1 and "homeassistant/device/stovewatch/config" in sent[0][0]
