"""On/off from the lights a stove has: no lamp, one lamp for everything, an oven lamp that only shows heating."""

import json

import pytest

from stovewatch.analyze import Thresholds, lights_say_off, part_on, why
from stovewatch.layout import Calibration, Knob, Lamp, Layout, load_layout

KNOBS = [
    Knob("oven_function", "oven", 0, 0, 5),
    Knob("oven_temp", "oven", 0, 0, 5),
    Knob("hob_1", "hob", 0, 0, 5),
    Knob("hob_2", "hob", 0, 0, 5),
]


def layout(lamps=None, window=True, window_shows="on"):
    return Layout(
        panel=(0, 0, 10, 10),
        lamps=lamps or {},
        oven_window=(0, 20, 10, 30) if window else None,
        knobs=KNOBS,
        window_shows=window_shows,
    )


def knobs(**states):
    """Every knob at 0 unless given: name="turned" / "unknown"."""
    return {k.name: {"state": states.get(k.name, "zero")} for k in KNOBS}


def lit(**on):
    return {name: {"on": v} for name, v in on.items()}


def test_no_lamps_knobs_decide():
    lay = layout(window=False)
    assert part_on("hob", lay, {}, None, knobs(hob_2="turned"), []) is True
    assert part_on("hob", lay, {}, None, knobs(), []) is False
    assert part_on("hob", lay, {}, None, knobs(hob_1="unknown"), []) is None
    assert part_on("oven", lay, {}, None, knobs(oven_function="unknown"), []) is None


def test_heating_lamp_dark_does_not_mean_off():
    """Oven hot, thermostat lamp out, function knob hidden: unknown, not off."""
    lamps = {"oven": Lamp((1, 1), ["oven"], shows="heating")}
    hidden = knobs(oven_function="unknown")
    assert part_on("oven", layout(lamps, window=False), lit(oven=False), None, hidden, []) is None
    # with an oven light that shows "on", the dark window does say off
    assert part_on("oven", layout(lamps), lit(oven=False), False, hidden, []) is False
    # a lamp that shows "on" says off by itself
    lamps["oven"].shows = "on"
    assert part_on("oven", layout(lamps, window=False), lit(oven=False), None, hidden, []) is False


def test_heating_lamp_lit_means_on():
    lamps = {"oven": Lamp((1, 1), ["oven"], shows="heating")}
    assert part_on("oven", layout(lamps), lit(oven=True), False, knobs(oven_function="unknown"), []) is True


def test_window_heating_only():
    lay = layout(window_shows="heating")
    hidden = knobs(oven_function="unknown")
    assert part_on("oven", lay, {}, False, hidden, []) is None
    assert part_on("oven", lay, {}, True, hidden, []) is True


def test_one_lamp_for_the_whole_stove():
    lamps = {"stove": Lamp((1, 1), ["hob", "oven"])}
    lay = layout(lamps, window=False)
    # lit, the oven knob turned: the oven is on; the hob knobs say off
    k = knobs(oven_function="turned")
    assert part_on("oven", lay, lit(stove=True), None, k, []) is True
    assert part_on("hob", lay, lit(stove=True), None, k, []) is False
    # lit, oven knob hidden, hob knobs at 0: the lamp can only mean the oven
    k = knobs(oven_function="unknown")
    assert part_on("oven", lay, lit(stove=True), None, k, []) is True
    # lit while every knob is at 0: detection error, reported for both parts
    issues: list[str] = []
    assert part_on("hob", lay, lit(stove=True), None, knobs(), issues) is None
    assert part_on("oven", lay, lit(stove=True), None, knobs(), issues) is None
    assert issues == ["hob_light_knobs_off", "oven_light_knobs_off"]
    # dark: both off, even with knobs hidden
    k = knobs(hob_1="unknown", oven_function="unknown")
    assert part_on("hob", lay, lit(stove=False), None, k, []) is False
    assert part_on("oven", lay, lit(stove=False), None, k, []) is False


def test_dark_lamp_overrules_knobs_read_on():
    """Every light that is lit the whole time the part is on is clearly dark, but a knob reads on (a new marking on
    the knob, a model that never saw it): the lights win, the knob loses its level, the mismatch is an issue.
    2026-12-21: tape on the knobs, every knob read one step too far, hob and oven lamps dark."""
    lamps = {"hob": Lamp((1, 1), ["hob"])}
    lay = layout(lamps, window=False)
    k = {**knobs(), "hob_1": {"state": "turned", "level": "1", "level_by": "line"}}
    issues: list[str] = []
    assert part_on("hob", lay, lit(hob=False), None, k, issues, lights_off="sure") is False
    assert issues == ["hob_knobs_on_light_off"]
    assert k["hob_1"]["state"] == "unknown" and "level" not in k["hob_1"]
    assert k["hob_1"]["overruled"] == "light_off" and k["hob_1"]["line_level"] == "1"
    # dark, but near the threshold: unknown (the tracker keeps what it saw)
    k = {**knobs(), "hob_1": {"state": "turned", "level": "1", "level_by": "ml"}}
    assert part_on("hob", lay, lit(hob=False), None, k, [], lights_off="unsure") is None
    # no light that proves it: the knobs decide as before
    assert part_on("hob", lay, lit(hob=False), None, k, [], lights_off=None) is True


def test_lights_say_off_needs_every_light_clearly_dark():
    th = Thresholds()
    lay = layout({"hob": Lamp((1, 1), ["hob"]), "oven": Lamp((2, 2), ["oven"], shows="heating")})
    dark = {"hob": {"on": False, "contrast": 5}, "oven": {"on": False, "contrast": 5}}
    assert lights_say_off("hob", lay, dark, {}, th) == "sure"
    assert lights_say_off("hob", lay, {**dark, "hob": {"on": False, "contrast": 45}}, {}, th) == "unsure"
    assert (
        lights_say_off("hob", lay, {**dark, "hob": {"on": None, "contrast": 5}}, {}, th) is None
    )  # not seen
    assert lights_say_off("hob", lay, {**dark, "hob": {"on": True, "contrast": 200}}, {}, th) is None
    # oven: its lamp only shows heating, the oven light shows on; IR has its own oven-light threshold
    assert lights_say_off("oven", lay, dark, {"lit": False, "ratio": 0.4}, th) == "sure"
    assert lights_say_off("oven", lay, dark, {"lit": False, "ratio": 1.1}, th) == "unsure"
    assert lights_say_off("oven", lay, dark, {"lit": False, "ratio": 1.1}, th, "ir") == "sure"
    assert lights_say_off("oven", layout(lay.lamps, window=False), dark, {}, th) is None  # nothing proves it


def test_layout_lights_from_toml(tmp_path):
    base = """
[panel]
rect = [0, 0, 10, 10]
[[knob]]
name = "hob_1"
kind = "hob"
pos = [5, 5]
r = 3
"""
    path = tmp_path / "layout.toml"
    path.write_text(base)
    lay = load_layout(path)
    assert lay.lamps == {} and lay.oven_window is None

    path.write_text(
        base
        + """
[[lamp]]
name = "stove"
pos = [1, 2]
parts = ["hob", "oven"]
[oven_window]
rect = [0, 20, 10, 30]
shows = "heating"
"""
    )
    lay = load_layout(path)
    assert lay.lamps == {"stove": Lamp((1, 2), ["hob", "oven"], "on")}
    assert lay.oven_window == (0, 20, 10, 30) and lay.window_shows == "heating"

    path.write_text(base + '[[lamp]]\nname = "x"\npos = [1, 2]\nparts = ["hob"]\nshows = "blinking"\n')
    with pytest.raises(ValueError, match="shows"):
        load_layout(path)
    path.write_text(base + '[[lamp]]\nname = "x"\npos = [1, 2]\nparts = ["grill"]\n')
    with pytest.raises(ValueError, match="parts"):
        load_layout(path)


def test_old_calibration_file_still_loads(tmp_path):
    """calibration.json written before lamps had parts: each lamp belongs to the part it is named after."""
    lay = layout({"hob": Lamp((1, 1), ["hob"])})
    path = tmp_path / "calibration.json"
    Calibration(layout=lay).save(path)
    data = json.loads(path.read_text())
    data["layout"]["lamps"] = {"hob": [3485, 1392], "oven": [3010, 1427]}
    del data["layout"]["window_shows"]
    path.write_text(json.dumps(data))
    loaded = Calibration.load(path).layout
    assert loaded.lamps == {"hob": Lamp((3485, 1392), ["hob"]), "oven": Lamp((3010, 1427), ["oven"])}
    assert loaded.window_shows == "on"
    assert Calibration.load(tmp_path / "calibration.json").layout.oven_window == (0, 20, 10, 30)


def test_why_follows_the_configured_lights():
    """Reasons name what was seen: a heating lamp that is dark is no reason for "off", a named lamp counts."""
    lamps = {"red": Lamp((1, 1), ["hob"]), "heat": Lamp((2, 2), ["oven"], shows="heating")}
    c = Calibration(layout=layout(lamps))
    turned = knobs(hob_1="turned") | {"hob_1": {"state": "turned", "level": "3"}}
    assert why("hob", True, c, lit(red=True), {}, turned) == ["lamp", "knob:hob_1:3"]
    # "turned" without a reading of the position (log lines of older versions): no reason
    assert why("hob", True, c, lit(red=False), {}, knobs(hob_2="turned")) == []
    assert why("oven", False, c, lit(heat=False), {"lit": False}, knobs()) == ["window_dark", "knobs_zero"]
    no_window = Calibration(layout=layout(lamps, window=False))
    assert why("oven", False, no_window, lit(heat=False), {}, knobs()) == ["knobs_zero"]
    assert why("hob", None, c, {}, {}, knobs()) == []
