"""Other stoves and cameras: nothing may depend on the knob names, plate count or picture size of one kitchen.

A stove with two plates and an oven whose knobs have other names and other labels (function off = "0"), filmed by a
1080p camera, goes through the setup, analyze, the tracker and the Home Assistant entities.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from stovewatch import ml, stove, vision
from stovewatch.analyze import Thresholds, analyze
from stovewatch.calibrate import load_references
from stovewatch.layout import REF_WIDTH, Calibration, Knob, Lamp, Layout, plates, scaled
from stovewatch.mqtt import discovery_payload
from stovewatch.tracker import Tracker

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "f4_off_color_marked.jpg"


def test_pixel_sizes_scale_with_the_picture_width():
    th = Thresholds()
    for px in (th.fallback_margin, th.hidden_lamp_search, th.background_max_shift, 120, 150):
        assert scaled(px, REF_WIDTH) == px  # same values as before at 4K
        assert scaled(px, 1920) == round(px / 2)
        assert scaled(px, 2560) == round(px * 2 / 3)
    assert scaled(1, 640) == 1  # never 0


def test_stove_area_fallback_scales_with_the_picture():
    def lay(f: float) -> Layout:
        return Layout(
            panel=(int(1000 * f), int(1200 * f), int(1800 * f), int(1300 * f)),
            lamps={},
            oven_window=None,
            knobs=[],
        )

    big = vision.stove_rect(lay(1), (0, 0), 3840, 2160)
    small = vision.stove_rect(lay(0.5), (0, 0), 1920, 1080)
    assert small == tuple(v // 2 for v in big)


def test_lamp_crop_follows_the_lamp_size():
    frame = np.zeros((1080, 1920, 3), np.uint8)

    def crop(r: int) -> tuple[int, int]:
        lay = Layout(
            panel=(0, 0, 10, 10), lamps={"l": Lamp((500, 500), ["hob"], r=r)}, oven_window=None, knobs=[]
        )
        return ml.element_crop(frame, lay, "lamp:l", (0, 0)).shape[:2]

    assert crop(8) == (48, 48)  # the 4K default: as before
    assert crop(4) == (24, 24)  # the same lamp in a 1080p picture


def test_old_calibration_lamp_size_from_its_picture_width(tmp_path):
    """Lamps of files from before lamps had a size: the default size, scaled to the picture of that file."""
    calib = Calibration(
        layout=Layout(panel=(0, 0, 10, 10), lamps={"hob": Lamp((5, 5), ["hob"])}, oven_window=None, knobs=[]),
        frame_size=(1920, 1080),
    )
    calib.save(tmp_path / "c.json")
    raw = (tmp_path / "c.json").read_text().replace('"r": 8', '"x": 0')
    (tmp_path / "c.json").write_text(raw)
    assert Calibration.load(tmp_path / "c.json").layout.lamps["hob"].r == 4


def other_stove() -> dict:
    """Two plates (left, right) and an oven: a thermostat and a programme selector whose off position is "0". Its
    lamps and oven light only show heating (dark lights prove nothing, so the knobs decide: the sample picture has
    every light dark, a "shows on" light would overrule the knob readings below)."""
    user = stove.from_calibration(Calibration.load(ROOT / "config" / "calibration" / "calibration.json"))
    hob = [k for k in user["knobs"] if k["type"] == "plate"][:2]
    temp = next(k for k in user["knobs"] if k["type"] == "temperature")
    mode = next(k for k in user["knobs"] if k["type"] == "mode")
    knobs = [
        {**hob[0], "name": "ring_l", "plate": "left", "positions": ["0", "1", "2", "3", "P"]},
        {**hob[1], "name": "ring_r", "plate": "right", "positions": ["0", "1", "2", "3", "P"]},
        {**temp, "name": "thermostat", "positions": ["0", "100", "200", "250"]},
        {**mode, "name": "selector", "positions": ["0", "1", "2", "3"]},
    ]
    lamps = [{**lamp, "shows": "heating"} for lamp in user["lamps"]]
    window = user["oven_window"] and {**user["oven_window"], "shows": "heating"}
    return stove.check_setup({**user, "knobs": knobs, "lamps": lamps, "oven_window": window})


@pytest.fixture(scope="module")
def setup_1080p(tmp_path_factory):
    if not SAMPLE.exists():
        pytest.skip("sample pictures not available")
    frame = cv2.resize(cv2.imread(str(SAMPLE)), (1920, 1080), interpolation=cv2.INTER_AREA)
    calib_dir = tmp_path_factory.mktemp("calibration")
    calib, _, _ = stove.apply_setup(other_stove(), frame, calib_dir, None, {})
    return frame, calib, load_references(calib, calib_dir)


def reader(levels: dict[str, str]):
    """A trained model that reads these levels reliably."""

    def read(frame, lay, knobs, mode, shift, light):
        return {"knobs": {n: {"level": v, "reliable": True} for n, v in levels.items()}}

    return read


def test_other_stove_through_analyze_tracker_and_mqtt(setup_1080p):
    frame, calib, refs = setup_1080p
    lay = calib.layout
    assert tuple(calib.frame_size) == (1920, 1080)
    assert plates(lay) == {"ring_l": "left", "ring_r": "right"}

    on = reader({"ring_l": "2", "ring_r": "P", "thermostat": "200", "selector": "2"})
    s = analyze(frame, calib, refs, ml=on)
    assert s.stove_visible and s.camera == "in_place"
    assert (s.oven_temp, s.oven_mode) == ("200", "2")  # read by knob type, not by name
    assert s.hob_level == "P"  # the highest position, also when it is not a number
    assert (s.hob_on, s.oven_on) == (True, True)

    tr = Tracker(None, list(plates(lay)))
    tr.update(s)
    summary, _ = tr.update(analyze(frame, calib, refs, ml=on))
    assert summary["hob"]["levels"] == {"ring_l": "2", "ring_r": "P"}
    assert (summary["oven"]["temp"], summary["oven"]["mode"]) == ("200", "2")
    assert summary["oven"]["on"] is True

    # selector at its off position "0", only the thermostat turned: the oven is not on (the temperature knob
    # alone does not switch it, whatever it is called)
    off = reader({"ring_l": "0", "ring_r": "0", "thermostat": "200", "selector": "0"})
    s = analyze(frame, calib, refs, ml=off)
    assert s.knobs["selector"]["state"] == "zero" and s.knobs["thermostat"]["state"] == "turned"
    assert s.oven_on is not True and s.hob_on is not True

    cmps = discovery_payload("en", lay)["cmps"]
    assert cmps["ring_l_level"]["name"] == "Hob left level"
    assert cmps["ring_r_level"]["name"] == "Hob right level"
    assert cmps["oven_mode"]["ops"] == ["0", "1", "2", "3"]
    assert "oven_temp" in cmps
    assert [c for c in cmps if c.endswith("_level")] == ["hob_level", "ring_l_level", "ring_r_level"]


def test_without_a_setup_no_knob_entities():
    """No layout known: only what every stove has, no plates or oven positions of one kitchen."""
    cmps = discovery_payload("en", None)["cmps"]
    assert {"hob", "oven", "camera_online"} <= set(cmps)
    assert not any(c.endswith("_level") and c != "hob_level" for c in cmps)
    assert "oven_mode" not in cmps and "oven_temp" not in cmps


def test_knob_without_type_does_not_count_by_name():
    """Files without knob types: an oven knob counts as the function knob, whatever its name says."""
    from stovewatch.layout import knob_switches, knob_type

    k = Knob("oven_temp", "oven", 0, 0, 5)
    assert knob_type(k) == "mode" and knob_switches(k)
    assert not knob_switches(Knob("x", "oven", 0, 0, 5, type="temperature"))
