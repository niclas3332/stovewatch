"""Knob positions from the painted lines (frames from the turning video, 2026-12-20).

Calibrated like on the real system: first the old reference, then the new one with the painted lines.
The camera had slipped by (1, 8) px in between; the second calibration must find that.
"""

from pathlib import Path

import cv2
import pytest

from stovewatch.analyze import analyze
from stovewatch.calibrate import calibrate, load_references
from stovewatch.layout import load_layout

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"

pytestmark = pytest.mark.skipif(not SAMPLES.exists(), reason="sample frames missing (data/samples)")


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory):
    out = tmp_path_factory.mktemp("calib")
    layout = load_layout(ROOT / "config" / "layout.toml")
    ir = [SAMPLES / "f3_off_ir_light.jpg", SAMPLES / "f3_off_ir_dark.jpg"]
    calibrate(layout, [SAMPLES / "f3_off_color_dim.jpg", *ir], out)
    calib = calibrate(layout, [SAMPLES / "f4_off_color_marked.jpg", *ir], out)
    return calib, load_references(calib, out)


def run(calibrated, name):
    calib, refs = calibrated
    return analyze(cv2.imread(str(SAMPLES / name)), calib, refs)


def test_camera_shift_found(calibrated):
    assert calibrated[0].layout_shift == (1, 8)


@pytest.mark.parametrize(
    "name, level",
    [
        ("f4_off_color_marked.jpg", "0"),
        ("f4_hob4_level2.jpg", "2"),
        ("f4_hob4_level4.jpg", "4"),
        ("f4_hob4_level5.jpg", "5"),
        ("f4_hob4_level9.jpg", "9"),
    ],
)
def test_hob_level(calibrated, name, level):
    s = run(calibrated, name)
    assert s.knobs["hob_4"]["level"] == level
    assert s.hob_level == level


@pytest.mark.parametrize(
    "name, temp, mode",
    [
        ("f4_off_color_marked.jpg", "0", "off"),
        ("f4_oven_temp150.jpg", "150", "off"),
        ("f4_oven_tempmax.jpg", "max", "off"),
        ("f4_oven_top_bottom.jpg", "0", "top_bottom_heat"),
        ("f4_oven_grill.jpg", "0", "grill"),
    ],
)
def test_oven_positions(calibrated, name, temp, mode):
    s = run(calibrated, name)
    assert s.oven_temp == temp
    assert s.oven_mode == mode


def test_daylight_on_the_oven_glass_is_not_oven_on(calibrated):
    """2026-12-20 09:46: nobody in the kitchen, daylight brightens the oven glass (window/panel 0.84).
    With the old limit 0.8 this gave dozens of false "oven on" events during the morning."""
    s = run(calibrated, "f5_off_daylight.jpg")
    assert s.oven_window["lit"] is False
    assert s.oven_on is False
    assert s.hob_on is False
    assert "oven_light_knobs_off" not in s.issues


@pytest.mark.parametrize("name", ["f4_oven_top_bottom.jpg", "f4_oven_grill.jpg"])
def test_oven_light_with_knob_turned(calibrated, name):
    s = run(calibrated, name)
    assert s.oven_window["lit"] is True
    assert s.oven_on is True
    assert "oven_light_knobs_off" not in s.issues


def test_light_with_all_knobs_off_is_reported(calibrated):
    """Oven window lit while both oven knobs are clearly at 0: one reading is wrong. It must show up as an
    issue and must not start an oven session (unknown: the tracker keeps the last state)."""
    calib, refs = calibrated
    frame = cv2.imread(str(SAMPLES / "f4_off_color_marked.jpg"))
    lit = cv2.imread(str(SAMPLES / "f4_oven_top_bottom.jpg"))  # same camera position, oven light on
    x0, y0, x1, y1 = calib.layout.oven_window
    frame[y0 - 30 : y1 + 30, x0 - 30 : x1 + 30] = lit[y0 - 30 : y1 + 30, x0 - 30 : x1 + 30]
    s = analyze(frame, calib, refs)
    assert s.knobs["oven_function"]["state"] == "zero"
    assert s.knobs["oven_temp"]["state"] == "zero"
    assert s.oven_window["lit"] is True
    assert s.oven_on is None
    assert "oven_light_knobs_off" in s.issues
    assert s.hob_on is False


@pytest.mark.parametrize("name", ["f4_oven_temp150.jpg", "f4_oven_tempmax.jpg"])
def test_temperature_alone_does_not_switch_the_oven_on(calibrated, name):
    """2026-12-20 03:28: only the temperature knob was turned, the function knob stayed at off. The oven does not
    heat then (user); the temperature is still read."""
    s = run(calibrated, name)
    assert s.knobs["oven_temp"]["state"] == "turned"
    assert s.oven_mode == "off"
    assert s.oven_on is False


def test_hand_in_the_knob_row_reads_no_level(calibrated):
    """2026-12-20 18:21:06-07: a hand covered hob_1 and hob_2 and reached for hob_3 (at 0). The edge of the hand
    was read as the painted line of hob_3: "9" twice in a row, so the history showed "hob_3 0 -> 9". A knob of the
    same row that is not seen means something is in front of the row: no level from that row."""
    s = run(calibrated, "f6_hand_on_hob3.jpg")
    assert s.knobs["hob_1"]["present"] is False
    assert "level" not in s.knobs["hob_3"]
    assert s.hob_level is None
    assert s.oven_mode == "off"  # the oven knobs of the other row are still read


def test_free_row_is_read(calibrated):
    """Same evening, 18:21:30, nobody in front: hob_3 at 5 (158 deg; the level itself depends on the learned table,
    the test uses the one from layout.toml)."""
    s = run(calibrated, "f6_hob3_level5.jpg")
    assert abs(s.knobs["hob_3"]["angle"] - 158) <= 4
    assert "level" in s.knobs["hob_3"]
    assert s.hob_level is not None


def test_arm_over_a_knob_is_covered(calibrated):
    """2026-12-20 15:56:46: an arm reaches across hob_1 to hob_2. Circle and edge pattern of hob_1 still passed
    (old check: present); the skin-coloured pixels on it show that it is covered."""
    s = run(calibrated, "f6_arm_over_hob1.jpg")
    assert s.knobs["hob_1"]["present"] is False
    assert s.knobs["hob_1"]["skin"] >= 0.002
    assert "level" not in s.knobs["hob_1"]
    assert s.knobs["oven_function"]["skin"] == 0  # free knobs: no skin pixel at all
    # hob_1 and hob_2 covered: then fewer than 5 knobs are seen and the whole panel counts as hidden
    assert {"knobs_covered", "stove_not_visible"} & set(s.issues)
    assert s.hob_level is None


@pytest.mark.parametrize("name", ["f4_off_color_marked.jpg", "f4_hob4_level5.jpg", "f5_off_daylight.jpg"])
def test_free_knobs_have_no_skin(calibrated, name):
    s = run(calibrated, name)
    assert all(k["skin"] < 0.002 for k in s.knobs.values())
    assert "knobs_covered" not in s.issues
