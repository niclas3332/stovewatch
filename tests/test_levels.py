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
