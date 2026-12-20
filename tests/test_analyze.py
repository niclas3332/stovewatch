"""Regression tests on real frames from the kitchen camera.

The frames live in data/samples/ (not in git: private kitchen photos). Tests skip without them.
Expected values were checked by looking at each frame.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from stovewatch import vision
from stovewatch.analyze import analyze
from stovewatch.calibrate import calibrate, load_references
from stovewatch.layout import Knob, load_layout

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
REFERENCES = ["f3_off_color_dim.jpg", "f3_off_ir_light.jpg", "f3_off_ir_dark.jpg"]

pytestmark = pytest.mark.skipif(
    not all((SAMPLES / r).exists() for r in REFERENCES), reason="sample frames not available"
)

OFF = {
    "hob_1": "zero",
    "hob_2": "zero",
    "hob_3": "zero",
    "hob_4": "zero",
    "oven_function": "zero",
    "oven_temp": "zero",
}


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory):
    out = tmp_path_factory.mktemp("calibration")
    calib = calibrate(load_layout(ROOT / "config" / "layout.toml"), [SAMPLES / r for r in REFERENCES], out)
    return calib, load_references(calib, out)


def run(calibrated, name):
    frame = cv2.imread(str(SAMPLES / name))
    assert frame is not None, name
    calib, refs = calibrated
    return analyze(frame, calib, refs)


@pytest.mark.parametrize(
    ("name", "knobs"),
    [
        ("f3_off_color_dim.jpg", OFF),
        ("f3_off_color_light.jpg", OFF),
        ("f3_off_undercabinet.jpg", OFF),
    ],
)
def test_all_off_in_colour(calibrated, name, knobs):
    s = run(calibrated, name)
    assert s.stove_visible is True
    assert s.hob_on is False
    assert s.oven_on is False
    # a knob is zero when its line was read at 0, unknown when not (no line, too dark); never turned
    states = {k: v["state"] for k, v in s.knobs.items()}
    assert all(states[k] in (v, "unknown") for k, v in knobs.items()), states
    assert s.camera == "in_place"


@pytest.mark.parametrize(
    ("name", "turned"),
    [
        ("f3_hob4_on_color.jpg", {"hob_4"}),
        ("f3_hob3_hob4_on_color.jpg", {"hob_3", "hob_4"}),
        # only the under-cabinet light on: the panel template fails, the knob check must take over
        ("f3_hob3_hob4_on_undercabinet.jpg", {"hob_3", "hob_4"}),
    ],
)
def test_hob_on(calibrated, name, turned):
    s = run(calibrated, name)
    assert s.stove_visible is True
    assert s.hob_on is True
    assert s.lamps["hob"]["on"] is True
    assert s.oven_on is False
    # the hob lamp says "on"; a knob only counts as turned when its line was read there (no false "turned")
    assert {k for k, v in s.knobs.items() if v["state"] == "turned"} <= turned


@pytest.mark.parametrize(
    "name",
    ["f3_person_covers.jpg", "f3_person_overexposed.jpg", "f3_person_partly.jpg", "f3_corrupt_frame.jpg"],
)
def test_stove_hidden(calibrated, name):
    s = run(calibrated, name)
    assert s.stove_visible is False
    assert s.hob_on is None
    assert s.oven_on is None
    assert "stove_not_visible" in s.issues


@pytest.mark.parametrize(
    "name", ["f3_person_covers.jpg", "f3_person_overexposed.jpg", "f3_person_partly.jpg"]
)
def test_person_in_front_is_not_a_moved_camera(calibrated, name):
    s = run(calibrated, name)
    assert s.camera == "in_place"
    assert "stove_covered" in s.issues
    assert "camera_moved" not in s.issues


def test_lamp_counts_when_knobs_are_covered(calibrated):
    """Knobs hidden (here: painted over), hob lamp still visible: the lamp alone must report the hob on."""
    calib, refs = calibrated
    frame = cv2.imread(str(SAMPLES / "f3_hob4_on_color.jpg"))
    rng = np.random.default_rng(0)
    frame[1410:1600, 2850:3720] = rng.integers(20, 60, size=(190, 870, 3), dtype=np.uint8)
    s = analyze(frame, calib, refs)
    assert s.stove_visible is False
    assert s.hob_on is True
    assert s.oven_on is None


def test_person_passing_close_is_not_hob_on(calibrated):
    """2026-12-20 03:29: someone walks close past the camera, not detected as a person. hob_4 is hidden,
    hob_3 blurred and read as turned; all lamps off. Must not report the hob on."""
    calib_dir = ROOT / "config" / "calibration"
    if not (calib_dir / "calibration.json").exists():
        pytest.skip("live calibration not available")
    from stovewatch.cli import _load_calibration

    calib, refs = _load_calibration(calib_dir)
    s = analyze(cv2.imread(str(SAMPLES / "f3_person_passing_close.jpg")), calib, refs)
    assert s.knobs["hob_4"]["state"] == "unknown"
    assert (
        s.knobs["hob_3"]["state"] != "turned"
    )  # the misread that caused the false "hob on" (notch rule, removed)
    assert s.lamps["hob"]["on"] is False
    assert s.hob_on is False
    assert s.oven_on is False


def test_camera_moved(calibrated):
    """Frame from the earlier camera position: the stove is elsewhere in the picture."""
    for name in ["f2_on_color_light.jpg", "f2_on_color_dark.jpg", "f2_on_ir_dark.jpg"]:
        s = run(calibrated, name)
        assert s.stove_visible is False, name
        assert s.camera == "moved", name
        assert "camera_moved" in s.issues, name
        assert "stove_covered" not in s.issues, name


@pytest.mark.parametrize("name", ["f3_off_ir_light.jpg", "f3_off_ir_dark.jpg"])
def test_ir_mode_off(calibrated, name):
    s = run(calibrated, name)
    assert s.mode == "ir"
    assert s.stove_visible is True
    assert s.hob_on is False
    assert s.oven_on is False
    assert all(v["state"] == "unknown" for v in s.knobs.values())


def test_black_frame(calibrated):
    s = run(calibrated, "f3_off_color_black.jpg")
    assert s.mode == "dark"
    assert s.camera == "no_picture"
    assert s.hob_on is False
    assert s.oven_on is False


def test_skin_share_on_a_knob():
    """Grey panel and knob: no skin. A skin-coloured finger on the knob: clearly above the limit."""
    k = Knob(name="hob_1", kind="hob", cx=100, cy=100, r=30)
    frame = np.full((200, 200, 3), 120, np.uint8)
    cv2.circle(frame, (100, 100), 30, (200, 200, 200), -1)
    assert vision.skin_share(frame, k) == 0
    cv2.rectangle(frame, (70, 90), (110, 105), (110, 140, 200), -1)  # BGR: a finger
    assert vision.skin_share(frame, k) > vision.SKIN_MAX_SHARE
