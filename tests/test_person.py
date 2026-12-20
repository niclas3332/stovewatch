"""Person detection on the sample frames. Skipped without the model file or the samples."""

from pathlib import Path

import cv2
import pytest

from stovewatch.analyze import analyze
from stovewatch.calibrate import calibrate, load_references
from stovewatch.layout import load_layout
from stovewatch.person import DEFAULT_MODEL, Person, PersonDetector

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
MODEL = ROOT / DEFAULT_MODEL

needs_samples = pytest.mark.skipif(not SAMPLES.exists(), reason="sample frames missing (data/samples)")
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="person model missing (models/)")


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory):
    out = tmp_path_factory.mktemp("calib")
    refs = [SAMPLES / n for n in ("f3_off_color_dim.jpg", "f3_off_ir_light.jpg", "f3_off_ir_dark.jpg")]
    calib = calibrate(load_layout(ROOT / "config" / "layout.toml"), refs, out)
    return calib, load_references(calib, out)


@pytest.fixture(scope="module")
def detector():
    return PersonDetector(MODEL)


@needs_samples
@needs_model
@pytest.mark.parametrize(
    "name, expected",
    [
        ("f3_person_covers.jpg", True),
        ("f3_person_overexposed.jpg", True),
        ("f3_person_partly.jpg", True),
        ("f3_person_at_door.jpg", True),
        ("f3_off_color_dim.jpg", False),
        ("f3_off_color_light.jpg", False),
        ("f3_off_undercabinet.jpg", False),
        ("f3_hob3_hob4_on_color.jpg", False),
        ("f3_off_ir_light.jpg", False),
    ],
)
def test_person_detected(detector, name, expected):
    assert bool(detector.detect(cv2.imread(str(SAMPLES / name)))) is expected


@needs_samples
@needs_model
def test_person_at_door_does_not_block_knobs(calibrated, detector):
    """Person in the picture, but away from the stove: knobs are still read."""
    calib, refs = calibrated
    frame = cv2.imread(str(SAMPLES / "f3_person_at_door.jpg"))
    s = analyze(frame, calib, refs, people=detector.detect(frame))
    assert s.person is True
    assert s.stove_visible is True
    assert "person_in_front" not in s.issues
    lines = {k.name for k in calib.layout.knobs if k.mark_deg is not None}  # knobs with a line to read
    assert all(v["state"] != "unknown" for name, v in s.knobs.items() if name in lines)


@needs_samples
def test_knobs_behind_person_are_not_read_but_lamp_counts(calibrated):
    """Person box over the hob knobs: those knobs are unknown, the hob lamp still reports the hob on."""
    calib, refs = calibrated
    frame = cv2.imread(str(SAMPLES / "f3_hob4_on_color.jpg"))
    s = analyze(frame, calib, refs, people=[Person(box=(3300, 0, 3840, 2160), score=0.9)])
    assert {k: v["state"] for k, v in s.knobs.items() if k.startswith("hob")} == dict.fromkeys(
        ["hob_1", "hob_2", "hob_3", "hob_4"], "unknown"
    )
    assert s.knobs["oven_function"]["state"] == "zero"
    assert "person_in_front" in s.issues
    assert s.hob_on is True


@needs_samples
@needs_model
def test_lamp_behind_person_is_unknown_not_off(calibrated, detector):
    """Person crouching in front of the oven, head over the hob lamp: an unlit lamp there proves nothing."""
    calib, refs = calibrated
    frame = cv2.imread(str(SAMPLES / "f3_person_crouching_oven.jpg"))
    s = analyze(frame, calib, refs, people=detector.detect(frame))
    assert s.camera == "in_place"
    assert s.person is True
    assert s.lamps["hob"]["on"] is None
    assert s.hob_on is None
    assert s.oven_on is None
