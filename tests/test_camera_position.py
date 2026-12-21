"""Camera moved? One background area at its place is enough; a dark picture cannot tell; single bad pictures do not
raise the alarm (2026-12-21: "camera moved" every time the light went off, and all day with two areas)."""

import numpy as np

from stovewatch import vision
from stovewatch.analyze import Thresholds, camera_position
from stovewatch.calibrate import References
from stovewatch.cli import CAMERA_MOVED_AFTER_S, confirm_moved
from stovewatch.layout import Calibration, Layout

W, H = 960, 540
AREAS = {"left": (100, 100, 228, 228), "right": (700, 100, 828, 228)}


def scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, size=(H // 8, W // 8, 3), dtype=np.uint8)
    return np.kron(small, np.ones((8, 8, 1), dtype=np.uint8))  # blocks: clear edges


def setup() -> tuple[Calibration, References]:
    frame = scene()
    lay = Layout(panel=(400, 300, 560, 360), lamps={}, oven_window=None, knobs=[], background=AREAS)
    refs = References(
        panels=[],
        knobs={},
        background={n: [vision.background_template(frame, r)] for n, r in AREAS.items()},
    )
    return Calibration(layout=lay, frame_size=(W, H)), refs


def test_same_picture_is_in_place():
    calib, refs = setup()
    assert camera_position(scene(), calib, refs, Thresholds(), "color")[0] == "in_place"


def test_one_area_spoilt_is_still_in_place():
    """e.g. daylight: one area is found at a wrong place, the other one sits where it belongs."""
    calib, refs = setup()
    frame = scene()
    x0, y0, x1, y1 = AREAS["right"]
    frame[y0 - 40 : y1 + 40, x0 - 40 : x1 + 40] = scene(7)[y0 - 40 : y1 + 40, x0 - 40 : x1 + 40]
    camera, info = camera_position(frame, calib, refs, Thresholds(), "color")
    assert info["areas"]["right"]["in_place"] is False
    assert camera == "in_place"


def test_whole_picture_shifted_is_moved():
    calib, refs = setup()
    frame = np.roll(scene(), (24, 24), axis=(0, 1))  # 24 px at 960 wide: ~96 px at 3840, far above the limit
    assert camera_position(frame, calib, refs, Thresholds(), "color")[0] == "moved"


def test_dark_picture_cannot_tell():
    calib, refs = setup()
    frame = (scene() // 20).astype(np.uint8)  # lights off: dim, but not black
    assert vision.lighting_mode(frame) == "dark"
    assert vision.structure(frame) >= Thresholds().no_picture_structure
    assert camera_position(frame, calib, refs, Thresholds(), "dark")[0] == "unknown"


def test_moved_is_reported_only_after_a_while():
    out = {"camera": "moved", "issues": ["camera_moved", "stove_not_visible"]}
    since = confirm_moved(out, None, 100.0)
    assert since == 100.0
    assert out == {"camera": "unknown", "issues": ["stove_not_visible"]}

    out = {"camera": "moved", "issues": ["camera_moved"]}
    since = confirm_moved(out, since, 100.0 + CAMERA_MOVED_AFTER_S)
    assert since == 100.0
    assert out == {"camera": "moved", "issues": ["camera_moved"]}


def test_a_check_in_place_or_in_the_dark_starts_over():
    for camera in ("in_place", "unknown", "no_picture"):
        out = {"camera": camera, "issues": []}
        assert confirm_moved(out, 100.0, 500.0) is None
        assert out["camera"] == camera
    out = {"camera": "moved", "issues": ["camera_moved"]}
    assert confirm_moved(out, None, 500.0) == 500.0
    assert out["camera"] == "unknown"
