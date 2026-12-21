"""A moved camera: the stove is found again without a new setup (realign.py). Synthetic kitchen: structure in the
room, a panel with round knobs (each with a line), and a clock overlay of the camera that never moves."""

import math

import cv2
import numpy as np
import pytest

from stovewatch import stove
from stovewatch.analyze import analyze
from stovewatch.calibrate import load_references
from stovewatch.layout import Calibration
from stovewatch.realign import RealignError, find_move, realign, turn_template

W, H = 1920, 1080
KNOBS = [(1100, 640), (1220, 640), (1340, 640), (1460, 640)]
R = 34


def kitchen(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(30, 230, size=(H // 24, W // 24, 3), dtype=np.uint8)
    img = cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)  # tiles, cupboards: blocks with edges
    for _ in range(60):  # some round and slanted things too
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.circle(img, (x, y), int(rng.integers(8, 40)), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    # the stove: panel with fine structure and four knobs with a line (all at 0: line up)
    cv2.rectangle(img, (1000, 560), (1560, 720), (95, 100, 105), -1)
    noise = rng.integers(
        -25, 25, size=(160, 560, 1)
    )  # gray, like brushed steel (coloured noise looks like skin)
    img[560:720, 1000:1560] = np.clip(img[560:720, 1000:1560].astype(int) + noise, 0, 255).astype(np.uint8)
    for i, (x, y) in enumerate(KNOBS):
        cv2.circle(img, (x, y), R + 6, (40, 40, 40), -1)
        cv2.circle(img, (x, y), R, (215, 215, 215), -1)
        cv2.line(img, (x, y - 4), (x, y - R + 4), (30, 30, 30), 5)
        cv2.putText(img, str(i + 1), (x - 8, y - R - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
    cv2.circle(img, (1050, 600), 6, (20, 20, 200), -1)  # lamp (off: dark red)
    return img


def overlay(img: np.ndarray) -> np.ndarray:
    """The camera's clock: always at the same place of the picture."""
    out = img.copy()
    cv2.putText(
        out, "21/12/2026 20:29:07 MON", (1300, 1050), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3
    )
    return out


def moved(img: np.ndarray, turn: float, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    m = cv2.getRotationMatrix2D((W / 2, H / 2), -turn, 1.0)  # cv2: positive = anticlockwise
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REFLECT), m


SETUP = {
    "stove": [900 / W, 450 / H, 1660 / W, 900 / H],
    "panel": [1000 / W, 560 / H, 1560 / W, 720 / H],
    "knobs": [
        {"type": "plate", "positions": [str(n) for n in range(10)], "center": [x / W, y / H], "r": R / W}
        for x, y in KNOBS
    ],
    "lamps": [{"name": "hob", "pos": [1050 / W, 600 / H], "parts": ["hob"], "shows": "on"}],
    "oven_window": None,
}


@pytest.fixture
def setup_dir(tmp_path):
    frame = overlay(kitchen())
    calib, _, _ = stove.apply_setup(stove.check_setup(SETUP), frame, tmp_path, None, {})
    return calib, tmp_path


def test_moved_camera_is_found_again(setup_dir):
    calib, folder = setup_dir
    scene, m = moved(kitchen(), 3.0, -70, 45)
    frame = overlay(scene)
    old = {k.name: (k.cx, k.cy, k.mark_deg) for k in calib.layout.knobs}

    new, reference, report = realign(calib, folder, frame, folder)

    assert report["knobs_found"] == "4/4"
    assert abs(report["stove"]["turn"] - 3.0) < 0.5
    for k in new.layout.knobs:
        x, y, mark = old[k.name]
        want = m @ np.array([x, y, 1.0])
        assert math.dist((k.cx, k.cy), want) < 4, k.name
        assert abs((k.mark_deg - mark - 3.0 + 180) % 360 - 180) < 1, k.name
    assert (folder / reference).is_file()
    # the new calibration is the active one and the stove is in view again
    active = Calibration.load(folder / "calibration.json")
    s = analyze(frame, active, load_references(active, folder))
    assert s.stove_visible is True
    assert s.camera == "in_place"
    assert max(abs(v) for v in s.shift) <= 4
    assert all(v["state"] == "zero" for v in s.knobs.values())


def test_the_clock_overlay_does_not_count_as_the_room():
    """Only the overlay stays in place; the room moved: the move of the room is found, not "no move"."""
    ref = overlay(kitchen())
    scene, m = moved(kitchen(), 0.0, 90, -60)
    move = find_move(ref, overlay(scene))
    assert np.allclose(move.matrix[:, 2], m[:, 2], atol=3)


def test_another_scene_is_not_taken(setup_dir):
    calib, folder = setup_dir
    before = (folder / "calibration.json").read_text()
    with pytest.raises(RealignError):
        realign(calib, folder, overlay(kitchen(seed=7)), folder)
    assert (folder / "calibration.json").read_text() == before


def test_stove_covered_is_not_taken(setup_dir):
    """Camera moved and someone stands in front of the knobs: wait instead of guessing."""
    calib, folder = setup_dir
    scene, _ = moved(kitchen(), 2.0, -40, 30)
    cv2.rectangle(scene, (950, 520), (1600, 760), (60, 80, 120), -1)
    with pytest.raises(RealignError) as e:
        realign(calib, folder, overlay(scene), folder)
    assert e.value.code in ("not_found", "no_match", "no_features")


def test_turned_template_keeps_its_content():
    patch = np.zeros((40, 80), np.uint8)
    patch[18:22, :] = 255  # a horizontal bar

    class M:  # a 90° turn
        matrix = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
        scale = 1.0

    out = turn_template(patch, M)
    assert out.shape == (40, 80)
    assert out[:, 38:42].mean() > out[:, :10].mean()  # the bar is vertical now
