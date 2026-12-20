"""Stove description (setup), its conversion to a layout, carrying knob names over, the SQLite store."""

import copy
from pathlib import Path

import numpy as np
import pytest

from stovewatch import stove
from stovewatch.layout import Calibration
from stovewatch.learn import import_learn_runs
from stovewatch.store import Store

ROOT = Path(__file__).resolve().parents[1]


def old_calib() -> Calibration:
    return Calibration.load(ROOT / "config" / "calibration" / "calibration.json")


def test_old_installation_becomes_a_setup_with_the_same_names_and_plates():
    calib = old_calib()
    setup = stove.from_calibration(calib)
    assert [k["name"] for k in setup["knobs"]] == [k.name for k in calib.layout.knobs]
    plates = {k["name"]: k["plate"] for k in setup["knobs"] if k["type"] == "plate"}
    assert plates == {
        "hob_1": "front_left",
        "hob_2": "back_left",
        "hob_3": "back_right",
        "hob_4": "front_right",
    }
    assert {lamp["name"]: lamp["shows"] for lamp in setup["lamps"]} == {"hob": "on", "oven": "heating"}
    # back to pixels: the same spots as before (rounding to 1/10000 of the picture: below one pixel)
    lay = stove.to_layout(setup, calib.frame_size, calib.layout.scales)
    for new, old in zip(lay.knobs, calib.layout.knobs, strict=True):
        assert abs(new.cx - old.cx) < 1 and abs(new.cy - old.cy) < 1 and abs(new.r - old.r) < 1
    assert lay.panel == calib.layout.panel


def marked_again(setup: dict) -> dict:
    """What the user marks in the setup page: same knobs, a few pixels off, in another order, without names."""
    new = copy.deepcopy(setup)
    for k in new["knobs"]:
        k["name"] = None
        k["plate"] = None
        k["center"] = [k["center"][0] + 0.002, k["center"][1] - 0.001]
    new["knobs"].reverse()
    for lamp in new["lamps"]:
        lamp["name"] = None
    return new


def test_knobs_marked_again_keep_their_names_tables_and_plates():
    old = stove.from_calibration(old_calib())
    new = marked_again(old)
    carried = stove.carry_names(new, old)
    checked = stove.check_setup(new)
    assert set(carried) == {"hob_1", "hob_2", "hob_3", "hob_4", "oven_temp", "oven_function"}
    by_name = {k["name"]: k for k in checked["knobs"]}
    assert by_name["hob_3"]["plate"] == "back_right"
    assert (
        abs(
            by_name["hob_3"]["center"][0] - next(k for k in old["knobs"] if k["name"] == "hob_3")["center"][0]
        )
        < 0.01
    )
    assert {lamp["name"] for lamp in checked["lamps"]} == {"hob", "oven"}


def test_a_new_knob_gets_a_free_name_and_far_marks_are_not_carried():
    old = stove.from_calibration(old_calib())
    new = marked_again(old)
    new["knobs"].append(
        {"type": "plate", "positions": ["0", "1", "2", "3"], "center": [0.1, 0.1], "r": 0.008}
    )
    new["knobs"][0]["center"] = [0.5, 0.5]  # moved far: a different knob
    carried = stove.carry_names(new, old)
    checked = stove.check_setup(new)
    names = [k["name"] for k in checked["knobs"]]
    assert len(set(names)) == len(names)
    assert len(carried) == 5
    assert "hob_5" in names


def test_other_positions_are_not_carried():
    old = stove.from_calibration(old_calib())
    new = marked_again(old)
    hob = next(k for k in new["knobs"] if k["type"] == "plate")
    hob["positions"] = ["0", "1", "2", "3", "4", "5", "6"]  # another stove with 6 levels
    carried = stove.carry_names(new, old)
    assert len(carried) == 5


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s: s.update(knobs=[]), "at least one knob"),
        (lambda s: s["knobs"][0].update(type="slider"), "type must be"),
        (lambda s: s["knobs"][0].update(positions=["0"]), "two different positions"),
        (lambda s: s["knobs"][0].update(center=[1.5, 0.2]), "between 0 and 1"),
        (lambda s: s["lamps"][0].update(shows="blinking"), "shows must be"),
        (lambda s: s.update(panel=[0.5, 0.5, 0.4, 0.6]), "right of"),
    ],
)
def test_wrong_setups_are_explained(change, message):
    setup = stove.from_calibration(old_calib())
    change(setup)
    with pytest.raises(ValueError, match=message):
        stove.check_setup(setup)


def test_lamp_always_on_is_no_signal_and_no_window_is_fine():
    setup = stove.from_calibration(old_calib())
    setup["lamps"][0]["shows"] = "always"
    setup["oven_window"] = None
    lay = stove.to_layout(stove.check_setup(setup), (1920, 1080))
    assert setup["lamps"][0]["name"] not in lay.lamps
    assert lay.oven_window is None


def test_unknown_knob_gets_an_even_table_until_learned():
    setup = stove.from_calibration(old_calib())
    lay = stove.to_layout(setup, (3840, 2160))
    table = lay.scales["hob_1"]
    assert table[0] == (0.0, "0") and table[-1] == (270.0, "9")


def test_background_areas_avoid_the_stove_and_spread_out():
    gray = np.zeros((1080, 1920), np.uint8)
    rng = np.random.default_rng(1)
    gray[:] = rng.integers(0, 255, gray.shape, dtype=np.uint8)  # structure everywhere
    avoid = (800, 400, 1200, 900)
    areas = stove.pick_background(gray, avoid)
    assert len(areas) == 4
    for x0, y0, x1, y1 in areas.values():
        assert x1 <= avoid[0] or x0 >= avoid[2] or y1 <= avoid[1] or y0 >= avoid[3]


def test_store_setups_samples_models(tmp_path):
    db = Store(tmp_path)
    first = db.add_setup({"v": 1}, None)
    second = db.add_setup({"v": 2}, "reference.jpg")
    assert db.active_setup()["id"] == second and first != second
    assert db.add_sample("knob:hob_1", "5", "learn", "learn/r/05_5/a.png") is not None
    assert db.add_sample("knob:hob_1", "5", "learn", "learn/r/05_5/a.png") is None  # same picture: once
    sid = db.add_sample("knob:hob_1", "6", "correction", "knobs/hob_1/b.png", light={"mode": "color"})
    assert db.counts() == {"knob:hob_1": {"5": 1, "6": 1}}
    db.exclude(sid)
    assert db.counts() == {"knob:hob_1": {"5": 1}}
    db.add_model("knob:hob_1", "dinov2s", "models/a.npz", 10, {"accuracy": 0.9}, active=True)
    db.add_model("knob:hob_1", "dinov2s", "models/b.npz", 12, {"accuracy": 0.95}, active=True)
    assert db.active_models()["knob:hob_1"]["path"] == "models/b.npz"
    assert Store(tmp_path).active_setup()["data"] == {"v": 2}  # survives reopening


def test_learning_runs_on_disk_become_samples_once(tmp_path):
    import json

    captures = tmp_path / "cap"
    run = captures / "learn" / "20261220-180123_hob_3"
    for step, label in ((0, "0"), (1, "1")):
        d = run / f"{step:02d}_{label}"
        d.mkdir(parents=True)
        for i in range(3):
            (d / f"180312_{i}.png").write_bytes(b"png")
    (run / "01_1" / "180250_0.png").write_bytes(b"png")  # taken before "back": not used
    (run / "run.json").write_text(
        json.dumps(
            {
                "knob": "hob_3",
                "positions": ["0", "1"],
                "angles": [1.0, 54.0],
                "light": [{"mode": "color", "panel": 49.6}, None],
            }
        )
    )
    db = Store(tmp_path / "state")
    assert import_learn_runs(db, captures) == 6
    assert import_learn_runs(db, captures) == 0
    samples = db.samples("knob:hob_3")
    assert {s["label"] for s in samples} == {"0", "1"}
    assert all("180250" not in s["image"] for s in samples)
    assert next(s for s in samples if s["label"] == "1")["angle"] == 54.0
