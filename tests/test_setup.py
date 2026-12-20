"""Setup page: still picture, dry run, applying a new setup (calibration swap, reload of the watch loop)."""

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from stovewatch import stove
from stovewatch.calibrate import load_references
from stovewatch.layout import Calibration
from stovewatch.learn import Learning, write_tables
from stovewatch.store import Store
from stovewatch.web import LiveState, create_app

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "f4_off_color_marked.jpg"
USER, PASSWORD = "admin", "pw"


def picture() -> np.ndarray:
    """A colour picture of the stove (sample if there, else coloured structure of the same size)."""
    if SAMPLE.exists():
        return cv2.imread(str(SAMPLE))
    rng = np.random.default_rng(3)
    return rng.integers(0, 255, (2160, 3840, 3), dtype=np.uint8)


@pytest.fixture
def app(tmp_path):
    calib = Calibration.load(ROOT / "config" / "calibration" / "calibration.json")
    calib_dir = tmp_path / "calibration"
    calib_dir.mkdir()
    calib.save(calib_dir / "calibration.json")
    state = tmp_path / "state"
    store = Store(state)
    store.add_setup(stove.from_calibration(calib), None)
    learning = Learning(calib, state, None, store=store)
    live = LiveState()
    live.update(frame=picture())
    client = TestClient(
        create_app(
            live,
            calib,
            USER,
            PASSWORD,
            state,
            tmp_path / "cap",
            None,
            learning=learning,
            store=store,
            calib_dir=calib_dir,
        )
    )
    assert client.post("/api/login", json={"username": USER, "password": PASSWORD}).status_code == 200
    return client, live, store, calib_dir, state, calib


def marked(client) -> dict:
    """What the page sends: the active setup, every knob moved a bit (as when marking again by hand)."""
    setup = copy.deepcopy(client.get("/api/setup").json()["setup"])
    for k in setup["knobs"]:
        k["center"] = [k["center"][0] + 0.001, k["center"][1]]
    return setup


def test_setup_needs_login(tmp_path):
    calib = Calibration.load(ROOT / "config" / "calibration" / "calibration.json")
    client = TestClient(create_app(LiveState(), calib, USER, PASSWORD, tmp_path / "s", tmp_path / "c", None))
    assert client.get("/api/setup").status_code == 401
    assert client.post("/api/setup/apply", json={}).status_code == 401


def test_picture_and_zoom(app):
    client, *_ = app
    info = client.post("/api/setup/picture").json()
    assert info["size"] == [picture().shape[1], picture().shape[0]]
    r = client.get("/api/setup/picture?w=800")
    assert r.headers["content-type"] == "image/jpeg"
    small = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert small.shape[1] == 800
    zoom = cv2.imdecode(
        np.frombuffer(client.get("/api/setup/picture?rect=0.7,0.6,0.98,0.75&w=3000").content, np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert zoom.shape[1] == round(0.28 * picture().shape[1])  # full resolution, not more
    assert client.get("/api/setup/picture?rect=0.5,0.5,0.4,0.6").status_code == 400


def test_no_camera_picture_yet(tmp_path):
    calib = Calibration.load(ROOT / "config" / "calibration" / "calibration.json")
    client = TestClient(create_app(LiveState(), calib, USER, PASSWORD, tmp_path / "s", tmp_path / "c", None))
    client.post("/api/login", json={"username": USER, "password": PASSWORD})
    assert client.post("/api/setup/picture").status_code == 409


def test_check_keeps_learned_knobs_and_names_new_ones(app):
    client, _, _, _, state, _ = app
    write_tables(
        state,
        {
            "hob_3": {
                "labels": [str(i) for i in range(10)],
                "angles": list(range(0, 300, 30)),
                "runs": [],
                "time": "x",
            }
        },
    )
    setup = marked(client)
    setup["knobs"].append(
        {"name": "hob_3", "type": "plate", "positions": ["0", "1", "2"], "center": [0.1, 0.1], "r": 0.01}
    )  # a name sent along does not count
    r = client.post("/api/setup/check", json={"setup": setup})
    assert r.status_code == 200, r.text
    knobs = {k["name"]: k for k in r.json()["knobs"]}
    assert knobs["hob_3"]["carried"] and knobs["hob_3"]["learned"]
    new = [k for k in r.json()["knobs"] if not k["carried"]]
    assert len(new) == 1 and new[0]["name"] == "hob_5"  # never a name a knob had before
    assert r.json()["dropped"] == []


def test_check_explains_errors(app):
    client, *_ = app
    setup = marked(client)
    setup["knobs"] = []
    r = client.post("/api/setup/check", json={"setup": setup})
    assert r.status_code == 400 and "knob" in r.json()["detail"]


def test_apply_swaps_calibration_and_asks_the_loop_to_reload(app):
    client, live, store, calib_dir, _, calib = app
    old_json = (calib_dir / "calibration.json").read_text()
    r = client.post("/api/setup/apply", json={"setup": marked(client)})
    assert r.status_code == 200, r.text
    assert live.reload.is_set()
    new = Calibration.load(calib_dir / "calibration.json")
    refs = load_references(new, calib_dir)  # every file it names is there
    assert len(refs.panels) == 1 and set(refs.knobs) == {k.name for k in new.layout.knobs}
    assert [k.name for k in new.layout.knobs] == [k.name for k in calib.layout.knobs]
    assert len(new.layout.background) >= 2
    backups = list(calib_dir.glob("calibration.json.bak-*"))
    assert len(backups) == 1 and backups[0].read_text() == old_json
    assert (calib_dir / r.json()["reference"]).exists()
    assert store.active_setup()["reference"] == r.json()["reference"]
    # the hob table of the old layout stays the default of every plate knob until it is learned
    assert (
        dict((lab, a) for a, lab in new.layout.scales["hob_1"])["5"]
        == dict((lab, a) for a, lab in calib.layout.scales["hob"])["5"]
    )


def test_failed_apply_keeps_the_old_calibration(app, monkeypatch):
    client, live, store, calib_dir, _, _ = app
    before = (calib_dir / "calibration.json").read_text()
    first = store.active_setup()["id"]

    def broken(*a, **kw):
        raise ValueError("cannot read the reference")

    monkeypatch.setattr(stove, "calibrate", broken)
    r = client.post("/api/setup/apply", json={"setup": marked(client)})
    assert r.status_code == 400 and "reference" in r.json()["detail"]
    assert (calib_dir / "calibration.json").read_text() == before
    assert not list(calib_dir.glob("setup-*")) and not live.reload.is_set()
    assert store.active_setup()["id"] == first


def test_dark_picture_is_refused(app):
    client, live, *_ = app
    live.update(frame=np.zeros((1080, 1920, 3), np.uint8))
    client.post("/api/setup/picture")
    r = client.post("/api/setup/apply", json={"setup": marked(client)})
    assert r.status_code == 400 and "dark" in r.json()["detail"]


def test_loop_side_reload(app):
    """What the watch loop does on reload: same calibration object, new layout, tracker and learning follow."""
    from stovewatch.cli import _load_calibration
    from stovewatch.layout import plates
    from stovewatch.tracker import Tracker

    client, _, _, calib_dir, state, calib = app
    setup = marked(client)
    setup["knobs"] = [k for k in setup["knobs"] if k["name"] != "hob_4"]  # this stove has only three plates
    assert client.post("/api/setup/apply", json={"setup": setup}).status_code == 200
    tracker = Tracker(state, list(plates(calib.layout)))
    learning = Learning(calib, state, None)
    new, _ = _load_calibration(calib_dir)
    stove.swap_in(calib, new)
    learning.relayout()
    tracker.relayout(list(plates(calib.layout)))
    assert tracker.hob_knobs == ("hob_1", "hob_2", "hob_3")
    assert "hob_4" not in tracker.state["hob"]["levels"]
    assert all(k.scale in calib.layout.scales for k in calib.layout.knobs)
    assert (
        json.loads((calib_dir / "calibration.json").read_text())["layout"]["knobs"][0]["name"]
        == "oven_function"
    )


def old_template_files(calib_dir: Path, calib: Calibration) -> None:
    """The template files the old calibration names (colour + two night references), as `calibrate` wrote them."""
    x0, y0, x1, y1 = calib.layout.panel
    rng = np.random.default_rng(5)
    for name in calib.templates:
        cv2.imwrite(str(calib_dir / name), rng.integers(0, 255, (y1 - y0, x1 - x0), dtype=np.uint8))
    for names in calib.background_templates.values():
        for name in names:
            cv2.imwrite(str(calib_dir / name), rng.integers(0, 255, (40, 40), dtype=np.uint8))


def test_apply_keeps_the_night_templates_when_the_panel_stays(app):
    client, _, _, calib_dir, _, calib = app
    old_template_files(calib_dir, calib)
    r = client.post("/api/setup/apply", json={"setup": marked(client)})
    assert r.status_code == 200, r.text
    assert r.json()["night"] == {"kept": len(calib.templates) - 1, "dropped": None}
    new = Calibration.load(calib_dir / "calibration.json")
    refs = load_references(new, calib_dir)  # the copies are in the new setup folder
    assert len(refs.panels) == len(calib.templates)
    assert all(t.startswith("setup-") for t in new.templates)
    for area, rect in new.layout.background.items():
        if calib.layout.background.get(area) == rect:  # area kept: its night templates too
            assert len(new.background_templates[area]) == len(calib.background_templates[area])


def test_apply_drops_the_night_templates_when_the_panel_moved(app):
    client, _, _, calib_dir, _, calib = app
    old_template_files(calib_dir, calib)
    setup = marked(client)
    setup["panel"] = [setup["panel"][0] + 0.01, *setup["panel"][1:]]  # ~38 px at 3840
    r = client.post("/api/setup/apply", json={"setup": setup})
    assert r.status_code == 200, r.text
    night = r.json()["night"]
    assert night["kept"] == 0 and "px away" in night["dropped"]
    assert len(Calibration.load(calib_dir / "calibration.json").templates) == 1


def test_night_templates_need_the_same_picture_size(tmp_path):
    old = Calibration.load(ROOT / "config" / "calibration" / "calibration.json")
    new = copy.deepcopy(old)
    new.frame_size, new.templates = (1920, 1080), ["setup-x/panel_0.png"]
    out = stove.carry_night_templates(old, new, tmp_path, tmp_path, "setup-x")
    assert out["kept"] == 0 and "picture size" in out["dropped"]
    assert new.templates == ["setup-x/panel_0.png"]
