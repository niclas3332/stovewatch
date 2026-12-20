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
    """The new calibration goes into the state dir (always writable; the configured folder may be read-only, as in
    the container) and is the active one from then on; the configured one stays as it was."""
    client, live, store, calib_dir, state, calib = app
    old_json = (calib_dir / "calibration.json").read_text()
    r = client.post("/api/setup/apply", json={"setup": marked(client)})
    assert r.status_code == 200, r.text
    assert live.reload.is_set()
    out = stove.setup_calibration_dir(state)
    assert stove.calibration_dir(calib_dir, state) == out
    assert (calib_dir / "calibration.json").read_text() == old_json
    new = Calibration.load(out / "calibration.json")
    refs = load_references(new, out)  # every file it names is there
    assert len(refs.panels) == 1 and set(refs.knobs) == {k.name for k in new.layout.knobs}
    assert [k.name for k in new.layout.knobs] == [k.name for k in calib.layout.knobs]
    assert len(new.layout.background) >= 2
    assert (out / r.json()["reference"]).exists()
    assert store.active_setup()["reference"] == r.json()["reference"]
    # applying again keeps the previous one as a backup
    first_json = (out / "calibration.json").read_text()
    assert client.post("/api/setup/apply", json={"setup": marked(client)}).status_code == 200
    backups = list(out.glob("calibration.json.bak-*"))
    assert len(backups) == 1 and backups[0].read_text() == first_json
    # the hob table of the old layout stays the default of every plate knob until it is learned
    assert (
        dict((lab, a) for a, lab in new.layout.scales["hob_1"])["5"]
        == dict((lab, a) for a, lab in calib.layout.scales["hob"])["5"]
    )


def test_failed_apply_keeps_the_old_calibration(app, monkeypatch):
    client, live, store, calib_dir, state, _ = app
    before = (calib_dir / "calibration.json").read_text()
    first = store.active_setup()["id"]

    def broken(*a, **kw):
        raise ValueError("cannot read the reference")

    monkeypatch.setattr(stove, "calibrate", broken)
    r = client.post("/api/setup/apply", json={"setup": marked(client)})
    assert r.status_code == 400 and "reference" in r.json()["detail"]
    assert (calib_dir / "calibration.json").read_text() == before
    out = stove.setup_calibration_dir(state)
    assert (
        not list(out.glob("setup-*")) and not (out / "calibration.json").exists() and not live.reload.is_set()
    )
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
    new, _ = _load_calibration(stove.calibration_dir(calib_dir, state))
    stove.swap_in(calib, new)
    learning.relayout()
    tracker.relayout(list(plates(calib.layout)))
    assert tracker.hob_knobs == ("hob_1", "hob_2", "hob_3")
    assert "hob_4" not in tracker.state["hob"]["levels"]
    assert all(k.scale in calib.layout.scales for k in calib.layout.knobs)
    assert (
        json.loads((stove.setup_calibration_dir(state) / "calibration.json").read_text())["layout"]["knobs"][
            0
        ]["name"]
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
    client, _, _, calib_dir, state, calib = app
    old_template_files(calib_dir, calib)
    r = client.post("/api/setup/apply", json={"setup": marked(client)})
    assert r.status_code == 200, r.text
    assert r.json()["night"] == {"kept": len(calib.templates) - 1, "dropped": None}
    out = stove.setup_calibration_dir(state)
    new = Calibration.load(out / "calibration.json")
    refs = load_references(new, out)  # the copies are in the new setup folder
    assert len(refs.panels) == len(calib.templates)
    assert all(t.startswith("setup-") for t in new.templates)
    for area, rect in new.layout.background.items():
        if calib.layout.background.get(area) == rect:  # area kept: its night templates too
            assert len(new.background_templates[area]) == len(calib.background_templates[area])


def test_apply_drops_the_night_templates_when_the_panel_moved(app):
    client, _, _, calib_dir, state, calib = app
    old_template_files(calib_dir, calib)
    setup = marked(client)
    setup["panel"] = [setup["panel"][0] + 0.01, *setup["panel"][1:]]  # ~38 px at 3840
    r = client.post("/api/setup/apply", json={"setup": setup})
    assert r.status_code == 200, r.text
    night = r.json()["night"]
    assert night["kept"] == 0 and "px away" in night["dropped"]
    assert len(Calibration.load(stove.setup_calibration_dir(state) / "calibration.json").templates) == 1


def test_night_templates_need_the_same_picture_size(tmp_path):
    old = Calibration.load(ROOT / "config" / "calibration" / "calibration.json")
    new = copy.deepcopy(old)
    new.frame_size, new.templates = (1920, 1080), ["setup-x/panel_0.png"]
    out = stove.carry_night_templates(old, new, tmp_path, tmp_path, "setup-x")
    assert out["kept"] == 0 and "picture size" in out["dropped"]
    assert new.templates == ["setup-x/panel_0.png"]


def test_new_installation_without_calibration_is_set_up_from_the_web(tmp_path, app):
    """No calibration.json yet (new user): the web UI starts with an empty setup, marking + apply writes the first
    calibration and asks the watch loop to load it."""
    marked_setup = marked(app[0])  # a valid setup to mark (positions of the sample stove)
    calib = stove.placeholder_calibration()
    calib_dir = tmp_path / "new" / "calibration"
    calib_dir.mkdir(parents=True)
    state = tmp_path / "new" / "state"
    store = Store(state)
    live = LiveState()
    frame = picture()
    calib.frame_size = (frame.shape[1], frame.shape[0])  # the watch loop sets it from the first picture
    live.update(out={"setup_needed": True, "camera_offline": False}, frame=frame)
    learning = Learning(calib, state, None, store=store)
    client = TestClient(
        create_app(
            live,
            calib,
            USER,
            PASSWORD,
            state,
            tmp_path / "cap2",
            None,
            learning=learning,
            store=store,
            calib_dir=calib_dir,
        )
    )
    assert client.post("/api/login", json={"username": USER, "password": PASSWORD}).status_code == 200
    assert client.get("/api/status").json()["setup_needed"] is True
    state_now = client.get("/api/setup").json()
    assert state_now["setup"]["knobs"] == [] and state_now["can_apply"]
    assert client.get("/api/setup/picture").status_code == 200
    r = client.post("/api/setup/apply", json={"setup": marked_setup})
    assert r.status_code == 200, r.text
    out = stove.setup_calibration_dir(state)
    assert (out / "calibration.json").exists() and live.reload.is_set()
    assert store.active_setup() is not None
    new = Calibration.load(out / "calibration.json")
    assert len(new.layout.knobs) == len(marked_setup["knobs"])
    load_references(new, out)  # the watch loop can load it


def test_watch_starts_in_setup_mode_and_loads_the_first_setup(tmp_path, app, monkeypatch):
    """`watch` without calibration.json: keeps the picture fresh, after "apply" it loads the setup and checks."""
    from stovewatch import cli

    marked_setup = marked(app[0])
    for k in ("MQTT_HOST", "ONVIF_USER", "IP_ADDR", "USERNAME_CAM", "PASSWORD_CAM"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / "w" / ".env"
    env.parent.mkdir()
    env.write_text("USERNAME_CAM=admin\nPASSWORD_CAM=pw\nIP_ADDR=192.0.2.9\n")
    calib_dir = tmp_path / "w" / "calibration"
    calib_dir.mkdir()
    apps: list = []
    monkeypatch.setattr(cli, "start_web", lambda a, port: apps.append(a))
    calls = {"n": 0}
    outs: list = []

    def grab(cam):
        calls["n"] += 1
        if calls["n"] == 2:  # the user marks the stove and applies, while the loop is in setup mode
            client = TestClient(apps[0])
            assert client.post("/api/login", json={"username": "admin", "password": "pw"}).status_code == 200
            assert client.get("/api/status").json()["setup_needed"] is True
            assert client.post("/api/setup/apply", json={"setup": marked_setup}).status_code == 200
        if calls["n"] == 4:
            status = TestClient(apps[0])
            status.post("/api/login", json={"username": "admin", "password": "pw"})
            outs.append(status.get("/api/status").json())
            raise KeyboardInterrupt
        return picture()

    monkeypatch.setattr(cli, "grab_frame", grab)
    with pytest.raises(KeyboardInterrupt):
        cli.main(
            [
                "--env",
                str(env),
                "--calibration",
                str(calib_dir),
                "--captures",
                str(tmp_path / "w" / "cap"),
                "--no-person",
                "watch",
                "--state",
                str(tmp_path / "w" / "state"),
                "--interval",
                "0.01",
                "--no-mqtt",
                "--no-ml",
            ]
        )
    assert (stove.setup_calibration_dir(tmp_path / "w" / "state") / "calibration.json").exists()
    last = outs[-1]
    assert "setup_needed" not in last and "hob" in last  # a normal check ran with the new setup


def test_stove_area_is_offered_for_old_setups_and_needed_to_apply(app):
    client, _, store, _, state, calib = app
    old = stove.from_calibration(calib)
    old.pop("stove")  # a setup saved before the stove area existed
    store.add_setup(old, None)
    offered = client.get("/api/setup").json()["setup"]["stove"]
    assert offered == stove.stove_rel(calib.layout, calib.frame_size)
    setup = marked(client)
    setup.pop("stove")
    r = client.post("/api/setup/check", json={"setup": setup})
    assert r.status_code == 400 and "stove area" in r.json()["detail"]
    setup = marked(client)
    assert client.post("/api/setup/apply", json={"setup": setup}).status_code == 200
    new = Calibration.load(stove.setup_calibration_dir(state) / "calibration.json")
    w, h = new.frame_size
    assert new.layout.stove == tuple(round(v * s) for v, s in zip(setup["stove"], (w, h, w, h), strict=True))


def test_errors_come_with_code_and_params(app):
    """400/409 answers of the setup page carry code + params next to the English detail."""
    client, live, *_ = app
    setup = marked(client)
    setup["panel"] = [0.01, 0.01, 0.02, 0.02]
    r = client.post("/api/setup/check", json={"setup": setup})
    assert r.status_code == 400
    assert r.json()["code"] == "panel_outside" and "stove area" in r.json()["detail"]
    with live.lock:
        live.frame = None
    r = client.post("/api/setup/picture")
    assert r.status_code == 409 and r.json()["code"] == "no_camera_picture"


def test_setup_state_names_the_active_setup(app):
    client, _, store, *_ = app
    assert client.get("/api/setup").json()["setup_id"] == store.active_setup()["id"]


def test_new_installation_offers_an_empty_setup(tmp_path):
    calib = stove.placeholder_calibration()
    state = tmp_path / "state"
    store = Store(state)
    client = TestClient(
        create_app(
            LiveState(),
            calib,
            USER,
            PASSWORD,
            state,
            tmp_path / "cap",
            None,
            learning=Learning(calib, state, None, store=store),
            store=store,
            calib_dir=tmp_path / "c",
        )
    )
    assert client.post("/api/login", json={"username": USER, "password": PASSWORD}).status_code == 200
    s = client.get("/api/setup").json()
    assert s["setup_id"] is None and s["setup"]["stove"] is None and s["setup"]["panel"] is None
    assert s["picture"] is None


def test_read_only_calibration_folder_still_applies_and_errors_are_readable(app, monkeypatch):
    """The configured calibration folder is read-only in the container: apply works anyway (state dir). If the target
    cannot be written, the answer is a readable error with a code, never a bare "Internal Server Error"."""
    client, _, _, calib_dir, _, _ = app
    calib_dir.chmod(0o555)
    try:
        assert client.post("/api/setup/apply", json={"setup": marked(client)}).status_code == 200
    finally:
        calib_dir.chmod(0o755)

    def no_disk(*a, **kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "mkdir", no_disk)
    r = client.post("/api/setup/apply", json={"setup": marked(client)})
    assert r.status_code == 500 and r.json()["code"] == "not_writable" and "No space" in r.json()["detail"]


def test_unexpected_errors_are_json(app, monkeypatch):
    client, *_ = app

    def boom(*a, **kw):
        raise RuntimeError("something broke")

    setup = marked(client)
    monkeypatch.setattr(stove, "apply_setup", boom)
    r = TestClient(client.app, raise_server_exceptions=False)
    r.cookies = client.cookies
    res = r.post("/api/setup/apply", json={"setup": setup})
    assert (
        res.status_code == 500
        and res.json()["code"] == "internal"
        and "something broke" in res.json()["detail"]
    )
