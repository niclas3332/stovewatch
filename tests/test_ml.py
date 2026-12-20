"""ML: heads trained on (synthetic) knob pictures with a small stand-in backbone, reliability per light, reading
in the watch loop only on change, decision logic, corrections, the confirming frame, training in the background."""

import json
import sys
import threading

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from stovewatch import ml
from stovewatch.analyze import Status, Thresholds, use_ml
from stovewatch.layout import Calibration, Knob, Lamp, Layout
from stovewatch.learn import knob_crop
from stovewatch.store import Store
from stovewatch.tracker import Tracker
from stovewatch.web import LiveState, confirm_picture, corrections_from_frame, create_app, fix_knobs

USER, PASSWORD = "cam", "pw"
POSITIONS = ["0", "1", "2", "3", "4"]
ANGLES = [0.0, 60.0, 120.0, 180.0, 240.0]
KNOB = Knob(
    "hob_1",
    "hob",
    100,
    100,
    20,
    mark_deg=0.0,
    scale="t",
    type="plate",
    positions=POSITIONS,
    plate="front_left",
)


class FakeBackbone:
    """Grey picture at 16x16 as "grid" features, mean colour as "cls"."""

    name = "fake"
    split = 256

    def __init__(self):
        self.calls = 0

    def ready(self):
        return True

    def ensure(self):
        return None

    def embed(self, crops):
        self.calls += len(crops)
        out = []
        for c in crops:
            g = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (16, 16), interpolation=cv2.INTER_AREA)
            out.append(np.concatenate([g.reshape(-1) / 255.0, c.reshape(-1, 3).mean(0) / 255.0]))
        return np.array(out, np.float32)


def layout() -> Layout:
    return Layout(
        panel=(40, 40, 260, 160),
        lamps={"hob": Lamp((200, 60), ["hob"])},
        oven_window=None,
        knobs=[KNOB],
        scales={"t": list(zip(ANGLES, POSITIONS, strict=True))},
    )


def frame_at(angle: float, seed: int = 0) -> np.ndarray:
    """A grey panel with one knob whose line points `angle` degrees clockwise from up."""
    rng = np.random.default_rng(seed)
    f = np.full((200, 300, 3), 120, np.uint8)
    cv2.circle(f, (100, 100), 20, (60, 60, 60), -1)
    t = np.radians(angle)
    tip = (round(100 + 17 * np.sin(t)), round(100 - 17 * np.cos(t)))
    cv2.line(f, (100, 100), tip, (240, 240, 240), 3)
    noise = rng.normal(0, 3, f.shape)
    return np.clip(f + noise, 0, 255).astype(np.uint8)


MEDIUM = {"mode": "color", "panel": 50.0, "text": "medium", "ir": None}


@pytest.fixture
def trained(tmp_path):
    """15 learning pictures (3 per position, medium light) and a trained, active knob model."""
    captures, state = tmp_path / "captures", tmp_path / "state"
    store = Store(state)
    d = captures / "learn" / "20261220-120000_hob_1"
    d.mkdir(parents=True)
    for i, (a, p) in enumerate(zip(ANGLES, POSITIONS, strict=True)):
        for n in range(3):
            path = d / f"{i:02d}_{p}_{n}.png"
            cv2.imwrite(str(path), knob_crop(frame_at(a + n - 1, seed=10 * i + n), KNOB, (0, 0)))
            store.add_sample(
                "knob:hob_1",
                p,
                "learn",
                str(path.relative_to(captures)),
                light=MEDIUM,
                run=d.name,
                angle=a + n - 1,
            )
    backbone = FakeBackbone()
    feats = ml.Features(backbone, ml.FeatureCache(state / "ml" / "features.db"), captures)
    report = ml.train_element(store, layout(), "knob:hob_1", feats, state)
    return store, state, captures, backbone, report


def test_numpy_heads_match_sklearn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 5))
    for y in (np.repeat(["a", "b", "c"], 20), np.repeat(["off", "on"], 30)):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(
            x + (y == y[0])[:, None], y
        )
        assert np.allclose(ml.softmax(ml.Linear.of(pipe)(x)), pipe.predict_proba(x), atol=1e-5)


def test_trained_knob_reads_its_positions(trained):
    store, state, _, backbone, report = trained
    assert report["active"] is True and report["reason"] == "first model"
    m = report["metrics"]
    assert m["optimistic"] is True  # one learning run: test pictures are near copies
    assert m["accuracy"] >= 0.9
    assert m["buckets"]["medium"]["reliable"] is True
    reader = ml.Reader(store, state, backbone)
    clear = {"hob_1": {"state": "zero", "present": True}}
    for a, p in zip(ANGLES, POSITIONS, strict=True):
        reader.memo.clear()
        out = reader.read(frame_at(a, seed=99), layout(), clear, "color", (0, 0), 50.0)
        assert out["knobs"]["hob_1"]["level"] == p
        assert out["knobs"]["hob_1"]["reliable"] is True


def test_light_without_test_pictures_is_not_reliable(trained):
    store, state, _, backbone, _ = trained
    reader = ml.Reader(store, state, backbone)
    out = reader.read(frame_at(120), layout(), {"hob_1": {"state": "turned"}}, "color", (0, 0), 90.0)
    assert out["knobs"]["hob_1"]["light"] == "bright"
    assert out["knobs"]["hob_1"]["reliable"] is False  # trained and tested in medium light only
    assert reader.read(frame_at(120), layout(), {"hob_1": {"state": "turned"}}, "ir", (0, 0), 90.0) == {}


def test_knob_is_embedded_again_only_when_it_changed(trained):
    store, state, _, backbone, _ = trained
    reader = ml.Reader(store, state, backbone)
    knobs = {"hob_1": {"state": "turned", "present": True}}
    before = backbone.calls
    reader.read(frame_at(120, seed=1), layout(), knobs, "color", (0, 0), 50.0)
    out = reader.read(frame_at(120, seed=2), layout(), knobs, "color", (0, 0), 50.0)  # noise only
    assert backbone.calls - before == 1
    assert out["knobs"]["hob_1"]["fresh"] is False
    out = reader.read(frame_at(240), layout(), knobs, "color", (0, 0), 50.0)  # turned
    assert backbone.calls - before == 2
    assert out["knobs"]["hob_1"]["level"] == "4"


@pytest.mark.parametrize(
    "info",
    [
        {"state": "unknown", "present": False},  # covered
        {"state": "turned", "present": True, "person": True},
        {"state": "turned", "present": True, "row_covered": True},  # hand on the neighbour
    ],
)
def test_unclear_knobs_are_not_read(trained, info):
    store, state, _, backbone, _ = trained
    reader = ml.Reader(store, state, backbone)
    out = reader.read(frame_at(120), layout(), {"hob_1": info}, "color", (0, 0), 50.0)
    assert "hob_1" not in out.get("knobs", {})


def test_too_few_pictures_train_nothing(tmp_path):
    store = Store(tmp_path / "state")
    store.add_sample("knob:hob_1", "0", "learn", "a.png")
    feats = ml.Features(FakeBackbone(), ml.FeatureCache(tmp_path / "f.db"), tmp_path)
    report = ml.train_element(store, layout(), "knob:hob_1", feats, tmp_path / "state")
    assert "too few" in report["skipped"]
    assert (
        ml.train_element(store, layout(), "knob:gone", feats, tmp_path)["skipped"] == "not part of this setup"
    )
    assert ml.needs_training(store, layout()) == []


def test_new_pictures_make_the_model_stale(trained):
    store, _, _, _, _ = trained
    assert ml.needs_training(store, layout()) == []
    store.set_correction("knob:hob_1", "2", "corrections/x.png")
    assert ml.needs_training(store, layout()) == ["knob:hob_1"]


def test_guard_keeps_the_better_model():
    old = {"metrics": {"accuracy": 0.98, "classes": POSITIONS}}
    assert ml.better({"accuracy": 0.97}, old, POSITIONS)[0] is True  # within the tolerance
    ok, reason = ml.better({"accuracy": 0.9}, old, POSITIONS)
    assert ok is False and "worse" in reason
    assert ml.better({"accuracy": 0.5}, old, ["0", "1"])[0] is True  # positions changed: old one does not fit
    assert ml.better({"accuracy": 0.5}, None, POSITIONS) == (True, "first model")


def test_folds_by_run_when_there_are_enough():
    samples = [{"label": str(i % 2), "run": f"r{i % 3}", "source": "learn"} for i in range(9)]
    test, optimistic = ml.folds(samples)
    assert optimistic is False and len(test) == 3
    for fold in test:
        assert len({samples[i]["run"] for i in fold}) == 1


def test_reliability_needs_enough_pictures_and_accuracy():
    rows = [{"label": "1", "pred": "1", "conf": 0.9, "light": "medium"}] * 12
    rows += [{"label": "1", "pred": "2", "conf": 0.4, "light": "medium"}]
    rows += [{"label": "1", "pred": "1", "conf": 0.9, "light": "dark"}] * 3
    m = ml.score(rows, ["0", "1", "2"], False)
    assert m["buckets"]["medium"]["reliable"] is True
    assert m["buckets"]["medium"]["threshold"] == 0.9  # the wrong one had lower confidence
    assert m["buckets"]["dark"]["reliable"] is False  # three pictures say nothing


def test_head_file_round_trip(trained):
    store, state, _, _, _ = trained
    model = store.active_models()["knob:hob_1"]
    head = ml.Head.load(state / model["path"])
    assert head.classes == POSITIONS and head.reg is not None and head.metrics["accuracy"] >= 0.9


# -- decision ------------------------------------------------------------------------------------------------


def knob(**kw):
    return {"state": "turned", "present": True, "level": "2"} | kw


def test_reliable_model_reading_wins():
    knobs = {"hob_1": knob()}
    found = {"knobs": {"hob_1": {"level": "0", "reliable": True, "confidence": 0.99}}}
    use_ml(layout(), knobs, {}, {}, found, 50.0, Thresholds())
    k = knobs["hob_1"]
    assert (k["level"], k["level_by"], k["line_level"]) == ("0", "ml", "2")
    assert (k["state"], k["notch_state"]) == ("zero", "turned")


def test_unreliable_model_leaves_the_line_reading():
    knobs = {"hob_1": knob()}
    use_ml(
        layout(), knobs, {}, {}, {"knobs": {"hob_1": {"level": "4", "reliable": False}}}, 50.0, Thresholds()
    )
    assert (knobs["hob_1"]["level"], knobs["hob_1"]["level_by"]) == ("2", "line")
    assert knobs["hob_1"]["ml"]["level"] == "4"


def test_too_dark_for_the_line_reading():
    knobs = {"hob_1": knob()}
    use_ml(layout(), knobs, {}, {}, {}, 20.0, Thresholds())
    assert (
        "level" not in knobs["hob_1"] and knobs["hob_1"]["line_level"] == "2" and knobs["hob_1"]["too_dark"]
    )
    knobs = {"hob_1": knob()}
    use_ml(
        layout(), knobs, {}, {}, {"knobs": {"hob_1": {"level": "3", "reliable": True}}}, 20.0, Thresholds()
    )
    assert knobs["hob_1"]["level"] == "3"  # a model tested in this darkness may still read it


def test_covered_model_and_lamp_model():
    knobs = {"hob_1": knob()}
    lamps = {"hob": {"on": False}}
    found = {
        "knobs": {"hob_1": {"level": "2", "reliable": True, "covered": {"label": "yes", "reliable": True}}},
        "lamps": {"hob": {"label": "on", "reliable": True}},
    }
    use_ml(layout(), knobs, lamps, {}, found, 50.0, Thresholds())
    assert knobs["hob_1"]["state"] == "unknown" and "level" not in knobs["hob_1"]
    assert lamps["hob"] == {"on": True, "classic": False, "ml": found["lamps"]["hob"]}


# -- confirming frame, corrections ---------------------------------------------------------------------------


def test_events_name_the_frame_of_the_confirming_check(tmp_path):
    tr = Tracker(None, ["hob_1"])

    def st(t, on):
        return Status(
            time=t, mode="color", stove_visible=True, panel_score=1, shift=(0, 0), hob_on=on, oven_on=False
        )

    tr.update(st("2026-12-20T10:00:00+01:00", False))
    assert tr.update(st("2026-12-20T10:00:01+01:00", True), frame="20261220/20261220-100001.jpg")[1] == []
    _, events = tr.update(st("2026-12-20T10:00:03+01:00", True), frame="20261220/20261220-100003.jpg")
    assert events[0]["time"] == "2026-12-20T10:00:01+01:00"  # first sighting
    assert events[0]["frame"] == "20261220/20261220-100003.jpg"  # the picture that confirmed it


def test_history_picture_is_the_confirming_frame(tmp_path):
    (tmp_path / "20261220").mkdir()
    cv2.imwrite(str(tmp_path / "20261220" / "20261220-100003.jpg"), np.zeros((8, 8, 3), np.uint8))
    events = [
        {"time": "2026-12-20T10:00:01+01:00", "event": "hob_on", "frame": "20261220/20261220-100003.jpg"}
    ]
    pic = confirm_picture([], events, tmp_path)
    assert (pic["file"], pic["confirm"]) == ("20261220-100003.jpg", True)
    assert confirm_picture([], [{"time": "x", "event": "hob_on"}], tmp_path) is None  # older events


def saved_check(captures, stamp, angle, knobs):
    day = captures / stamp[:8]
    day.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(day / f"{stamp}.jpg"), frame_at(angle), [cv2.IMWRITE_JPEG_QUALITY, 95])
    row = {
        "stamp": stamp,
        "full_frame": True,
        "mode": "color",
        "shift": [0, 0],
        "knobs": knobs,
        "light": 50.0,
    }
    with (day / "log.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return f"{stamp[:8]}/{stamp}.jpg"


def test_corrected_moment_becomes_training_pictures(tmp_path):
    store, captures = Store(tmp_path / "state"), tmp_path / "captures"
    rel = saved_check(captures, "20261220-100003", 180, {"hob_1": {"state": "turned", "present": True}})
    wanted = fix_knobs(layout(), {"levels": {"front_left": "3"}}, {"hob_1": "front_left"})
    assert wanted == {"hob_1": "3"}
    out = corrections_from_frame(store, captures, layout(), rel, wanted, None)
    assert out["added"] == ["hob_1"]
    (s,) = store.samples("knob:hob_1")
    assert (s["label"], s["source"], s["frame"], s["light"]["text"]) == ("3", "correction", rel, "medium")
    assert (captures / s["image"]).is_file()
    # labelled again: the new label counts; correction removed: the picture no longer counts
    corrections_from_frame(store, captures, layout(), rel, {"hob_1": "4"}, None)
    assert [x["label"] for x in store.samples("knob:hob_1")] == ["4"]
    corrections_from_frame(store, captures, layout(), rel, {}, None)
    assert store.samples("knob:hob_1") == []


def test_no_training_picture_from_a_covered_knob(tmp_path):
    store, captures = Store(tmp_path / "state"), tmp_path / "captures"
    rel = saved_check(captures, "20261220-100003", 180, {"hob_1": {"state": "unknown", "present": False}})
    out = corrections_from_frame(store, captures, layout(), rel, {"hob_1": "3"}, None)
    assert out["skipped"] == {"hob_1": "not_clear"} and store.samples() == []
    out = corrections_from_frame(store, captures, layout(), rel, {"hob_1": "3"}, "2026-12-21T00:00:00+01:00")
    assert out["skipped"] == {"hob_1": "older_setup"}


# -- API and trainer -----------------------------------------------------------------------------------------


@pytest.fixture
def api(tmp_path):
    state, captures = tmp_path / "state", tmp_path / "captures"
    store = Store(state)
    models = ml.Ml(store, state, tmp_path / "models", ["true"], backbone=FakeBackbone())
    live = LiveState()
    app = create_app(
        live, Calibration(layout=layout()), USER, PASSWORD, state, captures, None, store=store, ml=models
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"username": USER, "password": PASSWORD}).status_code == 200
    return client, live, store, models


def test_ml_state(api):
    client, *_ = api
    data = client.get("/api/ml").json()
    assert data["enabled"] is True and data["backbone"]["name"] == "fake"
    knob_entry = next(e for e in data["elements"] if e["element"] == "knob:hob_1")
    assert (
        knob_entry["labels"] == POSITIONS
        and knob_entry["active"] is None
        and "too few" in knob_entry["missing"]
    )


def test_correct_the_live_picture(api):
    client, live, store, models = api
    assert client.post("/api/ml/correct", json={"element": "knob:hob_1", "label": "3"}).status_code == 409
    live.update(
        out={
            "mode": "color",
            "shift": [0, 0],
            "light": 50.0,
            "knobs": {"hob_1": {"state": "turned", "present": True}},
        },
        frame=frame_at(180),
    )
    assert client.post("/api/ml/correct", json={"element": "knob:hob_1", "label": "x"}).status_code == 400
    assert client.post("/api/ml/correct", json={"element": "knob:nope", "label": "3"}).status_code == 404
    r = client.post("/api/ml/correct", json={"element": "knob:hob_1", "label": "3"})
    assert r.status_code == 200
    (s,) = store.samples("knob:hob_1")
    assert s["label"] == "3" and s["frame"].endswith(".jpg")
    assert models.trainer.state()["reasons"] == ["correction"]
    live.update(
        out={"mode": "color", "shift": [0, 0], "knobs": {"hob_1": {"state": "unknown", "present": False}}}
    )
    assert client.post("/api/ml/correct", json={"element": "knob:hob_1", "label": "3"}).status_code == 409


def test_history_fix_answers_with_the_training_pictures(api, tmp_path):
    """The history page shows "N correction pictures saved" from the answer of PUT /api/history/label."""
    client, _, store, models = api
    rel = saved_check(
        tmp_path / "captures", "20261220-100003", 180, {"hob_1": {"state": "turned", "present": True}}
    )
    start = "2026-12-20T10:00:01+01:00"
    (tmp_path / "state" / "events.jsonl").write_text(
        json.dumps({"time": start, "event": "hob_on", "frame": rel}) + "\n"
    )
    body = {"start": start, "fix": {"levels": {"front_left": "3"}}, "plates": {}}
    r = client.put("/api/history/label", json=body)
    assert r.status_code == 200
    assert r.json()["learned"] == {"frame": rel, "added": ["hob_1"], "skipped": {}}
    assert [x["label"] for x in store.samples("knob:hob_1")] == ["3"]
    assert models.trainer.state()["reasons"] == ["correction"]


def test_trainer_runs_once_and_reports(tmp_path):
    done = threading.Event()
    cmd = [sys.executable, "-c", 'print(\'[{"element": "knob:hob_1", "active": true}]\')']
    trainer = ml.Trainer(cmd, on_done=done.set, delay=0.05)
    trainer.start()
    trainer.request("correction")
    trainer.request("learning")  # both in one run
    assert done.wait(10)
    last = trainer.state()["last"]
    assert last["ok"] is True and last["reasons"] == ["correction", "learning"]
    assert last["reports"] == [{"element": "knob:hob_1", "active": True}]
