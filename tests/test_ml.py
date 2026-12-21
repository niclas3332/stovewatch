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
    # the night picture is its own light: read, but not reliable until tested on night pictures
    ir = reader.read(frame_at(120), layout(), {"hob_1": {"state": "turned"}}, "ir", (0, 0), 90.0)
    assert ir["knobs"]["hob_1"]["light"] == "ir" and ir["knobs"]["hob_1"]["reliable"] is False
    assert reader.read(frame_at(120), layout(), {"hob_1": {"state": "turned"}}, "dark", (0, 0), 90.0) == {}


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
    rows = [{"label": "1", "pred": "1", "conf": 0.9, "light": "medium"}] * 6
    rows += [{"label": "2", "pred": "2", "conf": 0.9, "light": "medium"}] * 6
    rows += [{"label": "1", "pred": "2", "conf": 0.4, "light": "medium"}]
    rows += [{"label": "1", "pred": "1", "conf": 0.9, "light": "dark"}] * 3
    m = ml.score(rows, ["0", "1", "2"], False)
    assert m["buckets"]["medium"]["reliable"] is True
    assert m["buckets"]["medium"]["threshold"] == 0.9  # the wrong one had lower confidence
    assert m["buckets"]["dark"]["reliable"] is False  # three pictures say nothing


def test_a_model_tested_under_older_rules_is_always_replaced():
    """Its dark light counted with only "off" pictures tested: keeping it would keep that."""
    old = {"metrics": {"accuracy": 1.0, "n": 40, "buckets": {"dark": {"n": 15, "reliable": True}}}}
    ok, why = ml.better({"accuracy": 0.9, "n": 40, "buckets": {}}, old, ["0", "1"])
    assert ok and "older rules" in why
    old["metrics"]["buckets"]["dark"]["kinds"] = 2
    assert ml.better({"accuracy": 0.9, "n": 40, "buckets": {}}, old, ["0", "1"])[0] is False


def test_threshold_is_rounded_down_so_it_can_be_reached():
    """2026-12-21 00:12: 14 right readings at 0.9995x and one wrong at 0.992 gave the threshold 1.000 (rounded): no
    reading ever counted in that light."""
    rows = [{"label": "0", "pred": "0", "conf": 0.99952 + i * 1e-6, "light": "dark"} for i in range(14)]
    rows += [{"label": "1", "pred": "1", "conf": 0.9999, "light": "dark"}]
    rows += [{"label": "0", "pred": "1", "conf": 0.992, "light": "dark"}]
    b = ml.score(rows, ["0", "1"], False)["buckets"]["dark"]
    assert b["reliable"] is True and 0.9995 <= b["threshold"] <= 0.99952


def test_a_light_with_only_one_position_tested_does_not_count():
    """Only "off" pictures in the dark (taken while the stove was off): 100 % right, but a model that reads every
    dim knob as off would pass that test too."""
    rows = [{"label": "0", "pred": "0", "conf": 0.95, "light": "dark"}] * 20
    m = ml.score(rows, ["0", "1", "2"], False)
    assert m["buckets"]["dark"]["kinds"] == 1 and m["buckets"]["dark"]["accuracy"] == 1.0
    assert m["buckets"]["dark"]["reliable"] is False
    rows += [{"label": "2", "pred": "2", "conf": 0.9, "light": "dark"}]
    assert ml.score(rows, ["0", "1", "2"], False)["buckets"]["dark"]["reliable"] is True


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
    assert (k["state"], k["line_state"]) == ("zero", "turned")


def test_unreliable_model_leaves_the_line_reading():
    knobs = {"hob_1": knob()}
    use_ml(
        layout(), knobs, {}, {}, {"knobs": {"hob_1": {"level": "4", "reliable": False}}}, 50.0, Thresholds()
    )
    assert (knobs["hob_1"]["level"], knobs["hob_1"]["level_by"]) == ("2", "line")
    assert knobs["hob_1"]["ml"]["level"] == "4"


def test_sure_model_that_sees_another_position_stops_the_line():
    """Not tested in this light yet, but 99 % sure of another position: the line does not count either (it may be
    the wrong marking: 2026-12-21 tape beside the old line read "top/bottom heat", the model said "off")."""
    knobs = {"hob_1": knob()}
    found = {"knobs": {"hob_1": {"level": "0", "reliable": False, "confidence": 0.99}}}
    use_ml(layout(), knobs, {}, {}, found, 50.0, Thresholds())
    k = knobs["hob_1"]
    assert k["state"] == "unknown" and "level" not in k and k["disagree"] is True and k["line_level"] == "2"
    # the same position: the line counts
    knobs = {"hob_1": knob()}
    found = {"knobs": {"hob_1": {"level": "2", "reliable": False, "confidence": 0.99}}}
    use_ml(layout(), knobs, {}, {}, found, 50.0, Thresholds())
    assert (knobs["hob_1"]["level"], knobs["hob_1"]["level_by"]) == ("2", "line")


def test_night_picture_reads_the_line_by_its_contrast():
    """The camera's black-and-white night picture has its own exposure: the colour brightness limit does not apply."""
    knobs = {"hob_1": knob()}
    use_ml(layout(), knobs, {}, {}, {}, 20.0, Thresholds(), "ir")
    assert (knobs["hob_1"]["level"], knobs["hob_1"]["level_by"]) == ("2", "line")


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


# -- "correct" confirmations and the training data page -----------------------------------------------------


def live_check(**kw) -> dict:
    """Status of a check: hob_1 clearly at 3, lamp "hob" clearly lit, colour picture."""
    return {
        "mode": "color",
        "stove_visible": True,
        "shift": [0, 0],
        "light": 90.0,
        "knobs": {"hob_1": {"state": "turned", "present": True, "level": "3"}},
        "lamps": {"hob": {"on": True, "peak": 250, "contrast": 180}},
    } | kw


def test_confirm_plan_takes_only_clear_readings():
    plan = ml_confirm_plan(live_check())
    assert plan == {"save": {"knob:hob_1": "3", "lamp:hob": "on"}, "skipped": {}}
    knobs = {"hob_1": {"state": "turned", "present": True, "level": "3", "person": True}}
    lamps = {"hob": {"on": False, "contrast": 70}}  # near the threshold (60)
    plan = ml_confirm_plan(live_check(knobs=knobs, lamps=lamps))
    assert plan["save"] == {}
    assert plan["skipped"]["knob:hob_1"] == {"why": "person", "label": "3"}
    assert plan["skipped"]["lamp:hob"] == {"why": "unsure", "label": "off"}
    plan = ml_confirm_plan(
        live_check(
            knobs={"hob_1": {"state": "turned", "present": True, "level": None, "too_dark": True}},
            lamps={"hob": {"on": False, "contrast": 3}},
        )
    )
    assert plan["save"] == {"lamp:hob": "off"} and plan["skipped"]["knob:hob_1"]["why"] == "too_dark"
    # seen but not read (the line too dark): no position, and not "covered"
    dark = {"hob_1": {"state": "unknown", "present": True, "too_dark": True, "line_level": "3"}}
    assert ml_confirm_plan(live_check(knobs=dark))["skipped"]["knob:hob_1"] == {
        "why": "too_dark",
        "label": None,
    }
    unread = {"hob_1": {"state": "unknown", "present": True}}
    assert ml_confirm_plan(live_check(knobs=unread))["skipped"]["knob:hob_1"]["why"] == "no_reading"
    # the lamp model says on, the brightness clearly says off: not certain
    plan = ml_confirm_plan(live_check(lamps={"hob": {"on": True, "classic": False, "contrast": 4}}))
    assert plan["skipped"]["lamp:hob"]["why"] == "disagree"
    plan = ml_confirm_plan(live_check(mode="dark"))
    assert plan["save"] == {} and {v["why"] for v in plan["skipped"].values()} == {"not_color"}
    assert ml_confirm_plan(live_check(mode="ir"))["save"]  # the night picture shows the stove as well
    plan = ml_confirm_plan(live_check(stove_visible=False))
    assert plan["skipped"]["lamp:hob"]["why"] == "hidden"


def ml_confirm_plan(out):
    from stovewatch.web import confirm_plan

    return confirm_plan(out, layout())


def test_confirm_the_live_picture(api):
    client, live, store, models = api
    assert client.post("/api/ml/confirm", json={"source": "now"}).status_code == 409  # no picture yet
    live.update(out=live_check(), frame=frame_at(180))
    assert client.post("/api/ml/confirm", json={"source": "file"}).status_code == 400
    r = client.post("/api/ml/confirm", json={"source": "now", "dry_run": True}).json()
    assert r["dry_run"] is True and r["light"] == "bright"
    assert r["saved"] == [{"element": "knob:hob_1", "label": "3"}, {"element": "lamp:hob", "label": "on"}]
    assert store.samples() == [] and models.trainer.state()["reasons"] == []
    # the page showed 3, the knob now reads 4: that one is left out
    expect = {"knob:hob_1": "2", "lamp:hob": "on"}
    r = client.post("/api/ml/confirm", json={"source": "now", "expect": expect}).json()
    assert r["saved"] == [{"element": "lamp:hob", "label": "on", "sample": r["saved"][0]["sample"]}]
    assert r["skipped"] == [{"element": "knob:hob_1", "label": "3", "why": "changed"}]
    r = client.post(
        "/api/ml/confirm", json={"source": "now", "expect": {"knob:hob_1": "3", "lamp:hob": "on"}}
    )
    assert r.status_code == 200 and [s["element"] for s in r.json()["saved"]] == ["knob:hob_1", "lamp:hob"]
    knob_sample = store.samples("knob:hob_1")[0]
    assert (knob_sample["label"], knob_sample["source"]) == ("3", "confirmed")
    assert knob_sample["light"]["text"] == "bright" and knob_sample["frame"].endswith(".jpg")
    assert models.trainer.state()["reasons"] == ["confirm"]
    data = client.get("/api/ml").json()
    entry = next(e for e in data["elements"] if e["element"] == "knob:hob_1")
    assert entry["sources"] == {"confirmed": 1}


def test_confirm_a_history_moment(api, tmp_path):
    client, _, store, models = api
    rel = saved_check(
        tmp_path / "captures", "20261220-100003", 180, {"hob_1": {"state": "turned", "present": True}}
    )
    start = "2026-12-20T10:00:01+01:00"
    events = [
        {"time": start, "event": "hob_on", "frame": rel},
        {"time": start, "event": "level", "knob": "hob_1", "from": "0", "to": "3", "frame": rel},
    ]
    (tmp_path / "state" / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    assert client.post("/api/history/confirm", json={"start": "2026-12-20T09:00:00+01:00"}).status_code == 404
    r = client.post("/api/history/confirm", json={"start": start}).json()
    assert (
        r["saved"] == [{"element": "knob:hob_1", "label": "3"}] and r["skipped"] == [] and r["frame"] == rel
    )
    (s,) = store.samples("knob:hob_1")
    assert (s["label"], s["source"], s["frame"]) == ("3", "confirmed", rel)
    assert models.trainer.state()["reasons"] == ["confirm"]
    # corrected afterwards: the correction counts, removing the correction does not touch other confirmations
    client.put(
        "/api/history/label", json={"start": start, "fix": {"levels": {"front_left": "4"}}, "plates": {}}
    )
    (s,) = store.samples("knob:hob_1")
    assert (s["label"], s["source"]) == ("4", "correction")
    # confirmed again: the corrected value is the truth of this moment
    r = client.post("/api/history/confirm", json={"start": start}).json()
    assert r["saved"] == [{"element": "knob:hob_1", "label": "4"}]


def test_history_confirm_skips_unclear_knobs_and_older_setups(api, tmp_path):
    client, _, store, _ = api
    rel = saved_check(
        tmp_path / "captures", "20261220-100003", 180, {"hob_1": {"state": "unknown", "present": False}}
    )
    start = "2026-12-20T10:00:01+01:00"
    event = {"time": start, "event": "level", "knob": "hob_1", "from": "0", "to": "3", "frame": rel}
    (tmp_path / "state" / "events.jsonl").write_text(json.dumps(event) + "\n")
    r = client.post("/api/history/confirm", json={"start": start}).json()
    assert r["saved"] == [] and r["skipped"] == [{"element": "knob:hob_1", "label": "3", "why": "not_clear"}]
    store.add_setup({"knobs": []}, None)  # a setup made after the picture
    r = client.post("/api/history/confirm", json={"start": start}).json()
    assert r["skipped"][0]["why"] == "older_setup" and store.samples() == []


def test_moment_knobs_correction_first_and_off_hob():
    from stovewatch.web import moment_knobs

    m = {"state": {"hob_on": True, "levels": {"hob_1": "2"}}, "label": None}
    assert moment_knobs(layout(), m, {"hob_1": "front_left"}) == ({"hob_1": "2"}, {})
    m["label"] = {"fix": {"levels": {"front_left": "4"}}, "plates": {}}
    assert moment_knobs(layout(), m, {"hob_1": "front_left"})[0] == {"hob_1": "4"}
    off = {"state": {"hob_on": False, "levels": {}}, "label": None}
    assert moment_knobs(layout(), off, {"hob_1": "front_left"})[0] == {"hob_1": "0"}
    unknown = {"state": {"hob_on": None, "levels": {}}, "label": None}
    assert moment_knobs(layout(), unknown, {}) == ({}, {"hob_1": "no_value"})


def add_pictures(store, captures):
    """Four pictures of hob_1 (learn medium, correction bright, confirmed dark, import) and one lamp picture."""
    d = captures / "corrections" / "20261220"
    d.mkdir(parents=True)
    ids = []
    for i, (label, source, panel) in enumerate(
        [("0", "learn", 50.0), ("1", "correction", 90.0), ("1", "confirmed", 20.0), ("2", "import", None)]
    ):
        path = d / f"20261220-10000{i}_knob_hob_1.png"
        cv2.imwrite(str(path), knob_crop(frame_at(60 * i), KNOB, (0, 0)))
        light = {"mode": "color", "panel": panel, "text": None, "ir": None} if panel else None
        ids.append(
            store.add_sample(
                "knob:hob_1",
                label,
                source,
                str(path.relative_to(captures)),
                light=light,
                created=f"2026-12-20T10:00:0{i}+01:00",
                angle=60.0 * i,
            )
        )
    lamp = d / "20261220-100009_lamp_hob.png"
    cv2.imwrite(str(lamp), np.zeros((48, 48, 3), np.uint8))
    full = d / "20261220-100009.jpg"
    cv2.imwrite(str(full), frame_at(0))
    ids.append(
        store.add_sample(
            "lamp:hob",
            "on",
            "confirmed",
            str(lamp.relative_to(captures)),
            frame=str(full.relative_to(captures)),
        )
    )
    return ids


def test_samples_list_filters_and_pages(api, tmp_path):
    client, _, store, _ = api
    ids = add_pictures(store, tmp_path / "captures")
    data = client.get("/api/ml/samples").json()
    assert data["total"] == 5 and data["next"] is None
    assert [x["id"] for x in data["items"]] == ids[::-1]  # newest first (lamp picture: created now)
    assert data["counts"] == {"knob:hob_1": {"0": 1, "1": 2, "2": 1}, "lamp:hob": {"on": 1}}
    assert data["elements"]["knob:hob_1"] == {"labels": POSITIONS, "in_setup": True}
    item = next(x for x in data["items"] if x["id"] == ids[2])
    assert (item["source"], item["light"], item["excluded"], item["doubt"]) == (
        "confirmed",
        "dark",
        False,
        False,
    )
    assert item["image"] == f"/api/ml/samples/{ids[2]}/image"
    assert [x["id"] for x in client.get("/api/ml/samples?source=confirmed").json()["items"]] == [
        ids[4],
        ids[2],
    ]
    assert [x["id"] for x in client.get("/api/ml/samples?light=bright").json()["items"]] == [ids[1]]
    assert [
        x["id"] for x in client.get("/api/ml/samples?light=unknown&element=knob:hob_1").json()["items"]
    ] == [ids[3]]
    one = client.get("/api/ml/samples?element=knob:hob_1&label=1").json()
    assert [x["id"] for x in one["items"]] == [ids[2], ids[1]]
    assert one["counts"]["lamp:hob"] == {"on": 1}  # counts ignore the element and label filters
    page = client.get("/api/ml/samples?limit=2").json()
    assert len(page["items"]) == 2 and page["next"] == 2
    assert client.get("/api/ml/samples?limit=2&offset=4").json()["next"] is None
    assert client.get("/api/ml/samples?excluded=maybe").status_code == 400


def test_samples_the_model_disagrees_with(api, tmp_path):
    client, _, store, _ = api
    ids = add_pictures(store, tmp_path / "captures")
    metrics = {"accuracy": 0.5, "wrong": [ids[0], ids[1]], "wrong_pred": {str(ids[1]): ["2", 0.81]}}
    store.add_model("knob:hob_1", "fake", "ml/models/x.npz", 4, metrics, True)
    data = client.get("/api/ml/samples?doubt=true").json()
    assert [x["id"] for x in data["items"]] == [ids[1], ids[0]]
    assert data["items"][0]["model"] == ["2", 0.81] and data["items"][1]["model"] is None
    assert all(x["doubt"] for x in data["items"])


def test_sample_pictures(api, tmp_path):
    client, _, store, _ = api
    ids = add_pictures(store, tmp_path / "captures")
    r = client.get(f"/api/ml/samples/{ids[0]}/image")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (64, 64)
    r = client.get(f"/api/ml/samples/{ids[4]}/image?full=1&w=150")
    assert r.headers["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR).shape[1] == 150
    r = client.get(f"/api/ml/samples/{ids[0]}/image?full=1")  # no frame kept: the crop
    assert r.headers["content-type"] == "image/png"
    assert client.get("/api/ml/samples/999/image").status_code == 404
    bad = store.add_sample("knob:hob_1", "0", "import", "../outside.png")
    assert client.get(f"/api/ml/samples/{bad}/image").status_code == 404


def test_take_pictures_out_back_in_and_relabel(api, tmp_path):
    client, _, store, models = api
    ids = add_pictures(store, tmp_path / "captures")
    r = client.patch(f"/api/ml/samples/{ids[0]}", json={"excluded": True})
    assert r.status_code == 200 and r.json()["items"][0]["excluded"] is True
    assert (tmp_path / "captures" / store.sample(ids[0])["image"]).is_file()  # the file stays
    assert [s["id"] for s in store.samples("knob:hob_1")] == ids[1:4]
    assert models.trainer.state()["reasons"] == ["edit"]
    assert [x["id"] for x in client.get("/api/ml/samples?excluded=yes").json()["items"]] == [ids[0]]
    assert client.get("/api/ml/samples?excluded=all").json()["total"] == 5
    client.patch(f"/api/ml/samples/{ids[0]}", json={"excluded": False})
    assert store.sample(ids[0])["excluded"] is False
    # another label: validated against the positions; the measured angle belonged to the old label
    assert client.patch(f"/api/ml/samples/{ids[3]}", json={"label": "9"}).status_code == 400
    assert client.patch(f"/api/ml/samples/{ids[3]}", json={}).status_code == 400
    assert client.patch("/api/ml/samples/999", json={"excluded": True}).status_code == 404
    r = client.patch(f"/api/ml/samples/{ids[3]}", json={"label": "4"}).json()
    assert (r["items"][0]["label"], r["items"][0]["source"]) == ("4", "correction")
    assert store.sample(ids[3])["angle"] is None
    # several at once
    assert client.patch("/api/ml/samples", json={"ids": []}).status_code == 400
    assert client.patch("/api/ml/samples", json={"ids": [ids[1], ids[4]], "label": "1"}).status_code == 400
    r = client.patch("/api/ml/samples", json={"ids": [ids[1], ids[2], ids[1]], "excluded": True})
    assert r.status_code == 200 and [x["id"] for x in r.json()["items"]] == [ids[1], ids[2]]
    assert [s["id"] for s in store.samples("knob:hob_1")] == [ids[0], ids[3]]


def test_relabelled_or_restored_pictures_make_the_model_stale(trained):
    store, *_ = trained
    assert ml.needs_training(store, layout()) == []
    first = store.samples("knob:hob_1")[0]
    store.relabel(first["id"], "1")
    assert ml.needs_training(store, layout()) == ["knob:hob_1"]


def test_test_results_keep_the_wrong_readings(trained):
    *_, report = trained
    m = report["metrics"]
    assert set(m["wrong_pred"]) == {str(i) for i in m["wrong"]}
    assert all(len(v) == 2 for v in m["wrong_pred"].values())


def test_a_seen_knob_is_read_by_the_model_and_can_be_corrected_without_a_line_reading(trained):
    """Dim kitchen: the knob is found where it was set up, but too dark for the line. The model must still be asked
    (that light is what it is for) and the picture can become a training picture (correction, "covered" is wrong)."""
    store, state, _, backbone, _ = trained
    dim = {"hob_1": {"state": "unknown", "present": True, "too_dark": True, "line_level": "0"}}
    assert ml.knob_clear(dim["hob_1"])
    out = ml.Reader(store, state, backbone).read(frame_at(120), layout(), dim, "color", (0, 0), 30.0)
    assert out["knobs"]["hob_1"]["level"] is not None
    assert not ml.knob_clear({"present": False})
    assert not ml.knob_clear({"present": True, "person": True})
    assert not ml.knob_clear({"present": True, "row_covered": True})


def test_confirm_takes_what_the_page_shows():
    """ "✓ correct" confirms the values on the status page (the tracker's), never one the page did not show: a model
    value of an untested light was saved as "1" while the page showed "0" (2026-12-21)."""
    dim = {
        "hob_1": {
            "state": "unknown",
            "present": True,
            "too_dark": True,
            "ml": {"level": "1", "reliable": False},
        }
    }
    shown = {"hob": {"levels": {"hob_1": "0"}}, "oven": {"temp": None, "mode": None}}
    plan = ml_confirm_plan(live_check(knobs=dim, **shown))
    assert plan["save"]["knob:hob_1"] == "0" and "by_model" not in plan
    # nothing shown ("?"): left out, not the model's value
    nothing = {"hob": {"levels": {"hob_1": None}}, "oven": {}}
    assert ml_confirm_plan(live_check(knobs=dim, **nothing))["skipped"]["knob:hob_1"]["why"] == "too_dark"
    # this check reads another position than the page shows (just turned): left out
    turned = {"hob_1": {"state": "turned", "present": True, "level": "3"}}
    assert ml_confirm_plan(live_check(knobs=turned, **shown))["skipped"]["knob:hob_1"]["why"] == "changed"
    hidden = {"hob_1": {"state": "unknown", "present": False, "ml": {"level": "0"}}}
    assert ml_confirm_plan(live_check(knobs=hidden, **shown))["skipped"]["knob:hob_1"]["why"] == "covered"


def test_confirm_plan_includes_the_oven_light():
    """The oven light is confirmed like the lamps: only when its brightness is clearly on or off."""
    from dataclasses import replace

    from stovewatch.web import confirm_plan

    lay = replace(layout(), oven_window=(150, 120, 250, 160))
    assert confirm_plan(live_check(oven_window={"lit": False, "ratio": 0.5}), lay)["save"]["window"] == "off"
    assert confirm_plan(live_check(oven_window={"lit": True, "ratio": 2.3}), lay)["save"]["window"] == "on"
    unsure = confirm_plan(live_check(oven_window={"lit": False, "ratio": 1.2}), lay)
    assert unsure["skipped"]["window"] == {"why": "unsure", "label": "off"}
    model = confirm_plan(live_check(oven_window={"lit": True, "classic": False, "ratio": 0.5}), lay)
    assert model["skipped"]["window"]["why"] == "disagree"
    assert "window" not in confirm_plan(live_check(), layout())["skipped"]  # stove without an oven light


def test_one_learning_run_plus_a_few_corrections_is_still_tested():
    """2026-12-20 23:08: 30 learning pictures (one run, medium light) + 1 correction + 1 confirmation (two more
    groups). Holding out whole groups left the learning run untested: the model counted in no light at all."""
    samples = [{"label": str(i % 10), "run": "r1", "source": "learn"} for i in range(30)]
    samples += [{"label": "0", "source": "correction", "created": "2026-12-20T22:38:15+01:00"}]
    samples += [{"label": "0", "source": "confirmed", "created": "2026-12-20T23:07:38+01:00"}]
    test, optimistic = ml.folds(samples)
    assert optimistic is True
    tested = {i for fold in test for i in fold}
    assert tested == set(range(len(samples)))
    for fold in test:  # every fold leaves a training set with every position
        assert {samples[i]["label"] for i in range(len(samples)) if i not in fold} == {
            str(i) for i in range(10)
        }


def cooking_photo(captures, stamp, angle, knobs, **extra):
    """A cooking photo (crop of the stove, here the whole small test frame at 0, 0) with its log line."""
    day = captures / "cooking" / stamp[:8]
    day.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(day / f"{stamp}.jpg"), frame_at(angle), [cv2.IMWRITE_JPEG_QUALITY, 95])
    t = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}+01:00"
    row = {"file": f"{stamp}.jpg", "time": t, "mode": "color", "hob_on": True, "hob_levels": {"hob_1": "3"}}
    row |= {"crop": [0, 0, 300, 200], "shift": [0, 0], "light": 50.0, "knobs": knobs} | extra
    with (day / "log.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return stamp[:8], f"{stamp}.jpg"


def test_a_cooking_photo_becomes_training_pictures(api, tmp_path):
    """Cooking page: "✓ correct" on a photo saves the shown values, a correction saves the corrected ones; a knob
    with a hand on it is skipped."""
    client, _, store, models = api
    captures = tmp_path / "captures"
    day, file = cooking_photo(
        captures, "20261220-100003", 180, {"hob_1": {"state": "turned", "present": True, "level": "3"}}
    )
    r = client.post(f"/api/cooking/{day}/{file}/train", json={"source": "confirmed"}).json()
    assert r["saved"] == [{"element": "knob:hob_1", "label": "3"}] and r["frame"] == f"cooking/{day}/{file}"
    (s,) = store.samples("knob:hob_1")
    assert (s["label"], s["source"]) == ("3", "confirmed")
    assert models.trainer.state()["reasons"] == ["confirmed"]
    # the crop is the knob of the photo (not the black frame around the stove crop)
    assert cv2.imread(str(captures / s["image"])).mean() > 30
    r = client.post(
        f"/api/cooking/{day}/{file}/train",
        json={"source": "correction", "fix": {"levels": {"front_left": "4"}}},
    ).json()
    assert r["saved"] == [{"element": "knob:hob_1", "label": "4"}]
    assert client.get(f"/api/cooking/{day}").json()["photos"][0]["fix"] == {"levels": {"front_left": "4"}}
    day, file = cooking_photo(
        captures, "20261220-100013", 180, {"hob_1": {"state": "turned", "present": False, "level": "3"}}
    )
    r = client.post(f"/api/cooking/{day}/{file}/train", json={"source": "confirmed"}).json()
    assert r["saved"] == [] and r["skipped"] == [{"element": "knob:hob_1", "label": "3", "why": "not_clear"}]
    # only the tracker knew "3" (the picture itself was not read): "correct" has nothing to save for that knob
    day, file = cooking_photo(
        captures, "20261220-100023", 180, {"hob_1": {"state": "unknown", "present": True}}
    )
    r = client.post(f"/api/cooking/{day}/{file}/train", json={"source": "confirmed"}).json()
    assert r["saved"] == []
    assert client.post(f"/api/cooking/{day}/{file}/train", json={"source": "x"}).status_code == 400


def test_a_bigger_test_is_not_compared_with_a_tiny_one():
    """2026-12-20 23:08: the active model was "100 %" on 2 test pictures; an honest test on 32 pictures must win."""
    old = {"metrics": {"accuracy": 1.0, "n": 2, "classes": POSITIONS}}
    assert ml.better({"accuracy": 0.95, "n": 32}, old, POSITIONS)[0] is True
    old = {"metrics": {"accuracy": 1.0, "n": 30, "classes": POSITIONS}}
    assert ml.better({"accuracy": 0.95, "n": 32}, old, POSITIONS)[0] is False


def test_train_now_by_hand_trains_every_model(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        ml.subprocess,
        "run",
        lambda cmd, **kw: (
            calls.append(cmd) or type("P", (), {"stdout": "[]", "stderr": "", "returncode": 0})()
        ),
    )
    trainer = ml.Ml(
        Store(tmp_path / "s"), tmp_path / "s", tmp_path / "m", ["train"], backbone=FakeBackbone()
    ).trainer
    trainer._run(["manual"])
    trainer._run(["correction"])
    assert calls == [["train", "--all"], ["train"]]


def off_check(**kw) -> dict:
    """A check with the stove certainly off: the lamp clearly dark, hob and oven off, nobody in front, dim light."""
    return (
        live_check(
            knobs={"hob_1": {"state": "unknown", "present": True, "too_dark": True}},
            lamps={"hob": {"on": False, "peak": 40, "contrast": 3}},
            light=28.0,
            camera="in_place",
            person=False,
            hob_on=False,
            oven_on=False,
            hob={"on": False, "held": False},
            oven={"on": False, "held": False},
        )
        | kw
    )


def test_auto_off_plan_only_when_the_stove_is_certainly_off():
    """The knobs stand at off when every lamp is certainly dark and hob and oven count as off: a picture of every
    knob seen clearly, whatever the light. Anything unsure (lamp near its threshold, someone in front, a counted
    reading that says turned, no lamps in the setup) gives no picture."""
    from dataclasses import replace

    from stovewatch.web import auto_off_plan

    off = POSITIONS[0]
    assert auto_off_plan(off_check(), layout()) == ({"knob:hob_1": off}, None)
    assert auto_off_plan(off_check(lamps={"hob": {"on": False, "contrast": 70}}), layout()) == ({}, "lamp")
    assert auto_off_plan(off_check(lamps={"hob": {"on": True, "contrast": 180}}), layout())[1] == "lamp"
    assert auto_off_plan(off_check(person=True), layout())[1] == "person"
    assert auto_off_plan(off_check(person=None), layout())[1] == "person"
    assert auto_off_plan(off_check(hob={"on": None}), layout())[1] == "on"
    assert auto_off_plan(off_check(hob={"on": True, "held": False}), layout())[1] == "on"
    # this check cannot tell (too dark to read, no lamp proves it): the tracker only keeps its last "off"
    assert auto_off_plan(off_check(hob_on=None, hob={"on": False, "held": True}), layout())[1] == "on"
    assert auto_off_plan(off_check(hob_on=None), layout())[1] == "on"
    assert auto_off_plan(off_check(mode="dark"), layout())[1] == "not_color"
    assert (
        auto_off_plan(off_check(mode="ir"), layout())[1] is None
    )  # the night picture shows the stove as well
    assert auto_off_plan(off_check(camera="moved"), layout())[1] == "hidden"
    turned = {"hob_1": {"state": "turned", "present": True, "level": POSITIONS[3], "level_by": "line"}}
    assert auto_off_plan(off_check(knobs=turned), layout())[1] == "knob_turned"
    # readings that do not count still stop it: the line in too dim light, a fairly sure model
    dim_line = {"hob_1": {"state": "unknown", "present": True, "too_dark": True, "line_level": POSITIONS[2]}}
    assert auto_off_plan(off_check(knobs=dim_line), layout())[1] == "knob_turned"
    model = {"hob_1": {"state": "unknown", "present": True, "ml": {"level": POSITIONS[2], "confidence": 0.7}}}
    assert auto_off_plan(off_check(knobs=model), layout())[1] == "knob_turned"
    unsure = {
        "hob_1": {"state": "unknown", "present": True, "ml": {"level": POSITIONS[2], "confidence": 0.2}}
    }
    assert auto_off_plan(off_check(knobs=unsure), layout())[0] == {"knob:hob_1": off}
    covered = {"hob_1": {"state": "unknown", "present": False}}
    assert auto_off_plan(off_check(knobs=covered), layout()) == ({}, "no_knob_clear")
    assert auto_off_plan(off_check(), replace(layout(), lamps={}))[1] == "no_lamps"
    window = replace(layout(), oven_window=(150, 120, 250, 160))
    assert auto_off_plan(off_check(), window)[1] == "window"  # oven light in the setup, but not read
    assert auto_off_plan(off_check(oven_window={"lit": False, "ratio": 0.4}), window)[0] == {
        "knob:hob_1": off
    }


def fake_clock(monkeypatch) -> list[float]:
    """Seconds of a fake clock for AutoOff; picture names (by the second) follow it too."""
    from datetime import datetime, timedelta

    from stovewatch import web

    now = [0.0]

    class Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 21, 1, 0, 0) + timedelta(seconds=now[0])

    monkeypatch.setattr(web, "datetime", Now)
    return now


def feed_until(auto, now, until, out=None, step=60.0) -> list[dict]:
    """One check a minute up to `until` (like the watch loop); every picture saved on the way."""
    saved = []
    while now[0] + step <= until:
        now[0] += step
        saved += auto.feed(out or off_check(), frame_at(180), layout())
    return saved


def test_auto_off_pictures_after_ten_minutes_off_then_every_half_hour(tmp_path, monkeypatch):
    from stovewatch import web

    store = Store(tmp_path / "state")
    trainer = ml.Trainer(["true"])
    now = fake_clock(monkeypatch)
    auto = web.AutoOff(store, tmp_path / "captures", trainer, clock=lambda: now[0])
    assert auto.feed(off_check(), frame_at(180), layout()) == []  # off from now on
    assert feed_until(auto, now, web.AUTO_OFF_AFTER_S - 60) == []
    saved = feed_until(auto, now, web.AUTO_OFF_AFTER_S)
    assert [(s["element"], s["label"]) for s in saved] == [("knob:hob_1", POSITIONS[0])]
    sample = store.samples("knob:hob_1")[0]
    assert sample["source"] == web.AUTO_OFF and sample["light"]["text"] == "dark"
    assert (tmp_path / "captures" / sample["image"]).exists()
    assert feed_until(auto, now, now[0] + web.AUTO_OFF_EVERY_S - 60) == []  # not yet again
    # the lamp lights up in between: off counts from the start again
    feed_until(auto, now, now[0] + 60, off_check(lamps={"hob": {"on": True, "contrast": 180}}))
    # off again from the next check (a minute later): ten minutes from there
    assert feed_until(auto, now, now[0] + web.AUTO_OFF_AFTER_S) == []
    assert len(feed_until(auto, now, now[0] + 60)) == 1
    assert trainer.state()["reasons"] == []  # training only after every few pictures
    more = feed_until(auto, now, now[0] + (web.AUTO_OFF_TRAIN_EVERY - 2) * web.AUTO_OFF_EVERY_S)
    assert len(more) == web.AUTO_OFF_TRAIN_EVERY - 2 and trainer.state()["reasons"] == [web.AUTO_OFF]
    assert len(store.samples("knob:hob_1")) == web.AUTO_OFF_TRAIN_EVERY


def test_auto_off_stops_when_a_light_has_enough(tmp_path, monkeypatch):
    from stovewatch import web

    monkeypatch.setattr(web, "AUTO_OFF_PER_LIGHT", 2)
    store = Store(tmp_path / "state")
    now = fake_clock(monkeypatch)
    auto = web.AutoOff(store, tmp_path / "captures", ml.Trainer(["true"]), clock=lambda: now[0])
    saved = feed_until(auto, now, web.AUTO_OFF_AFTER_S + 3 * web.AUTO_OFF_EVERY_S)
    assert len(saved) == 2  # dark has its two pictures
    assert (
        len(feed_until(auto, now, now[0] + web.AUTO_OFF_EVERY_S, off_check(light=50.0))) == 1
    )  # medium not yet


def test_auto_off_leaves_out_the_oven_temperature_and_unsure_heating_lamps():
    """The oven temperature knob may stay at 180 while the function knob switches the oven off: never labelled.
    A dark "heating" lamp proves nothing, so only its being lit stops the pictures, not its being unsure."""
    from dataclasses import replace

    from stovewatch.web import auto_off_plan

    temp = replace(KNOB, name="oven_temp", kind="oven", type="temperature", plate=None)
    mode = replace(KNOB, name="oven_mode", kind="oven", type="mode", plate=None, cx=200)
    lamps = {"hob": Lamp((200, 60), ["hob"]), "heat": Lamp((220, 60), ["oven"], shows="heating")}
    lay = replace(layout(), knobs=[KNOB, temp, mode], lamps=lamps)
    knobs = {n: {"state": "unknown", "present": True} for n in ("hob_1", "oven_temp", "oven_mode")}
    out = off_check(
        knobs=knobs, lamps={"hob": {"on": False, "contrast": 3}, "heat": {"on": False, "contrast": 70}}
    )
    save, why = auto_off_plan(out, lay)
    assert why is None and set(save) == {"knob:hob_1", "knob:oven_mode"}
    lit = off_check(
        knobs=knobs, lamps={"hob": {"on": False, "contrast": 3}, "heat": {"on": True, "contrast": 90}}
    )
    assert auto_off_plan(lit, lay)[1] == "lamp"


def test_auto_off_on_a_stove_without_an_oven():
    """A hob alone: no oven state is ever read, which must not block the pictures."""
    from stovewatch.web import auto_off_plan

    out = off_check(oven_on=None, oven={"on": None, "held": False})
    assert auto_off_plan(out, layout()) == ({"knob:hob_1": POSITIONS[0]}, None)


def test_auto_off_starts_again_after_a_gap_and_keeps_pictures_of_the_same_second(tmp_path, monkeypatch):
    from stovewatch import web

    store = Store(tmp_path / "state")
    now = fake_clock(monkeypatch)
    auto = web.AutoOff(store, tmp_path / "captures", ml.Trainer(["true"]), clock=lambda: now[0])
    frame, lay = frame_at(180), layout()
    auto.feed(off_check(), frame, lay)
    now[0] = web.AUTO_OFF_AFTER_S + 2 * web.AUTO_OFF_GAP_S  # camera away in between: no checks
    assert auto.feed(off_check(), frame, lay) == []
    now[0] += web.AUTO_OFF_AFTER_S
    # a confirmation in this very second already saved this frame: its label stays
    lab = POSITIONS[2]
    web.save_live_pictures(
        store, tmp_path / "captures", frame, lay, off_check(), {"knob:hob_1": lab}, "confirmed"
    )
    assert auto.feed(off_check(), frame, lay) == []
    assert [(s["label"], s["source"]) for s in store.samples("knob:hob_1")] == [(lab, "confirmed")]
