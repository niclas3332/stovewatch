"""Learning phase: one knob turned a step at a time gives its angle table and labelled crops."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stovewatch.analyze import Status, nearest_label
from stovewatch.layout import Calibration, Knob, Layout
from stovewatch.learn import HOLD_READS, Learning, check_table
from stovewatch.web import LiveState, create_app

TRUE = [1.0, 52.0, 80.0, 104.0, 128.0, 162.0, 189.0, 214.0, 245.0, 298.0]  # hob_2, 2026-12-20


def calib():
    return Calibration(
        layout=Layout(
            panel=(0, 0, 400, 200),
            lamps={},
            oven_window=None,
            knobs=[
                Knob(
                    "hob_2",
                    "hob",
                    100,
                    100,
                    20,
                    mark_deg=0.0,
                    scale="hob",
                    type="plate",
                    positions=[str(i) for i in range(10)],
                ),
                Knob(
                    "hob_x",
                    "hob",
                    200,
                    100,
                    20,
                    mark_deg=None,
                    scale="hob",
                    type="plate",
                    positions=[str(i) for i in range(10)],
                ),
            ],
            scales={
                "hob": list(
                    zip(
                        [0, 46, 74, 98, 120, 143, 171, 198, 233, 272],
                        [str(i) for i in range(10)],
                        strict=True,
                    )
                )
            },
        )
    )


FRAME = np.zeros((200, 400, 3), np.uint8)


def status(angle=None, person=False, state="turned", issues=()):
    knob = {"state": state, "present": True, "person": person}
    if angle is not None:
        knob["angle"] = angle
    return Status(
        time="2026-12-20T17:00:00+01:00",
        mode="color",
        stove_visible=True,
        panel_score=0.9,
        shift=(0, 0),
        hob_on=None,
        oven_on=None,
        knobs={"hob_2": knob},
        issues=list(issues),
    )


def hold(learning, angle, n=HOLD_READS, jitter=1.0):
    for i in range(n):
        learning.feed(status(angle + (jitter if i % 2 else 0)), FRAME)


@pytest.fixture
def learning(tmp_path):
    return Learning(calib(), tmp_path / "state", tmp_path / "captures")


def test_full_run_learns_the_table(learning, tmp_path):
    learning.start("hob_2")
    for a in TRUE:
        learning.feed(status(a), FRAME)  # still at the step before: not counted ... (first one is)
        hold(learning, a)
        hold(learning, a)  # held longer: no second step from the same position
    run = learning.snapshot()["run"]
    assert run["done"] is True
    assert run["angles"] == pytest.approx(TRUE, abs=1.0)
    assert run["result"]["problems"] == []

    table = learning.apply()
    assert table["labels"] == [str(i) for i in range(10)]
    saved = json.loads((tmp_path / "state" / "knob_tables.json").read_text())
    assert saved["hob_2"]["angles"] == table["angles"]
    knob = learning.calib.layout.knobs[0]
    assert knob.scale == "learned:hob_2"
    assert nearest_label(learning.calib.layout.scales[knob.scale], 163) == "5"  # read as 6 with the old table
    steps = sorted(p.name for p in (tmp_path / "captures" / "learn").iterdir().__next__().iterdir())
    assert steps[0] == "00_0" and steps[-1] == "09_9" and len(steps) == 10

    # a new start (service restart) still uses it; reset goes back to layout.toml
    again = Learning(calib(), tmp_path / "state", None)
    assert again.calib.layout.knobs[0].scale == "learned:hob_2"
    again.reset("hob_2")
    assert again.calib.layout.knobs[0].scale == "hob"


def test_unclear_checks_do_not_count(learning):
    learning.start("hob_2")
    hold(learning, 1.0)  # step 0
    learning.feed(status(52), FRAME)
    learning.feed(status(52, person=True), FRAME)  # someone in front: start counting again
    assert learning.snapshot()["live"]["reason"] == "person"
    learning.feed(status(52), FRAME)
    learning.feed(status(None), FRAME)  # line not found
    assert learning.snapshot()["live"]["reason"] == "no_line"
    learning.feed(status(52, state="unknown"), FRAME)
    assert learning.snapshot()["live"]["reason"] == "covered"
    assert learning.snapshot()["run"]["index"] == 1
    learning.feed(status(40), FRAME)  # still turning: readings far apart
    learning.feed(status(52), FRAME)
    learning.feed(status(52), FRAME)
    assert learning.snapshot()["run"]["index"] == 1
    learning.feed(status(52), FRAME)
    assert learning.snapshot()["run"]["index"] == 2


def test_not_turned_far_enough(learning):
    learning.start("hob_2")
    hold(learning, 1.0)
    hold(learning, 5.0)  # 4° from step 0: not the next position yet
    assert learning.snapshot()["run"]["index"] == 1
    assert learning.snapshot()["live"]["reason"] == "not_moved"


def test_back_skip_and_apply_checks(learning):
    learning.start("hob_2")
    hold(learning, 1.0)
    hold(learning, 52.0)
    learning.back()  # step 1 again
    assert learning.snapshot()["run"]["index"] == 1
    assert learning.snapshot()["run"]["angles"][1] is None
    hold(learning, 52.0)
    for _ in range(8):
        learning.skip()  # steps 2..9 keep the angles of the old table
    run = learning.snapshot()["run"]
    assert run["done"] is True
    assert run["result"]["angles"][2:] == [74, 98, 120, 143, 171, 198, 233, 272]
    learning.apply()

    learning.start("hob_2")
    hold(learning, 1.0)
    with pytest.raises(ValueError, match="not finished"):
        learning.apply()
    learning.cancel()
    assert learning.snapshot()["run"] is None
    with pytest.raises(ValueError, match="painted line"):
        learning.start("hob_x")


def test_check_table():
    assert check_table([0, 50, 80]) == []
    assert check_table([0, 50, None]) == ["missing"]
    assert check_table([0, 80, 50]) == ["order"]
    assert check_table([0, 50, 54]) == ["close"]
    assert check_table([358, 10, 40]) == []  # 0 just left of up
    assert check_table([0, 300, 270]) == []  # turning anticlockwise


def test_learn_api(tmp_path):
    c = calib()
    learning = Learning(c, tmp_path / "state", None)
    client = TestClient(
        create_app(LiveState(), c, "u", "p", tmp_path / "state", tmp_path / "cap", None, learning=learning)
    )
    assert client.post("/api/login", json={"username": "u", "password": "p"}).status_code == 200
    r = client.get("/api/learn").json()
    assert [k["name"] for k in r["knobs"]] == ["hob_2", "hob_x"]
    assert r["knobs"][0]["positions"][-1] == "9" and r["knobs"][0]["learned"] is None
    assert client.post("/api/learn/start", json={"knob": "nope"}).status_code == 404
    assert client.post("/api/learn/start", json={"knob": "hob_x"}).status_code == 400
    r = client.post("/api/learn/start", json={"knob": "hob_2"}).json()
    assert r["run"]["knob"] == "hob_2" and r["run"]["index"] == 0
    assert client.get("/api/learn/picture").status_code == 404  # no check yet
    learning.feed(status(1.0), FRAME)
    assert client.get("/api/learn/picture").headers["content-type"] == "image/jpeg"
    assert client.post("/api/learn/apply").status_code == 400
    assert client.post("/api/learn/cancel").json()["run"] is None
    assert client.post("/api/learn/jump").status_code == 404
