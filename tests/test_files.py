"""Gallery of every file in the captures dir: classification, counts (same as diagnostics), paging, file access."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from stovewatch.files import FileIndex, classify, resolve, select, summary
from stovewatch.layout import Calibration, Knob, Lamp, Layout
from stovewatch.web import LiveState, create_app

USER, PASSWORD = "cam", "s3cret$pw"


@pytest.mark.parametrize(
    "rel, kind, info",
    [
        ("20261220/20261220-182107.jpg", "frame", {"stamp": "20261220-182107"}),
        ("20261220/20261220-182107_panel.jpg", "panel", {"stamp": "20261220-182107"}),
        ("cooking/20261220/20261220-182107.jpg", "stove", {"stamp": "20261220-182107"}),
        (
            "knobs/hob_3/20261220-182107_color_turned.png",
            "knob",
            {"knob": "hob_3", "mode": "color", "state": "turned", "stamp": "20261220-182107"},
        ),
        (
            "learn/20261220-180123_hob_3/05_5/180335_1.png",
            "learn",
            {"run": "20261220-180123_hob_3", "step": 5, "label": "5"},
        ),
        ("20261220/log.jsonl", "data", {}),
        ("cooking/moments.json", "data", {}),
        ("learn/20261220-180123_hob_3/run.json", "data", {}),
        ("somewhere/else.bin", "other", {}),
        ("20261220/notes.jpg", "other", {}),
    ],
)
def test_every_kind_is_recognised(rel, kind, info):
    e = classify(rel, 10, 1766250000.0)
    assert e.kind == kind
    assert e.info == info
    if kind in ("frame", "panel", "stove", "knob"):
        assert e.time == "2026-12-20T18:21:07" and e.day == "20261220"
    if kind == "learn":
        assert e.time == "2026-12-20T18:03:35"


def jpg(path, w=64, h=48):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 128, np.uint8))


def tree(captures):
    """A small captures dir with every kind of file."""
    for s in ("182107", "182109", "182110"):
        jpg(captures / "20261220" / f"20261220-{s}.jpg", 320, 180)
        jpg(captures / "20261220" / f"20261220-{s}_panel.jpg")
    (captures / "20261220" / "log.jsonl").write_text(
        json.dumps(
            {
                "full_frame": True,
                "stamp": "20261220-182107",
                "mode": "color",
                "hob_on": True,
                "knobs": {"hob_3": {"level": "9"}},
                "lamps": {"hob": {"on": True}},
                "issues": ["knobs_covered"],
            }
        )
        + "\n"
    )
    jpg(captures / "cooking" / "20261220" / "20261220-182108.jpg")
    for i, state in enumerate(("zero", "turned", "unknown")):
        jpg(captures / "knobs" / "hob_3" / f"20261220-18210{i}_color_{state}.png", 40, 40)
    jpg(captures / "knobs" / "hob_1" / "20261219-101010_ir_unknown.png", 40, 40)
    jpg(captures / "learn" / "20261220-180123_hob_3" / "05_5" / "180335_0.png", 40, 40)
    (captures / "learn" / "20261220-180123_hob_3" / "run.json").write_text("{}")
    (captures / "cooking" / "moments.json").write_text("{}")
    (captures / "stray.bin").write_bytes(b"x")
    return (
        3 * 2 + 1 + 1 + 4 + 1 + 1 + 1 + 1
    )  # frames+panels, log, cooking photo, knobs, learn, run.json, moments, stray


@pytest.fixture
def app(tmp_path):
    layout = Layout(
        panel=(10, 10, 50, 30),
        lamps={"hob": Lamp((20, 20), ["hob"])},
        oven_window=(10, 40, 50, 60),
        knobs=[Knob("hob_3", "hob", 30, 20, 5, mark_deg=0.0)],
    )
    captures = tmp_path / "captures"
    n = tree(captures)
    client = TestClient(
        create_app(
            LiveState(), Calibration(layout=layout), USER, PASSWORD, tmp_path / "state", captures, None
        )
    )
    assert client.post("/api/login", json={"username": USER, "password": PASSWORD}).status_code == 200
    return client, captures, n


def test_summary_counts_every_file_like_the_diagnostics(app):
    client, _, n = app
    s = client.get("/api/files/summary").json()
    d = client.get("/api/diagnostics").json()["storage"]
    assert s["total"] == n == d["captures_files"]
    assert s["bytes"] == d["captures_bytes"]
    assert s["kinds"] == {
        "frame": 3,
        "stove": 1,
        "panel": 3,
        "knob": 4,
        "learn": 1,
        "sample": 0,
        "data": 3,
        "other": 1,
    }
    assert sum(s["kinds"].values()) == s["total"]
    assert s["knobs"] == {"hob_1": 1, "hob_3": 3}
    assert [d["day"] for d in s["days"]][:2] == ["20261220", "20261219"]


def test_paging_newest_first_and_filters(app):
    client, _, n = app
    seen, cursor = [], None
    while True:
        r = client.get("/api/files", params={"limit": 4} | ({"cursor": cursor} if cursor else {})).json()
        seen += r["items"]
        cursor = r["next"]
        if not cursor:
            break
    assert len(seen) == n and len({i["path"] for i in seen}) == n
    times = [i["time"] for i in seen]
    assert times == sorted(times, reverse=True)
    knobs = client.get("/api/files", params={"kind": "knob", "knob": "hob_3", "state": "turned"}).json()[
        "items"
    ]
    assert [k["path"] for k in knobs] == ["knobs/hob_3/20261220-182101_color_turned.png"]
    frames = client.get("/api/files", params={"kind": "frame", "day": "20261220"}).json()["items"]
    assert len(frames) == 3
    first = next(f for f in frames if f["stamp"] == "20261220-182107")
    assert first["check"]["levels"] == {"hob_3": "9"} and first["check"]["lamps"] == {"hob": True}
    assert client.get("/api/files", params={"kind": "nonsense"}).status_code == 400
    on = client.get("/api/files", params={"kind": "frame", "check": "on"}).json()["items"]
    assert [f["stamp"] for f in on] == ["20261220-182107"]
    assert client.get("/api/files", params={"check": "issues"}).json()["items"][0]["kind"] in (
        "frame",
        "panel",
    )


def test_new_files_do_not_shift_the_next_page(tmp_path):
    for i in range(5):
        jpg(tmp_path / "20261220" / f"20261220-10000{i}.jpg")
    index = FileIndex(tmp_path, refresh_s=0)
    page, cursor = select(index.entries(), limit=2)
    jpg(tmp_path / "20261220" / "20261220-235959.jpg")  # a newer one arrives
    rest, _ = select(index.entries(force=True), cursor=cursor, limit=10)
    assert [e.path for e in page + rest] == [f"20261220/20261220-10000{i}.jpg" for i in range(4, -1, -1)]


def test_thumbs_and_raw_files(app):
    client, _, _ = app
    r = client.get("/api/files/thumb/20261220/20261220-182107.jpg", params={"w": 100})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR).shape[1] == 100
    assert (
        client.get("/api/files/thumb/knobs/hob_3/20261220-182100_color_zero.png").headers["content-type"]
        == "image/png"
    )
    log = client.get("/api/files/raw/20261220/log.jsonl")
    assert (
        log.status_code == 200
        and "knobs_covered" in log.text
        and log.headers["content-type"].startswith("text/plain")
    )
    assert len(client.get("/api/files/raw/20261220/log.jsonl", params={"head": 10}).content) == 10
    assert client.get("/api/files/thumb/cooking/moments.json").status_code == 404  # not a picture


@pytest.mark.parametrize(
    "rel",
    [
        "../secret.txt",
        "20261220/../../secret.txt",
        ".hidden",
        "20261220/.x.jpg",
        "nope/none.jpg",
        "/etc/passwd",
    ],
)
def test_other_paths_are_refused(app, tmp_path, rel):
    client, captures, _ = app
    (tmp_path / "secret.txt").write_text("secret")
    assert resolve(captures, rel) is None
    assert client.get(f"/api/files/raw/{rel}").status_code == 404


def test_gallery_needs_login(tmp_path):
    layout = Layout(panel=(10, 10, 50, 30), lamps={}, oven_window=None, knobs=[])
    client = TestClient(
        create_app(
            LiveState(), Calibration(layout=layout), USER, PASSWORD, tmp_path / "s", tmp_path / "c", None
        )
    )
    assert client.get("/api/files/summary").status_code == 401
    assert client.get("/api/files/raw/x.json").status_code == 401


def test_summary_of_an_empty_dir(tmp_path):
    assert summary(FileIndex(tmp_path).entries())["total"] == 0


def test_corrections_and_imports_are_training_pictures():
    from stovewatch.files import classify

    e = classify("corrections/20261220/20261220-181500_knob_hob_1.png", 10, 0)
    assert (e.kind, e.info["element"], e.info["source"], e.time) == (
        "sample",
        "knob:hob_1",
        "correction",
        "2026-12-20T18:15:00",
    )
    assert classify("corrections/20261220/20261220-181500_window.png", 10, 0).info["element"] == "window"
    e = classify("import/knob/hob_2/abc123.jpg", 10, 0)
    assert (e.kind, e.info["element"], e.info["source"]) == ("sample", "knob:hob_2", "import")
    assert classify("import/window/abc.png", 10, 0).info["element"] == "window"
