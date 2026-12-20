"""Web API: login, status, history, cooking photos with labels."""

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from stovewatch.layout import Calibration, Knob, Lamp, Layout
from stovewatch.web import (
    LiveState,
    best_picture,
    check_token,
    create_app,
    current_run,
    make_token,
    mark_doubtful,
    mark_doubtful_events,
    photo_sessions,
    runs,
    sessions,
    switching_knobs,
)

USER, PASSWORD = "cam", "s3cret$pw"
ROOT = Path(__file__).resolve().parents[1]


def user_knobs() -> list[Knob]:
    """The knobs of the user's stove as its setup describes them (config/calibration: types, plates, positions,
    tables), all at the spot of the small test picture."""
    calib = Calibration.load(ROOT / "config" / "calibration" / "calibration.json")
    return [replace(k, cx=30, cy=20, r=5, mark_deg=0.0) for k in calib.layout.knobs]


# the knobs that switch hob and oven on, for the false-detection filter
SWITCHING = switching_knobs(Layout(panel=(0, 0, 1, 1), lamps={}, oven_window=None, knobs=user_knobs()))


@pytest.fixture
def setup(tmp_path):
    layout = Layout(
        panel=(10, 10, 50, 30),
        lamps={"hob": Lamp((20, 20), ["hob"])},
        oven_window=(10, 40, 50, 60),
        knobs=user_knobs(),
    )
    calib = Calibration(layout=layout)
    live = LiveState()
    state, captures = tmp_path / "state", tmp_path / "captures"
    app = create_app(live, calib, USER, PASSWORD, state, captures, None)
    return TestClient(app), live, state, captures


def login(client):
    r = client.post("/api/login", json={"username": USER, "password": PASSWORD})
    assert r.status_code == 200
    return client


def test_api_needs_login(setup):
    client, *_ = setup
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/photo").status_code == 401
    assert client.get("/api/session").status_code == 401


def test_wrong_password_and_lockout(setup):
    client, *_ = setup
    for _ in range(5):
        assert client.post("/api/login", json={"username": USER, "password": "x"}).status_code == 401
    # locked now, even with the right password
    assert client.post("/api/login", json={"username": USER, "password": PASSWORD}).status_code == 429


def test_token_is_signed_and_expires():
    secret = b"k" * 32
    token = make_token(secret, "cam", now=1000)
    assert check_token(secret, token, now=1001) == "cam"
    assert check_token(secret, token, now=1000 + 31 * 86400) is None
    assert check_token(b"other" * 7, token, now=1001) is None
    assert check_token(secret, token[:-4] + "AAAA", now=1001) is None


def test_status_and_photo(setup):
    client, live, *_ = setup
    login(client)
    assert client.get("/api/status").status_code == 503
    live.update(out={"time": "t", "hob": {"on": True}}, photo=b"\xff\xd8jpeg")
    assert client.get("/api/status").json()["hob"]["on"] is True
    r = client.get("/api/photo")
    assert r.headers["content-type"] == "image/jpeg" and r.content == b"\xff\xd8jpeg"


def test_history_sessions(setup):
    client, _, state, _ = setup
    state.mkdir(parents=True, exist_ok=True)
    events = [
        {"time": "2026-12-20T18:00:00+01:00", "event": "hob_on"},
        {"time": "2026-12-20T18:05:00+01:00", "event": "level", "knob": "hob_4", "from": "5", "to": "3"},
        {
            "time": "2026-12-20T18:30:00+01:00",
            "event": "hob_off",
            "since": "2026-12-20T18:00:00+01:00",
            "minutes": 30,
        },
    ]
    (state / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    login(client)
    r = client.get("/api/history", params={"day": "2026-12-20"}).json()
    assert r["days"] == ["2026-12-20"]
    assert len(r["sessions"]) == 1
    s = r["sessions"][0]
    assert (s["part"], s["minutes"], len(s["changes"])) == ("hob", 30, 1)
    assert client.get("/api/history", params={"day": "../x"}).status_code == 400


def test_cooking_photo_values_are_the_ones_read_in_that_picture(setup):
    """2026-12-20 23:48:20: the picture shows the temperature knob at 0, the log line said 100 (the tracker still
    held it, the change waited for the next check). A photo shows what was read in it; the tracker's values stay
    as "tracked"; photos without readings per picture say their values come from the history."""
    import cv2

    client, _, _, captures = setup
    day = captures / "cooking" / "20261220"
    day.mkdir(parents=True)
    tracked = {
        "hob_on": False,
        "hob_levels": {"hob_4": "0"},
        "oven_on": False,
        "oven_temp": "100",
        "oven_mode": "off",
    }
    rows = [
        # logged since 2026-12-21: the values of the picture itself
        {
            "file": "20261220-234830.jpg",
            **tracked,
            "read": {**tracked, "oven_temp": "0", "hob_levels": {"hob_4": None}},
        },
        # 2026-12-20 evening: the knob details of the picture only
        {
            "file": "20261220-234820.jpg",
            **tracked,
            "knobs": {"oven_temp": {"state": "zero", "level": "0"}, "hob_4": {}},
        },
        # older: nothing per picture
        {"file": "20261220-180000.jpg", **tracked},
    ]
    for r in rows:
        cv2.imwrite(str(day / r["file"]), np.zeros((100, 80, 3), np.uint8))
    (day / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    login(client)
    photos = {p["file"]: p for p in client.get("/api/cooking/20261220").json()["photos"]}
    new, evening, old = (photos[r["file"]] for r in rows)
    assert (new["values"], new["oven_temp"], new["hob_levels"]) == ("picture", "0", {"hob_4": None})
    assert new["tracked"]["oven_temp"] == "100"
    assert (evening["values"], evening["oven_temp"], evening["hob_levels"]) == (
        "picture",
        "0",
        {"hob_4": None},
    )
    assert (old["values"], old["oven_temp"]) == ("history", "100")


def test_open_session_counts_minutes_until_now():
    s = sessions([{"time": "2026-12-20T18:00:00+01:00", "event": "oven_on"}], now="2026-12-20T18:45:00+01:00")
    assert s[0]["end"] is None and s[0]["minutes"] == 45


def test_cooking_photos_and_labels(setup):
    client, _, _, captures = setup
    day = captures / "cooking" / "20261220"
    day.mkdir(parents=True)
    import cv2

    cv2.imwrite(str(day / "20261220-180000.jpg"), np.zeros((100, 80, 3), np.uint8))
    (day / "log.jsonl").write_text(
        json.dumps({"file": "20261220-180000.jpg", "hob_levels": {"hob_4": "7"}}) + "\n"
    )
    login(client)
    assert client.get("/api/cooking").json()["days"] == [{"day": "20261220", "count": 1, "labeled": 0}]
    photos = client.get("/api/cooking/20261220").json()["photos"]
    assert photos[0]["label"] is None and photos[0]["hob_levels"] == {"hob_4": "7"}
    thumb = client.get("/api/cooking/20261220/20261220-180000.jpg", params={"w": 64})
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"

    url = "/api/cooking/20261220/20261220-180000.jpg/label"
    assert client.put(url, json={"label": "burnt"}).status_code == 200
    assert client.get("/api/cooking/20261220").json()["photos"][0]["label"] == "burnt"
    assert client.put(url, json={"label": "nonsense"}).status_code == 400
    assert client.put(url, json={"label": None}).status_code == 200
    assert client.get("/api/cooking/20261220").json()["photos"][0]["label"] is None

    # no way out of the captures folder
    assert client.get("/api/cooking/..%2F..%2Fstate/x.jpg").status_code in (400, 404)
    assert client.get("/api/cooking/20261220/..%2Flog.jsonl").status_code in (400, 404)


def test_diagnostics(setup):
    client, live, *_ = setup
    login(client)
    live.update(
        out={
            "mode": "color",
            "shift": [0, 0],
            "knobs": {"hob_4": {"state": "zero", "angle": 0, "level": "0"}},
        },
        frame=np.zeros((80, 80, 3), np.uint8),
    )
    d = client.get("/api/diagnostics").json()
    assert d["check"]["mode"] == "color" and "captures_bytes" in d["storage"]
    assert client.get("/api/diagnostics/overlay").headers["content-type"] == "image/jpeg"


def test_static_files_without_login(tmp_path):
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("<html>app</html>")
    (web / "favicon.svg").write_text("<svg/>")
    layout = Layout(panel=(10, 10, 50, 30), lamps={}, oven_window=(10, 40, 50, 60), knobs=[])
    app = create_app(
        LiveState(), Calibration(layout=layout), USER, PASSWORD, tmp_path / "s", tmp_path / "c", web
    )
    client = TestClient(app)
    r = client.get("/favicon.svg")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")
    assert client.get("/history").text == "<html>app</html>"  # SPA route
    assert client.get("/../../etc/passwd").text == "<html>app</html>"


def test_history_events_get_the_saved_frame(setup):
    client, _, state, captures = setup
    state.mkdir(parents=True, exist_ok=True)
    events = [
        {"time": "2026-12-20T03:29:14+01:00", "event": "hob_on"},
        {
            "time": "2026-12-20T03:29:15+01:00",
            "event": "hob_off",
            "since": "2026-12-20T03:29:14+01:00",
            "minutes": 0,
        },
        {"time": "2026-12-20T05:00:00+01:00", "event": "oven_on"},  # no frame nearby
    ]
    (state / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    day = captures / "20261220"
    day.mkdir(parents=True)
    import cv2

    for name in ["20261220-032915.jpg", "20261220-032915_panel.jpg", "20261220-032916.jpg"]:
        cv2.imwrite(str(day / name), np.zeros((40, 60, 3), np.uint8))
    login(client)
    r = client.get("/api/history", params={"day": "2026-12-20"}).json()
    assert [e.get("photo") for e in r["events"]] == ["20261220-032915.jpg", "20261220-032916.jpg", None]
    assert r["sessions"][0]["start_photo"] == "20261220-032915.jpg"
    assert client.get("/api/frames/20261220/20261220-032915.jpg", params={"w": 64}).status_code == 200
    assert client.get("/api/frames/20261220/20261220-032915.jpg", params={"panel": 1}).status_code == 200
    assert client.get("/api/frames/20261220/20261220-032916.jpg", params={"panel": 1}).status_code == 404
    assert client.get("/api/frames/20261220/..%2Fx.jpg").status_code in (400, 404)


def test_stove_layout(setup):
    client, *_ = setup
    login(client)
    s = client.get("/api/stove").json()
    assert s["plates"] == {
        "hob_1": "front_left",
        "hob_2": "back_left",
        "hob_3": "back_right",
        "hob_4": "front_right",
    }
    assert s["vessels"] == ["none", "pot", "pot_lid", "pan", "other", "object"]
    assert s["labels"] == ["ok", "smoke", "burnt", "boiling_over"]


def _cooking_day(captures, names):
    import cv2

    day = captures / "cooking" / "20261220"
    day.mkdir(parents=True)
    for n in names:
        cv2.imwrite(str(day / n), np.zeros((20, 20, 3), np.uint8))
    (day / "log.jsonl").write_text("".join(json.dumps({"file": n}) + "\n" for n in names))
    return day


def test_plates_per_photo_and_for_many_photos(setup):
    client, _, _, captures = setup
    names = ["20261220-180000.jpg", "20261220-180010.jpg", "20261220-180020.jpg"]
    _cooking_day(captures, names)
    login(client)
    plates = {"front_right": {"vessel": "pan", "state": "burnt"}, "back_right": {"vessel": "pot_lid"}}
    r = client.put("/api/cooking/20261220/plates", json={"files": names[:2], "plates": plates})
    assert r.status_code == 200
    photos = client.get("/api/cooking/20261220").json()["photos"]
    assert [p["plates"] for p in photos] == [plates, plates, {}]
    assert client.get("/api/cooking").json()["days"][0]["labeled"] == 2

    # the photo label stays independent of the plates
    client.put(f"/api/cooking/20261220/{names[0]}/label", json={"label": "smoke"})
    p0 = client.get("/api/cooking/20261220").json()["photos"][0]
    assert p0["label"] == "smoke" and p0["plates"] == plates

    # empty plates remove them again
    client.put("/api/cooking/20261220/plates", json={"files": [names[1]], "plates": {}})
    assert client.get("/api/cooking/20261220").json()["photos"][1]["plates"] == {}


@pytest.mark.parametrize(
    "body",
    [
        {"files": ["20261220-180000.jpg"], "plates": {"middle": {"vessel": "pot"}}},
        {"files": ["20261220-180000.jpg"], "plates": {"front_left": {"vessel": "bucket"}}},
        {"files": ["20261220-180000.jpg"], "plates": {"front_left": {"state": "fine"}}},
        {"files": ["20261220-180000.jpg"], "plates": {"front_left": {"vessel": "pot", "extra": 1}}},
        {"files": ["../x.jpg"], "plates": {}},
        {"files": ["20261220-235959.jpg"], "plates": {}},  # does not exist
    ],
)
def test_plates_are_checked(setup, body):
    client, _, _, captures = setup
    _cooking_day(captures, ["20261220-180000.jpg"])
    login(client)
    assert client.put("/api/cooking/20261220/plates", json=body).status_code in (400, 404)


def test_old_string_labels_still_load(setup):
    client, _, _, captures = setup
    day = _cooking_day(captures, ["20261220-180000.jpg"])
    (day / "labels.json").write_text(json.dumps({"20261220-180000.jpg": "burnt"}))
    login(client)
    p = client.get("/api/cooking/20261220").json()["photos"][0]
    assert p["label"] == "burnt" and p["plates"] == {}


@pytest.fixture
def scaled(tmp_path):
    """App whose layout has the knob tables, for corrections."""
    layout = Layout(
        panel=(10, 10, 50, 30),
        lamps={},
        oven_window=(10, 40, 50, 60),
        knobs=user_knobs(),
        scales={
            "hob": [
                (0, "0"),
                (46, "1"),
                (74, "2"),
                (98, "3"),
                (120, "4"),
                (143, "5"),
                (171, "6"),
                (198, "7"),
                (233, "8"),
                (272, "9"),
            ],
            "oven_temp": [
                (0, "0"),
                (45, "50"),
                (93, "100"),
                (133, "150"),
                (174, "200"),
                (227, "250"),
                (304, "max"),
            ],
            "oven_function": [
                (0, "off"),
                (72, "top_bottom_heat"),
                (140, "fan"),
                (196, "grill"),
                (274, "grill_fan"),
            ],
        },
    )
    captures = tmp_path / "captures"
    app = create_app(LiveState(), Calibration(layout=layout), USER, PASSWORD, tmp_path / "s", captures, None)
    return login(TestClient(app)), captures


def test_stove_lists_vessels_and_settings(scaled):
    client, _ = scaled
    s = client.get("/api/stove").json()
    assert s["vessels"] == ["none", "pot", "pot_lid", "pan", "other", "object"]
    assert s["settings"] == {
        "hob": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
        "oven_temp": ["0", "50", "100", "150", "200", "250", "max"],
        "oven_mode": ["off", "top_bottom_heat", "fan", "grill", "grill_fan"],
    }


def test_object_is_a_vessel(scaled):
    client, captures = scaled
    _cooking_day(captures, ["20261220-180000.jpg"])
    body = {"files": ["20261220-180000.jpg"], "plates": {"back_right": {"vessel": "object"}}}
    assert client.put("/api/cooking/20261220/plates", json=body).status_code == 200


def test_correct_detected_settings(scaled):
    client, captures = scaled
    _cooking_day(captures, ["20261220-180000.jpg", "20261220-180010.jpg"])
    url = "/api/cooking/20261220/20261220-180000.jpg/fix"
    fix = {"levels": {"front_right": "8"}, "oven_temp": "200", "oven_mode": "fan"}
    assert client.put(url, json={"fix": fix}).status_code == 200
    photos = client.get("/api/cooking/20261220").json()["photos"]
    assert photos[0]["fix"] == fix and photos[1]["fix"] == {}
    assert client.get("/api/cooking").json()["days"][0]["labeled"] == 1

    for bad in (
        {"levels": {"front_right": "10"}},
        {"levels": {"middle": "3"}},
        {"oven_temp": "180"},
        {"oven_mode": "steam"},
        {"weather": "sunny"},
    ):
        assert client.put(url, json={"fix": bad}).status_code == 400, bad

    assert client.put(url, json={"fix": {}}).status_code == 200
    assert client.get("/api/cooking/20261220").json()["photos"][0]["fix"] == {}


def test_stove_lists_knob_dials(scaled):
    """Angles of every knob position, for drawing the knobs in the UI."""
    client, _ = scaled
    dials = client.get("/api/stove").json()["dials"]
    assert dials["hob"][:3] == [[0, "0"], [46, "1"], [74, "2"]]
    assert dials["oven_temp"][-1] == [304, "max"]
    assert dials["oven_mode"][2] == [140, "fan"]


def ev(time, event, **kw):
    return {"time": f"2026-12-20T{time}+01:00", "event": event, **kw}


RUN = [
    ev("12:00:00", "hob_on"),
    ev("12:20:00", "hob_off", since="2026-12-20T12:00:00+01:00", minutes=20),  # earlier run
    ev("18:05:10", "hob_on"),
    ev("18:05:10", "level", knob="hob_3", **{"from": "0", "to": "7"}),
    ev("18:10:02", "oven_on"),
    ev("18:10:02", "oven_temp", **{"from": "0", "to": "200"}),
    ev("18:20:00", "hob_off", since="2026-12-20T18:05:10+01:00", minutes=15),  # oven still on
]


def test_current_run_covers_overlapping_parts():
    run = current_run(RUN, now="2026-12-20T18:30:10+01:00")
    assert run["active"] is True
    assert (run["start"], run["end"], run["minutes"]) == ("2026-12-20T18:05:10+01:00", None, 25)
    assert [e["event"] for e in run["events"]] == ["hob_on", "level", "oven_on", "oven_temp", "hob_off"]


def test_finished_run_and_no_run():
    run = current_run([*RUN, ev("18:40:00", "oven_off", minutes=30)], now="2026-12-20T19:00:00+01:00")
    assert run["active"] is False
    assert (run["end"], run["minutes"], len(run["events"])) == ("2026-12-20T18:40:00+01:00", 34, 6)
    assert current_run([], now="2026-12-20T19:00:00+01:00") is None


def test_run_endpoint(setup):
    client, _, state, _ = setup
    state.mkdir(parents=True, exist_ok=True)
    (state / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in RUN))
    login(client)
    run = client.get("/api/run").json()
    assert run["active"] is True and run["events"][0]["event"] == "hob_on"


def test_all_saved_frames_per_day(setup):
    """Every full frame of a day with what the check saw; frames without a log line still show up."""
    client, _, _, captures = setup
    d = captures / "20261220"
    d.mkdir(parents=True)
    for f in ("20261220-180000.jpg", "20261220-180000_panel.jpg", "20261220-190000.jpg"):
        (d / f).write_bytes(b"\xff\xd8jpeg")
    lines = [
        {"stamp": "20261220-175900", "full_frame": False, "time": "x"},  # knob crops only, no frame
        {
            "stamp": "20261220-180000",
            "full_frame": True,
            "time": "2026-12-20T18:00:00+01:00",
            "mode": "color",
            "hob_on": True,
            "oven_on": False,
            "knobs": {"hob_4": {"state": "turned", "level": "7"}, "oven_temp": {"state": "unknown"}},
            "oven_temp": "0",
            "oven_mode": "off",
            "person": True,
            "issues": ["person_in_front"],
            "camera": "in_place",
        },
    ]
    (d / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    login(client)
    assert client.get("/api/frames").json() == [{"day": "20261220", "count": 2}]
    rows = client.get("/api/frames/20261220").json()
    assert [r["file"] for r in rows] == ["20261220-180000.jpg", "20261220-190000.jpg"]
    first, second = rows
    assert first["levels"] == {"hob_4": "7", "oven_temp": None}
    assert (first["hob_on"], first["person"], first["issues"]) == (True, True, ["person_in_front"])
    assert second["time"] == "2026-12-20T19:00:00" and second["mode"] is None
    assert client.get("/api/frames/2026-12").status_code == 400


def test_thumbnails_decode_small(tmp_path):
    """Thumbnails of 4K frames are decoded at reduced size (memory), and still come out at the asked width."""
    from stovewatch.web import jpeg_response, jpeg_size

    img = np.zeros((200, 400, 3), np.uint8)
    img[:, 200:] = 255
    path = tmp_path / "f.jpg"
    path.write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
    assert jpeg_size(path.read_bytes()) == (400, 200)
    assert jpeg_size(b"not a jpeg") is None
    for w in (100, 150, 400):
        out = cv2.imdecode(np.frombuffer(jpeg_response(path, w).body, np.uint8), cv2.IMREAD_COLOR)
        assert out.shape[1] == w and out.shape[0] == w // 2
    empty = tmp_path / "empty.jpg"  # left behind when the NAS froze while writing
    empty.write_bytes(b"")
    with pytest.raises(HTTPException) as err:
        jpeg_response(empty, 100)
    assert err.value.status_code == 404


def status_line(time, oven="zero", hob="zero", mode="color", visible=True):
    """One line of captures/<day>/log.jsonl as far as the false-detection filter reads it."""
    knobs = {"oven_function": {"state": oven, "level": "off" if oven == "zero" else "grill"}}
    knobs |= {"oven_temp": {"state": "zero", "level": "0"}, "hob_4": {"state": hob, "level": "0"}}
    return {"time": f"2026-12-20T{time}+01:00", "mode": mode, "stove_visible": visible, "knobs": knobs}


def write_log(captures, lines):
    d = captures / "20261220"
    d.mkdir(parents=True, exist_ok=True)
    (d / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


# 09:07 daylight on the oven glass, knobs at 0: false. 18:00 oven really on (knob turned).
# 03:00 dark (knobs not readable): cannot tell, stays.
DAY = [
    ev("03:00:00", "oven_on"),
    ev("03:05:00", "oven_off", minutes=5),
    ev("09:07:51", "oven_on"),
    ev("09:12:22", "oven_off", minutes=4),
    ev("18:00:00", "oven_on"),
    ev("18:00:00", "oven_mode", **{"from": "off", "to": "grill"}),
    ev("18:30:00", "oven_off", minutes=30),
]
DAY_LOG = [
    status_line("03:00:00", mode="dark", visible=None),
    status_line("09:07:51"),
    status_line("09:10:00"),
    status_line("09:12:22"),
    status_line("18:00:00", oven="turned"),
    status_line("18:30:00"),
]


def test_false_detection_knobs_at_zero_the_whole_time(tmp_path):
    write_log(tmp_path, DAY_LOG)
    marked = mark_doubtful(sessions(DAY), tmp_path, switching=SWITCHING)
    assert [(s["start"][11:16], s["doubtful"]) for s in marked] == [
        ("03:00", False),
        ("09:07", True),
        ("18:00", False),
    ]


def test_running_session_and_hob_lines_are_never_doubtful(tmp_path):
    write_log(tmp_path, [status_line("10:00:00"), status_line("10:01:00", hob="turned")])
    events = [ev("10:00:00", "oven_on"), ev("10:00:30", "hob_on"), ev("10:02:00", "hob_off", minutes=1)]
    marked = mark_doubtful(sessions(events), tmp_path, switching=SWITCHING)
    assert [(s["part"], s["doubtful"]) for s in marked] == [("oven", False), ("hob", False)]


def test_last_run_skips_false_detections(tmp_path):
    write_log(tmp_path, [*DAY_LOG, status_line("19:00:00"), status_line("19:01:00")])
    events = [*DAY, ev("19:00:00", "oven_on"), ev("19:01:00", "oven_off", minutes=1)]
    run = current_run(events, "2026-12-20T20:00:00+01:00", tmp_path, switching=SWITCHING)
    assert (run["start"], run["end"]) == ("2026-12-20T18:00:00+01:00", "2026-12-20T18:30:00+01:00")
    assert "doubtful" not in run["events"][0]
    assert current_run(events, "2026-12-20T20:00:00+01:00")["start"].endswith("19:00:00+01:00")  # unfiltered


def test_history_marks_false_detections(setup):
    client, _, state, captures = setup
    state.mkdir(parents=True, exist_ok=True)
    (state / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in DAY))
    write_log(captures, DAY_LOG)
    login(client)
    h = client.get("/api/history?day=2026-12-20").json()
    assert [s["doubtful"] for s in h["sessions"]] == [False, True, False]
    assert [e["doubtful"] for e in h["events"]] == [False, False, True, True, False, False, False]


def photo(time, **kw):
    return {"file": f"20261220-{time.replace(':', '')}.jpg", "time": f"2026-12-20T{time}+01:00", **kw}


def test_cooking_photos_grouped_by_run(tmp_path):
    """Newest run first, photos inside a run oldest first; a false run is marked; stray photos by gaps."""
    write_log(tmp_path, DAY_LOG)
    all_runs = runs(mark_doubtful(sessions(DAY), tmp_path, switching=SWITCHING))
    photos = [
        photo("18:20:00"),
        photo("09:08:00"),
        photo("18:00:10"),
        photo("09:10:00"),
        photo("21:00:00", hob_on=True),  # no run recorded
        photo("21:03:00", hob_on=True),
        photo("21:30:00", oven_on=True),  # more than 5 min later: own group
    ]
    groups = photo_sessions(photos, all_runs)
    assert [(g["start"][11:16], g["doubtful"], g["parts"]) for g in groups] == [
        ("21:30", False, ["oven"]),
        ("21:00", False, ["hob"]),
        ("18:00", False, ["oven"]),
        ("09:07", True, ["oven"]),
    ]
    assert groups[2]["files"] == ["20261220-180010.jpg", "20261220-182000.jpg"]
    assert groups[1]["files"] == ["20261220-210000.jpg", "20261220-210300.jpg"]


def test_cooking_day_returns_sessions(setup):
    client, _, state, captures = setup
    state.mkdir(parents=True, exist_ok=True)
    (state / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in DAY))
    write_log(captures, DAY_LOG)
    d = captures / "cooking" / "20261220"
    d.mkdir(parents=True)
    rows = [photo("09:08:00", oven_on=True), photo("18:00:10", oven_on=True)]
    for r in rows:
        (d / r["file"]).write_bytes(b"\xff\xd8jpeg")
    (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    login(client)
    data = client.get("/api/cooking/20261220").json()
    assert [(g["doubtful"], g["files"]) for g in data["sessions"]] == [
        (False, ["20261220-180010.jpg"]),
        (True, ["20261220-090800.jpg"]),
    ]


def test_only_temperature_turned_is_a_false_oven_session(tmp_path):
    """03:28: the temperature knob turned 0 -> 100 -> 0, the function knob stayed at off. "Oven on" was wrong,
    the temperature changes were right and stay visible."""
    temp = {"oven_temp": {"state": "turned", "level": "100"}}
    write_log(tmp_path, [status_line("03:28:39") | {"knobs": status_line("03:28:39")["knobs"] | temp}])
    events = [
        ev("03:28:39", "oven_on"),
        ev("03:28:39", "oven_temp", **{"from": "0", "to": "100"}),
        ev("03:29:14", "oven_temp", **{"from": "100", "to": "0"}),
        ev("03:29:14", "oven_off", minutes=0),
    ]
    marked = mark_doubtful(sessions(events), tmp_path, switching=SWITCHING)
    assert marked[0]["doubtful"] is True
    flags = [(e["event"], e["doubtful"]) for e in mark_doubtful_events(events, marked)]
    assert flags == [("oven_on", True), ("oven_temp", False), ("oven_temp", False), ("oven_off", True)]


COOKING = [
    ev("15:32:03", "hob_on"),
    ev("15:32:04", "level", knob="hob_4", **{"from": "0", "to": "5"}),
    ev("15:34:30", "level", knob="hob_4", **{"from": "5", "to": "6"}),  # misread, person in front
    ev("15:34:38", "level", knob="hob_4", **{"from": "6", "to": "5"}),
    ev("15:35:18", "oven_on"),  # misread
    ev("15:35:45", "oven_off", since="2026-12-20T15:35:18+01:00", minutes=0),
    ev("15:50:00", "hob_off", since="2026-12-20T15:32:03+01:00", minutes=17),
]


def _write_events(state, events):
    state.mkdir(parents=True, exist_ok=True)
    (state / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_events_marked_wrong(setup):
    client, _, state, _ = setup
    _write_events(state, COOKING)
    login(client)
    r = client.put("/api/events/wrong", json={"events": [COOKING[2], COOKING[3]], "wrong": True})
    assert r.status_code == 200
    h = client.get("/api/history?day=2026-12-20").json()
    assert [e["wrong"] for e in h["events"]] == [False, False, True, True, False, False, False]
    assert [c["to"] for c in h["sessions"][0]["changes"]] == ["5"]  # the 5 -> 6 -> 5 pair is gone

    # "oven on" and its "off" wrong: no oven session any more, also not in the run log
    client.put("/api/events/wrong", json={"events": [COOKING[4], COOKING[5]], "wrong": True})
    h = client.get("/api/history?day=2026-12-20").json()
    assert [s["part"] for s in h["sessions"]] == ["hob"]
    oven = next(m for m in h["moments"] if m["events"][0]["event"] == "oven_on")
    assert oven["counts"] is False and oven["state"]["oven_on"] is None
    run = client.get("/api/run").json()
    assert [e["event"] for e in run["events"]] == ["hob_on", "level", "hob_off"]

    # undo
    client.put("/api/events/wrong", json={"events": [COOKING[4], COOKING[5]], "wrong": False})
    assert [s["part"] for s in client.get("/api/history?day=2026-12-20").json()["sessions"]] == [
        "hob",
        "oven",
    ]


def test_events_wrong_is_checked(setup):
    client, _, state, _ = setup
    _write_events(state, COOKING)
    login(client)
    assert client.put("/api/events/wrong", json={"events": [], "wrong": True}).status_code == 400
    assert client.put("/api/events/wrong", json={"events": [COOKING[0]], "wrong": "yes"}).status_code == 400
    other = ev("09:00:00", "hob_on")
    assert client.put("/api/events/wrong", json={"events": [other], "wrong": True}).status_code == 404


def test_history_moments(setup):
    """Each check with events is one moment: the stove afterwards, newest first; hidden events change nothing."""
    client, _, state, _ = setup
    _write_events(state, COOKING)
    login(client)
    client.put("/api/events/wrong", json={"events": [COOKING[2], COOKING[3]], "wrong": True})
    moments = client.get("/api/history?day=2026-12-20").json()["moments"]
    assert [m["start"][11:19] for m in moments] == [
        "15:50:00",
        "15:35:45",
        "15:35:18",
        "15:34:38",
        "15:34:30",
        "15:32:03",
    ]
    first = moments[-1]
    assert [e["event"] for e in first["events"]] == ["hob_on", "level"]  # 15:32:03 + :04 = one check
    assert first["state"]["levels"] == {"hob_4": "5"} and first["state"]["hob_on"] is True
    assert first["end"] == "2026-12-20T15:35:18+01:00"  # next moment that counts (the wrong pair does not)
    wrong = moments[3]
    assert wrong["counts"] is False and wrong["events"][0]["wrong"] is True
    assert wrong["state"]["levels"] == {"hob_4": "5"}


def test_moment_picture_skips_the_person(setup):
    """The picture of a moment: the first one after it without anybody in front."""
    client, _, state, captures = setup
    _write_events(state, COOKING)
    d = captures / "cooking" / "20261220"
    d.mkdir(parents=True)
    rows = [
        photo("15:32:05") | {"person": True, "issues": ["person_in_front"]},
        photo("15:32:30") | {"person": False, "issues": ["knobs_covered"]},
        photo("15:33:00") | {"person": False, "issues": []},
    ]
    for r in rows:
        (d / r["file"]).write_bytes(b"\xff\xd8jpeg")
    (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    login(client)
    moments = client.get("/api/history?day=2026-12-20").json()["moments"]
    assert moments[-1]["picture"]["file"] == "20261220-153300.jpg"
    assert moments[-1]["picture"]["kind"] == "cooking"
    assert moments[0]["picture"] is None  # 15:50: nothing after it


def test_moment_picture_stays_inside_the_moment():
    """The picture shows the stove as the moment says, never a later state (user 2026-12-20: "hob_3 0 -> 9" showed
    the picture of 18:21:29 with hob_3 already at 5). Inside the moment: clear, else no person, else the first."""
    t0 = datetime(2026, 12, 20, 15, 39, 37).astimezone()

    def pic(sec, person, clear=False):
        return {"time": t0 + timedelta(seconds=sec), "file": f"{sec}.jpg", "person": person, "clear": clear}

    end = t0 + timedelta(seconds=11)
    busy = [pic(-1, True), pic(5, True), pic(24, False, clear=True)]
    assert (
        best_picture(busy, t0, end)["file"] == "-1.jpg"
    )  # the check itself, not the clear one after the next
    assert best_picture([pic(3, True), pic(8, False, clear=True)], t0, end)["file"] == "8.jpg"
    assert best_picture([pic(5, True), pic(9, False)], t0, end)["file"] == "9.jpg"  # no clear one: no person
    assert best_picture([pic(5, True), pic(30, True)], t0, end)["file"] == "5.jpg"
    assert best_picture([pic(700, False, clear=True)], t0, None) is None  # too late


def test_label_a_moment(scaled):
    """A label on a moment fills in the cooking photos until the next moment; vessels carry on, own entries win."""
    client, captures = scaled
    _write_events(captures.parent / "s", COOKING)  # state dir of the scaled app
    d = captures / "cooking" / "20261220"
    d.mkdir(parents=True, exist_ok=True)
    rows = [
        photo("15:33:00", hob_levels={"hob_4": "5"}),
        photo("15:34:33", hob_levels={"hob_4": "6"}),  # misread level in the photo row
        photo("15:40:00"),  # after the next moment (15:35:45)
        photo("16:30:00"),  # hob off
    ]
    for r in rows:
        (d / r["file"]).write_bytes(b"\xff\xd8jpeg")
    (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    login(client)
    client.put(
        "/api/cooking/20261220/plates",
        json={"files": ["20261220-153433.jpg"], "plates": {"front_right": {"state": "smoke"}}},
    )
    client.put("/api/events/wrong", json={"events": [COOKING[2], COOKING[3]], "wrong": True})
    body = {
        "start": "2026-12-20T15:32:03+01:00",
        "fix": {"levels": {"front_right": "5"}},
        "plates": {"front_right": {"vessel": "pot_lid", "state": "ok"}},
    }
    assert client.put("/api/history/label", json=body).status_code == 200

    photos = {p["file"]: p for p in client.get("/api/cooking/20261220").json()["photos"]}
    first, second, later, off = (photos[r["file"]] for r in rows)
    assert first["from_history"] is True
    assert first["fix"] == {"levels": {"front_right": "5"}}
    assert first["plates"] == {"front_right": {"vessel": "pot_lid", "state": "ok"}}
    assert second["plates"] == {"front_right": {"state": "smoke"}}  # own entry wins
    assert second["fix"]["levels"] == {"front_right": "5"}
    assert (
        later["plates"] == body["plates"] and later["fix"] == {}
    )  # vessel carries on, the level fix does not
    assert "from_history" not in off and off["plates"] == {}

    moments = client.get("/api/history?day=2026-12-20").json()["moments"]
    assert moments[-1]["label"] == {"fix": body["fix"], "plates": body["plates"]}
    assert moments[0]["plates"] == {}  # hob off: vessels end

    # empty label removes it; bad values and unknown times are refused
    client.put("/api/history/label", json={"start": body["start"], "fix": {}, "plates": {}})
    assert client.get("/api/history?day=2026-12-20").json()["moments"][-1]["label"] is None
    bad = body | {"fix": {"levels": {"front_right": "12"}}}
    assert client.put("/api/history/label", json=bad).status_code == 400
    assert client.put("/api/history/label", json=body | {"start": "gestern"}).status_code == 404


def test_on_and_off_of_one_part_are_separate_moments(setup):
    """2026-12-20 16:54:21/23: "hob on" and "hob off" two seconds apart were shown as one entry. Each now gets its own
    moment; old events get their signals from the log line of the check that saw them."""
    client, _, state, captures = setup
    on, off = "2026-12-20T16:54:21+01:00", "2026-12-20T16:54:23+01:00"
    _write_events(
        state,
        [
            {"time": on, "event": "hob_on"},
            {"time": off, "event": "hob_off", "since": on, "minutes": 0},
        ],
    )
    d = captures / "20261220"
    d.mkdir(parents=True)
    zero = {f"hob_{i}": {"state": "zero", "level": "0"} for i in (1, 2, 3)}  # the other plates of the stove
    lines = [
        {
            "time": on,
            "lamps": {"hob": {"on": False}},
            "knobs": zero | {"hob_4": {"state": "turned", "level": "0"}},
        },
        {
            "time": off,
            "lamps": {"hob": {"on": False}},
            "knobs": zero | {"hob_4": {"state": "zero", "level": "0"}},
        },
    ]
    (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    login(client)
    moments = client.get("/api/history?day=2026-12-20").json()["moments"]
    assert [[e["event"] for e in m["events"]] for m in moments] == [["hob_off"], ["hob_on"]]
    assert (
        moments[1]["events"][0]["why"] == []
    )  # "turned" at level 0: an old notch reading, no reason any more
    assert moments[0]["events"][0]["why"] == ["lamp_off", "knobs_zero"]


def test_saved_frame_shows_lamps_and_oven_light(setup):
    """/frames draws the indicator lamps and the oven light of the check (hidden stove: no window reading)."""
    client, _, _, captures = setup
    d = captures / "20261220"
    d.mkdir(parents=True)
    for f in ("20261220-180000.jpg", "20261220-180100.jpg"):
        (d / f).write_bytes(b"\xff\xd8jpeg")
    lines = [
        {
            "stamp": "20261220-180000",
            "full_frame": True,
            "time": "2026-12-20T18:00:00+01:00",
            "lamps": {"hob": {"on": True, "peak": 255, "contrast": 203}, "oven": {"on": False}},
            "oven_window": {"lit": False, "brightness": 25.4, "ratio": 0.48},
        },
        {
            "stamp": "20261220-180100",
            "full_frame": True,
            "time": "2026-12-20T18:01:00+01:00",
            "oven_window": {},
        },
    ]
    (d / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    login(client)
    first, second = client.get("/api/frames/20261220").json()
    assert first["lamps"] == {"hob": True, "oven": False}
    assert first["oven_window"] == {"lit": False, "ratio": 0.48}
    assert second["lamps"] == {} and second["oven_window"] is None


def test_audio_stream(tmp_path, monkeypatch):
    """/api/audio passes the MP3 of ffmpeg through; without a camera there is no sound; login required."""
    import stovewatch.web as web
    from stovewatch.camera import CameraConfig, audio_cmd

    cam = CameraConfig("192.0.2.1", "u", "p")
    assert "h264Preview_01_sub" in audio_cmd(cam)[audio_cmd(cam).index("-i") + 1]  # sound from the sub stream
    monkeypatch.setattr(web, "audio_cmd", lambda cfg: ["sh", "-c", "printf 'ID3mp3data'"])
    layout = Layout(panel=(10, 10, 50, 30), lamps={}, oven_window=(10, 40, 50, 60), knobs=[])
    calib = Calibration(layout=layout)
    with_cam = TestClient(
        create_app(LiveState(), calib, USER, PASSWORD, tmp_path / "s", tmp_path / "c", None, cam)
    )
    assert with_cam.get("/api/audio").status_code == 401
    login(with_cam)
    r = with_cam.get("/api/audio")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg" and r.content == b"ID3mp3data"
    for _ in range(web.MAX_LISTENERS + 1):  # every finished stream frees its place
        assert with_cam.get("/api/audio").status_code == 200

    no_cam = login(
        TestClient(create_app(LiveState(), calib, USER, PASSWORD, tmp_path / "s", tmp_path / "c", None))
    )
    assert no_cam.get("/api/audio").status_code == 404
