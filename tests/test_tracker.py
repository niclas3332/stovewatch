"""Sessions across checks: unknown checks must not end or restart a session."""

import json

from stovewatch.analyze import Status
from stovewatch.tracker import Tracker

PLATE_KNOBS = ["hob_1", "hob_2", "hob_3", "hob_4"]  # the plate knobs of the stove (layout.plates)


def status(time: str, hob_on, hob_4=None, oven_on=False) -> Status:
    knobs = {"hob_4": {"level": hob_4}} if hob_4 is not None else {}
    return Status(
        time=time,
        mode="color",
        stove_visible=hob_on is not None,
        panel_score=0.9,
        shift=(0, 0),
        hob_on=hob_on,
        oven_on=oven_on if hob_on is not None else None,
        knobs=knobs,
    )


def t(minute: int) -> str:
    return f"2026-12-20T18:{minute:02d}:00+01:00"


def twice(tr: Tracker, s: Status):
    """A change counts once a second check shows it too (it keeps the time of the first one)."""
    assert tr.update(s)[1] == [] or s.hob_on is None
    return tr.update(s)


def test_person_in_front_keeps_the_session(tmp_path):
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(t(0), False, "0"))
    summary, events = twice(tr, status(t(1), True, "5"))
    assert [e["event"] for e in events] == ["hob_on", "level"]
    assert summary["hob"]["since"] == t(1)

    # person in front: nothing can be read
    for m in (2, 3, 4):
        summary, events = tr.update(status(t(m), None))
        assert events == []
        assert summary["hob"]["on"] is True
        assert summary["hob"]["held"] is True
        assert summary["hob"]["since"] == t(1)
        assert summary["hob"]["level"] == "5"

    # person gone, still on 5: same session, no new events
    summary, events = tr.update(status(t(5), True, "5"))
    assert events == []
    assert summary["hob"]["since"] == t(1)
    assert summary["hob"]["held"] is False
    assert summary["hob"]["minutes"] == 4


def test_camera_offline_keeps_the_session(tmp_path):
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(t(0), True, "9"))
    summary, events = tr.update(None, now=t(30))
    assert events == []
    assert summary["hob"]["on"] is True
    assert summary["hob"]["held"] is True
    assert summary["hob"]["minutes"] == 30


def test_level_changed_while_hidden_is_reported_when_seen(tmp_path):
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(t(0), True, "5"))
    tr.update(status(t(1), None))
    summary, events = twice(tr, status(t(2), True, "2"))
    assert events == [{"time": t(2), "event": "level", "knob": "hob_4", "from": "5", "to": "2"}]
    assert summary["hob"]["since"] == t(0)
    assert summary["hob"]["level"] == "2"


def test_off_only_when_seen_off_and_logged(tmp_path):
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(t(0), True, "5"))
    tr.update(status(t(10), None))
    summary, events = twice(tr, status(t(25), False, "0"))
    assert events[0] == {"time": t(25), "event": "hob_off", "since": t(0), "minutes": 25, "why": []}
    assert summary["hob"]["on"] is False
    assert summary["hob"]["since"] is None
    log = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    # the very first level seen (5) is part of the session start, not a change
    assert [e["event"] for e in log] == ["hob_on", "hob_off", "level"]
    assert (log[2]["from"], log[2]["to"]) == ("5", "0")


def test_state_survives_restart(tmp_path):
    Tracker(tmp_path, PLATE_KNOBS).update(status(t(0), True, "7"))
    summary, _ = Tracker(tmp_path, PLATE_KNOBS).update(status(t(3), None))
    assert summary["hob"]["on"] is True
    assert summary["hob"]["since"] == t(0)
    assert summary["hob"]["level"] == "7"


def test_empty_state_file_after_power_loss_starts_fresh(tmp_path):
    (tmp_path / "tracker.json").write_text("")
    summary, _ = Tracker(tmp_path, PLATE_KNOBS).update(status(t(0), True, "3"))
    assert summary["hob"]["on"] is True
    assert list(tmp_path.glob("tracker.json.broken-*"))


def shaky(time: str, hob_on, hob_4=None, oven_on=False) -> Status:
    """A check with someone in front of the panel: its readings need a second look."""
    s = status(time, hob_on, hob_4, oven_on)
    s.issues = ["person_in_front"]
    return s


def sec(second: int) -> str:
    return f"2026-12-20T15:34:{second:02d}+01:00"


def test_single_shaky_reading_is_no_change(tmp_path):
    """2026-12-20 15:34: hob stays on 5, one frame with a person in front reads 6."""
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(sec(0), True, "5"))
    _, events = tr.update(shaky(sec(30), True, "6"))
    assert events == []
    tr.update(status(sec(32), None))  # hidden: the reading waits
    summary, events = tr.update(status(sec(38), True, "5"))
    assert events == []
    assert summary["hob"]["level"] == "5"


def test_shaky_reading_counts_when_seen_again_with_its_first_time(tmp_path):
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(sec(0), True, "5"))
    tr.update(shaky(sec(30), True, "6"))
    summary, events = tr.update(shaky(sec(31), True, "6"))
    assert events == [{"time": sec(30), "event": "level", "knob": "hob_4", "from": "5", "to": "6"}]
    assert summary["hob"]["level_since"]["hob_4"] == sec(30)


def test_single_shaky_oven_on_is_no_session(tmp_path):
    """15:35:18: stove hidden, one frame shows something bright at the oven lamp."""
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(sec(0), True, "5", oven_on=False))
    hidden = status(sec(18), None)
    hidden.oven_on, hidden.stove_visible = True, False
    _, events = tr.update(hidden)
    assert events == []
    summary, events = tr.update(status(sec(45), True, "5", oven_on=False))
    assert events == [] and summary["oven"]["on"] is False


def test_clear_reading_needs_a_second_check(tmp_path):
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(sec(0), True, "5"))
    _, events = tr.update(status(sec(10), True, "7"))
    assert events == []
    assert tr.pending  # the watch loop checks again at once
    _, events = tr.update(status(sec(11), True, "7"))
    assert [(e["time"], e["to"]) for e in events] == [(sec(10), "7")]


def test_single_overexposed_frame_is_no_session(tmp_path):
    """2026-12-20 16:54:21: kitchen light switched on, one overexposed frame made the notches look turned
    (hob and oven "on"), the next check two seconds later saw everything off."""
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(sec(0), False, "0"))
    bright = status(sec(21), True, "0", oven_on=True)
    bright.why = {"hob": ["notch:hob_1", "notch:hob_3"], "oven": ["notch:oven_function"]}
    _, events = tr.update(bright)
    assert events == []
    summary, events = tr.update(status(sec(23), False, "0"))
    assert events == [] and not tr.pending
    assert summary["hob"]["on"] is False and summary["oven"]["on"] is False


def test_on_event_carries_the_signals_of_the_first_sighting(tmp_path):
    tr = Tracker(tmp_path, PLATE_KNOBS)
    tr.update(status(sec(0), False, "0"))
    first = status(sec(10), True, "3")
    first.why = {"hob": ["lamp", "knob:hob_4:3"], "oven": []}
    tr.update(first)
    _, events = tr.update(status(sec(11), True, "3"))
    assert events[0] == {"time": sec(10), "event": "hob_on", "why": ["lamp", "knob:hob_4:3"]}
