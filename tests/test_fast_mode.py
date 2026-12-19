"""Back-to-back checks while someone is in the kitchen or the stove is on."""

from stovewatch.cli import fast_mode

OFF = {"hob": {"on": False}, "oven": {"on": False}}


def test_normal_interval_when_off_and_nobody_there():
    assert not fast_mode(OFF, occupied=False, last_motion=None, now=1000, after_motion=300)


def test_fast_while_occupied_and_for_a_while_after():
    assert fast_mode(OFF, occupied=True, last_motion=990, now=1000, after_motion=300)
    assert fast_mode(OFF, occupied=False, last_motion=800, now=1000, after_motion=300)
    assert not fast_mode(OFF, occupied=False, last_motion=600, now=1000, after_motion=300)


def test_fast_while_stove_on_even_without_motion_sensor():
    assert fast_mode({"hob": {"on": True}, "oven": {"on": False}}, False, None, 1000, 300)
    assert fast_mode({"hob": {"on": None}, "oven": {"on": True}}, False, None, 1000, 300)
