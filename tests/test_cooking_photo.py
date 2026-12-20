"""Training data while cooking: full-size stove crop + settings line."""

import json

import numpy as np

from stovewatch.analyze import Status
from stovewatch.cli import save_cooking_photo


def test_photo_and_log_line(tmp_path):
    status = Status(
        time="2026-12-20T18:00:00+01:00",
        mode="color",
        stove_visible=True,
        panel_score=0.9,
        shift=(0, 0),
        hob_on=True,
        oven_on=False,
    )
    summary = {
        "hob": {"on": True, "since": "2026-12-20T17:50:00+01:00", "held": False, "levels": {"hob_4": "5"}},
        "oven": {"on": False, "since": None, "held": False, "temp": "0", "mode": "off"},
    }
    path = save_cooking_photo(np.zeros((40, 30, 3), np.uint8), status, summary, tmp_path)
    assert path.exists() and path.parent.parent.name == "cooking"
    line = json.loads((path.parent / "log.jsonl").read_text())
    assert line["file"] == path.name
    assert line["hob_levels"] == {"hob_4": "5"}
    assert line["oven_mode"] == "off"
