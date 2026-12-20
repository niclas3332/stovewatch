"""import-samples / export-samples: sample folder format, mapping, duplicates, dry run, manifest."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from stovewatch import dataset
from stovewatch.cli import main
from stovewatch.layout import Calibration
from stovewatch.store import Store

ROOT = Path(__file__).resolve().parents[1]


def layout():
    return Calibration.load(ROOT / "config" / "calibration" / "calibration.json").layout


def crop(path: Path, seed: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.random.default_rng(seed).integers(0, 255, (60, 60, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return path


def folder(tmp_path: Path) -> Path:
    """Pictures of another stove: its left knob is called front_left there."""
    src = tmp_path / "other"
    crop(src / "knob" / "front_left" / "0" / "a.png", 1)
    crop(src / "knob" / "front_left" / "3" / "b.png", 2)
    crop(src / "knob" / "front_left" / "42" / "c.png", 3)  # a position this stove's knob does not have
    crop(src / "lamp" / "hob" / "on" / "d.jpg", 4)
    crop(src / "window" / "off" / "e.png", 5)
    (src / "knob" / "front_left" / "3" / "notes.txt").write_text("not a picture")
    return src


def test_import_maps_names_checks_labels_and_skips_duplicates(tmp_path):
    store, captures = Store(tmp_path / "state"), tmp_path / "cap"
    src = folder(tmp_path)
    rename = dataset.parse_map(["knob:front_left=knob:hob_1"])
    r = dataset.import_samples(src, store, captures, layout(), rename=rename)
    assert dict(r.added) == {"knob:hob_1": 2, "lamp:hob": 1, "window": 1}
    assert sum(r.skipped.values()) == 1 and "label '42'" in next(iter(r.skipped))
    samples = store.samples("knob:hob_1")
    assert {s["label"] for s in samples} == {"0", "3"} and {s["source"] for s in samples} == {"import"}
    assert all((captures / s["image"]).is_file() for s in samples)
    assert all(s["image"].startswith("import/knob/hob_1/") for s in samples)
    again = dataset.import_samples(src, store, captures, layout(), rename=rename)
    assert sum(again.added.values()) == 0 and again.duplicates == 4


def test_unknown_elements_need_a_map_or_all(tmp_path):
    store, captures = Store(tmp_path / "state"), tmp_path / "cap"
    src = folder(tmp_path)
    r = dataset.import_samples(src, store, captures, layout())
    assert "knob:hob_1" not in r.added
    assert any("front_left is not part of this setup" in why for why in r.skipped)
    r = dataset.import_samples(src, store, captures, layout(), keep_unknown=True)
    assert r.added["knob:front_left"] == 3


def test_dry_run_changes_nothing(tmp_path):
    store, captures = Store(tmp_path / "state"), tmp_path / "cap"
    r = dataset.import_samples(folder(tmp_path), store, captures, layout(), dry_run=True)
    assert sum(r.added.values()) == 2  # lamp and window; the knob needs --map
    assert store.samples() == [] and not captures.exists()


def test_export_and_import_again_with_manifest(tmp_path):
    store, captures = Store(tmp_path / "state"), tmp_path / "cap"
    crop(captures / "learn" / "run" / "00_0" / "x.png", 7)
    crop(captures / "learn" / "run" / "01_1" / "y.png", 8)
    store.add_sample(
        "knob:hob_2", "0", "learn", "learn/run/00_0/x.png", light={"mode": "color", "panel": 50.0}
    )
    store.add_sample("knob:hob_2", "1", "learn", "learn/run/01_1/y.png", angle=31.5)
    store.add_sample("knob:hob_3", "1", "correction", "missing.png")
    out = tmp_path / "export"
    r = dataset.export_samples(store, captures, out, sources=["learn"])
    assert dict(r.added) == {"knob:hob_2": 2}
    manifest = json.loads((out / "manifest.json").read_text())["samples"]
    assert {m["file"].split("/")[2] for m in manifest} == {"0", "1"}
    assert any(m["angle"] == 31.5 for m in manifest) and any(m["light"] for m in manifest)
    with pytest.raises(ValueError, match="not empty"):
        dataset.export_samples(store, captures, out)

    other = Store(tmp_path / "state2")
    r = dataset.import_samples(out, other, tmp_path / "cap2", layout())
    assert r.added["knob:hob_2"] == 2
    by_label = {s["label"]: s for s in other.samples("knob:hob_2")}
    assert by_label["1"]["angle"] == 31.5 and by_label["0"]["light"]["panel"] == 50.0


def test_manifest_may_not_point_outside(tmp_path):
    src = tmp_path / "evil"
    src.mkdir()
    crop(tmp_path / "secret.png", 9)
    (src / "manifest.json").write_text(
        json.dumps({"samples": [{"file": "../secret.png", "element": "window", "label": "on"}]})
    )
    with pytest.raises(ValueError, match="outside"):
        dataset.import_samples(src, Store(tmp_path / "s"), tmp_path / "c", layout())


def test_cli_import_and_export(tmp_path, capsys):
    src = folder(tmp_path)
    base = ["--calibration", str(ROOT / "config" / "calibration"), "--captures", str(tmp_path / "cap")]
    state = ["--state", str(tmp_path / "state")]
    main([*base, "import-samples", str(src), *state, "--map", "knob:front_left=knob:hob_1"])
    out = capsys.readouterr().out
    assert "added 4" in out and "knob:hob_1: 2 new" in out
    main([*base, "export-samples", str(tmp_path / "exp"), *state, "--element", "knob:hob_1"])
    assert "knob:hob_1: 2 exported" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="old=new"):
        main([*base, "import-samples", str(src), *state, "--map", "nonsense"])
