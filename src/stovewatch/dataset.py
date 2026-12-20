"""Training pictures in and out: `stovewatch import-samples` / `export-samples`.

Format of a sample folder (export writes it, import reads it):

    <dir>/knob/<knob name>/<label>/<file>.jpg|png      e.g. knob/hob_1/3/a.png  (label = position)
    <dir>/lamp/<lamp name>/<label>/<file>              label on | off
    <dir>/covered/<knob name>/<label>/<file>           label yes | no (a hand or an object in front of the knob)
    <dir>/window/<label>/<file>                        oven light seen through the window: on | off
    <dir>/manifest.json                                optional, see below

Every picture is a crop of one element, cut like stovewatch cuts it (ml.element_crop):
- knob: a square around the knob centre with a side of 3.2 x the knob radius (learn.knob_crop),
- lamp: a square of 48 px around the lamp (at the camera's resolution),
- window: the oven window.

manifest.json, if there, lists the pictures instead of the folder names, with what is known about each:

    {"samples": [{"file": "knob/hob_1/3/a.png", "element": "knob:hob_1", "label": "3",
                  "light": {"mode": "color", "panel": 52.0}, "angle": 121.5}]}

Imported pictures are copied to <captures>/import/<kind>/<name>/<sha256>.<ext> and become samples with source
"import". The same picture is never added twice for an element (the file name is its content hash). Names of
another stove are mapped with --map (e.g. `--map knob:front_left=knob:hob_1`); only elements and labels of the
active setup are imported unless --all.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from stovewatch.layout import Layout
from stovewatch.store import Store

KINDS = ("knob", "lamp", "covered", "window")
EXTENSIONS = (".jpg", ".jpeg", ".png")
IMPORT_DIR = "import"
MANIFEST = "manifest.json"
_SAFE = re.compile(r"^[A-Za-z0-9_.+-]+$")  # element names and labels used as folder names


@dataclass
class Item:
    file: Path
    element: str
    label: str
    light: dict | None = None
    angle: float | None = None


@dataclass
class Result:
    added: Counter = field(default_factory=Counter)  # element -> new samples
    duplicates: int = 0
    skipped: Counter = field(default_factory=Counter)  # reason -> pictures

    def text(self) -> str:
        lines = [f"{e}: {n} new" for e, n in sorted(self.added.items())]
        lines.append(f"added {sum(self.added.values())}, already there {self.duplicates}")
        lines += [f"skipped {n}: {why}" for why, n in sorted(self.skipped.items())]
        return "\n".join(lines)


def element_folder(element: str) -> Path:
    """knob:hob_1 -> knob/hob_1, window -> window."""
    kind, _, name = element.partition(":")
    return Path(kind) / name if name else Path(kind)


def _from_folders(src: Path) -> list[Item]:
    items = []
    for kind in KINDS:
        base = src / kind
        if not base.is_dir():
            continue
        depth = 2 if kind == "window" else 3  # [name/]label/file
        for f in sorted(base.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in EXTENSIONS:
                continue
            parts = f.relative_to(base).parts
            if len(parts) != depth:
                continue
            element = kind if kind == "window" else f"{kind}:{parts[0]}"
            items.append(Item(f, element, parts[-2]))
    return items


def _from_manifest(src: Path) -> list[Item]:
    data = json.loads((src / MANIFEST).read_text())
    items = []
    for s in data.get("samples") or []:
        if not isinstance(s, dict) or not s.get("file") or not s.get("element") or s.get("label") is None:
            raise ValueError(f"{MANIFEST}: every sample needs file, element and label: {s}")
        path = (src / s["file"]).resolve()
        if src.resolve() not in path.parents:
            raise ValueError(f"{MANIFEST}: {s['file']} is outside the folder")
        angle = s.get("angle")
        items.append(
            Item(
                path,
                str(s["element"]),
                str(s["label"]),
                s.get("light") if isinstance(s.get("light"), dict) else None,
                float(angle) if isinstance(angle, (int, float)) else None,
            )
        )
    return items


def read_items(src: Path) -> list[Item]:
    """The pictures of a sample folder: from manifest.json if there, else from the folder names."""
    if not src.is_dir():
        raise ValueError(f"{src} is not a folder")
    return _from_manifest(src) if (src / MANIFEST).is_file() else _from_folders(src)


def parse_map(pairs: list[str] | None) -> dict[str, str]:
    out = {}
    for p in pairs or []:
        old, sep, new = p.partition("=")
        if not sep or not old or not new:
            raise ValueError(f"--map needs old=new, e.g. knob:front_left=knob:hob_1 (got {p!r})")
        out[old] = new
    return out


def import_samples(
    src: Path,
    store: Store,
    captures: Path,
    layout: Layout | None,
    rename: dict[str, str] | None = None,
    keep_unknown: bool = False,
    dry_run: bool = False,
) -> Result:
    """Copy the pictures of a sample folder into the captures and add them as samples (source "import").

    layout: the active setup; pictures of elements it does not have, or with labels its elements do not know, are
    skipped (keep_unknown: imported anyway, e.g. for a setup made later). dry_run: only count."""
    from stovewatch.ml import element_spec  # ml pulls in more; the module itself only needs it here

    rename = rename or {}
    result = Result()
    known: dict[str, set[str]] = {}  # element -> pictures it already has
    for item in read_items(src):
        element = rename.get(item.element, item.element)
        kind = element.partition(":")[0]
        if kind not in KINDS:
            result.skipped[f"unknown kind {kind!r} (one of {', '.join(KINDS)})"] += 1
            continue
        if not keep_unknown and layout is not None:
            spec = element_spec(layout, element)
            if spec is None:
                result.skipped[f"{element} is not part of this setup (use --map or --all)"] += 1
                continue
            if item.label not in spec["labels"]:
                result.skipped[f"{element}: label {item.label!r} unknown"] += 1
                continue
        if not item.file.is_file():
            result.skipped["file missing"] += 1
            continue
        img = cv2.imread(str(item.file))
        if img is None or not img.size:
            result.skipped["not a readable picture"] += 1
            continue
        data = item.file.read_bytes()
        ext = item.file.suffix.lower() if item.file.suffix.lower() in EXTENSIONS else ".png"
        rel = Path(IMPORT_DIR) / element_folder(element) / f"{hashlib.sha256(data).hexdigest()[:24]}{ext}"
        if element not in known:
            known[element] = {s["image"] for s in store.samples(element, include_excluded=True)}
        if str(rel) in known[element]:
            result.duplicates += 1
            continue
        known[element].add(str(rel))
        if dry_run:
            result.added[element] += 1
            continue
        target = captures / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(data)
        if store.add_sample(element, item.label, "import", str(rel), light=item.light, angle=item.angle):
            result.added[element] += 1
        else:
            result.duplicates += 1
    return result


def export_samples(
    store: Store,
    captures: Path,
    out: Path,
    elements: list[str] | None = None,
    sources: list[str] | None = None,
) -> Result:
    """Write the samples (crops only, never full frames) in the folder format above, with manifest.json."""
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    result = Result()
    manifest = []
    for s in store.samples():
        if (elements and s["element"] not in elements) or (sources and s["source"] not in sources):
            continue
        label = str(s["label"])
        if not _SAFE.match(label) or not all(_SAFE.match(p) for p in element_folder(s["element"]).parts):
            result.skipped["name not usable as a folder name"] += 1
            continue
        src = captures / s["image"]
        if not src.is_file():
            result.skipped["picture missing"] += 1
            continue
        rel = element_folder(s["element"]) / label / f"{s['id']}{src.suffix.lower()}"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / rel)
        manifest.append(
            {
                "file": rel.as_posix(),
                "element": s["element"],
                "label": label,
                "light": s.get("light"),
                "angle": s.get("angle"),
                "source": s["source"],
            }
        )
        result.added[s["element"]] += 1
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).write_text(json.dumps({"version": 1, "samples": manifest}, indent=1))
    return result
