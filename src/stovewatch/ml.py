"""Machine learning on top of the classic detection: knob positions (and lamps, oven light, covered knobs) from a
pretrained image backbone plus small heads trained for this one installation.

Backbone: DINOv2-small (ONNX export of facebook/dinov2-small, Apache 2.0), downloaded on first use into the models
dir and checked by sha256. Input: the crop of an element, resized to 224 px. Features: the 16x16 patch grid pooled
to 4x4 (6144 values, "grid") and the CLS token (384, "cls").
(Phase 0, 2026-12-20: best of DINOv2 / MobileNet v3 / v4 x features x heads on 1148 labelled knob frames:
97.1 % exact, by light <35: 83 %, <65: 97 %, <110: 99 %, >=110: 94 %.)

Heads, one per element (store.py samples):
- knob:<name>   logistic regression over the positions (grid features), ensembled with a ridge regression of the
                angle (sin, cos). Training pictures are augmented: the cap turned to the angles of the neighbour
                positions (label = that neighbour) and by +-6 degrees, and light variants (darker, brighter, warmer,
                colder, dark + noise, overexposed). Corrections get no light variants (single odd frames got worse
                with them in Phase 0).
- lamp:<name>, window, covered:<knob>   logistic regression on the CLS token ("on"/"off", "yes"/"no").

Quality: cross validation grouped by learning run / correction day, per light (learn.light_text of the panel
brightness). A reading is "reliable" only in light the model was tested in (MIN_BUCKET_N pictures there) and with a
confidence at or above the one where the test reached TARGET_ACCURACY. Anywhere else (e.g. darkness, or light no
picture was taken in) the classic detection or the lamps decide. With a single learning run the test pictures are
near copies of training pictures (same few seconds): metrics["optimistic"] says so.

A new model replaces the active one only if it is not worse (GUARD_TOLERANCE); otherwise it is kept inactive.

Training runs in its own process (`stovewatch train`, low CPU priority), started by Trainer. The watch loop only
reads (Reader): a knob is embedded again only when its crop changed or REFRESH_S passed (~0.2 s per crop on the
2-core server).
"""

from __future__ import annotations

import json
import math
import sqlite3
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stovewatch import vision
from stovewatch.layout import Knob, Layout, knob_positions
from stovewatch.learn import knob_crop, light_text
from stovewatch.person import ensure_model
from stovewatch.store import Store

BACKBONES = {
    "dinov2s": {
        "file": "dinov2s.onnx",
        "url": "https://huggingface.co/onnx-community/dinov2-small/resolve/main/onnx/model.onnx",
        "sha256": "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a",
        "size": 224,
        "grid": 4,  # patch grid pooled to grid x grid
    }
}
DEFAULT_BACKBONE = "dinov2s"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BATCH = 16

TARGET_ACCURACY = 0.98  # reliable: the test reached this accuracy at or above the confidence threshold ...
MIN_BUCKET_N = 10  # ... with at least this many test pictures in that light ...
MIN_COVERAGE = 0.5  # ... and at least this share of them above the threshold
CONF_FLOOR = 0.5  # threshold when every test reading of a light was right
GUARD_TOLERANCE = (
    0.02  # a new model may be this much less accurate in the test (more, harder data) and still win
)
MIN_SAMPLES = 8  # per element
MIN_PER_CLASS = 4  # lamp / window / covered: pictures per label
NEIGHBOUR_MAX_DEG = 60.0
JITTER_DEG = (-6.0, 6.0)
REG_TURNS = (-16.0, -12.0, -8.0, -4.0, 4.0, 8.0, 12.0, 16.0)
VOTE_SIGMA_DEG = 12.0
LAMP_CROP = (
    3.0  # lamp crop: square of 2 * LAMP_CROP lamp radii around the lamp (24 px for the default 8 px lamp)
)

REFRESH_S = 300.0  # embed a knob again after this long even if its crop looks the same
CHANGE_DIFF = 4.0  # mean grey difference of the 24 px thumbnails that counts as a changed crop
MAX_WRONG = 1000  # wrong test readings kept per model (metrics["wrong_pred"])
DEBOUNCE_S = 60.0  # training starts this long after the last request (several corrections in a row: one run)
TRAIN_TIMEOUT_S = 6 * 3600

ML_DIR = "ml"


# -- backbone ------------------------------------------------------------------------------------------------


def pool(x: np.ndarray, n: int) -> np.ndarray:
    """Adaptive average pooling of an (H, W, C) map to (n, n, C)."""
    h, w = x.shape[:2]
    ys = [(h * i // n, -(-h * (i + 1) // n)) for i in range(n)]
    xs = [(w * i // n, -(-w * (i + 1) // n)) for i in range(n)]
    return np.stack([np.stack([x[a:b, c:d].mean((0, 1)) for c, d in xs]) for a, b in ys])


def prep(crops: list[np.ndarray], size: int) -> np.ndarray:
    out = []
    for c in crops:
        rgb = cv2.cvtColor(cv2.resize(c, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        out.append(((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))
    return np.stack(out)


class Backbone:
    """DINOv2-small through onnxruntime. embed() -> (n, split + cls) float32: [grid features | CLS token]."""

    def __init__(self, models_dir: Path, name: str = DEFAULT_BACKBONE, threads: int = 2):
        self.name = name
        self.spec = BACKBONES[name]
        self.path = models_dir / self.spec["file"]
        self.threads = threads
        self.split = 6144  # grid features first, CLS after
        self._session = None
        self.lock = threading.Lock()

    def ready(self) -> bool:
        return self.path.is_file()

    def ensure(self) -> Path:
        """Download the model file if it is missing (checksum verified before it is used)."""
        return ensure_model(self.path, self.spec["url"], self.spec["sha256"])

    def _get(self):
        if self._session is None:
            import onnxruntime as ort  # only where the ML runs

            so = ort.SessionOptions()
            so.intra_op_num_threads = self.threads
            so.inter_op_num_threads = 1
            self._session = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
        return self._session

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        size, g = self.spec["size"], self.spec["grid"]
        out = []
        with self.lock:
            session = self._get()
            for i in range(0, len(crops), BATCH):
                h = session.run(None, {"pixel_values": prep(crops[i : i + BATCH], size)})[0]
                cls, patches = h[:, 0], h[:, 1:]
                side = round(math.sqrt(patches.shape[1]))
                grid = np.stack([pool(p.reshape(side, side, -1), g) for p in patches]).reshape(len(h), -1)
                out.append(np.concatenate([grid, cls], 1).astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, self.split + 384), np.float32)


# -- crops and augmentation ----------------------------------------------------------------------------------


def find_knob(lay: Layout, name: str) -> Knob | None:
    return next((k for k in lay.knobs if k.name == name), None)


def element_crop(frame: np.ndarray, lay: Layout, element: str, shift: tuple[int, int]) -> np.ndarray | None:
    """The picture an element is judged on: knob crop (same cut as the learning pictures), a square around a lamp,
    the oven window. None if the element is not part of this layout."""
    kind, _, name = element.partition(":")
    dx, dy = shift
    h, w = frame.shape[:2]
    if kind in ("knob", "covered"):
        k = find_knob(lay, name)
        return None if k is None else knob_crop(frame, k, shift)
    if kind == "lamp":
        lamp = lay.lamps.get(name)
        if lamp is None:
            return None
        x, y = lamp.pos[0] + dx, lamp.pos[1] + dy
        half = max(4, round(LAMP_CROP * lamp.r))
        return frame[max(0, y - half) : y + half, max(0, x - half) : x + half]
    if kind == "window" and lay.oven_window:
        x0, y0, x1, y1 = lay.oven_window
        return frame[max(0, y0 + dy) : min(h, y1 + dy), max(0, x0 + dx) : min(w, x1 + dx)]
    return None


def element_spec(lay: Layout, element: str) -> dict | None:
    """What a head of this element predicts: kind "knob" (positions, angle table) or "class" (labels)."""
    kind, _, name = element.partition(":")
    if kind == "knob":
        k = find_knob(lay, name)
        if k is None:
            return None
        table = {label: float(a) for a, label in lay.scales.get(k.scale or "", [])}
        return {"kind": "knob", "labels": knob_positions(k, lay), "table": table}
    if kind == "covered" and find_knob(lay, name):
        return {"kind": "class", "labels": ["no", "yes"]}
    if kind == "lamp" and name in lay.lamps:
        return {"kind": "class", "labels": ["off", "on"]}
    if kind == "window" and lay.oven_window:
        return {"kind": "class", "labels": ["off", "on"]}
    return None


def elements_of(lay: Layout) -> list[str]:
    """Every element a model can be trained for with this layout."""
    out = [f"knob:{k.name}" for k in lay.knobs] + [f"covered:{k.name}" for k in lay.knobs]
    out += [f"lamp:{n}" for n in lay.lamps]
    return out + (["window"] if lay.oven_window else [])


def circ(a: float, b: float) -> float:
    return (a - b + 180) % 360 - 180


def rotate_cap(crop: np.ndarray, delta_cw: float) -> np.ndarray:
    """Turn the cap (circle of ~1.05 r; the crop is 1.6 r to each side) clockwise by delta degrees; the panel around
    it stays."""
    h, w = crop.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -delta_cw, 1.0)
    rot = cv2.warpAffine(crop, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    r = w / 2 / 1.6
    yy, xx = np.mgrid[:h, :w] + 0.5
    mask = np.clip((r * 1.05 - np.hypot(xx - w / 2, yy - h / 2)) / 2.0 + 0.5, 0, 1)[..., None]
    return (rot * mask + crop * (1 - mask)).astype(np.uint8)


PHOTO_VARIANTS = 6


def photo(crop: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Light variant k: darker, brighter (gamma), warmer, colder, dark + noise, overexposed."""
    f = crop.astype(np.float32) / 255
    if k == 0:
        out = f**0.55
    elif k == 1:
        out = f**1.8
    elif k == 2:
        out = f * np.array([0.8, 1.0, 1.2], np.float32)
    elif k == 3:
        out = f * np.array([1.2, 1.0, 0.85], np.float32)
    elif k == 4:
        out = f * 0.45 + np.random.default_rng(seed).normal(0, 0.025, f.shape).astype(np.float32)
    else:
        out = f * 1.6
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def variant(crop: np.ndarray, name: str, seed: int) -> np.ndarray:
    """Variant names: "o" (as it is), "r<deg>" (cap turned), "p<k>" (light), combined with "|": "r+6.0|p2"."""
    out = crop
    for part in name.split("|"):
        if part.startswith("r"):
            out = rotate_cap(out, float(part[1:]))
        elif part.startswith("p"):
            out = photo(out, int(part[1:]), seed)
    return out


def turn(d: float) -> str:
    return f"r{d:+.1f}"


# -- feature cache -------------------------------------------------------------------------------------------


class FeatureCache:
    """Backbone features per (picture, variant), state/ml/features.db (float16). Pictures never change."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS feats (backbone TEXT, key TEXT, data BLOB, PRIMARY KEY (backbone, key))"
            )

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def get(self, backbone: str, keys: list[str]) -> dict[str, np.ndarray]:
        out = {}
        with self._db() as db:
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                rows = db.execute(
                    f"SELECT key, data FROM feats WHERE backbone = ? AND key IN ({','.join('?' * len(part))})",
                    [backbone, *part],
                )
                for key, data in rows:
                    out[key] = np.frombuffer(data, np.float16).astype(np.float32)
        return out

    def put(self, backbone: str, items: dict[str, np.ndarray]) -> None:
        with self._db() as db:
            db.executemany(
                "INSERT OR REPLACE INTO feats (backbone, key, data) VALUES (?, ?, ?)",
                [(backbone, k, v.astype(np.float16).tobytes()) for k, v in items.items()],
            )


class Features:
    """Features of sample pictures and their variants: from the cache, the rest computed with the backbone."""

    def __init__(
        self, backbone, cache: FeatureCache, captures: Path, log: Callable[[str], None] | None = None
    ):
        self.backbone = backbone
        self.cache = cache
        self.captures = captures
        self.log = log or (lambda msg: None)
        self.computed = 0

    def image(self, sample: dict) -> np.ndarray | None:
        img = cv2.imread(str(self.captures / sample["image"]))
        return img if img is not None and img.size else None

    def __call__(self, items: list[tuple[dict, str]]) -> np.ndarray:
        keys = [f"{s['image']}|{v}" for s, v in items]
        have = self.cache.get(self.backbone.name, sorted(set(keys)))
        todo: dict[str, tuple[dict, str]] = {}
        for k, (s, v) in zip(keys, items, strict=True):
            if k not in have and k not in todo:
                todo[k] = (s, v)
        missing = [(k, s, v) for k, (s, v) in todo.items()]
        images: dict[str, np.ndarray | None] = {}
        for i in range(0, len(missing), BATCH * 4):
            part = missing[i : i + BATCH * 4]
            crops = []
            for _, s, v in part:
                if s["image"] not in images:
                    images[s["image"]] = self.image(s)
                img = images[s["image"]]
                assert img is not None, s["image"]
                crops.append(variant(img, v, zlib.crc32(f"{s['image']}|{v}".encode())))
            feats = self.backbone.embed(crops)
            # same precision as from the cache, so a model does not depend on what was cached before
            new = {
                k: f.astype(np.float16).astype(np.float32) for (k, _, _), f in zip(part, feats, strict=True)
            }
            self.cache.put(self.backbone.name, new)
            have |= new
            self.computed += len(part)
            self.log(f"embedded {i + len(part)}/{len(missing)} pictures")
        return np.stack([have[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)


# -- heads ---------------------------------------------------------------------------------------------------


@dataclass
class Linear:
    """Standardise, then a linear map: what sklearn's StandardScaler + LogisticRegression / Ridge compute."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.scale) @ self.coef.T + self.intercept

    @classmethod
    def of(cls, pipe) -> Linear:
        scaler, model = pipe[0], pipe[-1]
        coef = np.atleast_2d(model.coef_).astype(np.float32)
        return cls(
            scaler.mean_.astype(np.float32),
            scaler.scale_.astype(np.float32),
            coef,
            np.atleast_1d(model.intercept_).astype(np.float32),
        )


def softmax(z: np.ndarray) -> np.ndarray:
    if z.shape[1] == 1:  # binary logistic regression: one column for the second class
        p = 1 / (1 + np.exp(-z[:, 0]))
        return np.stack([1 - p, p], 1)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@dataclass
class Head:
    element: str
    kind: str  # "knob" / "class"
    part: str  # "grid" / "cls": which features
    classes: list[str]
    clf: Linear
    reg: Linear | None = None  # knobs: angle regression (sin, cos)
    angles: dict[str, float] = field(default_factory=dict)  # label -> table angle (ensemble vote)
    metrics: dict = field(default_factory=dict)

    def features(self, x: np.ndarray, split: int) -> np.ndarray:
        return x[:, :split] if self.part == "grid" else x[:, split:]

    def predict(self, x: np.ndarray, split: int) -> list[tuple[str, float, float | None]]:
        """(label, confidence, regressed angle) per row."""
        f = self.features(x, split)
        p = softmax(self.clf(f))
        ang: list[float | None] = [None] * len(f)
        if self.reg is not None and self.angles:
            sc = self.reg(f)
            ang = list((np.degrees(np.arctan2(sc[:, 0], sc[:, 1])) + 360) % 360)
            vote = np.array(
                [
                    [
                        math.exp(-0.5 * (circ(a, self.angles[c]) / VOTE_SIGMA_DEG) ** 2)
                        if c in self.angles
                        else 0.0
                        for c in self.classes
                    ]
                    for a in ang
                ]
            )
            p = p * (0.25 + vote)
            p = p / p.sum(1, keepdims=True)
        best = p.argmax(1)
        return [
            (self.classes[int(b)], float(p[i, b]), None if ang[i] is None else round(float(ang[i]), 1))
            for i, b in enumerate(best)
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"clf_{k}": getattr(self.clf, k) for k in ("mean", "scale", "coef", "intercept")}
        if self.reg is not None:
            arrays |= {f"reg_{k}": getattr(self.reg, k) for k in ("mean", "scale", "coef", "intercept")}
        meta = {
            "element": self.element,
            "kind": self.kind,
            "part": self.part,
            "classes": self.classes,
            "angles": self.angles,
            "metrics": self.metrics,
        }
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Head:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            clf = Linear(*(z[f"clf_{k}"] for k in ("mean", "scale", "coef", "intercept")))
            reg = (
                Linear(*(z[f"reg_{k}"] for k in ("mean", "scale", "coef", "intercept")))
                if "reg_coef" in z
                else None
            )
        return cls(
            meta["element"],
            meta["kind"],
            meta["part"],
            meta["classes"],
            clf,
            reg,
            meta["angles"],
            meta["metrics"],
        )


# -- training ------------------------------------------------------------------------------------------------


def sample_light(s: dict) -> str | None:
    light = s.get("light") or {}
    if light.get("mode") not in (None, "color"):
        return light.get("mode")
    return light.get("text") or light_text(light.get("panel"))


def knob_items(spec: dict, samples: list[dict], photos: bool) -> tuple[list, list]:
    """Training rows of a knob head: (sample, variant, label) for the classifier, (sample, variant, angle) for the
    angle regression (only where the angle is known)."""
    labels, table = spec["labels"], spec["table"]
    cls_rows, reg_rows = [], []
    for s in samples:
        label = s["label"]
        a = s.get("angle")
        a = float(a) if a is not None else table.get(label)
        rows = [(s, "o", label)]
        if a is not None:
            i = labels.index(label)
            for j in (i - 1, i + 1):
                if 0 <= j < len(labels) and labels[j] in table:
                    d = circ(table[labels[j]], a)
                    if abs(d) <= NEIGHBOUR_MAX_DEG:
                        rows.append((s, turn(d), labels[j]))
            rows += [(s, turn(d), label) for d in JITTER_DEG]
            reg_rows += [(s, "o", a)] + [(s, turn(d), a + d) for d in REG_TURNS]
        if photos and s["source"] == "learn":
            rows += [
                (x, f"{v}|p{k}" if v != "o" else f"p{k}", lab)
                for x, v, lab in rows
                for k in range(PHOTO_VARIANTS)
            ]
            if a is not None:
                reg_rows += [(s, f"p{k}", a) for k in range(PHOTO_VARIANTS)]
        cls_rows += rows
    return cls_rows, reg_rows


def class_items(samples: list[dict]) -> list:
    return [(s, "o", s["label"]) for s in samples]


def fit(
    element: str, spec: dict, samples: list[dict], feats: Features, split: int, photos: bool = True
) -> Head:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if spec["kind"] == "knob":
        rows, reg_rows = knob_items(spec, samples, photos)
        part = "grid"
    else:
        rows, reg_rows = class_items(samples), []
        part = "cls"
    x = feats([(s, v) for s, v, _ in rows])
    x = x[:, :split] if part == "grid" else x[:, split:]
    y = [lab for _, _, lab in rows]
    clf = make_pipeline(StandardScaler(), LogisticRegression(alpha=2.0, max_iter=3000)).fit(x, y)
    reg = None
    if len({a for _, _, a in reg_rows}) >= 2 and len({s["label"] for s, _, _ in reg_rows}) >= 2:
        xr = feats([(s, v) for s, v, _ in reg_rows])[:, :split]
        rad = np.radians([a for _, _, a in reg_rows])
        reg = Linear.of(
            make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(
                xr, np.stack([np.sin(rad), np.cos(rad)], 1)
            )
        )
    angles = {lab: a for lab, a in spec.get("table", {}).items()} if reg is not None else {}
    return Head(element, spec["kind"], part, [str(c) for c in clf.classes_], Linear.of(clf), reg, angles)


def groups_of(samples: list[dict]) -> list[str]:
    """Pictures that were taken together: one learning run, or the corrections of one day."""
    return [s.get("run") or f"{s['source']}:{(s.get('created') or '')[:10]}" for s in samples]


def folds(samples: list[dict]) -> tuple[list[list[int]], bool]:
    """Test folds (indexes) and whether they are optimistic (no independent groups: the pictures of one learning
    step are split over the folds, so near copies are in training and test)."""
    groups = groups_of(samples)
    names = sorted(set(groups))
    # Whole groups are held out only if none of them is most of the pictures: one learning run (30 pictures) next to
    # a correction and a confirmation from today would otherwise be tested by a model trained on just those two
    # (that fold cannot be trained, so the learning pictures and their light were never tested at all).
    largest = max((groups.count(g) for g in names), default=0)
    if len(names) >= 3 and largest <= len(samples) / 2:
        k = min(5, len(names))
        by = {g: i % k for i, g in enumerate(names)}
        return [[i for i, g in enumerate(groups) if by[g] == f] for f in range(k)], False
    seen: dict[str, int] = {}
    fold = []
    for s in samples:
        n = seen.get(s["label"], 0)
        seen[s["label"]] = n + 1
        fold.append(n % 3)
    return [[i for i, f in enumerate(fold) if f == j] for j in range(3)], True


def score(rows: list[dict], labels: list[str], optimistic: bool) -> dict:
    """rows: {label, pred, conf, light} of the test pictures. Accuracy overall and per light, with the confidence
    threshold above which the readings in that light count as reliable."""
    n = len(rows)
    order = {lab: i for i, lab in enumerate(labels)}

    def pm1(r):
        return r["pred"] in order and r["label"] in order and abs(order[r["pred"]] - order[r["label"]]) <= 1

    buckets = {}
    for light in sorted({r["light"] or "unknown" for r in rows}):
        br = sorted((r for r in rows if (r["light"] or "unknown") == light), key=lambda r: -r["conf"])
        ok = [r["pred"] == r["label"] for r in br]
        best = 0
        for k in range(1, len(br) + 1):
            if sum(ok[:k]) / k >= TARGET_ACCURACY:
                best = k
        # Only one position tested in this light (e.g. only "off" pictures taken while the stove was off): the test
        # cannot show that the model tells positions apart there, a model that reads "dim = off" would pass it.
        kinds = len({r["label"] for r in br})
        reliable = (
            light != "unknown"
            and len(br) >= MIN_BUCKET_N
            and best >= math.ceil(MIN_COVERAGE * len(br))
            and kinds >= 2
        )
        buckets[light] = {
            "n": len(br),
            "kinds": kinds,  # different true values among the test pictures
            "accuracy": round(sum(ok) / len(br), 3),
            # every test reading of this light within the target: no evidence for a cut-off above CONF_FLOOR.
            # Rounded down: 0.99952 must not become 1.000, which no reading ever reaches.
            "threshold": math.floor(
                (min(br[-1]["conf"], CONF_FLOOR) if best == len(br) else br[best - 1]["conf"]) * 1e5
            )
            / 1e5
            if best
            else None,
            "coverage": round(best / len(br), 3),
            "reliable": reliable,
        }
    return {
        "n": n,
        "accuracy": round(sum(r["pred"] == r["label"] for r in rows) / n, 3) if n else None,
        "pm1": round(sum(pm1(r) for r in rows) / n, 3) if n else None,
        "optimistic": optimistic,
        "buckets": buckets,
        "labels": {
            lab: sum(r["label"] == lab for r in rows)
            for lab in labels
            if any(r["label"] == lab for r in rows)
        },
    }


def usable(spec: dict, samples: list[dict]) -> str | None:
    """Why there is not enough to train on (None: enough)."""
    labels = {s["label"] for s in samples}
    if len(samples) < MIN_SAMPLES:
        return f"too few pictures ({len(samples)} of {MIN_SAMPLES})"
    if len(labels) < 2:
        return "only one label"
    if spec["kind"] == "class":
        few = [lab for lab in spec["labels"] if sum(s["label"] == lab for s in samples) < MIN_PER_CLASS]
        if few:
            return f"too few pictures of {', '.join(few)} (at least {MIN_PER_CLASS} each)"
    return None


def evaluate(element: str, spec: dict, samples: list[dict], feats: Features, split: int) -> dict:
    """Cross validation: train on the other folds, test on the original pictures of one fold."""
    test_folds, optimistic = folds(samples)
    rows = []
    for test in test_folds:
        if not test:
            continue
        held = set(test)
        train = [s for i, s in enumerate(samples) if i not in held]
        if len({s["label"] for s in train}) < 2:
            continue
        head = fit(element, spec, train, feats, split)
        tested = [samples[i] for i in test]
        x = feats([(s, "o") for s in tested])
        for s, (pred, conf, _) in zip(tested, head.predict(x, split), strict=True):
            rows.append(
                {"label": s["label"], "pred": pred, "conf": conf, "light": sample_light(s), "id": s["id"]}
            )
    metrics = score(rows, spec["labels"], optimistic)
    wrong = [r for r in rows if r["pred"] != r["label"]]
    metrics["wrong"] = [r["id"] for r in wrong][:50]
    # what the test read on each wrong picture (training data page: "model disagrees"), id -> [label, confidence]
    metrics["wrong_pred"] = {str(r["id"]): [r["pred"], round(r["conf"], 3)] for r in wrong[:MAX_WRONG]}
    return metrics


def better(metrics: dict, active: dict | None, classes: list[str]) -> tuple[bool, str]:
    """Does the new model replace the active one? Not if its test accuracy is clearly lower."""
    if not active:
        return True, "first model"
    old = active.get("metrics") or {}
    if old.get("classes") and old["classes"] != classes:
        return True, "positions changed"
    if any("kinds" not in b for b in (old.get("buckets") or {}).values()):
        # tested before a light needed more than one position: its "counts in this light" is not comparable
        return True, "old model tested under older rules"
    new_acc, old_acc = metrics.get("accuracy"), old.get("accuracy")
    if old_acc is None or new_acc is None:
        return True, "no test result to compare"
    # an accuracy from a few test pictures says little: a test with far more pictures is not compared with it
    old_n, new_n = old.get("n"), metrics.get("n")
    if old_n is not None and new_n is not None and (old_n < MIN_BUCKET_N or new_n >= 2 * old_n):
        return True, f"test accuracy {new_acc:.3f} on {new_n} pictures (before {old_acc:.3f} on only {old_n})"
    if new_acc >= old_acc - GUARD_TOLERANCE:
        return True, f"test accuracy {new_acc:.3f} (before {old_acc:.3f})"
    return False, f"worse: test accuracy {new_acc:.3f} < {old_acc:.3f}"


def _time(iso: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(iso) if iso else None
    except ValueError:
        return None


def stale(store: Store, element: str, samples: list[dict] | None = None) -> bool:
    """New, removed or relabelled pictures since the last model of this element (or none yet)."""
    samples = store.samples(element) if samples is None else samples
    models = store.models(element)
    if not samples:
        return False
    if not models:
        return True
    last = models[0]
    newest = max((t for s in samples if (t := _time(s["created"]))), default=None)
    # relabelled / taken back in: seconds resolution, a change in the same second as the model is not in it
    edited = max((t for s in samples if (t := _time(s.get("edited")))), default=None)
    made = _time(last["created"])
    return (
        last["samples"] != len(samples)
        or bool(newest and made and newest > made)
        or bool(edited and made and edited >= made)
    )


def train_element(
    store: Store,
    lay: Layout,
    element: str,
    feats: Features,
    state_dir: Path,
    save: bool = True,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Test and train one element; with save the model is stored (active if not worse). Returns a short report."""
    log = log or (lambda msg: None)
    spec = element_spec(lay, element)
    if spec is None:
        return {"element": element, "skipped": "not part of this setup"}
    samples = [
        s
        for s in store.samples(element)
        if s["label"] in spec["labels"] and feats.image(s) is not None  # picture deleted or broken: left out
    ]
    why = usable(spec, samples)
    if why:
        return {"element": element, "skipped": why, "samples": len(samples)}
    split = feats.backbone.split
    log(f"{element}: testing on {len(samples)} pictures")
    started = time.monotonic()
    metrics = evaluate(element, spec, samples, feats, split)
    log(f"{element}: test accuracy {metrics['accuracy']}, training the model")
    head = fit(element, spec, samples, feats, split)
    metrics |= {"classes": head.classes, "seconds": round(time.monotonic() - started, 1)}
    head.metrics = metrics
    report = {"element": element, "samples": len(samples), "metrics": metrics}
    if not save:
        return report
    active = store.active_models().get(element)
    ok, reason = better(metrics, active, head.classes)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rel = Path(ML_DIR) / "models" / f"{element.replace(':', '_')}-{stamp}.npz"
    head.save(state_dir / rel)
    report["model"] = store.add_model(
        element, feats.backbone.name, str(rel), len(samples), metrics | {"reason": reason}, ok
    )
    report["active"], report["reason"] = ok, reason
    return report


def train_all(
    store: Store,
    lay: Layout,
    feats: Features,
    state_dir: Path,
    only: list[str] | None = None,
    force: bool = False,
    save: bool = True,
    log: Callable[[str], None] | None = None,
) -> list[dict]:
    """Every element of this layout with pictures (only: these; force: also those without new pictures)."""
    reports = []
    for element in only or sorted(store.counts()):
        if not only and element_spec(lay, element) is None:
            continue
        if save and not force and not only and not stale(store, element):
            continue
        reports.append(train_element(store, lay, element, feats, state_dir, save, log))
    return reports


def needs_training(store: Store, lay: Layout) -> list[str]:
    """Elements of this layout with enough pictures and new ones since their last model."""
    out = []
    for element in sorted(store.counts()):
        spec = element_spec(lay, element)
        if spec is None:
            continue
        samples = [s for s in store.samples(element) if s["label"] in spec["labels"]]
        if not usable(spec, samples) and stale(store, element, samples):
            out.append(element)
    return out


# -- reading in the watch loop -------------------------------------------------------------------------------


def thumb(crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def knob_clear(info: dict) -> bool:
    """The knob is seen clearly: found round where it was set up, no hand or person over it, its row free.
    Whether its position could be read (line, light) does not matter: in dim light the model is asked exactly
    because the line cannot be read, and a picture there is what a correction teaches it."""
    return (
        info.get("present") is not False
        and not info.get("covered_by")
        and not info.get("person")
        and not info.get("row_covered")
    )


class Reader:
    """Active heads applied to the checks of the watch loop. Knob crops are embedded only when they changed."""

    def __init__(self, store: Store, state_dir: Path, backbone):
        self.store = store
        self.state_dir = state_dir
        self.backbone = backbone
        self.heads: dict[str, Head] = {}
        self.memo: dict[str, tuple[np.ndarray, float, dict]] = {}  # element -> (thumbnail, time, prediction)
        self.dirty = threading.Event()
        self.dirty.set()
        self.stats = {"embedded": 0, "reused": 0, "last_ms": None, "errors": 0, "error": None}

    def reload(self) -> None:
        self.dirty.clear()
        heads = {}
        if self.backbone.ready():
            for element, m in self.store.active_models().items():
                if m["backbone"] != self.backbone.name:
                    continue
                try:
                    heads[element] = Head.load(self.state_dir / m["path"])
                except (OSError, ValueError, KeyError) as e:
                    print(f"warning: model {m['path']} not loaded: {e}", file=sys.stderr, flush=True)
        self.heads = heads
        self.memo.clear()

    def _predict(self, todo: list[tuple[str, np.ndarray, np.ndarray]], now: float) -> None:
        """Embed the crops and run every head that reads them (knob and covered heads share a knob crop)."""
        if not todo:
            return
        x = self.backbone.embed([c for _, c, _ in todo])
        self.stats["embedded"] += len(todo)
        for (key, _, th), row in zip(todo, x, strict=True):
            pred = {}
            for element in (key, f"covered:{key[5:]}") if key.startswith("knob:") else (key,):
                head = self.heads.get(element)
                if head:
                    label, conf, angle = head.predict(row[None], self.backbone.split)[0]
                    pred[element] = (label, conf, angle)
            self.memo[key] = (th, now, pred)

    def read(
        self,
        frame: np.ndarray,
        lay: Layout,
        knobs: dict,
        mode: str,
        shift: tuple[int, int],
        light: float | None,
    ) -> dict:
        """{"knobs": {name: {...}}, "lamps": {name: {...}}, "window": {...}} for the heads that have something to
        read in this check: label, confidence, reliable (light tested, confidence high enough)."""
        if self.dirty.is_set():
            self.reload()
        if not self.heads or mode not in vision.READABLE_MODES:
            return {}
        started = time.monotonic()
        # the night picture (IR) is its own "light": a model counts there only once it was tested on IR pictures
        text = mode if mode != "color" else light_text(light)
        todo, keys = [], []
        for k in lay.knobs:
            key = f"knob:{k.name}"
            if key not in self.heads and f"covered:{k.name}" not in self.heads:
                continue
            if not knob_clear(knobs.get(k.name, {})):
                self.memo.pop(key, None)
                continue
            keys.append(key)
        keys += [e for e in self.heads if e.startswith("lamp:") or e == "window"]
        for key in keys:
            crop = element_crop(frame, lay, key, shift)
            if crop is None or crop.size == 0 or min(crop.shape[:2]) < 8:
                continue
            th = thumb(crop)
            m = self.memo.get(key)
            if m and started - m[1] < REFRESH_S and float(np.abs(th - m[0]).mean()) < CHANGE_DIFF:
                self.stats["reused"] += 1
                continue
            todo.append((key, crop, th))
        try:
            self._predict(todo, started)
        except Exception as e:  # a broken model must not stop the watch loop
            self.stats["errors"] += 1
            self.stats["error"] = str(e)[:300]
            return {}
        out: dict = {"knobs": {}, "lamps": {}, "window": None}
        for key in keys:
            m = self.memo.get(key)
            if not m:
                continue
            fresh = m[1] == started
            for element, (label, conf, angle) in m[2].items():
                head = self.heads[element]
                bucket = (head.metrics.get("buckets") or {}).get(text or "unknown") or {}
                threshold = bucket.get("threshold")
                if threshold is not None and threshold >= 1.0:
                    threshold = 0.99999  # models saved before the threshold was rounded down
                reliable = bool(bucket.get("reliable")) and conf >= (threshold or 2.0)
                r = {
                    "label": label,
                    "confidence": math.floor(conf * 1e5) / 1e5,
                    # why it does not count (None: it counts), same order as the test: pictures, positions, light
                    "why_not": None
                    if reliable
                    else "few_tests"
                    if bucket.get("n", 0) < MIN_BUCKET_N
                    else "one_position"
                    if bucket.get("kinds") == 1
                    else "light_failed"
                    if not bucket.get("reliable")
                    else "low_confidence",
                    "reliable": reliable,
                    "light": text,
                    "fresh": fresh,
                    # why it counts or not (status page "how was it read"): the test in this light. tested: test
                    # pictures in this light; light_ok: enough of them and right often enough; threshold: confidence
                    # from which readings in this light count
                    "tested": bucket.get("n", 0),
                    "tested_kinds": bucket.get("kinds"),
                    "light_ok": bool(bucket.get("reliable")),
                    "threshold": threshold,
                }
                kind, _, name = element.partition(":")
                if kind == "knob":
                    out["knobs"].setdefault(name, {}).update(r | {"level": label, "angle": angle})
                elif kind == "covered":
                    out["knobs"].setdefault(name, {})["covered"] = r
                elif kind == "lamp":
                    out["lamps"][name] = r
                else:
                    out["window"] = r
        if todo:
            self.stats["last_ms"] = round((time.monotonic() - started) * 1000)
        return out


# -- training in the background ------------------------------------------------------------------------------


class Trainer:
    """Runs `stovewatch train` in its own low-priority process, DEBOUNCE_S after the last request. One at a time; a
    request while it runs starts another run afterwards. on_done: the models may have changed."""

    def __init__(self, cmd: list[str], on_done: Callable[[], None] | None = None, delay: float = DEBOUNCE_S):
        self.cmd = cmd
        self.on_done = on_done
        self.delay = delay
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.due: float | None = None
        self.reasons: list[str] = []
        self.running: dict | None = None
        self.last: dict | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="ml-trainer", daemon=True)
            self._thread.start()

    def request(self, reason: str, delay: float | None = None) -> None:
        with self.lock:
            # every request moves the start out again (several corrections in a row: one run); 0 = right away
            self.due = time.monotonic() + (self.delay if delay is None else delay)
            if reason not in self.reasons:
                self.reasons.append(reason)
        self.wake.set()

    def state(self) -> dict:
        with self.lock:
            due = None if self.due is None else max(0, round(self.due - time.monotonic()))
            return {
                "due_in_s": due,
                "reasons": list(self.reasons),
                "running": self.running,
                "last": self.last,
            }

    def _loop(self) -> None:
        while True:
            with self.lock:
                wait = None if self.due is None else self.due - time.monotonic()
            if wait is None or wait > 0:
                self.wake.wait(wait)
                self.wake.clear()
                continue
            with self.lock:
                reasons, self.reasons, self.due = self.reasons, [], None
                self.running = {
                    "started": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "reasons": reasons,
                }
            self.last = self._run(reasons)
            with self.lock:
                self.running = None
            if self.on_done:
                self.on_done()

    def _run(self, reasons: list[str]) -> dict:
        started = time.monotonic()
        result: dict = {"started": self.running["started"] if self.running else None, "reasons": reasons}
        try:
            # "train now" by hand: every model, also those without new pictures (e.g. after a change of the test)
            cmd = self.cmd + (["--all"] if "manual" in reasons else [])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TRAIN_TIMEOUT_S, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            return result | {"ok": False, "error": str(e)[:500], "seconds": round(time.monotonic() - started)}
        lines = proc.stdout.strip().splitlines()
        try:
            reports = json.loads(lines[-1]) if lines else []
        except ValueError:
            reports = []
        result |= {
            "ok": proc.returncode == 0,
            "seconds": round(time.monotonic() - started),
            "reports": reports,
        }
        if proc.returncode != 0:
            result["error"] = proc.stderr.strip()[-1000:]
        print(f"ml training done: {json.dumps(_short(result))}", file=sys.stderr, flush=True)
        return result


def _short(result: dict) -> dict:
    return {
        "ok": result.get("ok"),
        "seconds": result.get("seconds"),
        "models": [
            {
                "element": r["element"],
                "active": r.get("active"),
                "accuracy": (r.get("metrics") or {}).get("accuracy"),
                "skipped": r.get("skipped"),
            }
            for r in result.get("reports") or []
        ],
        "error": result.get("error"),
    }


class Ml:
    """Everything ML in the watch process: backbone, the reader for the checks and the background trainer."""

    def __init__(self, store: Store, state_dir: Path, models_dir: Path, train_cmd: list[str], backbone=None):
        self.store = store
        self.state_dir = state_dir
        self.backbone = backbone or Backbone(models_dir)
        self.reader = Reader(store, state_dir, self.backbone)
        self.trainer = Trainer(train_cmd, on_done=self.reader.dirty.set)

    def read(self, *args, **kw) -> dict:
        return self.reader.read(*args, **kw)

    def status(self, lay: Layout) -> dict:
        counts = self.store.counts()
        active = self.store.active_models()
        elements = []
        for element in sorted(set(counts) | set(active) | set(elements_of(lay))):
            spec = element_spec(lay, element)
            if spec is None and element not in counts:
                continue
            m = active.get(element)
            last = (self.store.models(element) or [None])[0]
            samples = [s for s in self.store.samples(element) if spec and s["label"] in spec["labels"]]
            elements.append(
                {
                    "element": element,
                    "in_setup": spec is not None,
                    "labels": spec["labels"] if spec else [],
                    "samples": counts.get(element, {}),
                    "sources": _sources(samples),
                    "missing": usable(spec, samples) if spec else None,
                    "active": m and {k: m[k] for k in ("id", "created", "samples", "metrics")},
                    "last": last
                    and {k: last[k] for k in ("id", "created", "samples", "active")}
                    | {"reason": (last["metrics"] or {}).get("reason")},
                }
            )
        return {
            "backbone": {"name": self.backbone.name, "ready": self.backbone.ready()},
            "loaded": sorted(self.reader.heads),
            "reader": dict(self.reader.stats),
            "training": self.trainer.state(),
            "elements": elements,
            "limits": {
                "target_accuracy": TARGET_ACCURACY,
                "min_bucket_pictures": MIN_BUCKET_N,
                "min_samples": MIN_SAMPLES,
                "min_per_class": MIN_PER_CLASS,
            },
        }


def _sources(samples: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in samples:
        out[s["source"]] = out.get(s["source"], 0) + 1
    return out


# -- corrections ---------------------------------------------------------------------------------------------

CORRECTIONS = "corrections"


def save_correction(
    store: Store,
    captures: Path,
    frame: np.ndarray,
    lay: Layout,
    element: str,
    label: str,
    shift: tuple[int, int],
    light: dict | None,
    frame_rel: str | None = None,
    stamp: str | None = None,
    source: str = "correction",
) -> int | None:
    """The element's crop of this frame as a training picture with the label the user gave:
    captures/corrections/<day>/<stamp>_<element>.png. Labelled again: the new label counts. None if the element
    has no crop in this layout. source: "correction" (the detection was wrong) or "confirmed" (it was right)."""
    crop = element_crop(frame, lay, element, shift)
    if crop is None or crop.size == 0:
        return None
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    d = captures / CORRECTIONS / stamp[:8]
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{stamp}_{element.replace(':', '_')}.png"
    cv2.imwrite(str(path), crop)
    return store.set_correction(element, label, str(path.relative_to(captures)), frame_rel, light, source)
