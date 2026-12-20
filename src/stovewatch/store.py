"""SQLite database of one installation (data/state/stovewatch.db): setups, training samples and models.

- setups: every stove description made in the web UI (stove.py), the newest active one is in use.
- samples: labelled pictures for training. element = what it shows ("knob:hob_3", "lamp:hob", "window",
  "covered:hob_3"), label = the true value ("5", "on", "off", "yes", ...), source = where the label comes from
  ("learn" = learning run, "correction" = the user corrected a detection, "confirmed" = the user said a detection
  was right, "lamp_test" = guided lamp test in the setup, "import" = dataset of another stove,
  "auto_off" = taken by itself while the stove was certainly off: knobs at their off position). image = picture file
  relative to the captures dir. light = picture mode and panel brightness when it was taken. A sample can be excluded
  (the user said the label is wrong; the picture stays, it can be taken back in). edited = last change of label or
  excluded (a model trained before it is out of date).
- models: trained heads per element with their measured quality; only one active model per element.

Thread-safe: one connection per call, WAL mode (the watch loop and the web thread both write).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DB_FILE = "stovewatch.db"
SCHEMA = [
    """CREATE TABLE setups (
        id INTEGER PRIMARY KEY,
        created TEXT NOT NULL,
        data TEXT NOT NULL,           -- stove description (JSON, see stove.py)
        reference TEXT,               -- picture the parts were marked on (relative to the calibration dir)
        active INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE samples (
        id INTEGER PRIMARY KEY,
        element TEXT NOT NULL,
        label TEXT NOT NULL,
        source TEXT NOT NULL,
        created TEXT NOT NULL,
        image TEXT NOT NULL,
        frame TEXT,                   -- full frame the picture was cut from, if kept
        light TEXT,                   -- JSON {mode, panel, text, ir}
        run TEXT,                     -- learning run id
        angle REAL,                   -- knobs: measured angle when known
        excluded INTEGER NOT NULL DEFAULT 0,
        UNIQUE (element, image)
    )""",
    "CREATE INDEX samples_element ON samples (element, excluded)",
    """CREATE TABLE models (
        id INTEGER PRIMARY KEY,
        element TEXT NOT NULL,
        created TEXT NOT NULL,
        backbone TEXT NOT NULL,
        path TEXT NOT NULL,           -- model file relative to the state dir
        samples INTEGER NOT NULL,
        metrics TEXT NOT NULL,        -- JSON: accuracy overall and per light, see ml.py
        active INTEGER NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX models_element ON models (element, active)",
    "ALTER TABLE samples ADD COLUMN edited TEXT",
]


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Store:
    def __init__(self, state_dir: Path):
        state_dir.mkdir(parents=True, exist_ok=True)
        self.path = state_dir / DB_FILE
        with self._db() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            for i, statement in enumerate(SCHEMA[version:], start=version):
                db.execute(statement)
                db.execute(f"PRAGMA user_version = {i + 1}")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode = WAL")
            yield db
            db.commit()
        finally:
            db.close()

    # -- setups ----------------------------------------------------------------------------------------------

    def add_setup(self, data: dict, reference: str | None, active: bool = True) -> int:
        with self._db() as db:
            if active:
                db.execute("UPDATE setups SET active = 0")
            cur = db.execute(
                "INSERT INTO setups (created, data, reference, active) VALUES (?, ?, ?, ?)",
                (_now(), json.dumps(data), reference, int(active)),
            )
            return int(cur.lastrowid)

    def active_setup(self) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM setups WHERE active = 1 ORDER BY id DESC LIMIT 1").fetchone()
        return _setup(row) if row else None

    def setups(self) -> list[dict]:
        with self._db() as db:
            return [_setup(r) for r in db.execute("SELECT * FROM setups ORDER BY id DESC")]

    # -- samples ---------------------------------------------------------------------------------------------

    def add_sample(
        self,
        element: str,
        label: str,
        source: str,
        image: str,
        frame: str | None = None,
        light: dict | None = None,
        run: str | None = None,
        angle: float | None = None,
        created: str | None = None,
    ) -> int | None:
        """Id of the new sample; None if this picture is already a sample of the element (then nothing changes)."""
        with self._db() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO samples (element, label, source, created, image, frame, light, run, angle) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (element, str(label), source, created or _now(), image, frame, json.dumps(light), run, angle),
            )
            return int(cur.lastrowid) if cur.rowcount else None

    def samples(self, element: str | None = None, include_excluded: bool = False) -> list[dict]:
        query, args = "SELECT * FROM samples WHERE 1", []
        if element:
            query += " AND element = ?"
            args.append(element)
        if not include_excluded:
            query += " AND excluded = 0"
        with self._db() as db:
            return [_sample(r) for r in db.execute(query + " ORDER BY id", args)]

    def sample(self, sample_id: int) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM samples WHERE id = ?", (sample_id,)).fetchone()
        return _sample(row) if row else None

    def samples_by_id(self, ids: list[int]) -> list[dict]:
        out: list[dict] = []
        with self._db() as db:
            for i in range(0, len(ids), 500):
                part = ids[i : i + 500]
                out += [
                    _sample(r)
                    for r in db.execute(
                        f"SELECT * FROM samples WHERE id IN ({','.join('?' * len(part))})", part
                    )
                ]
        return sorted(out, key=lambda s: s["id"])

    def exclude(self, sample_id: int, excluded: bool = True) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE samples SET excluded = ?, edited = ? WHERE id = ?", (int(excluded), _now(), sample_id)
            )

    def exclude_run_step(self, run: str, element: str, label: str) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE samples SET excluded = 1, edited = ? WHERE run = ? AND element = ? AND label = ?",
                (_now(), run, element, label),
            )

    def relabel(self, sample_id: int, label: str) -> None:
        """The user gave the picture another label. The measured angle belonged to the old one: dropped."""
        with self._db() as db:
            db.execute(
                "UPDATE samples SET label = ?, source = 'correction', angle = NULL, edited = ? WHERE id = ?",
                (str(label), _now(), sample_id),
            )

    def set_correction(
        self,
        element: str,
        label: str,
        image: str,
        frame: str | None = None,
        light: dict | None = None,
        source: str = "correction",
    ) -> int:
        """A picture the user labelled (source "correction": a detection was wrong, "confirmed": it was right): new,
        or the new label for it."""
        with self._db() as db:
            db.execute(
                "INSERT INTO samples (element, label, source, created, image, frame, light) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (element, image) DO UPDATE SET label = excluded.label, source = excluded.source, "
                "created = excluded.created, frame = excluded.frame, light = excluded.light, excluded = 0",
                (element, str(label), source, _now(), image, frame, json.dumps(light)),
            )
            row = db.execute(
                "SELECT id FROM samples WHERE element = ? AND image = ?", (element, image)
            ).fetchone()
            return int(row["id"])

    def corrections(self, frame: str) -> list[dict]:
        """Correction samples cut from this full frame (relative to the captures dir)."""
        with self._db() as db:
            return [
                _sample(r)
                for r in db.execute(
                    "SELECT * FROM samples WHERE frame = ? AND source = 'correction' ORDER BY id", (frame,)
                )
            ]

    def counts(self) -> dict[str, dict[str, int]]:
        """element -> label -> number of samples in use."""
        out: dict[str, dict[str, int]] = {}
        with self._db() as db:
            for r in db.execute(
                "SELECT element, label, COUNT(*) AS n FROM samples WHERE excluded = 0 GROUP BY element, label"
            ):
                out.setdefault(r["element"], {})[r["label"]] = r["n"]
        return out

    # -- models ----------------------------------------------------------------------------------------------

    def add_model(
        self, element: str, backbone: str, path: str, samples: int, metrics: dict, active: bool
    ) -> int:
        with self._db() as db:
            if active:
                db.execute("UPDATE models SET active = 0 WHERE element = ?", (element,))
            cur = db.execute(
                "INSERT INTO models (element, created, backbone, path, samples, metrics, active) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (element, _now(), backbone, path, samples, json.dumps(metrics), int(active)),
            )
            return int(cur.lastrowid)

    def active_models(self) -> dict[str, dict]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM models WHERE active = 1").fetchall()
        return {r["element"]: _model(r) for r in rows}

    def models(self, element: str) -> list[dict]:
        with self._db() as db:
            return [
                _model(r)
                for r in db.execute("SELECT * FROM models WHERE element = ? ORDER BY id DESC", (element,))
            ]


def _setup(r: sqlite3.Row) -> dict:
    return {
        "id": r["id"],
        "created": r["created"],
        "data": json.loads(r["data"]),
        "reference": r["reference"],
        "active": bool(r["active"]),
    }


def _sample(r: sqlite3.Row) -> dict:
    return dict(r) | {
        "light": json.loads(r["light"]) if r["light"] else None,
        "excluded": bool(r["excluded"]),
    }


def _model(r: sqlite3.Row) -> dict:
    return dict(r) | {"metrics": json.loads(r["metrics"]), "active": bool(r["active"])}
