"""Command line: calibrate, check (one frame), watch (loop), snapshot, train / evaluate (ML models),
import-samples / export-samples (training pictures)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stovewatch import dataset, realign, stove, vision
from stovewatch import ml as mlmod
from stovewatch.analyze import Status, analyze
from stovewatch.calibrate import References, calibrate, load_references
from stovewatch.camera import (
    CameraOffline,
    KeyframeStream,
    grab_frame,
    load_camera_config,
    load_settings,
)
from stovewatch.layout import Calibration, load_layout, plates
from stovewatch.learn import Learning, import_learn_runs, read_tables, use_tables
from stovewatch.person import DEFAULT_MODEL, PersonDetector, ensure_model
from stovewatch.plugins import load_plugins
from stovewatch.store import Store
from stovewatch.tracker import Tracker
from stovewatch.web import AutoOff, LiveState, create_app
from stovewatch.web import start as start_web

DEFAULT_ENV = Path.home() / ".reolink"
DEFAULT_LAYOUT = Path("config/layout.toml")
DEFAULT_CALIB = Path("config/calibration")
DEFAULT_CAPTURES = Path("data/captures")
DEFAULT_STATE = Path("data/state")
DEFAULT_WEB = Path("web/dist")
DEFAULT_MODELS = Path("models")
STARTUP_TRAINING_S = 120.0  # pictures without a model at start: train after this (the loop settles first)
# "camera moved" is reported only when every check for this long said so: a person close to the lens, motion blur
# or the light being switched spoil single pictures (2026-12-20: up to 28 s in a row), a moved camera stays moved.
CAMERA_MOVED_AFTER_S = 60.0
REALIGN_EVERY_S = 300.0  # camera moved: try to find the stove again at most this often (realign.py)


def save_capture(
    frame: np.ndarray, status: Status, calib: Calibration, root: Path, full: bool, stamp: str | None = None
) -> Path | None:
    """Collect training data.

    Always: one crop per knob (~15 KB each) and one status line in <day>/log.jsonl.
    With full=True also the whole frame (~1.7 MB) and an annotated crop of the panel.
    stamp: time in the file names (YYYYMMDD-HHMMSS), default now.
    Returns the path of the full frame, if one was written.
    """
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    day = root / stamp[:8]
    day.mkdir(parents=True, exist_ok=True)
    with (day / "log.jsonl").open("a") as log:
        log.write(json.dumps(asdict(status) | {"stamp": stamp, "full_frame": full}) + "\n")

    dx, dy = status.shift
    overlay = frame.copy() if full else None
    for k in calib.layout.knobs:
        state = status.knobs.get(k.name, {}).get("state", "unknown")
        h = round(k.r * 1.6)
        cx, cy = round(k.cx + dx), round(k.cy + dy)
        knob_dir = root / "knobs" / k.name
        knob_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(knob_dir / f"{stamp}_{status.mode}_{state}.png"), frame[cy - h : cy + h, cx - h : cx + h]
        )
        if overlay is not None:
            color = {"zero": (0, 255, 0), "turned": (0, 0, 255)}.get(state, (0, 255, 255))
            vision.knob_overlay(overlay, k, dx, dy, color)
    if overlay is None:
        return None

    cv2.imwrite(str(day / f"{stamp}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    for name, lamp in calib.layout.lamps.items():
        on = status.lamps.get(name, {}).get("on")
        x, y = lamp.pos
        cv2.circle(overlay, (x + dx, y + dy), 14, (0, 0, 255) if on else (128, 128, 128), 2)
    x0, y0, x1, y1 = calib.layout.panel
    cv2.imwrite(
        str(day / f"{stamp}_panel.jpg"), overlay[y0 + dy - 40 : y1 + dy + 40, x0 + dx - 40 : x1 + dx + 40]
    )
    return day / f"{stamp}.jpg"


def stove_crop(frame: np.ndarray, layout, shift: tuple[int, int]) -> np.ndarray:
    """The stove: from well above the hob (pots, steam) down to the oven window, moved with the camera."""
    h, w = frame.shape[:2]
    left, top, right, bottom = vision.stove_rect(layout, shift, w, h)
    return frame[top:bottom, left:right]


def stove_photo(frame: np.ndarray, layout, shift: tuple[int, int], width: int = 1100) -> bytes:
    """JPEG of stove_crop for Home Assistant, scaled down to `width`."""
    crop = stove_crop(frame, layout, shift)
    if crop.shape[1] > width:
        crop = cv2.resize(
            crop, (width, round(crop.shape[0] * width / crop.shape[1])), interpolation=cv2.INTER_AREA
        )
    ok, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes() if ok else b""


# per knob in a cooking photo's log line: enough to tell whether it can become a training picture
COOKING_KNOB_KEYS = ("state", "level", "present", "person", "row_covered", "covered_by", "skin")


def save_cooking_photo(
    crop: np.ndarray, status: Status, summary: dict, root: Path, rect: tuple[int, int, int, int] | None = None
) -> Path:
    """Training data while the stove is on: full-resolution stove crop + one log line with the settings.

    data/captures/cooking/<day>/<time>.jpg and <day>/log.jsonl (file, hob levels, oven, person, issues, and where
    the crop lies in the frame with the knob details, so a photo can become a training picture later).
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    day = root / "cooking" / stamp[:8]
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"{stamp}.jpg"
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    hob, oven = summary["hob"], summary["oven"]
    line = {
        "file": path.name,
        "time": status.time,
        "mode": status.mode,
        "hob_on": hob["on"],
        "hob_since": hob["since"],
        "hob_levels": hob["levels"],
        "oven_on": oven["on"],
        "oven_since": oven["since"],
        "oven_temp": oven["temp"],
        "oven_mode": oven["mode"],
        "held": hob["held"] or oven["held"],
        "person": status.person,
        "issues": status.issues,
        "crop": list(rect) if rect else None,
        "shift": list(status.shift) if status.shift else None,
        "light": status.light,
        "knobs": {
            n: {k: v for k, v in i.items() if k in COOKING_KNOB_KEYS} for n, i in (status.knobs or {}).items()
        },
        # what this very picture shows; the values above are the tracker's, which lag: a change counts only once
        # the next check confirms it, and an unreadable knob keeps its last value
        "read": {
            "hob_on": status.hob_on,
            "oven_on": status.oven_on,
            "hob_levels": {n: ((status.knobs or {}).get(n) or {}).get("level") for n in hob["levels"]},
            "oven_temp": status.oven_temp,
            "oven_mode": status.oven_mode,
        },
    }
    with (day / "log.jsonl").open("a") as log:
        log.write(json.dumps(line) + "\n")
    return path


def _state_key(status: Status) -> tuple:
    """What counts as a change worth a full frame."""
    return (status.stove_visible, status.hob_on, status.oven_on, status.mode, status.camera, status.person)


def _detector(args: argparse.Namespace) -> PersonDetector | None:
    if args.no_person:
        return None
    try:
        return PersonDetector(ensure_model(args.person_model))
    except (OSError, ValueError) as exc:
        print(f"warning: {exc}; running without person detection", file=sys.stderr)
        return None


def _analyze(frame: np.ndarray, calib, refs, detector: PersonDetector | None, **kw) -> Status:
    """kw: see analyze (last_shift, ml)."""
    # A black frame shows no people; skip the model there.
    people = None
    if detector is not None and vision.lighting_mode(frame) != "dark":
        people = detector.detect(frame)
    return analyze(frame, calib, refs, people=people, **kw)


def _calib_dir(args: argparse.Namespace) -> Path:
    """The active calibration folder: the one the setup page wrote (state dir) if there is one, else --calibration."""
    return stove.calibration_dir(args.calibration, getattr(args, "state", None))


def _load_calibration(calib_dir: Path) -> tuple[Calibration, References]:
    path = calib_dir / "calibration.json"
    if not path.exists():
        sys.exit(f"no calibration in {calib_dir}; run `stovewatch calibrate` first")
    calib = Calibration.load(path)
    return calib, load_references(calib, calib_dir)


def cmd_calibrate(args: argparse.Namespace) -> None:
    calib = calibrate(load_layout(args.layout), args.references, args.out)
    for k in calib.layout.knobs:
        print(
            f"{k.name:14s} centre=({k.cx:.1f}, {k.cy:.1f}) r={k.r:.1f} line={'-' if k.mark_deg is None else f'{k.mark_deg:.0f}°'}"
        )
    print(f"written to {args.out} (check {args.out / 'calibration_check.jpg'})")


def _frame(args: argparse.Namespace) -> np.ndarray:
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            sys.exit(f"cannot read {args.image}")
        return frame
    return grab_frame(load_camera_config(args.env))


def cmd_check(args: argparse.Namespace) -> None:
    calib, refs = _load_calibration(_calib_dir(args))
    try:
        frame = _frame(args)
    except CameraOffline as exc:
        print(
            json.dumps(
                {
                    "time": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "camera_offline": True,
                    "error": str(exc),
                }
            )
        )
        sys.exit(2)
    status = _analyze(frame, calib, refs, _detector(args))
    out = asdict(status)
    if args.save:
        out["saved"] = str(save_capture(frame, status, calib, args.captures, full=True))
    print(json.dumps(out, indent=None if args.compact else 2))


def _offline_state(error: str, failures: int) -> dict:
    """Same keys as a normal status, so Home Assistant templates never see a missing key."""
    return {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": None,
        "stove_visible": None,
        "hob_on": None,
        "oven_on": None,
        "hob_level": None,
        "oven_temp": None,
        "oven_mode": None,
        "person": None,
        "camera": "unknown",
        "issues": ["camera_offline"],
        "camera_offline": True,
        "failures": failures,
        "error": error,
    }


def _report_key(status: Status, summary: dict) -> tuple:
    """Everything that should reach logs, MQTT and captures at once when it changes."""
    hob, oven = summary["hob"], summary["oven"]
    return (
        _state_key(status),
        tuple(status.issues),
        hob["on"],
        hob["held"],
        tuple(sorted(hob["levels"].items())),
        oven["on"],
        oven["held"],
        oven["temp"],
        oven["mode"],
    )


def confirm_moved(out: dict, since: float | None, now: float) -> float | None:
    """Reports "moved" (out["camera"], issue camera_moved) only after CAMERA_MOVED_AFTER_S of checks that all said
    so; until then the camera is "unknown". since: time.monotonic() of the first check of the current "moved" run.
    Returns the new since."""
    if out.get("camera") != "moved":
        return None
    since = now if since is None else since
    if now - since < CAMERA_MOVED_AFTER_S:
        out["camera"] = "unknown"
        out["issues"] = [i for i in out.get("issues") or [] if i != "camera_moved"]
    return since


def try_realign(
    args: argparse.Namespace, calib: Calibration, frame: np.ndarray, store: Store, learning: Learning
):
    """The camera was moved: find the stove again (realign.py). On success the new calibration is the active one
    (also in the setup list, like one made on the setup page) and `calib` is updated in place; returns its
    references. None if the stove was not found for sure (tried again later)."""
    out_dir = stove.setup_calibration_dir(args.state)
    try:
        new, reference, report = realign.realign(
            calib, _calib_dir(args), frame, out_dir, learning.default_scales()
        )
    except realign.RealignError as e:
        print(f"camera moved, stove not found again ({e.code}): {e}", file=sys.stderr, flush=True)
        return None
    except (OSError, ValueError) as e:
        print(f"camera moved, finding the stove again failed: {e}", file=sys.stderr, flush=True)
        return None
    store.add_setup(stove.from_calibration(new), reference)
    stove.swap_in(calib, new)
    print(json.dumps({"event": "camera_realigned", **report}), flush=True)
    return load_references(calib, out_dir)


def fast_mode(
    summary: dict, occupied: bool, last_motion: float | None, now: float, after_motion: float
) -> bool:
    """Check back-to-back while someone is (or just was) in the kitchen or the stove is on."""
    if summary.get("hob", {}).get("on") or summary.get("oven", {}).get("on"):
        return True
    if occupied:
        return True
    return last_motion is not None and now - last_motion < after_motion


def cmd_watch(args: argparse.Namespace) -> None:
    # New installation without calibration.json: wait for the setup page of the web UI (setup mode)
    setup_needed = not (_calib_dir(args) / "calibration.json").exists()
    if setup_needed:
        calib, refs = stove.placeholder_calibration(), None
        print(
            "no calibration yet: mark the stove on the setup page of the web UI", file=sys.stderr, flush=True
        )
    else:
        calib, refs = _load_calibration(_calib_dir(args))
    settings = load_settings(args.env)
    cam = load_camera_config(args.env)
    detector = _detector(args)
    store = Store(args.state)
    if store.active_setup() is None and not setup_needed:
        # installation from before setups (layout.toml): its description becomes the first setup, same names
        store.add_setup(stove.from_calibration(calib), None)
    if args.save and args.captures.exists():
        added = import_learn_runs(store, args.captures)
        if added:
            print(f"{added} learning pictures added as training samples", file=sys.stderr, flush=True)
    tracker = Tracker(args.state, list(plates(calib.layout)))
    # optional add-ons (MQTT/Home Assistant, motion sensor, ONVIF), each switched on by its settings
    plugins = load_plugins(settings, args.env, calib.layout, no_mqtt=args.no_mqtt)
    plugins.start()
    for info in plugins.info():
        state = "on" if info["enabled"] else "off"
        print(f"plugin {info['name']}: {state} ({info['text']})", file=sys.stderr, flush=True)
    live = LiveState()
    # learned knob tables (data/state/knob_tables.json) replace the ones from layout.toml from here on
    learning = Learning(calib, args.state, args.captures if args.save else None, store=store)
    learning.wake = plugins.motion.wake  # starting a learning phase: check at once, in fast mode
    ml = None
    if not args.no_ml:
        # trained models read knobs (and lamps, oven light) where they were tested; training in its own process
        train_cmd = [
            sys.executable,
            "-m",
            "stovewatch.cli",
            "--calibration",
            str(args.calibration),
            "--captures",
            str(args.captures),
            "--models",
            str(args.models),
            "train",
            "--state",
            str(args.state),
        ]
        ml = mlmod.Ml(store, args.state, args.models, train_cmd)
        ml.trainer.start()
        todo = mlmod.needs_training(store, calib.layout)
        if todo:
            print(f"ml: new pictures for {', '.join(todo)}, training soon", file=sys.stderr, flush=True)
            ml.trainer.request("start", delay=STARTUP_TRAINING_S)
    # knob pictures in every light without anyone: while the stove is certainly off, the knobs stand at off
    auto_off = AutoOff(store, args.captures, ml.trainer) if ml else None
    if args.web_port:
        app = create_app(
            live,
            calib,
            cam.user,
            cam.password,
            args.state,
            args.captures,
            args.web_dir,
            camera=cam,
            learning=learning,
            store=store,  # setup page
            calib_dir=args.calibration,
            plugins=plugins,
            ml=ml,
        )
        start_web(app, args.web_port)
        print(f"web UI on port {args.web_port}", file=sys.stderr, flush=True)
    # SIGTERM (docker stop) -> normal exit, so the finally block marks the service offline.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    stream = KeyframeStream(cam)
    seq = 0
    fast = False
    failures = 0
    last_key = None  # state key of the last saved capture (full frame on change)
    last_report_key = None
    last_report = 0.0  # time.monotonic() of the last log line / MQTT message
    last_photo = 0.0
    last_cooking = 0.0
    last_shift = (0, 0)  # shift of the last frame with the stove in view
    moved_since: float | None = None  # first check of the current "camera moved" run (confirm_moved)
    last_realign = -REALIGN_EVERY_S  # time.monotonic() of the last try to find the stove again
    summary: dict = tracker.summary(datetime.now().astimezone().isoformat(timespec="seconds"))
    try:
        while True:
            started = time.monotonic()
            # -- new setup from the web UI (/api/setup/apply): load its calibration ------------------------
            if live.reload.is_set():
                live.reload.clear()
                try:
                    new_calib, refs = _load_calibration(_calib_dir(args))
                except (OSError, ValueError, SystemExit) as e:
                    print(
                        f"error: new setup not loaded, keeping the old one: {e}", file=sys.stderr, flush=True
                    )
                else:
                    stove.swap_in(calib, new_calib)  # same object: web UI and learning see it too
                    learning.relayout()
                    tracker.relayout(list(plates(calib.layout)))
                    plugins.relayout(calib.layout)  # e.g. Home Assistant entities of the new stove
                    if ml:
                        ml.reader.dirty.set()  # models of knobs that are gone are not read any more
                    last_shift = (0, 0)
                    setup_needed = False
                    print("new setup loaded", file=sys.stderr, flush=True)
            # -- setup mode: only keep the camera picture fresh for the setup page --------------------------------
            if setup_needed:
                now = datetime.now().astimezone().isoformat(timespec="seconds")
                try:
                    frame = grab_frame(cam)
                    calib.frame_size = (frame.shape[1], frame.shape[0])
                    live.update(out={"setup_needed": True, "camera_offline": False, "time": now}, frame=frame)
                except CameraOffline as exc:
                    live.update(
                        out={"setup_needed": True, "camera_offline": True, "error": str(exc), "time": now}
                    )
                live.reload.wait(args.interval)
                continue
            # ---------------------------------------------------------------------------------------------------
            try:
                # Fast mode: keep the stream open and take every key frame (~1-2 s).
                # Otherwise one short connection per check, so the camera WLAN link stays idle.
                if fast:
                    stream.start()
                    seq, frame = stream.next_frame(seq)
                else:
                    stream.stop()
                    frame = grab_frame(cam)
                failures = 0
                status = _analyze(
                    frame, calib, refs, detector, last_shift=last_shift, ml=ml.read if ml else None
                )
                if status.stove_visible:
                    last_shift = status.shift
                # A check that confirms a change is saved as a full frame: the history shows exactly that picture.
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                summary, events = tracker.update(
                    status, frame=f"{stamp[:8]}/{stamp}.jpg" if args.save else None
                )
                extra = plugins.values()  # e.g. ir_mode from the onvif plugin
                learning.feed(status, frame, extra.get("ir_mode"))
                out = (
                    asdict(status)
                    | {"camera_offline": False, "fast": fast, "ir_mode": None}
                    | extra
                    | summary
                )
                moved_since = confirm_moved(out, moved_since, time.monotonic())
                if (
                    out["camera"] == "moved"
                    and status.mode != "dark"
                    and status.person is not True
                    and not learning.active
                    and time.monotonic() - last_realign >= REALIGN_EVERY_S
                ):
                    last_realign = time.monotonic()
                    found = try_realign(args, calib, frame, store, learning)
                    if found is not None:
                        refs = found
                        learning.relayout()
                        tracker.relayout(list(plates(calib.layout)))
                        plugins.relayout(calib.layout)
                        if ml:
                            ml.reader.dirty.set()
                        last_shift, moved_since = (0, 0), None
                        out["camera"] = "in_place"
                        out["issues"] = [i for i in out["issues"] if i != "camera_moved"]
                # Report (log line, MQTT, training crops) on every change at once, else once per --interval.
                key = (_report_key(status, summary), out["camera"])  # out: "moved" once confirmed
                report = (
                    key != last_report_key or bool(events) or time.monotonic() - last_report >= args.interval
                )
                if report:
                    last_report_key, last_report = key, time.monotonic()
                    if args.save:
                        state_key = _state_key(status)
                        saved = save_capture(
                            frame,
                            status,
                            calib,
                            args.captures,
                            full=state_key != last_key or bool(events),
                            stamp=stamp,
                        )
                        last_key = state_key
                        if saved:
                            out["saved"] = str(saved)
                    plugins.status(out)
                # Training data while hob or oven are on (no idle pictures): every --cooking-interval and on
                # every change.
                cooking = summary["hob"]["on"] or summary["oven"]["on"]
                if (
                    args.save
                    and cooking
                    and (events or time.monotonic() - last_cooking >= args.cooking_interval)
                ):
                    shift = status.shift if status.stove_visible else last_shift
                    crop = stove_crop(frame, calib.layout, shift)
                    rect = vision.stove_rect(calib.layout, shift, frame.shape[1], frame.shape[0])
                    save_cooking_photo(crop, status, summary, args.captures, rect)
                    last_cooking = time.monotonic()
                # Photo of the stove: for the web UI after every check (the status page loads it with each new
                # check), for HA with every report, in fast mode at least every --photo-interval.
                photo = stove_photo(frame, calib.layout, status.shift if status.stove_visible else last_shift)
                live.update(out=out, frame=frame, photo=photo)
                if auto_off is not None:
                    try:
                        for item in auto_off.feed(out, frame, calib.layout):
                            print(f"ml: off picture {item['element']}", file=sys.stderr, flush=True)
                    except Exception as e:  # extra training pictures must never stop the watching
                        print(f"ml: off picture not saved: {e}", file=sys.stderr, flush=True)
                if photo and (report or (fast and time.monotonic() - last_photo >= args.photo_interval)):
                    plugins.photo(photo)
                    last_photo = time.monotonic()
            except CameraOffline as exc:
                report = True
                failures += 1
                out = _offline_state(str(exc), failures)
                out["camera_offline"] = failures >= args.offline_after
                events = []
                if out["camera_offline"]:
                    summary, events = tracker.update(None)
                    out |= summary
                    live.update(out=out)
                    plugins.status(out)
            for event in events:
                print(json.dumps({"event": event}), flush=True)
            plugins.events(events)
            if report:
                print(json.dumps(out), flush=True)
            fast = (
                fast_mode(
                    summary,
                    plugins.motion.occupied,
                    plugins.motion.last,
                    time.monotonic(),
                    args.fast_after_motion * 60,
                )
                or learning.active
                or bool(tracker.pending)  # a change waits for its second check: check again at once
            )
            interval = args.fast_interval if fast else args.interval
            wait = max(0.0, interval - (time.monotonic() - started))
            # Motion in the kitchen (or a learning phase started): check right away, not after the interval.
            if plugins.motion.wait(wait):
                fast = True  # someone just came in: open the stream right away
    finally:
        stream.stop()
        plugins.stop()


def _ml_parts(args: argparse.Namespace) -> tuple[Calibration, Store, mlmod.Features]:
    """Layout with the learned knob tables, the database and the feature source for train / evaluate."""
    path = _calib_dir(args) / "calibration.json"
    if not path.exists():
        sys.exit(f"no calibration in {_calib_dir(args)}")
    calib = Calibration.load(path)
    use_tables(calib, read_tables(args.state), {k.name: k.scale for k in calib.layout.knobs})
    store = Store(args.state)
    backbone = mlmod.Backbone(args.models)
    backbone.ensure()
    cache = mlmod.FeatureCache(args.state / mlmod.ML_DIR / "features.db")
    feats = mlmod.Features(
        backbone, cache, args.captures, log=lambda m: print(m, file=sys.stderr, flush=True)
    )
    return calib, store, feats


def cmd_train(args: argparse.Namespace) -> None:
    """Train the models of every element with new pictures; prints the reports as one JSON line at the end."""
    if args.nice:
        os.nice(args.nice)  # the watch loop comes first
    calib, store, feats = _ml_parts(args)
    reports = mlmod.train_all(
        store,
        calib.layout,
        feats,
        args.state,
        only=args.element or None,
        force=args.all,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    for r in reports:
        state = (
            "skipped: " + r["skipped"] if r.get("skipped") else ("active" if r.get("active") else "kept old")
        )
        print(f"{r['element']}: {state} {r.get('reason') or ''}", file=sys.stderr, flush=True)
    print(json.dumps(reports), flush=True)


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Cross validation of every element (nothing is saved): accuracy overall and per light."""
    calib, store, feats = _ml_parts(args)
    reports = mlmod.train_all(store, calib.layout, feats, args.state, only=args.element or None, save=False)
    if args.json:
        print(json.dumps(reports, indent=1))
        return
    for r in reports:
        if r.get("skipped"):
            print(f"{r['element']:24s} skipped: {r['skipped']}")
            continue
        m = r["metrics"]
        lights = "  ".join(
            f"{name}: {b['accuracy']:.3f} (n={b['n']}{', reliable' if b['reliable'] else ''})"
            for name, b in m["buckets"].items()
        )
        flag = " (optimistic: one learning run)" if m["optimistic"] else ""
        print(f"{r['element']:24s} n={m['n']:4d} exact={m['accuracy']:.3f} ±1={m['pm1']:.3f}{flag}  {lights}")


def cmd_import_samples(args: argparse.Namespace) -> None:
    """Pictures of a sample folder (format: stovewatch.dataset) as training pictures of this installation."""
    layout = None
    path = _calib_dir(args) / "calibration.json"
    if not args.all:
        if not path.exists():
            sys.exit(f"no calibration in {_calib_dir(args)}: set up the stove first, or use --all")
        calib = Calibration.load(path)
        use_tables(calib, read_tables(args.state), {k.name: k.scale for k in calib.layout.knobs})
        layout = calib.layout
    try:
        result = dataset.import_samples(
            args.folder,
            Store(args.state),
            args.captures,
            layout,
            rename=dataset.parse_map(args.map),
            keep_unknown=args.all,
            dry_run=args.dry_run,
        )
    except ValueError as e:
        sys.exit(str(e))
    print(result.text())
    if args.dry_run:
        print("dry run: nothing was copied or added")
    elif sum(result.added.values()):
        print("the watch loop trains the new models by itself (or run `stovewatch train`)")


def cmd_export_samples(args: argparse.Namespace) -> None:
    try:
        result = dataset.export_samples(
            Store(args.state), args.captures, args.folder, args.element, args.source
        )
    except ValueError as e:
        sys.exit(str(e))
    print(result.text().replace(" new", " exported").replace("added", "exported"))
    print(f"written to {args.folder}")


def cmd_snapshot(args: argparse.Namespace) -> None:
    frame = grab_frame(load_camera_config(args.env))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(args.out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="stovewatch", description=__doc__)
    p.add_argument(
        "--env",
        type=Path,
        default=DEFAULT_ENV,
        help="settings file: USERNAME_CAM, PASSWORD_CAM, IP_ADDR, optional MQTT_* (env vars override)",
    )
    p.add_argument("--calibration", type=Path, default=DEFAULT_CALIB)
    p.add_argument("--captures", type=Path, default=DEFAULT_CAPTURES)
    p.add_argument("--person-model", type=Path, default=DEFAULT_MODEL, help="YOLOX ONNX file")
    p.add_argument("--no-person", action="store_true", help="skip person detection")
    p.add_argument(
        "--models", type=Path, default=DEFAULT_MODELS, help="model files (downloaded on first use)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="refine layout from reference frames (everything off)")
    c.add_argument("references", type=Path, nargs="+", help="first: colour + light on; more: e.g. IR mode")
    c.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    c.add_argument("--out", type=Path, default=DEFAULT_CALIB)
    c.set_defaults(func=cmd_calibrate)

    c = sub.add_parser("check", help="analyse one frame (live or --image) and print JSON")
    c.add_argument("--image", type=Path)
    c.add_argument("--save", action="store_true", help="store frame, overlay and knob crops")
    c.add_argument("--compact", action="store_true")
    c.set_defaults(func=cmd_check)

    c = sub.add_parser("watch", help="check every --interval seconds, one JSON line per check")
    c.add_argument("--interval", type=float, default=60.0, help="seconds between checks (motion: at once)")
    c.add_argument(
        "--offline-after", type=int, default=3, help="failed grabs in a row before camera_offline=true"
    )
    c.add_argument(
        "--fast-interval",
        type=float,
        default=0.0,
        help="seconds between checks while someone is in the kitchen or the stove is on (0 = back-to-back)",
    )
    c.add_argument(
        "--fast-after-motion", type=float, default=5.0, help="minutes of fast checks after the last motion"
    )
    c.add_argument(
        "--photo-interval", type=float, default=5.0, help="seconds between stove photos to MQTT in fast mode"
    )
    c.add_argument(
        "--cooking-interval",
        type=float,
        default=10.0,
        help="with --save: seconds between full-size stove photos while hob or oven are on",
    )
    c.add_argument("--web-port", type=int, default=8080, help="web UI port (0 = off)")
    c.add_argument("--web-dir", type=Path, default=DEFAULT_WEB, help="built React app (web/dist)")
    c.add_argument("--save", action="store_true")
    c.add_argument("--no-mqtt", action="store_true", help="do not publish even if MQTT_HOST is set")
    c.add_argument("--no-ml", action="store_true", help="no trained models (classic detection only)")
    c.add_argument(
        "--state", type=Path, default=DEFAULT_STATE, help="hob/oven sessions (tracker.json) and events.jsonl"
    )
    c.set_defaults(func=cmd_watch)

    for name, func, text in (
        (
            "train",
            cmd_train,
            "train the ML models of elements with new pictures (the watch loop does this itself)",
        ),
        ("evaluate", cmd_evaluate, "test the ML models on the pictures in the database, nothing is saved"),
    ):
        c = sub.add_parser(name, help=text)
        c.add_argument("--state", type=Path, default=DEFAULT_STATE)
        c.add_argument("--element", action="append", help="only this element (e.g. knob:hob_1), repeatable")
        if name == "train":
            c.add_argument("--all", action="store_true", help="also elements without new pictures")
            c.add_argument(
                "--nice", type=int, default=10, help="lower CPU priority by this much (0 = no change)"
            )
        else:
            c.add_argument("--json", action="store_true")
        c.set_defaults(func=func)

    c = sub.add_parser(
        "import-samples",
        help="add labelled crops (e.g. of another stove) as training pictures, format: stovewatch.dataset",
        description=dataset.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    c.add_argument("folder", type=Path, help="sample folder (knob/<name>/<label>/..., or manifest.json)")
    c.add_argument("--state", type=Path, default=DEFAULT_STATE)
    c.add_argument(
        "--map",
        action="append",
        metavar="OLD=NEW",
        help="element name in the folder -> name here, repeatable",
    )
    c.add_argument(
        "--all", action="store_true", help="also elements and labels the active setup does not have"
    )
    c.add_argument("--dry-run", action="store_true", help="only count, copy and add nothing")
    c.set_defaults(func=cmd_import_samples)

    c = sub.add_parser(
        "export-samples",
        help="write the training pictures to a folder, format: stovewatch.dataset",
        description="Write the training pictures (crops of knobs, lamps and the oven window, never full frames) "
        "with a manifest.json, e.g. to share them. Warning: the crops may still show hands, clothes or parts of "
        "the kitchen; look through them before sharing.",
    )
    c.add_argument("folder", type=Path, help="new or empty folder")
    c.add_argument("--state", type=Path, default=DEFAULT_STATE)
    c.add_argument("--element", action="append", help="only this element (e.g. knob:hob_1), repeatable")
    c.add_argument(
        "--source", action="append", help="only pictures from learn, correction, import, ... (repeatable)"
    )
    c.set_defaults(func=cmd_export_samples)

    c = sub.add_parser("snapshot", help="save one live frame")
    c.add_argument("out", type=Path)
    c.set_defaults(func=cmd_snapshot)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
