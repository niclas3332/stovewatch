"""Command line: calibrate, check (one frame), watch (loop), snapshot."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stovewatch import stove, vision
from stovewatch.analyze import Status, analyze
from stovewatch.calibrate import References, calibrate, load_references
from stovewatch.camera import (
    CameraOffline,
    IrKeeper,
    KeyframeStream,
    Onvif,
    grab_frame,
    load_camera_config,
    load_onvif_config,
    load_settings,
)
from stovewatch.layout import Calibration, load_layout, plates
from stovewatch.learn import Learning, import_learn_runs
from stovewatch.mqtt import Publisher, mqtt_config
from stovewatch.person import DEFAULT_MODEL, PersonDetector, ensure_model
from stovewatch.store import Store
from stovewatch.tracker import Tracker
from stovewatch.web import LiveState, create_app
from stovewatch.web import start as start_web

DEFAULT_ENV = Path.home() / ".reolink"
DEFAULT_LAYOUT = Path("config/layout.toml")
DEFAULT_CALIB = Path("config/calibration")
DEFAULT_CAPTURES = Path("data/captures")
DEFAULT_STATE = Path("data/state")
DEFAULT_WEB = Path("web/dist")


def save_capture(
    frame: np.ndarray, status: Status, calib: Calibration, root: Path, full: bool
) -> Path | None:
    """Collect training data.

    Always: one crop per knob (~15 KB each) and one status line in <day>/log.jsonl.
    With full=True also the whole frame (~1.7 MB) and an annotated crop of the panel.
    Returns the path of the full frame, if one was written.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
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


def save_cooking_photo(crop: np.ndarray, status: Status, summary: dict, root: Path) -> Path:
    """Training data while the stove is on: full-resolution stove crop + one log line with the settings.

    data/captures/cooking/<day>/<time>.jpg and <day>/log.jsonl (file, hob levels, oven, person, issues).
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
    # A black frame shows no people; skip the model there.
    people = None
    if detector is not None and vision.lighting_mode(frame) != "dark":
        people = detector.detect(frame)
    return analyze(frame, calib, refs, people=people, **kw)


def _load_calibration(calib_dir: Path) -> tuple[Calibration, References]:
    path = calib_dir / "calibration.json"
    if not path.exists():
        sys.exit(f"no calibration in {calib_dir}; run `stovewatch calibrate` first")
    calib = Calibration.load(path)
    return calib, load_references(calib, calib_dir)


def cmd_calibrate(args: argparse.Namespace) -> None:
    calib = calibrate(load_layout(args.layout), args.references, args.out)
    for k in calib.layout.knobs:
        print(f"{k.name:14s} centre=({k.cx:.1f}, {k.cy:.1f}) r={k.r:.1f} notch={k.notch_deg:.0f}°")
    print(f"written to {args.out} (check {args.out / 'calibration_check.jpg'})")


def _frame(args: argparse.Namespace) -> np.ndarray:
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            sys.exit(f"cannot read {args.image}")
        return frame
    return grab_frame(load_camera_config(args.env))


def cmd_check(args: argparse.Namespace) -> None:
    calib, refs = _load_calibration(args.calibration)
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
    calib, refs = _load_calibration(args.calibration)
    settings = load_settings(args.env)
    cam = load_camera_config(args.env)
    onvif = load_onvif_config(args.env)  # optional: IR mode of the camera (read, and kept with IR_MODE)
    ir = IrKeeper(Onvif(onvif)) if onvif else None
    detector = _detector(args)
    store = Store(args.state)
    if store.active_setup() is None:
        # installation from before setups (layout.toml): its description becomes the first setup, same names
        store.add_setup(stove.from_calibration(calib), None)
    if args.save and args.captures.exists():
        added = import_learn_runs(store, args.captures)
        if added:
            print(f"{added} learning pictures added as training samples", file=sys.stderr, flush=True)
    tracker = Tracker(args.state, list(plates(calib.layout)))
    mq = None if args.no_mqtt else mqtt_config(settings)
    publisher = Publisher(mq) if mq else None
    if publisher:
        publisher.start()
    live = LiveState()
    # learned knob tables (data/state/knob_tables.json) replace the ones from layout.toml from here on
    learning = Learning(calib, args.state, args.captures if args.save else None, store=store)
    if publisher:
        learning.wake = publisher.motion.set  # starting a learning phase: check at once, in fast mode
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
    summary: dict = tracker.summary(datetime.now().astimezone().isoformat(timespec="seconds"))
    try:
        while True:
            started = time.monotonic()
            # -- new setup from the web UI (/api/setup/apply): load its calibration ------------------------
            if live.reload.is_set():
                live.reload.clear()
                try:
                    new_calib, refs = _load_calibration(args.calibration)
                except (OSError, ValueError, SystemExit) as e:
                    print(
                        f"error: new setup not loaded, keeping the old one: {e}", file=sys.stderr, flush=True
                    )
                else:
                    stove.swap_in(calib, new_calib)  # same object: web UI and learning see it too
                    learning.relayout()
                    tracker.relayout(list(plates(calib.layout)))
                    last_shift = (0, 0)
                    print("new setup loaded", file=sys.stderr, flush=True)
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
                status = _analyze(frame, calib, refs, detector, last_shift=last_shift)
                if status.stove_visible:
                    last_shift = status.shift
                summary, events = tracker.update(status)
                ir_mode = ir.check() if ir else None
                learning.feed(status, frame, ir_mode)
                out = asdict(status) | {"camera_offline": False, "fast": fast, "ir_mode": ir_mode} | summary
                # Report (log line, MQTT, training crops) on every change at once, else once per --interval.
                key = _report_key(status, summary)
                report = key != last_report_key or time.monotonic() - last_report >= args.interval
                if report:
                    last_report_key, last_report = key, time.monotonic()
                    if args.save:
                        state_key = _state_key(status)
                        saved = save_capture(frame, status, calib, args.captures, full=state_key != last_key)
                        last_key = state_key
                        if saved:
                            out["saved"] = str(saved)
                    if publisher:
                        publisher.publish(out)
                # Training data while hob or oven are on (no idle pictures): every --cooking-interval and on
                # every change.
                cooking = summary["hob"]["on"] or summary["oven"]["on"]
                if (
                    args.save
                    and cooking
                    and (events or time.monotonic() - last_cooking >= args.cooking_interval)
                ):
                    crop = stove_crop(
                        frame, calib.layout, status.shift if status.stove_visible else last_shift
                    )
                    save_cooking_photo(crop, status, summary, args.captures)
                    last_cooking = time.monotonic()
                # Photo of the stove for HA and the web UI: with every report, in fast mode at least every
                # --photo-interval.
                live.update(out=out, frame=frame)
                if report or (fast and time.monotonic() - last_photo >= args.photo_interval):
                    photo = stove_photo(
                        frame, calib.layout, status.shift if status.stove_visible else last_shift
                    )
                    if photo:
                        live.update(photo=photo)
                        if publisher:
                            publisher.publish_photo(photo)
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
                    if publisher:
                        publisher.publish(out)
            for event in events:
                print(json.dumps({"event": event}), flush=True)
                if publisher:
                    publisher.publish_event(event)
            if report:
                print(json.dumps(out), flush=True)
            fast = (
                fast_mode(
                    summary,
                    publisher.occupied if publisher else False,
                    publisher.last_motion if publisher else None,
                    time.monotonic(),
                    args.fast_after_motion * 60,
                )
                or learning.active
                or bool(tracker.pending)  # a change waits for its second check: check again at once
            )
            interval = args.fast_interval if fast else args.interval
            wait = max(0.0, interval - (time.monotonic() - started))
            if publisher:
                # Motion in the kitchen: check right away instead of waiting for the next interval.
                if publisher.motion.wait(wait):
                    publisher.motion.clear()
                    fast = True  # someone just came in: open the stream right away
            else:
                time.sleep(wait)
    finally:
        stream.stop()
        if publisher:
            publisher.stop()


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
    c.add_argument(
        "--state", type=Path, default=DEFAULT_STATE, help="hob/oven sessions (tracker.json) and events.jsonl"
    )
    c.set_defaults(func=cmd_watch)

    c = sub.add_parser("snapshot", help="save one live frame")
    c.add_argument("out", type=Path)
    c.set_defaults(func=cmd_snapshot)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
