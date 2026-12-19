"""Command line: calibrate, check (one frame), watch (loop), snapshot."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stovewatch import vision
from stovewatch.analyze import Status, analyze
from stovewatch.calibrate import References, calibrate, load_references
from stovewatch.camera import CameraOffline, grab_frame, load_camera_config
from stovewatch.layout import Calibration, load_layout
from stovewatch.person import DEFAULT_MODEL, PersonDetector, ensure_model

DEFAULT_ENV = Path.home() / ".reolink"
DEFAULT_LAYOUT = Path("config/layout.toml")
DEFAULT_CALIB = Path("config/calibration")
DEFAULT_CAPTURES = Path("data/captures")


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
    for name, (x, y) in calib.layout.lamps.items():
        on = status.lamps.get(name, {}).get("on")
        cv2.circle(overlay, (x + dx, y + dy), 14, (0, 0, 255) if on else (128, 128, 128), 2)
    x0, y0, x1, y1 = calib.layout.panel
    cv2.imwrite(
        str(day / f"{stamp}_panel.jpg"), overlay[y0 + dy - 40 : y1 + dy + 40, x0 + dx - 40 : x1 + dx + 40]
    )
    return day / f"{stamp}.jpg"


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
                    "time": datetime.now().isoformat(timespec="seconds"),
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


def cmd_watch(args: argparse.Namespace) -> None:
    calib, refs = _load_calibration(args.calibration)
    cam = load_camera_config(args.env)
    detector = _detector(args)
    failures = 0
    last_key = None
    last_shift = (0, 0)  # shift of the last frame with the stove in view
    while True:
        started = time.monotonic()
        try:
            frame = grab_frame(cam)
            failures = 0
            status = _analyze(frame, calib, refs, detector, last_shift=last_shift)
            if status.stove_visible:
                last_shift = status.shift
            out = asdict(status) | {"camera_offline": False}
            if args.save:
                key = _state_key(status)
                saved = save_capture(frame, status, calib, args.captures, full=key != last_key)
                last_key = key
                if saved:
                    out["saved"] = str(saved)
        except CameraOffline as exc:
            failures += 1
            out = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "camera_offline": failures >= args.offline_after,
                "failures": failures,
                "error": str(exc),
            }
        print(json.dumps(out), flush=True)
        time.sleep(max(0.0, args.interval - (time.monotonic() - started)))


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
        help="camera access file (USERNAME_CAM, PASSWORD_CAM, IP_ADDR)",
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
    c.add_argument("--interval", type=float, default=30.0)
    c.add_argument(
        "--offline-after", type=int, default=3, help="failed grabs in a row before camera_offline=true"
    )
    c.add_argument("--save", action="store_true")
    c.set_defaults(func=cmd_watch)

    c = sub.add_parser("snapshot", help="save one live frame")
    c.add_argument("out", type=Path)
    c.set_defaults(func=cmd_snapshot)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
