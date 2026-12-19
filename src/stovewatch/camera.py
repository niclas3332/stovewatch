"""Grab single frames from the Reolink camera over RTSP (via ffmpeg)."""

from __future__ import annotations

import os
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np


class CameraOffline(Exception):
    """The camera did not deliver a frame (not reachable, auth error, stream error)."""


@dataclass(frozen=True)
class CameraConfig:
    host: str
    user: str
    password: str
    port: int = 554
    stream: str = "h264Preview_01_main"
    timeout_s: float = 20.0

    def rtsp_url(self) -> str:
        return f"rtsp://{quote(self.user, safe='')}:{quote(self.password, safe='')}@{self.host}:{self.port}/{self.stream}"


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_settings(path: Path | None) -> dict[str, str]:
    """KEY=VALUE file (if it exists), overridden by environment variables of the same name.

    File values are taken literally; no shell expansion (passwords may contain `$`).
    The environment variables are used in the container.
    """
    values = _parse_env_file(path) if path and path.exists() else {}
    return values | {k: v for k, v in os.environ.items() if k in SETTINGS_KEYS and v}


SETTINGS_KEYS = (
    "USERNAME_CAM",
    "PASSWORD_CAM",
    "IP_ADDR",
    "MQTT_HOST",
    "MQTT_PORT",
    "MQTT_USER",
    "MQTT_PASSWORD",
    "MQTT_MOTION_TOPIC",
    "MQTT_LANG",
)


def load_camera_config(path: Path | None) -> CameraConfig:
    """Camera access: USERNAME_CAM, PASSWORD_CAM, IP_ADDR (see load_settings)."""
    values = load_settings(path)
    missing = [k for k in ("USERNAME_CAM", "PASSWORD_CAM", "IP_ADDR") if not values.get(k)]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    return CameraConfig(host=values["IP_ADDR"], user=values["USERNAME_CAM"], password=values["PASSWORD_CAM"])


def port_open(host: str, port: int, timeout_s: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def grab_frame(cfg: CameraConfig) -> np.ndarray:
    """Return one BGR frame from the main stream. Raises CameraOffline on any failure."""
    if not port_open(cfg.host, cfg.port):
        raise CameraOffline(f"RTSP port {cfg.host}:{cfg.port} not reachable")
    # -skip_frame nokey: decode only key frames. The first frame of a stream can otherwise be a
    # delta frame without its reference and comes out with green/pink garbage blocks.
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-rtsp_transport",
        "tcp",
        "-skip_frame",
        "nokey",
        "-i",
        cfg.rtsp_url(),
        "-frames:v",
        "1",
        "-c:v",
        "mjpeg",
        "-q:v",
        "2",
        "-f",
        "image2pipe",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=cfg.timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        raise CameraOffline(f"no frame within {cfg.timeout_s:.0f}s") from exc
    if proc.returncode != 0 or not proc.stdout:
        # ffmpeg may echo the URL; never let the password reach logs.
        err = proc.stderr.decode(errors="replace").replace(cfg.rtsp_url(), "rtsp://***@" + cfg.host)
        raise CameraOffline(f"ffmpeg failed: {err.strip()[:300]}")
    frame = cv2.imdecode(np.frombuffer(proc.stdout, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise CameraOffline("could not decode frame")
    return frame
