"""Frames from the Reolink camera over RTSP (via ffmpeg): single grabs or a stream that stays open."""

from __future__ import annotations

import collections
import os
import socket
import subprocess
import threading
import time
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


class KeyframeStream:
    """Keeps the RTSP stream open and decodes only key frames (one per "Interframe Space", 1-2 s).

    One grab_frame() needs ~7 s (connect + wait for a key frame); an open stream delivers every key frame.
    ffmpeg writes each frame as BMP (no encoding cost) to a pipe; a reader thread keeps the newest one.
    If ffmpeg ends (camera gone, network), the thread starts it again after a short pause.
    """

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._error = ""
        self._running = False
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="keyframe-stream", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        proc = self._proc
        if proc and proc.poll() is None:
            proc.terminate()
        if self._thread:
            self._thread.join(timeout=10)
        with self._cond:
            self._frame = None

    def next_frame(self, after: int, timeout_s: float | None = None) -> tuple[int, np.ndarray]:
        """Wait for a frame newer than sequence number `after`. Raises CameraOffline on timeout."""
        timeout_s = self.cfg.timeout_s if timeout_s is None else timeout_s
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > after and self._frame is not None, timeout_s):
                raise CameraOffline(f"stream: no key frame within {timeout_s:.0f}s {self._error}".strip())
            return self._seq, self._frame

    def _cmd(self) -> list[str]:
        return [
            "ffmpeg",
            "-loglevel",
            "error",
            "-rtsp_transport",
            "tcp",
            "-timeout",
            "10000000",  # socket timeout in microseconds: a hanging stream ends ffmpeg
            "-skip_frame",
            "nokey",
            "-i",
            self.cfg.rtsp_url(),
            "-an",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "bmp",
            "-f",
            "image2pipe",
            "-",
        ]

    def _run(self) -> None:
        while self._running:
            if not port_open(self.cfg.host, self.cfg.port):
                self._error = f"(RTSP port {self.cfg.host}:{self.cfg.port} not reachable)"
                time.sleep(5)
                continue
            err_tail: collections.deque[str] = collections.deque(maxlen=5)
            self._proc = subprocess.Popen(
                self._cmd(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            stderr_thread = threading.Thread(
                target=self._drain, args=(self._proc.stderr, err_tail), daemon=True
            )
            stderr_thread.start()
            try:
                self._read_frames(self._proc.stdout)
            finally:
                if self._proc.poll() is None:
                    self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                stderr_thread.join(timeout=2)
            # ffmpeg may echo the URL; never let the password reach logs.
            err = " ".join(err_tail).replace(self.cfg.rtsp_url(), "rtsp://***@" + self.cfg.host)
            self._error = f"(ffmpeg ended: {err[:200]})" if err else "(ffmpeg ended)"
            if self._running:
                time.sleep(2)

    def _read_frames(self, out) -> None:
        while self._running:
            head = out.read(6)  # "BM" + file size (little endian)
            if len(head) < 6 or head[:2] != b"BM":
                return
            size = int.from_bytes(head[2:6], "little")
            rest = out.read(size - 6)
            if len(rest) < size - 6:
                return
            frame = cv2.imdecode(np.frombuffer(head + rest, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._error = ""
                self._cond.notify_all()

    @staticmethod
    def _drain(stream, tail: collections.deque) -> None:
        for line in iter(stream.readline, b""):
            tail.append(line.decode(errors="replace").strip())


# Sound of the kitchen (the camera microphone, AAC 16 kHz mono) as MP3 for the browser. The microphone is quiet
# (2026-12-20: mean -43 dB): dynaudnorm lifts quiet sounds like bubbling, highpass drops the hum.
AUDIO_FILTER = "highpass=f=80,dynaudnorm=f=100:g=7:m=30"  # 0.7 s look-ahead


def audio_cmd(cfg: CameraConfig) -> list[str]:
    """ffmpeg command: sound of the sub stream (no second main stream for the camera) as MP3 on stdout."""
    sub = CameraConfig(cfg.host, cfg.user, cfg.password, cfg.port, "h264Preview_01_sub", cfg.timeout_s)
    return [
        "ffmpeg",
        "-loglevel",
        "error",
        "-rtsp_transport",
        "tcp",
        "-timeout",
        "10000000",
        "-fflags",
        "nobuffer",
        "-probesize",  # short probe: sound after ~4 s instead of ~8 s
        "32768",
        "-analyzeduration",
        "500000",
        "-i",
        sub.rtsp_url(),
        "-vn",
        "-af",
        AUDIO_FILTER,
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        "-flush_packets",
        "1",
        "-f",
        "mp3",
        "-",
    ]
