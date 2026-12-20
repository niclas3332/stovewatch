"""Frames from the Reolink camera over RTSP (via ffmpeg): single grabs or a stream that stays open."""

from __future__ import annotations

import base64
import collections
import hashlib
import os
import re
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.sax.saxutils import escape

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
    stream: str = "h264Preview_01_main"  # RTSP path of the picture (RTSP_PATH); default: Reolink main stream
    timeout_s: float = 20.0
    audio_stream: str = "h264Preview_01_sub"  # RTSP path for the live sound (RTSP_AUDIO_PATH)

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
    "ONVIF_USER",
    "ONVIF_PASSWORD",
    "ONVIF_PORT",
    "IR_MODE",
    "RTSP_PORT",
    "RTSP_PATH",
    "RTSP_AUDIO_PATH",
)


def load_camera_config(path: Path | None) -> CameraConfig:
    """Camera access: USERNAME_CAM, PASSWORD_CAM, IP_ADDR; optional RTSP_PORT (554), RTSP_PATH (stream path,
    default the Reolink main stream) and RTSP_AUDIO_PATH (stream with sound, default the Reolink sub stream; set it
    to the same path as RTSP_PATH if the camera has only one stream). See load_settings."""
    values = load_settings(path)
    missing = [k for k in ("USERNAME_CAM", "PASSWORD_CAM", "IP_ADDR") if not values.get(k)]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    try:
        port = int(values.get("RTSP_PORT") or 554)
    except ValueError:
        raise ValueError(f"{path}: RTSP_PORT must be a number") from None
    path_main = (values.get("RTSP_PATH") or "h264Preview_01_main").lstrip("/")
    return CameraConfig(
        host=values["IP_ADDR"],
        user=values["USERNAME_CAM"],
        password=values["PASSWORD_CAM"],
        port=port,
        stream=path_main,
        audio_stream=(values.get("RTSP_AUDIO_PATH") or "h264Preview_01_sub").lstrip("/"),
    )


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
    sub = CameraConfig(cfg.host, cfg.user, cfg.password, cfg.port, cfg.audio_stream, cfg.timeout_s)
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


# -- ONVIF ---------------------------------------------------------------------------------------------------
# Only used when ONVIF_USER and ONVIF_PASSWORD are set (Reolink: the same login as RTSP, port 8000).
# IR: the RLC-811A offers the IR cut filter modes AUTO (switches to IR in the dark) and OFF (always colour, which is
# how stovewatch wants it: on a black frame the red lamps are the clearest signal).
# IR_MODE = off / auto: keep the camera in this mode (set it back if it changed); not set: only read it.


class OnvifError(Exception):
    pass


@dataclass
class OnvifConfig:
    host: str
    user: str
    password: str
    port: int = 8000
    ir_mode: str | None = None  # "OFF" / "AUTO": keep the camera in this mode


def load_onvif_config(path: Path | None) -> OnvifConfig | None:
    values = load_settings(path)
    if not (values.get("ONVIF_USER") and values.get("ONVIF_PASSWORD") and values.get("IP_ADDR")):
        return None
    ir = (values.get("IR_MODE") or "").upper() or None
    if ir not in (None, "OFF", "AUTO"):
        raise ValueError(f"IR_MODE must be off or auto, not {values['IR_MODE']!r}")
    return OnvifConfig(
        values["IP_ADDR"],
        values["ONVIF_USER"],
        values["ONVIF_PASSWORD"],
        int(values.get("ONVIF_PORT") or 8000),
        ir,
    )


def _security(user: str, password: str) -> str:
    """WS-Security UsernameToken with password digest (the password itself is never sent)."""
    nonce = os.urandom(16)
    created = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + password.encode()).digest()).decode()
    wsse = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-"
    return (
        f'<s:Header><Security s:mustUnderstand="1" xmlns="{wsse}wssecurity-secext-1.0.xsd"><UsernameToken>'
        f"<Username>{escape(user)}</Username>"
        f'<Password Type="{wsse}username-token-profile-1.0#PasswordDigest">{digest}</Password>'
        f'<Nonce EncodingType="{wsse}soap-message-security-1.0#Base64Binary">{base64.b64encode(nonce).decode()}</Nonce>'
        f'<Created xmlns="{wsse}wssecurity-utility-1.0.xsd">{created}</Created>'
        "</UsernameToken></Security></s:Header>"
    )


IMAGING = 'xmlns="http://www.onvif.org/ver20/imaging/wsdl"'


class Onvif:
    def __init__(self, cfg: OnvifConfig, timeout_s: float = 5.0):
        self.cfg = cfg
        self.timeout_s = timeout_s
        self._source: str | None = None

    def call(self, service: str, body: str) -> str:
        env = (
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            f"{_security(self.cfg.user, self.cfg.password)}<s:Body>{body}</s:Body></s:Envelope>"
        )
        req = Request(
            f"http://{self.cfg.host}:{self.cfg.port}/onvif/{service}",
            data=env.encode(),
            headers={"Content-Type": "application/soap+xml; charset=utf-8"},
        )
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:
                return resp.read().decode(errors="replace")
        except (URLError, OSError) as exc:  # HTTPError (e.g. 400 wrong login) is a URLError
            raise OnvifError(f"onvif {service}: {exc}") from None

    def source(self) -> str:
        if self._source is None:
            xml = self.call(
                "media_service", '<GetVideoSources xmlns="http://www.onvif.org/ver10/media/wsdl"/>'
            )
            m = re.search(r'VideoSources[^>]*token="([^"]+)"', xml)
            if not m:
                raise OnvifError("onvif: no video source")
            self._source = m.group(1)
        return self._source

    def ir_mode(self) -> str:
        """IR cut filter mode: "OFF" (colour) or "AUTO" (IR in the dark)."""
        xml = self.call(
            "imaging_service",
            f"<GetImagingSettings {IMAGING}><VideoSourceToken>{self.source()}</VideoSourceToken></GetImagingSettings>",
        )
        m = re.search(r"IrCutFilter>([A-Z]+)<", xml)
        if not m:
            raise OnvifError("onvif: no IrCutFilter in the imaging settings")
        return m.group(1)

    def set_ir_mode(self, mode: str) -> None:
        self.call(
            "imaging_service",
            f"<SetImagingSettings {IMAGING}><VideoSourceToken>{self.source()}</VideoSourceToken>"
            f'<ImagingSettings><IrCutFilter xmlns="http://www.onvif.org/ver10/schema">{mode}</IrCutFilter>'
            "</ImagingSettings></SetImagingSettings>",
        )


class IrKeeper:
    """Reads the IR mode once a minute (for the status) and, with IR_MODE set, puts it back if it changed."""

    def __init__(self, onvif: Onvif, every_s: float = 60.0):
        self.onvif = onvif
        self.every_s = every_s
        self.mode: str | None = None
        self.error: str | None = None
        self._last = -1e9

    def check(self, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        if now - self._last < self.every_s:
            return self.mode
        self._last = now
        want = self.onvif.cfg.ir_mode
        try:
            mode = self.onvif.ir_mode()
            if want and mode != want:
                self.onvif.set_ir_mode(want)
                print(f"camera IR mode was {mode}, set back to {want} (IR_MODE)", file=sys.stderr, flush=True)
                mode = self.onvif.ir_mode()
            self.mode, self.error = mode, None
        except OnvifError as exc:
            if self.error != str(exc):
                print(f"warning: {exc}", file=sys.stderr, flush=True)
            self.mode, self.error = None, str(exc)
        return self.mode
