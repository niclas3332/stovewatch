"""Person detection with YOLOX-S (OpenCV model zoo, Apache 2.0), run on the CPU through cv2.dnn.

Model file: models/object_detection_yolox_2022nov.onnx (not in git, see README).
Pre- and post-processing follow the reference code in opencv_zoo/models/object_detection_yolox.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MODEL = Path("models/object_detection_yolox_2022nov.onnx")
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
PERSON_CLASS = 0  # COCO class 0 = person


@dataclass
class Person:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in frame pixels
    score: float


def _anchors() -> tuple[np.ndarray, np.ndarray]:
    grids, strides = [], []
    for stride in STRIDES:
        size = INPUT_SIZE // stride
        xv, yv = np.meshgrid(np.arange(size), np.arange(size))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((size * size, 1), stride))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


class PersonDetector:
    def __init__(self, model: Path = DEFAULT_MODEL, min_score: float = 0.5, nms: float = 0.5):
        if not model.exists():
            raise FileNotFoundError(f"person model missing: {model} (see README)")
        self.net = cv2.dnn.readNet(str(model))
        self.min_score = min_score
        self.nms = nms
        self.grids, self.strides = _anchors()

    def detect(self, frame: np.ndarray) -> list[Person]:
        h, w = frame.shape[:2]
        ratio = min(INPUT_SIZE / h, INPUT_SIZE / w)
        rw, rh = int(w * ratio), int(h * ratio)
        padded = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114.0, dtype=np.float32)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        padded[:rh, :rw] = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
        self.net.setInput(np.transpose(padded, (2, 0, 1))[np.newaxis])
        dets = self.net.forward(self.net.getUnconnectedOutLayersNames())[0][0]

        xy = (dets[:, :2] + self.grids) * self.strides
        wh = np.exp(dets[:, 2:4]) * self.strides
        scores = dets[:, 4] * dets[:, 5 + PERSON_CLASS]
        keep = scores >= self.min_score
        if not keep.any():
            return []
        xy, wh, scores = xy[keep], wh[keep], scores[keep]
        boxes = np.concatenate([xy - wh / 2, wh], axis=1)  # x, y, w, h in letterbox pixels
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.min_score, self.nms)
        people = []
        for i in np.array(idx).flatten():
            x, y, bw, bh = boxes[i] / ratio
            box = (max(0, int(x)), max(0, int(y)), min(w, int(x + bw)), min(h, int(y + bh)))
            people.append(Person(box=box, score=round(float(scores[i]), 2)))
        return people


def covers(box: tuple[int, int, int, int], x: float, y: float, margin: int = 0) -> bool:
    x0, y0, x1, y1 = box
    return x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin
