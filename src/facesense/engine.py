"""Face analysis split in stages so the pipeline can skip work on frames that don't need it.

- detect():    every frame (SCRFD, ~11 ms on Apple Neural Engine)
- identify():  ArcFace embedding + age/gender, only when a track needs it
- emotions():  HSEmotion, batched, only when a track needs it
- analyze():   all of the above (used for still photos)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from .config import Settings
from .emotion import EmotionModel

ort.set_default_logger_severity(3)
warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class FaceResult:
    bbox: np.ndarray  # x1, y1, x2, y2 (float)
    det_score: float
    embedding: np.ndarray | None = None  # L2-normalized, 512-d
    age: int | None = None
    gender: str | None = None  # "M" | "F"
    emotions: np.ndarray | None = None  # (8,) probabilities, see emotion.LABELS
    raw: Any = field(default=None, repr=False)  # insightface Face (holds landmarks)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float((x2 - x1) * (y2 - y1))

    def crop(self, frame: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return crop_box(frame, self.bbox, margin)


def crop_box(frame: np.ndarray, bbox: np.ndarray, margin: float = 0.0) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(int(x1 - mx), 0), max(int(y1 - my), 0)
    x2, y2 = min(int(x2 + mx), w), min(int(y2 + my), h)
    return frame[y1:y2, x1:x2]


def providers() -> list:
    available = ort.get_available_providers()
    preferred = ["CoreMLExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    return [p for p in preferred if p in available]


class FaceEngine:
    def __init__(self, settings: Settings) -> None:
        from insightface.app import FaceAnalysis  # heavy import, keep it lazy
        from insightface.app.common import Face

        self._Face = Face
        self.settings = settings
        self.app = FaceAnalysis(
            name=settings.model_pack,
            allowed_modules=["detection", "recognition", "genderage"],
            providers=providers(),
        )
        self.app.prepare(ctx_id=0, det_size=(settings.det_size, settings.det_size))
        self.recognizer = self.app.models["recognition"]
        self.genderage = self.app.models["genderage"]
        self.emotion = EmotionModel()

    def detect(self, frame: np.ndarray) -> list[FaceResult]:
        bboxes, kpss = self.app.det_model.detect(frame, max_num=0, metric="default")
        s = self.settings
        faces = []
        for box, kps in zip(bboxes, kpss if kpss is not None else [None] * len(bboxes)):
            bbox, score = box[:4].astype(np.float32), float(box[4])
            if score < s.min_det_score or min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < s.min_face_px:
                continue
            if crop_box(frame, bbox).size == 0:
                continue
            faces.append(
                FaceResult(bbox=bbox, det_score=score, raw=self._Face(bbox=bbox, kps=kps, det_score=score))
            )
        return faces

    def identify(self, frame: np.ndarray, faces: list[FaceResult]) -> None:
        """Fill embedding, age and gender in place."""
        for f in faces:
            self.recognizer.get(frame, f.raw)
            self.genderage.get(frame, f.raw)
            f.embedding = f.raw.normed_embedding.astype(np.float32)
            f.age, f.gender = int(f.raw.age), f.raw.sex

    def emotions(self, frame: np.ndarray, faces: list[FaceResult]) -> None:
        """Fill emotion probabilities in place."""
        probs = self.emotion.predict([f.crop(frame) for f in faces])
        for f, p in zip(faces, probs):
            f.emotions = p

    def analyze(self, frame: np.ndarray) -> list[FaceResult]:
        faces = self.detect(frame)
        self.identify(frame, faces)
        self.emotions(frame, faces)
        return faces

    def analyze_image_file(self, data: bytes) -> tuple[list[FaceResult], np.ndarray]:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Imagem inválida")
        return self.analyze(img), img
