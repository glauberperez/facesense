"""Facial emotion recognition with HSEmotion (EfficientNet-B0 trained on AffectNet).

Model: https://github.com/HSE-asavchenko/face-emotion-recognition (Apache-2.0).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL_NAME = "enet_b0_8_best_vgaf"
MODEL_URL = (
    "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/"
    f"models/affectnet_emotions/onnx/{MODEL_NAME}.onnx"
)
LABELS = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
LABELS_PT = {
    "anger": "Raiva",
    "contempt": "Desprezo",
    "disgust": "Nojo",
    "fear": "Medo",
    "happiness": "Feliz",
    "neutral": "Neutro",
    "sadness": "Triste",
    "surprise": "Surpresa",
}

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _model_path() -> Path:
    path = Path.home() / ".facesense" / "models" / f"{MODEL_NAME}.onnx"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading emotion model to {path} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(path)
    return path


class EmotionModel:
    size = 224

    def __init__(self) -> None:
        providers: list = ["CPUExecutionProvider"]
        if "CoreMLExecutionProvider" in ort.get_available_providers():
            # MLProgram runs on the Neural Engine/GPU, so it doesn't compete with other CPU load.
            coreml = {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}
            providers.insert(0, ("CoreMLExecutionProvider", coreml))
        self.session = ort.InferenceSession(str(_model_path()), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Return an (N, 8) array of probabilities, columns ordered as LABELS."""
        if not crops_bgr:
            return np.zeros((0, len(LABELS)), dtype=np.float32)
        batch = np.stack([self._preprocess(c) for c in crops_bgr])
        logits = self.session.run(None, {self.input_name: batch})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def _preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(crop_bgr, (self.size, self.size)), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
        return x.transpose(2, 0, 1)
