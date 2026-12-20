"""Runtime settings, overridable via FACESENSE_* environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"FACESENSE_{name}", default)


@dataclass
class Settings:
    # Where the SQLite database (people, face embeddings, events) lives. Never commit it.
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data")))
    # InsightFace model pack: buffalo_l (most accurate) or buffalo_s (lighter).
    model_pack: str = field(default_factory=lambda: _env("MODEL_PACK", "buffalo_l"))
    det_size: int = field(default_factory=lambda: int(_env("DET_SIZE", "640")))
    # Cosine similarity above which a face is considered a registered person.
    match_threshold: float = field(default_factory=lambda: float(_env("MATCH_THRESHOLD", "0.45")))
    # Minimum detector confidence / face size (px) for a face to be analyzed.
    min_det_score: float = 0.6
    min_face_px: int = 40
    # Do not log the same person again within this many seconds.
    event_cooldown_s: float = 60.0

    @property
    def db_path(self) -> Path:
        return self.data_dir / "facesense.db"
