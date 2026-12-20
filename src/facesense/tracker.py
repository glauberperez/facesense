"""Lightweight IoU tracker that smooths identity, emotion and age across frames.

Detections are matched to tracks every frame; the heavier per-face results
(embedding, age/gender, emotion) arrive only on some frames and are folded in
with `Track.observe`.
"""

from __future__ import annotations

import itertools
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .engine import FaceResult


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _ema(old, new, alpha: float):
    return new if old is None else (1 - alpha) * old + alpha * new


@dataclass
class Track:
    id: int
    face: FaceResult
    alpha: float = 0.3  # EMA weight of the newest observation
    emotions: np.ndarray | None = None
    age: float | None = None
    male_score: float | None = None  # EMA of P(male)
    hits: int = 1
    misses: int = 0
    first_seen: float = field(default_factory=time.monotonic)
    # Recent recognition results: (person_id or None, similarity)
    votes: deque = field(default_factory=lambda: deque(maxlen=15))
    logged: bool = False
    emotion_staleness: int = 0  # frames since emotion was last updated

    @property
    def gender(self) -> str | None:
        return None if self.male_score is None else ("M" if self.male_score >= 0.5 else "F")

    def due(self, every: int) -> bool:
        """True on 1 of every `every` frames, staggered by track id to spread the load."""
        return (self.hits + self.id) % every == 0

    def observe(self, face: FaceResult) -> None:
        """Fold whatever this frame's face carries (emotion, age, gender) into the averages."""
        a = self.alpha
        if face.emotions is not None:
            self.emotions = _ema(self.emotions, face.emotions, a)
            self.emotion_staleness = 0
        else:
            self.emotion_staleness += 1
        if face.age is not None:
            self.age = _ema(self.age, float(face.age), a)
        if face.gender is not None:
            self.male_score = _ema(self.male_score, 1.0 if face.gender == "M" else 0.0, a)

    def identity(self, min_votes: int = 3) -> tuple[int | None, float]:
        """Most frequent person among recent votes, with its mean similarity."""
        known = [pid for pid, _ in self.votes if pid is not None]
        if not known:
            return None, max((s for _, s in self.votes), default=0.0)
        pid, count = Counter(known).most_common(1)[0]
        # Require a majority of a minimum size so one lucky frame doesn't flip identity.
        if count < min(min_votes, len(self.votes)) or count * 2 < len(self.votes):
            return None, 0.0
        sims = [s for p, s in self.votes if p == pid]
        return pid, float(np.mean(sims))


class Tracker:
    def __init__(self, iou_threshold: float = 0.3, max_misses: int = 10, alpha: float = 0.3) -> None:
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.alpha = alpha
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)

    def update(self, faces: list[FaceResult]) -> list[tuple[Track, FaceResult]]:
        """Assign detections to tracks by box overlap. Returns (track, face) pairs for this frame."""
        pairs = sorted(
            (
                (iou(t.face.bbox, f.bbox), ti, fi)
                for ti, t in enumerate(self.tracks)
                for fi, f in enumerate(faces)
            ),
            reverse=True,
        )
        used_t, used_f, matched = set(), set(), []
        for score, ti, fi in pairs:
            if score < self.iou_threshold:
                break
            if ti in used_t or fi in used_f:
                continue
            used_t.add(ti)
            used_f.add(fi)
            t = self.tracks[ti]
            t.face = faces[fi]
            t.hits += 1
            t.misses = 0
            matched.append((t, faces[fi]))

        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

        for fi, f in enumerate(faces):
            if fi not in used_f:
                t = Track(id=next(self._ids), face=f, alpha=self.alpha)
                self.tracks.append(t)
                matched.append((t, f))
        return matched

    def reset_identities(self) -> None:
        for t in self.tracks:
            t.votes.clear()
