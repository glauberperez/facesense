"""Camera loop: capture -> analyze -> track -> recognize -> annotate -> log events."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Settings
from .emotion import LABELS, LABELS_PT
from .engine import FaceEngine, FaceResult
from .enrollment import EnrollmentError, make_thumbnail
from .source import FrameSource
from .storage import Store
from .tracker import Track, Tracker

KNOWN_COLOR = (80, 200, 60)  # BGR
UNKNOWN_COLOR = (0, 165, 255)

# Once a track is established, re-run the heavier models only on some frames.
RECOGNIZE_EVERY = 5  # embedding + age/gender
EMOTIONS_PER_FRAME = 2  # emotion is the slowest model (~17 ms/face): cap it per frame
WARMUP_HITS = 5  # recognize every frame while a track is new


@dataclass
class Snapshot:
    frame_id: int
    frame: np.ndarray  # raw (mirrored) frame
    faces: list[FaceResult]


class Pipeline:
    def __init__(self, engine: FaceEngine, store: Store, settings: Settings, source: str | int = 0):
        self.engine = engine
        self.store = store
        self.settings = settings
        self.source = FrameSource(source)
        self.tracker = Tracker()
        self.fps = 0.0
        self.camera_ok = False
        self._jpeg: bytes = _placeholder("Iniciando camera...")
        self._live: list[dict] = []
        self._snapshot: Snapshot | None = None
        self._frame_id = 0
        self._store_version = store.version
        self._last_logged: dict[int, float] = {}
        self._capturing = 0  # >0 while an enrollment needs embeddings on every frame
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="facesense-pipeline", daemon=True)

    # ---- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        self.source.start()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)
        self.source.stop()

    # ---- outputs ------------------------------------------------------------

    @property
    def frame_id(self) -> int:
        return self._frame_id

    def jpeg(self) -> bytes:
        return self._jpeg

    def live_faces(self) -> list[dict]:
        return self._live

    def wait_frame(self, after: int, timeout: float = 1.0) -> int:
        with self._cond:
            self._cond.wait_for(lambda: self._frame_id > after, timeout=timeout)
            return self._frame_id

    # ---- enrollment ---------------------------------------------------------

    def capture_samples(
        self, n: int = 8, interval: float = 0.25, timeout: float = 12.0
    ) -> list[tuple[np.ndarray, bytes]]:
        """Grab `n` embeddings of the single face in front of the camera, spaced in time."""
        samples: list[tuple[np.ndarray, bytes]] = []
        deadline = time.monotonic() + timeout
        last_id, last_t = -1, 0.0
        multiple_faces = False
        self._capturing += 1
        try:
            while len(samples) < n and time.monotonic() < deadline:
                last_id = self.wait_frame(last_id, timeout=1.0)
                snap = self._snapshot
                if snap is None or time.monotonic() - last_t < interval:
                    continue
                if len(snap.faces) > 1:
                    multiple_faces = True
                    continue
                if len(snap.faces) == 1 and snap.faces[0].embedding is not None:
                    face = snap.faces[0]
                    samples.append((face.embedding, make_thumbnail(snap.frame, face)))
                    last_t = time.monotonic()
        finally:
            self._capturing -= 1
        if len(samples) < max(3, n // 2):
            if not self.camera_ok:
                raise EnrollmentError("Câmera indisponível")
            if multiple_faces:
                raise EnrollmentError("Mais de um rosto na imagem: fique sozinho na frente da câmera")
            raise EnrollmentError("Nenhum rosto detectado: olhe para a câmera com boa iluminação")
        return samples

    # ---- main loop ----------------------------------------------------------

    def _run(self) -> None:
        last = time.monotonic()
        seq = 0
        while not self._stop.is_set():
            seq, frame = self.source.read(seq)
            if frame is None:
                self.camera_ok = False
                self._publish(_placeholder("Camera indisponivel - verifique a permissao"), [], None)
                continue
            self.camera_ok = True

            if self.store.version != self._store_version:
                self._store_version = self.store.version
                self.tracker.reset_identities()

            faces = self.engine.detect(frame)
            pairs = self.tracker.update(faces)
            self._analyze(frame, pairs)

            visible = [t for t in self.tracker.tracks if t.misses == 0]
            live = [self._describe(t) for t in visible]
            self._log_events(visible)

            annotated = frame.copy()
            for t, info in zip(visible, live):
                _draw(annotated, t, info)
            now = time.monotonic()
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            _draw_hud(annotated, self.fps)
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self._publish(buf.tobytes(), live, Snapshot(self._frame_id + 1, frame, faces))

    def _analyze(self, frame: np.ndarray, pairs: list[tuple[Track, FaceResult]]) -> None:
        """Run recognition / emotion only for the tracks that need it this frame."""
        capturing = self._capturing > 0
        to_identify = [
            (t, f)
            for t, f in pairs
            if capturing or t.hits <= WARMUP_HITS or not t.votes or t.due(RECOGNIZE_EVERY)
        ]
        # New faces first, then the ones whose emotion is most out of date.
        by_need = sorted(pairs, key=lambda p: (p[0].emotions is not None, -p[0].emotion_staleness))
        to_emote = [p for i, p in enumerate(by_need) if i < EMOTIONS_PER_FRAME or p[0].emotions is None]
        self.engine.identify(frame, [f for _, f in to_identify])
        self.engine.emotions(frame, [f for _, f in to_emote])
        for t, f in to_identify:
            match, sim = self.store.match(f.embedding, self.settings.match_threshold)
            t.votes.append((match.person.id if match else None, sim))
        for t, f in pairs:
            t.observe(f)

    def _publish(self, jpeg: bytes, live: list[dict], snap: Snapshot | None) -> None:
        with self._cond:
            self._jpeg, self._live, self._snapshot = jpeg, live, snap
            self._frame_id += 1
            self._cond.notify_all()

    def _describe(self, t: Track) -> dict:
        pid, sim = t.identity()
        person = self.store.get_person(pid) if pid else None
        emotions = t.emotions if t.emotions is not None else np.zeros(len(LABELS))
        top = int(np.argmax(emotions))
        return {
            "track_id": t.id,
            "bbox": [round(float(v)) for v in t.face.bbox],
            "person": person.public() if person else None,
            "similarity": round(sim, 3),
            "emotion": LABELS[top],
            "emotion_pt": LABELS_PT[LABELS[top]],
            "emotion_score": round(float(emotions[top]), 3),
            "emotions": {LABELS_PT[k]: round(float(v), 3) for k, v in zip(LABELS, emotions)},
            "age": round(t.age) if t.age is not None else None,
            "gender": t.gender,
        }

    def _log_events(self, tracks: list[Track]) -> None:
        """Log a sighting once a track is stable (~5 frames), with a per-person cooldown."""
        now = time.monotonic()
        for t in tracks:
            if t.logged or t.hits < 5 or t.emotions is None or t.age is None:
                continue
            t.logged = True
            pid, sim = t.identity()
            if pid is not None:
                if now - self._last_logged.get(pid, -1e9) < self.settings.event_cooldown_s:
                    continue
                self._last_logged[pid] = now
            emotion = LABELS_PT[LABELS[int(np.argmax(t.emotions))]]
            self.store.log_event(pid, emotion, round(t.age), t.gender, round(sim, 3) if pid else None)


# ---- drawing helpers ---------------------------------------------------------


def _label(img: np.ndarray, text: str, x: int, y: int, color: tuple, scale: float = 0.55) -> int:
    # OpenCV >= 5 renders UTF-8 (accents) with its built-in font.
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(0, min(x, img.shape[1] - w - 8))  # keep the label inside the frame
    cv2.rectangle(img, (x, y - h - base - 4), (x + w + 8, y), color, -1)
    cv2.putText(
        img, text, (x + 4, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA
    )
    return h + base + 4


def _draw(img: np.ndarray, t: Track, info: dict) -> None:
    x1, y1, x2, y2 = info["bbox"]
    person = info["person"]
    color = KNOWN_COLOR if person else UNKNOWN_COLOR
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if person:
        title = person["name"] + (f"  {person['cpf_masked']}" if person["cpf_masked"] else "")
        title += f"  ({info['similarity']:.2f})"
    else:
        title = "Desconhecido"
    detail = f"{info['emotion_pt']} {info['emotion_score']:.0%}  |  {info['age']} anos  {info['gender']}"
    y = max(y1, 50)  # keep labels on screen when the face touches the top edge
    y -= _label(img, detail, x1, y, color)
    _label(img, title, x1, y, color, 0.6)


def _draw_hud(img: np.ndarray, fps: float) -> None:
    cv2.putText(
        img, f"{fps:4.1f} FPS", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
    )


def _placeholder(text: str) -> bytes:
    img = np.full((720, 1280, 3), 30, np.uint8)
    cv2.putText(img, text, (60, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (200, 200, 200), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()
