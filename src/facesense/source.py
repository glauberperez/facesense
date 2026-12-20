"""Frame sources: webcam, video file or still image, grabbed on a background thread.

The grabber always keeps only the newest frame, so a slow analysis step drops
frames instead of falling behind the camera (no growing lag).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class FrameSource:
    def __init__(self, source: str | int, fps: float = 30.0) -> None:
        self.source = source
        self.is_camera = isinstance(source, int)
        self.fps = fps
        self.still = (
            cv2.imread(str(source))
            if not self.is_camera and Path(str(source)).suffix.lower() in IMAGE_SUFFIXES
            else None
        )
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._grab_loop, name="facesense-grabber", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    def read(self, after: int, timeout: float = 2.0) -> tuple[int, np.ndarray | None]:
        """Wait for a frame newer than sequence number `after`. Returns (seq, frame or None)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > after, timeout=timeout):
                return after, None
            return self._seq, self._frame

    # ---- grabber thread -----------------------------------------------------

    def _put(self, frame: np.ndarray) -> None:
        with self._cond:
            self._frame = frame
            self._seq += 1
            self._cond.notify_all()

    def _grab_loop(self) -> None:
        if self.still is not None:
            while not self._stop.wait(1 / self.fps):
                self._put(self.still)
            return

        cap: cv2.VideoCapture | None = None
        while not self._stop.is_set():
            if cap is None:
                cap = self._open()
                if cap is None:
                    time.sleep(1.0)
                    continue
            started = time.monotonic()
            ok, frame = cap.read()
            if not ok and not self.is_camera:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop video files
                ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                time.sleep(1.0)
                continue
            self._put(cv2.flip(frame, 1) if self.is_camera else frame)
            if not self.is_camera:  # cameras pace themselves; files would play too fast
                time.sleep(max(0.0, 1 / self.fps - (time.monotonic() - started)))
        if cap is not None:
            cap.release()

    def _open(self) -> cv2.VideoCapture | None:
        if self.is_camera:
            cap = cv2.VideoCapture(self.source, cv2.CAP_AVFOUNDATION)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            cap = cv2.VideoCapture(str(self.source))
            self.fps = cap.get(cv2.CAP_PROP_FPS) or self.fps
        if not cap.isOpened():
            cap.release()
            return None
        return cap
