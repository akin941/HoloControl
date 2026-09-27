"""Threaded camera capture exposing only the newest frame.

A queue-based pipeline builds backlog under load and every stale frame adds
latency that never recovers. This capture keeps a single slot guarded by a
lock: readers always get the most recent frame plus a sequence counter used
to skip already-processed frames.
"""

from __future__ import annotations

import logging
import platform
import threading
import time

import cv2
import numpy as np

from holocontrol import config

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the camera device cannot be opened."""


class Camera:
    def __init__(
        self,
        device: int = config.CAMERA_DEVICE,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        fps: int = config.TARGET_FPS,
    ) -> None:
        if platform.system() == "Darwin":
            self._cap = cv2.VideoCapture(device, cv2.CAP_AVFOUNDATION)
        else:
            self._cap = cv2.VideoCapture(device)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

        if not self._cap.isOpened():
            hint = ""
            if platform.system() == "Darwin":
                # By far the most common cause on macOS: camera access is
                # granted per launching app (Terminal, iTerm, VS Code...), not
                # to Python, and the first run only triggers the prompt.
                hint = (
                    ". On macOS this usually means the app you launched this from "
                    "(Terminal, iTerm, VS Code, ...) has not been allowed to use the "
                    "camera: accept the permission prompt, or enable it in System "
                    "Settings > Privacy & Security > Camera, then run the command again"
                )
            raise CameraError(f"could not open camera device {device!r}{hint}")

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._timestamp = 0.0
        self._sequence = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="holocontrol-camera", daemon=True)
        self._thread.start()
        logger.info("camera opened device=%r %dx%d@%d", device, width, height, fps)

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                # Transient read failures (device warm-up): back off briefly
                # rather than spinning.
                time.sleep(0.01)
                continue
            now = time.monotonic()
            with self._lock:
                self._frame = frame
                self._timestamp = now
                self._sequence += 1

    def latest(self) -> tuple[np.ndarray | None, float, int]:
        """Return (frame, timestamp, sequence).

        The slot is never consumed: callers compare `sequence` against their
        last-seen value to detect a genuinely new frame.
        """
        with self._lock:
            return self._frame, self._timestamp, self._sequence

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._cap.release()
        logger.info("camera closed")
