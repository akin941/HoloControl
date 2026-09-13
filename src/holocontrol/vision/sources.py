"""Frame sources: camera, video file, image directory.

The pipeline only needs three things from a source: the newest frame, a
timestamp, and a sequence number.  Making that a protocol means the whole
application, MediaPipe included, can be driven from a file, which is what
turns "does the double-click work" into a repeatable test instead of a
question that can only be answered by waving at a webcam.  See
``docs/analysis/DIGITAL_TESTING.md``.

Timestamps matter.  MediaPipe's VIDEO running mode requires strictly
increasing timestamps and raises otherwise, so file-backed sources synthesize
them from the frame index and a declared frame rate rather than using the
wall clock.  That also makes a run reproducible: the same file produces the
same timestamps every time, including across a ``loop=True`` wrap.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from holocontrol.vision.camera import Camera


class FrameSourceError(RuntimeError):
    """Raised when a frame source cannot be opened or read."""


class FrameSource(Protocol):
    def latest(self) -> tuple[np.ndarray | None, float, int]:
        """Return (frame, timestamp_seconds, sequence).

        ``sequence`` increases by one per distinct frame; callers compare it
        against their last-seen value to detect a new frame, exactly as
        ``Camera.latest`` already works.
        """
        ...

    @property
    def exhausted(self) -> bool:
        """True when a finite source has no frames left."""
        ...

    def close(self) -> None: ...


class CameraSource:
    """Adapts the existing threaded ``Camera`` to the ``FrameSource`` protocol.

    Wraps rather than modifies ``Camera``: the live capture thread, the
    single-slot latest-frame behavior and the AVFoundation backend are all
    unchanged.
    """

    def __init__(self, camera: Camera) -> None:
        self._camera = camera

    def latest(self) -> tuple[np.ndarray | None, float, int]:
        return self._camera.latest()

    @property
    def exhausted(self) -> bool:
        return False

    def close(self) -> None:
        self._camera.close()


def _natural_key(path: Path) -> tuple:
    """Sort key that orders 'frame_2' before 'frame_10'."""
    parts = re.split(r"(\d+)", path.name)
    return tuple(int(p) if p.isdigit() else p for p in parts)


class _FileSourceBase:
    """Shared pacing/looping/timestamp logic for file-backed sources.

    A single-slot ``latest()`` is maintained just like ``Camera``, so the
    frame loop's polling pattern (compare sequence, sleep if unchanged) works
    unmodified regardless of which source is behind it.
    """

    def __init__(self, *, fps: float, loop: bool, pace: str) -> None:
        if fps <= 0:
            raise FrameSourceError(f"fps must be > 0, got {fps}")
        if pace not in ("realtime", "fast"):
            raise FrameSourceError(f"pace must be 'realtime' or 'fast', got {pace!r}")
        self._fps = float(fps)
        self._loop = bool(loop)
        self._pace = pace
        self._sequence = -1
        self._frame_index = 0
        self._total_frames_served = 0
        self._exhausted = False
        self._last_emit_wall: float | None = None
        self._frame: np.ndarray | None = None
        self._t = 0.0

    @property
    def exhausted(self) -> bool:
        return self._exhausted

    def _read_frame(self, index: int) -> np.ndarray | None:
        """Return the frame at ``index``, or None past the end.  Override."""
        raise NotImplementedError

    def latest(self) -> tuple[np.ndarray | None, float, int]:
        if self._exhausted:
            return self._frame, self._t, self._sequence

        frame = self._read_frame(self._frame_index)
        if frame is None:
            if self._loop and self._frame_index > 0:
                self._frame_index = 0
                frame = self._read_frame(0)
            if frame is None:
                self._exhausted = True
                return self._frame, self._t, self._sequence

        if self._pace == "realtime":
            target_interval = 1.0 / self._fps
            if self._last_emit_wall is not None:
                elapsed = time.monotonic() - self._last_emit_wall
                remaining = target_interval - elapsed
                if remaining > 0:
                    time.sleep(remaining)
            self._last_emit_wall = time.monotonic()

        # Timestamps come from the running total of frames served, not the
        # (possibly reset) index within the file, so a loop wrap never
        # produces a timestamp less than or equal to the previous one --
        # the exact thing MediaPipe's VIDEO mode forbids.
        self._t = self._total_frames_served / self._fps
        self._sequence += 1
        self._total_frames_served += 1
        self._frame_index += 1
        self._frame = frame
        return self._frame, self._t, self._sequence

    def close(self) -> None:
        pass


class VideoFileSource(_FileSourceBase):
    """Reads frames from a video file via ``cv2.VideoCapture``."""

    def __init__(
        self,
        path: str | Path,
        *,
        fps: float | None = None,
        loop: bool = False,
        pace: str = "fast",
    ) -> None:
        import cv2

        self._cv2 = cv2
        path = Path(path)
        if not path.exists():
            raise FrameSourceError(f"video file not found: {path}")
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise FrameSourceError(f"could not open video file: {path}")

        declared_fps = fps
        if declared_fps is None:
            file_fps = self._cap.get(cv2.CAP_PROP_FPS)
            declared_fps = file_fps if file_fps and file_fps > 0 else 30.0

        super().__init__(fps=declared_fps, loop=loop, pace=pace)
        self._path = path
        self._served_any = False

    def _read_frame(self, index: int) -> np.ndarray | None:
        # cv2.VideoCapture.read() advances on its own, so a plain forward
        # read is all that is needed for the common (non-looping) path.  The
        # base class resets self._frame_index to 0 *before* calling us again
        # on a loop wrap, so index alone cannot distinguish "first ever
        # frame" from "wrapped back to the start" -- track that separately.
        if index == 0 and self._served_any:
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = self._cap.read()
        if not ok:
            return None
        self._served_any = True
        return frame

    def close(self) -> None:
        self._cap.release()


class ImageDirSource(_FileSourceBase):
    """Reads every .png/.jpg in a directory, in natural filename order."""

    def __init__(
        self,
        path: str | Path,
        *,
        fps: float = 30.0,
        loop: bool = False,
        pace: str = "fast",
    ) -> None:
        import cv2

        self._cv2 = cv2
        path = Path(path)
        if not path.is_dir():
            raise FrameSourceError(f"not a directory: {path}")
        files = sorted(
            (p for p in path.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")),
            key=_natural_key,
        )
        if not files:
            raise FrameSourceError(f"no .png/.jpg images found in: {path}")
        self._files = files
        super().__init__(fps=fps, loop=loop, pace=pace)

    def _read_frame(self, index: int) -> np.ndarray | None:
        if index >= len(self._files):
            return None
        frame = self._cv2.imread(str(self._files[index]))
        return frame if frame is not None else None
