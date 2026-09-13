"""Perception modalities behind one protocol (T29).

Hands are required; face is optional and off by default.  Keeping them
behind a protocol means a modality can be started and stopped at runtime
without the frame loop knowing what it is running, and means a modality can
be replaced by a fake in tests.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from holocontrol.vision.hand_tracker import HandTracker
from holocontrol.vision.landmarks import Hand


class Perception(Protocol):
    name: str

    def process(self, frame_bgr: np.ndarray, t_ms: int) -> object | None:
        """Run inference, or return None when this frame is skipped."""
        ...

    def close(self) -> None: ...


class HandPerception:
    """Adapts the existing HandTracker to the Perception protocol.

    HandTracker's own public API (``detect``/``close``) is unchanged and
    still used directly by the hot per-frame path in ``app/loop.py`` -- this
    adapter exists for callers that want the uniform ``process``/``close``
    shape (tests, and any future code that iterates modalities generically)
    without touching the already-verified hand path itself.
    """

    name = "hand"

    def __init__(self, tracker: HandTracker) -> None:
        self._tracker = tracker

    def process(self, frame_bgr: np.ndarray, t_ms: int) -> list[Hand] | None:
        hands = self._tracker.detect(frame_bgr, t_ms)
        return hands or None

    def close(self) -> None:
        self._tracker.close()
