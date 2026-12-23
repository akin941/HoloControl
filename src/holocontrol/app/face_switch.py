"""The face model, there only while its switch is on.

Somebody who never turns it on never loads it, and turning it off, from the control page
too, closes it at once.
"""

from __future__ import annotations

import contextlib
import logging
import sys
from typing import TYPE_CHECKING

import numpy as np

from holocontrol import config
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.logging_setup import log_event

if TYPE_CHECKING:
    from holocontrol.vision.face_tracker import FaceReading, FaceTracker


class FaceSwitch:
    def __init__(self, capabilities: CapabilitySet, *, often: bool) -> None:
        """``often``: the holographic desktop follows the head and needs it more often."""
        self._capabilities, self._often = capabilities, often
        self._tracker: FaceTracker | None = None

    @property
    def active(self) -> bool:
        return self._tracker is not None

    def follow(self) -> None:
        """Load or close the model, as the switch says."""
        wanted = self._capabilities.is_enabled(Capability.FACE_TRACKING)
        if wanted and self._tracker is None:
            self._load()
        elif not wanted and self._tracker is not None:
            self._tracker.close()
            self._tracker = None
            log_event("output", "face tracker closed")

    def _load(self) -> None:
        print("Loading face model (face_tracking enabled)...")
        log_event("output", "face tracker loading")
        try:
            from holocontrol.vision.face_tracker import FaceTracker

            self._tracker = (
                FaceTracker(detect_every_n_frames=config.HOLO_FACE_EVERY_N_FRAMES) if self._often
                else FaceTracker()
            )
            print("Face model loaded.")
            log_event("output", "face tracker ready")
        except Exception as exc:
            print(f"face tracking unavailable: {exc}", file=sys.stderr)
            log_event("output", f"face tracker init failed: {exc}", level=logging.ERROR)
            # The switch must not say that it is on when it is not.
            self._capabilities.request({Capability.FACE_TRACKING: False})

    def look(self, frame: np.ndarray, t_ms: int) -> FaceReading | None:
        return self._tracker.process(frame, t_ms) if self._tracker is not None else None

    def close(self) -> None:
        if self._tracker is not None:
            with contextlib.suppress(Exception):
                self._tracker.close()
