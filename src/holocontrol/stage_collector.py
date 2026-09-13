"""Shared warm-up/counting mechanics for calibration stage collectors.

Every calibration flow (pinch, pose, cursor motion) follows the same two
sampling rules: the first `warmup_frames` observed frames are transition
frames and are always discarded, then up to `sample_frames` frames admitted
by the caller's own validation are collected. Only what an admitted frame
stores differs between flows (a pinch distance, a pose score vector, a
filtered cursor displacement), so this base class owns just the
warm-up/rejection bookkeeping shared by all three, and leaves sample
storage to each subclass.
"""

from __future__ import annotations


class BaseStageCollector:
    """Warm-up/counting base for a single calibration stage.

    Subclasses call `_advance(ok, reason)` once per observed frame; a
    `True` return means the frame is outside warm-up and was admitted, so
    the subclass should append its own sample and call `_mark_accepted()`.
    """

    def __init__(self, stage: str, sample_frames: int, warmup_frames: int) -> None:
        self.stage = stage
        self.sample_frames = sample_frames
        self.warmup_frames = warmup_frames
        self.rejected: dict[str, int] = {}
        self._frames_observed = 0
        self._accepted = 0

    @property
    def in_warmup(self) -> bool:
        """True for the first `warmup_frames` observed frames."""
        return self._frames_observed <= self.warmup_frames

    @property
    def frames_observed(self) -> int:
        return self._frames_observed

    @property
    def is_done(self) -> bool:
        return self._accepted >= self.sample_frames

    def _advance(self, ok: bool, reason: str) -> bool:
        self._frames_observed += 1
        if self.in_warmup:
            self.rejected["warmup"] = self.rejected.get("warmup", 0) + 1
            return False
        if not ok:
            self.rejected[reason] = self.rejected.get(reason, 0) + 1
            return False
        return True

    def _mark_accepted(self) -> None:
        self._accepted += 1
