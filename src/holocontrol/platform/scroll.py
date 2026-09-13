"""Pure scroll decision layer (T20).

Converts hand movement, while the scroll gesture is held, into discrete
scroll deltas. It holds no clock and touches no OS: the caller feeds it
whether the scroll pose/pinch is currently held, the per-frame hand delta
and dt, and it returns how much to scroll.

The accumulator matters. Hand movement is continuous but scroll events are
discrete, so fractional movement is banked until it crosses a notch and the
remainder is carried. Without that, slow deliberate scrolling would emit
nothing at all.

Direction convention: moving the hand UP scrolls content the way a trackpad
does with "natural" scrolling -- the viewport moves toward what is above,
i.e. a positive ``hand_dy`` (image-space, downward-positive, matching the
rest of this project's landmark convention) maps to a negative ``lines_y``
wheel delta. See ``_HAND_UP_IS_NEGATIVE_DY`` below and
``test_direction_sign_matches_natural_scrolling``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ScrollDecision:
    active: bool
    lines_y: float
    lines_x: float
    state: str
    """ARMING / SCROLLING / IDLE, for the overlay."""
    capped: bool = False


class ScrollController:
    """Bank hand movement into scroll notches while a pose/pinch is held.

    Pure: no clock, no OS. ``update()`` is called once per frame regardless
    of whether the gesture is active; the controller itself decides what
    that means.
    """

    IDLE = "IDLE"
    ARMING = "ARMING"
    SCROLLING = "SCROLLING"

    def __init__(
        self,
        *,
        units_per_notch: float,
        max_per_frame: float,
        confirm_frames: int,
        horizontal: bool = False,
    ) -> None:
        self._units_per_notch = max(1e-6, float(units_per_notch))
        self._max_per_frame = max(0.0, float(max_per_frame))
        self._confirm_frames = max(0, int(confirm_frames))
        self._horizontal = bool(horizontal)
        self._state = self.IDLE
        self._armed_frames = 0
        self._remainder_y = 0.0
        self._remainder_x = 0.0

    @property
    def state(self) -> str:
        return self._state

    @property
    def pending_y(self) -> float:
        """Banked sub-notch remainder, for the debug overlay."""
        return self._remainder_y

    @property
    def pending_x(self) -> float:
        return self._remainder_x

    def reset(self) -> None:
        self._state = self.IDLE
        self._armed_frames = 0
        self._remainder_y = 0.0
        self._remainder_x = 0.0

    def update(
        self, scroll_pose_active: bool, hand_dx: float, hand_dy: float, dt: float
    ) -> ScrollDecision:
        if not scroll_pose_active:
            # Reset the accumulator on release, so a new scroll starts from
            # zero rather than carrying a stale remainder into a later,
            # unrelated scroll gesture.
            self.reset()
            return ScrollDecision(active=False, lines_y=0.0, lines_x=0.0, state=self.IDLE)

        if self._state == self.IDLE:
            self._state = self.ARMING
            self._armed_frames = 0

        if self._state == self.ARMING:
            self._armed_frames += 1
            # Movement during arming is discarded, not banked: the approach
            # into the pose must never itself scroll. This includes the
            # exact frame arming completes -- scrolling begins cleanly from
            # the frame after, never the arming frame itself.
            if self._armed_frames < self._confirm_frames:
                return ScrollDecision(active=True, lines_y=0.0, lines_x=0.0, state=self.ARMING)
            self._state = self.SCROLLING
            return ScrollDecision(active=True, lines_y=0.0, lines_x=0.0, state=self.SCROLLING)

        # -- SCROLLING --
        # Natural-scrolling convention: hand_dy is image-space (y increases
        # downward), so moving the hand UP is a negative hand_dy. That must
        # scroll content up (the same direction the hand moved), which is a
        # POSITIVE lines_y in this controller's output -- hence the negation.
        # RealOutput/the backend pass lines_y straight through to
        # CGEventCreateScrollWheelEvent, so this is the one place the sign
        # convention is decided; see test_direction_sign_matches_natural_scrolling.
        self._remainder_y += -hand_dy / self._units_per_notch
        if self._horizontal:
            self._remainder_x += hand_dx / self._units_per_notch
        # else: horizontal movement is ignored entirely, not banked, so
        # enabling it later does not release a stored burst.

        lines_y, self._remainder_y = _take_whole(self._remainder_y)
        lines_x, self._remainder_x = _take_whole(self._remainder_x) if self._horizontal else (0.0, 0.0)

        capped = False
        if abs(lines_y) > self._max_per_frame:
            lines_y = math.copysign(self._max_per_frame, lines_y)
            capped = True
        if abs(lines_x) > self._max_per_frame:
            lines_x = math.copysign(self._max_per_frame, lines_x)
            capped = True

        return ScrollDecision(
            active=True, lines_y=lines_y, lines_x=lines_x, state=self.SCROLLING, capped=capped
        )


def _take_whole(value: float) -> tuple[float, float]:
    """Split off the whole part toward zero; return (whole, remainder)."""
    whole = math.trunc(value)
    return float(whole), value - whole
