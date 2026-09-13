"""Platform-independent LEFT MOUSE BUTTON controller (Phase 4.2).

Phase 4.2 replaces the click-on-release model with real mouse-button
semantics::

    PINCH_START   -> LEFT_DOWN  (button held)
    PINCH_HOLD    -> nothing    (button stays down; cursor keeps moving)
    PINCH_RELEASE -> LEFT_UP    (button released)

Consequences are entirely native macOS behavior, driven by the OS:

* a short pinch = DOWN then UP = a normal click;
* two quick short pinches = DOWN UP DOWN UP = a native double-click (no
  special gesture/action);
* pinch + move while holding = a native drag; release = drop.

This module is PURE and never touches the OS.  It only decides, per frame,
whether a LEFT_DOWN / LEFT_UP / (nothing) should be emitted, and tracks the
button state so duplicates are impossible:

* repeated PINCH_START while DOWN -> no duplicate DOWN
* repeated PINCH_HOLD -> no events
* repeated PINCH_RELEASE while UP -> no duplicate UP

The safety-critical guarantee (never a stuck button) is coordinated with the
caller: ``force_up()`` records that an emergency UP has been emitted so the
controller returns to UP without sending a second UP.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from holocontrol.gestures.types import Action


class ButtonState(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    DISABLED = "DISABLED"


class ButtonEvent(str, Enum):
    NONE = "NONE"
    LEFT_DOWN = "LEFT_DOWN"
    LEFT_UP = "LEFT_UP"
    WOULD_DOWN = "WOULD_DOWN"
    WOULD_UP = "WOULD_UP"


class DoubleClickReason(str, Enum):
    """Why a DOWN was or was not promoted to the second click of a double."""

    PROMOTED = "PROMOTED"
    """Sent with clickState=2; macOS should see a double-click."""
    FIRST_CLICK = "FIRST_CLICK"
    """No previous click to pair with."""
    REJECTED_TIME = "REJECTED_TIME"
    """A clean first click existed but the gap exceeded the window."""
    REJECTED_DISTANCE = "REJECTED_DISTANCE"
    """Inside the window but too far from the first click."""
    REJECTED_NO_POSITION = "REJECTED_NO_POSITION"
    """Cursor position was unavailable, so distance could not be checked."""
    CLEARED_DRAG = "CLEARED_DRAG"
    """The previous interaction moved too far to count as a clean click."""
    CLEARED_ABORT = "CLEARED_ABORT"
    """The previous interaction ended in an emergency release or hand switch."""
    CLEARED_AFTER_DOUBLE = "CLEARED_AFTER_DOUBLE"
    """The previous pair was already a double-click; no triple-click support."""


@dataclass
class ButtonEmergency:
    """Why the button had to be released outside a normal PINCH_RELEASE."""

    triggered: bool = False
    reason: str = ""


def compute_emergency(snapshot, driver_disabled: bool) -> ButtonEmergency:
    """Pure decision: should the button be force-released this frame?

    Triggers on hand loss, on a genuine ownership switch (not a label-flip
    continuity match), on the mapping guard, or on the real driver being
    disabled.  ``snapshot`` is a ``CursorSnapshot``; only ``movement_state``,
    ``active`` and ``last_switch_reason`` are read, so this has no dependency
    on any concrete cursor implementation.

    This is the single copy of the emergency-release policy.  It briefly
    existed twice during the T16 refactor -- once as
    ``RealOutput.emergency_reason`` and once pasted into ``Session.step``
    under a same-named stub class -- which is exactly the drift risk T16 was
    meant to remove.  Both call this function now.
    """
    triggered = not snapshot.active
    if not triggered and snapshot.movement_state == "HAND_SWITCH":
        triggered = snapshot.last_switch_reason == "OWNERSHIP_SWITCH"
    if not triggered and snapshot.movement_state == "MAPPING_GUARD":
        triggered = True
    if not triggered and driver_disabled:
        triggered = True
    reason = ""
    if triggered:
        if not snapshot.active:
            reason = "hand lost"
        elif snapshot.movement_state == "HAND_SWITCH":
            reason = "ownership switch"
        elif snapshot.movement_state == "MAPPING_GUARD":
            reason = "mapping guard"
        else:
            reason = "real driver disabled"
    return ButtonEmergency(triggered=triggered, reason=reason)


@dataclass(frozen=True)
class ClickDecision:
    """Result of asking the tracker what clickState the next DOWN should use."""

    click_state: int
    reason: DoubleClickReason
    age_ms: float = 0.0
    """Time since the previous clean click's release, in milliseconds."""
    distance_points: float = 0.0
    """Distance from the previous clean click, in logical points."""
    first_position: tuple[float, float] | None = None
    """Where the previous clean click happened (used by the snap in T09)."""


@dataclass
class ButtonDecision:
    """Per-frame button decision (pure, no OS side effects)."""

    state: ButtonState
    event: ButtonEvent
    down_age_ms: float = 0.0
    drag_dist_points: float = 0.0


class ButtonController:
    """Up/Down state machine over the pinch action stream (Phase 4.2)."""

    def __init__(self) -> None:
        self._state = ButtonState.UP
        self._disabled = False
        self._down_at: float = float("nan")
        self._down_pos: tuple[float, float] | None = None
        self._down_age_ms = 0.0
        self._drag_dist = 0.0

    # -- public API ------------------------------------------------------

    @property
    def state(self) -> ButtonState:
        return self._state

    @property
    def disabled(self) -> bool:
        return self._disabled

    @property
    def is_down(self) -> bool:
        return self._state is ButtonState.DOWN

    def disable(self) -> None:
        self._disabled = True

    def reset(self) -> None:
        self._state = ButtonState.UP
        self._disabled = False
        self._down_at = float("nan")
        self._down_pos = None
        self._down_age_ms = 0.0
        self._drag_dist = 0.0

    def force_up(self) -> None:
        """Record that an emergency UP was already emitted (no duplicate UP)."""
        self._state = ButtonState.UP
        self._down_pos = None

    # -- per-frame decision ---------------------------------------------

    def on_action(
        self,
        action: Action,
        now: float,
        position: tuple[float, float] | None = None,
    ) -> ButtonDecision:
        if self._disabled:
            return ButtonDecision(ButtonState.DISABLED, ButtonEvent.NONE)

        if action is Action.PINCH_START:
            return self._on_start(now, position)

        if action is Action.PINCH_RELEASE:
            return self._on_release(now)

        if action is Action.PINCH_HOLD:
            if self._state is ButtonState.DOWN:
                self._update_drag(position)
                self._down_age_ms = (now - self._down_at) * 1000.0
                return ButtonDecision(
                    ButtonState.DOWN, ButtonEvent.NONE,
                    down_age_ms=self._down_age_ms, drag_dist_points=self._drag_dist,
                )
            return ButtonDecision(self._state, ButtonEvent.NONE)

        # Action.NONE (or unknown): if down, keep down (no event); drag may
        # still be live via HOLD later, but a vanished action stream is the
        # caller's job to escalate to emergency-up.
        if self._state is ButtonState.DOWN:
            self._update_drag(position)
            self._down_age_ms = (now - self._down_at) * 1000.0
            return ButtonDecision(
                ButtonState.DOWN, ButtonEvent.NONE,
                down_age_ms=self._down_age_ms, drag_dist_points=self._drag_dist,
            )
        return ButtonDecision(self._state, ButtonEvent.NONE)

    # -- internals -------------------------------------------------------

    def _on_start(self, now: float, position: tuple[float, float] | None) -> ButtonDecision:
        if self._state is ButtonState.DOWN:
            # Already down: ignore duplicate START.
            return ButtonDecision(ButtonState.DOWN, ButtonEvent.NONE,
                                  down_age_ms=self._down_age_ms,
                                  drag_dist_points=self._drag_dist)
        self._state = ButtonState.DOWN
        self._down_at = now
        self._down_pos = position
        self._down_age_ms = 0.0
        self._drag_dist = 0.0
        return ButtonDecision(ButtonState.DOWN, ButtonEvent.LEFT_DOWN)

    def _on_release(self, now: float) -> ButtonDecision:
        if self._state is not ButtonState.DOWN:
            return ButtonDecision(self._state, ButtonEvent.NONE)
        self._state = ButtonState.UP
        age = (now - self._down_at) * 1000.0
        self._down_pos = None
        return ButtonDecision(ButtonState.UP, ButtonEvent.LEFT_UP, down_age_ms=age,
                              drag_dist_points=self._drag_dist)

    def _update_drag(self, position: tuple[float, float] | None) -> None:
        if position is not None and self._down_pos is not None:
            dx = position[0] - self._down_pos[0]
            dy = position[1] - self._down_pos[1]
            self._drag_dist = (dx * dx + dy * dy) ** 0.5


@dataclass
class ButtonLastEventView:
    event: str
    down_age_ms: float
    drag_dist_points: float


class ButtonDebugLatch:
    """Debug-only last-event latch (does not affect the button state machine)."""

    def __init__(self, display_seconds: float = 1.5) -> None:
        self._display = float(display_seconds)
        self._event = ""
        self._down_age_ms = 0.0
        self._drag_dist = 0.0
        self._at = float("-inf")
        self.down_count = 0
        self.up_count = 0
        self.emergency_count = 0
        self.resolved_count = 0

    def record(self, event: str, down_age_ms: float, drag_dist_points: float, now: float) -> None:
        self._event = event
        self._down_age_ms = down_age_ms
        self._drag_dist = drag_dist_points
        self._at = now
        self.resolved_count += 1
        if event in ("LEFT_DOWN", "WOULD_DOWN"):
            self.down_count += 1
        elif event in ("LEFT_UP", "WOULD_UP"):
            self.up_count += 1
        elif event == "EMERGENCY_UP":
            self.emergency_count += 1

    def view(self, now: float) -> ButtonLastEventView | None:
        if not self._event or (now - self._at) > self._display:
            return None
        return ButtonLastEventView(self._event, self._down_age_ms, self._drag_dist)


class ClickSequenceTracker:
    """Gesture-aware double-click bookkeeping (Phase 4.2.3).

    Decides the ``kCGMouseEventClickState`` (1 vs 2) for each down/up pair so
    that two natural pinch cycles become a single native double-click even
    though gesture timing is slower than physical mouse clicks.

    * The FIRST click is always sent immediately, clickState=1 (no wait).
    * When the next DOWN begins within ``window_seconds`` of a clean first
      click AND within ``max_distance_points`` of it, that DOWN/UP pair gets
      clickState=2 (the OS then sees a native double-click).
    * Only CLEAN clicks (small movement) qualify as the "first" click; a drag
      or emergency release never seeds a future double-click.
    * After a completed clickState=2 pair, the history resets, so a third
      click is clickState=1 (no triple-click support).

    Pure; uses monotonic time supplied by the caller.
    """

    def __init__(
        self,
        window_seconds: float = 0.8,
        max_distance_points: float = 20.0,
    ) -> None:
        self._window = float(window_seconds)
        self._max_dist = float(max_distance_points)
        self._last_time = float("-inf")
        self._last_pos: tuple[float, float] | None = None
        self._valid = False
        self._cleared_reason = DoubleClickReason.FIRST_CLICK

    @property
    def has_pending(self) -> bool:
        return self._valid

    def begin_down(
        self, now: float, position: tuple[float, float] | None
    ) -> ClickDecision:
        """Decide the clickState for the DOWN that is about to be posted.

        The pending first-click history is consumed on every DOWN, qualified
        or not, so one click can never seed two promotions.
        """
        if not self._valid:
            return ClickDecision(1, self._cleared_reason)

        age_ms = (now - self._last_time) * 1000.0
        first_pos = self._last_pos
        self._valid = False
        self._last_pos = None

        if now - self._last_time > self._window:
            self._cleared_reason = DoubleClickReason.FIRST_CLICK
            return ClickDecision(1, DoubleClickReason.REJECTED_TIME, age_ms=age_ms)
        if position is None or first_pos is None:
            self._cleared_reason = DoubleClickReason.FIRST_CLICK
            return ClickDecision(
                1, DoubleClickReason.REJECTED_NO_POSITION, age_ms=age_ms
            )

        dx = position[0] - first_pos[0]
        dy = position[1] - first_pos[1]
        distance = (dx * dx + dy * dy) ** 0.5
        if distance > self._max_dist:
            self._cleared_reason = DoubleClickReason.FIRST_CLICK
            return ClickDecision(
                1,
                DoubleClickReason.REJECTED_DISTANCE,
                age_ms=age_ms,
                distance_points=distance,
                first_position=first_pos,
            )

        self._cleared_reason = DoubleClickReason.CLEARED_AFTER_DOUBLE
        return ClickDecision(
            2,
            DoubleClickReason.PROMOTED,
            age_ms=age_ms,
            distance_points=distance,
            first_position=first_pos,
        )

    def complete_clean_click(self, now: float, position: tuple[float, float] | None) -> None:
        """Record a clean, small-movement click as a potential future double."""
        self._last_time = now
        self._last_pos = position
        self._valid = True
        self._cleared_reason = DoubleClickReason.FIRST_CLICK

    def invalidate(
        self, reason: DoubleClickReason = DoubleClickReason.CLEARED_ABORT
    ) -> None:
        """Drop the pending first click and remember why."""
        self._valid = False
        self._last_pos = None
        self._cleared_reason = reason

    def age_since_last_ms(self, now: float) -> float:
        if not self._valid:
            return 0.0
        return (now - self._last_time) * 1000.0

    def pending_within_window(self, now: float) -> bool:
        """True while a clean click is pending AND still inside the window.

        ``has_pending`` stays true until the next DOWN consumes it, so it
        alone would keep the pipeline primed forever after one click.
        """
        if not self._valid:
            return False
        return (now - self._last_time) <= self._window


class DragGate:
    """Suppresses OS movement until a held button has travelled far enough.

    A pinch that is meant as a click still moves the cursor a little, because
    closing the fingers shifts the hand anchor.  Sending those points to
    the OS turns a click into a tiny drag, which is why files do not open and
    text gets selected accidentally.  The gate accumulates the movement while
    the button is down and stays closed until the total passes the slop
    radius; from then on the interaction is a drag and every frame passes.

    Pure: it holds no clock and touches no OS.
    """

    def __init__(self, slop_points: float) -> None:
        self._slop = max(0.0, float(slop_points))
        self._travelled = 0.0
        self._engaged = False

    @property
    def engaged(self) -> bool:
        """True once the movement passed the slop radius (a real drag)."""
        return self._engaged

    @property
    def travelled_points(self) -> float:
        return self._travelled

    def on_button_down(self) -> None:
        self._travelled = 0.0
        self._engaged = False

    def on_button_up(self) -> None:
        self._travelled = 0.0
        self._engaged = False

    def allow(self, dx_points: float, dy_points: float) -> bool:
        """Accumulate a movement and report whether it may be sent."""
        if self._engaged:
            return True
        self._travelled += (dx_points * dx_points + dy_points * dy_points) ** 0.5
        if self._travelled > self._slop:
            self._engaged = True
            return True
        return False
