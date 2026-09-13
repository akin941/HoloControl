"""Explicit engage / disengage gate for real OS output.

Pure: it is fed the pose, the hand speed, an elapsed time and whether a hand
is present each frame, and reports whether real output is currently allowed.
It performs no I/O and reads no clock, so the live loop, replay and tests all
drive it identically by supplying ``dt``.

The gate exists because handing the mouse to a camera should be a deliberate
act.  A session starts DISENGAGED (when the gate is enabled at all), the user
engages by holding an open palm still, and disengages by holding a fist.

The two directions are deliberately asymmetric.  Engaging requires the hand
to be nearly still, because an ordinary moving open palm must never engage by
accident.  Disengaging does not require stillness: turning control off must
always be the easy direction, even while the hand is mid-gesture, because a
gate that is harder to release than to acquire is worse than no gate.

A hand loss cancels an in-progress hold but never changes the engaged state
on its own: losing tracking for one frame must not silently turn control on
or off.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from holocontrol import config
from holocontrol.gestures.types import Pose

# Repeated dt additions (e.g. 0.1 nine times) accumulate float error that can
# leave the sum a hair under the threshold; a real 30 fps camera's dt values
# have the same property.  This epsilon absorbs it without weakening the
# hold requirement in any way a person could perceive.
_EPS = 1e-9


class ControlState(str, Enum):
    DISENGAGED = "DISENGAGED"
    ENGAGING = "ENGAGING"
    ENGAGED = "ENGAGED"
    DISENGAGING = "DISENGAGING"


@dataclass(frozen=True)
class GateStatus:
    """Per-frame result of asking the gate what it currently allows."""

    state: ControlState
    output_allowed: bool
    progress: float
    """0.0 to 1.0 while a hold is in progress; 0.0 in the settled states."""
    hint: str
    """Short text for the overlay/HUD, e.g. 'hold open palm to engage'."""
    just_changed: bool = False
    """True on exactly the one frame ``output_allowed`` flipped."""


class ControlGate:
    """Engage/disengage state machine.  Pure; ``dt`` comes from the caller."""

    def __init__(
        self,
        *,
        enabled: bool = config.CONTROL_GATE_ENABLED,
        engaged: bool = False,
        engage_seconds: float = config.CONTROL_ENGAGE_HOLD_SECONDS,
        disengage_seconds: float = config.CONTROL_DISENGAGE_HOLD_SECONDS,
        max_speed: float = config.CONTROL_ENGAGE_MAX_SPEED,
    ) -> None:
        self._enabled = bool(enabled)
        self._engaged = bool(engaged)
        self._engage_seconds = max(0.0, float(engage_seconds))
        self._disengage_seconds = max(0.0, float(disengage_seconds))
        self._max_speed = float(max_speed)
        self._hold_elapsed = 0.0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def engaged(self) -> bool:
        return self._engaged

    @property
    def output_allowed(self) -> bool:
        return (not self._enabled) or self._engaged

    def toggle(self) -> None:
        """Flip the engaged state immediately (e.g. a keyboard shortcut)."""
        self._engaged = not self._engaged
        self._hold_elapsed = 0.0

    def disengage(self) -> None:
        """Force disengaged.  Used on shutdown and on an output failure."""
        self._engaged = False
        self._hold_elapsed = 0.0

    def update(
        self,
        pose: Pose,
        speed: float,
        dt: float,
        hand_present: bool,
    ) -> GateStatus:
        """Advance the gate by one frame and report the current status."""
        if not self._enabled:
            return GateStatus(
                state=ControlState.ENGAGED,
                output_allowed=True,
                progress=0.0,
                hint="",
            )

        if not hand_present:
            self._hold_elapsed = 0.0
            state = ControlState.ENGAGED if self._engaged else ControlState.DISENGAGED
            return GateStatus(
                state=state,
                output_allowed=self._engaged,
                progress=0.0,
                hint="no hand",
            )

        if not self._engaged:
            if pose is Pose.OPEN_PALM and speed <= self._max_speed:
                self._hold_elapsed += dt
                if self._hold_elapsed >= self._engage_seconds - _EPS:
                    self._engaged = True
                    self._hold_elapsed = 0.0
                    return GateStatus(
                        state=ControlState.ENGAGED,
                        output_allowed=True,
                        progress=0.0,
                        hint="engaged",
                        just_changed=True,
                    )
                progress = (
                    self._hold_elapsed / self._engage_seconds
                    if self._engage_seconds > 0
                    else 1.0
                )
                return GateStatus(
                    state=ControlState.ENGAGING,
                    output_allowed=False,
                    progress=min(1.0, progress),
                    hint="hold still to engage",
                )
            self._hold_elapsed = 0.0
            return GateStatus(
                state=ControlState.DISENGAGED,
                output_allowed=False,
                progress=0.0,
                hint="hold an open palm still to engage",
            )

        # Engaged: a held fist disengages, regardless of movement.
        if pose is Pose.FIST:
            self._hold_elapsed += dt
            if self._hold_elapsed >= self._disengage_seconds - _EPS:
                self._engaged = False
                self._hold_elapsed = 0.0
                return GateStatus(
                    state=ControlState.DISENGAGED,
                    output_allowed=False,
                    progress=0.0,
                    hint="disengaged",
                    just_changed=True,
                )
            progress = (
                self._hold_elapsed / self._disengage_seconds
                if self._disengage_seconds > 0
                else 1.0
            )
            return GateStatus(
                state=ControlState.DISENGAGING,
                output_allowed=True,
                progress=min(1.0, progress),
                hint="hold fist to disengage",
            )

        self._hold_elapsed = 0.0
        return GateStatus(
            state=ControlState.ENGAGED,
            output_allowed=True,
            progress=0.0,
            hint="",
        )
