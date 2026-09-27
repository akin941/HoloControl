"""Control gate: deliberate activation of real OS output.

States (docs/analysis/ACTIVATION.md)::

    DISARMED --open palm held still (CONTROL_ENGAGE_HOLD_SECONDS)--> ARMED
             (reported as ARMING while the hold is in progress)
    ARMED    --a NEW index pinch starts (CONTROL_ARM_CONFIRM_SECONDS)--> ACTIVE
    ARMED    --window expires / fist / hand lost / other hand--> DISARMED
    ACTIVE   --fist held (CONTROL_DISENGAGE_HOLD_SECONDS)--> DISARMED
    ACTIVE   --control hand absent (CONTROL_ACTIVE_HAND_LOSS_SECONDS)--> DISARMED
    ACTIVE   --a different hand takes control (ownership switch)--> DISARMED

An open palm alone can therefore never grant control: it only ARMS, and a
separate, fresh pinch confirms. "Fresh" is structural: only a PINCH_START
observed on a frame AFTER the arming frame confirms, and the pinch detector
only emits PINCH_START for a pinch that closed from open, so a pinch already
held while arming can never count. The caller (Session) must consume the
confirming pinch: on the frame ``activated`` is true it stops that pinch
from reaching the button until it is released.

Pure: the caller supplies its own clock ``t`` (monotonic seconds) each frame;
the gate reads no clock and performs no I/O, so live, replay and tests drive
it identically. Every duration is measured on that clock, never in frames, so
a frame-rate drop does not change any dwell, window or timeout.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from holocontrol import config
from holocontrol.gestures.types import Action, Pose

# Timestamps are subtracted, not accumulated; this only absorbs the
# representation error of the caller's float clock.
_EPS = 1e-9


class ControlState(str, Enum):
    DISARMED = "DISARMED"
    ARMING = "ARMING"
    ARMED = "ARMED"
    ACTIVE = "ACTIVE"


@dataclass(frozen=True)
class GateStatus:
    """Per-frame result of asking the gate what it currently allows."""

    state: ControlState
    output_allowed: bool
    progress: float
    """0..1: the arming dwell (ARMING) or the disarm fist hold (ACTIVE)."""
    hint: str
    """Short text for the overlay/HUD."""
    just_changed: bool = False
    """True on exactly the one frame ``output_allowed`` flipped."""
    activated: bool = False
    """True on the frame the gate became ACTIVE. The caller must consume any
    pinch held at that moment (the confirmation pinch) until it releases."""
    confirm_remaining: float = 0.0
    """Seconds left to confirm while ARMED; 0 otherwise."""
    hand_lost_for: float = 0.0
    """Seconds the control hand has been absent while ACTIVE; 0 otherwise."""
    disarm_reason: str = ""
    """Set on the frame the gate falls back to DISARMED: "fist", "hand_lost",
    "hand_changed", "confirm_timeout", "armed_hand_lost", "armed_hand_changed",
    "armed_fist", "clock_reset", "toggle" or "forced"."""


class ControlGate:
    """DISARMED -> ARMED -> ACTIVE state machine. Pure; ``t`` from the caller."""

    def __init__(
        self,
        *,
        enabled: bool = config.CONTROL_GATE_ENABLED,
        engaged: bool = False,
        engage_seconds: float = config.CONTROL_ENGAGE_HOLD_SECONDS,
        disengage_seconds: float = config.CONTROL_DISENGAGE_HOLD_SECONDS,
        max_speed: float = config.CONTROL_ENGAGE_MAX_SPEED,
        confirm_seconds: float = config.CONTROL_ARM_CONFIRM_SECONDS,
        hand_loss_seconds: float = config.CONTROL_ACTIVE_HAND_LOSS_SECONDS,
    ) -> None:
        self._enabled = bool(enabled)
        self._engage_seconds = max(0.0, float(engage_seconds))
        self._disengage_seconds = max(0.0, float(disengage_seconds))
        self._max_speed = float(max_speed)
        self._confirm_seconds = max(0.0, float(confirm_seconds))
        self._hand_loss_seconds = max(0.0, float(hand_loss_seconds))

        self._state = ControlState.ACTIVE if engaged else ControlState.DISARMED
        # An ACTIVE start (--engage-on-start) or a keyboard toggle reports
        # ``activated`` on the next update, so the caller consumes any pinch
        # already held -- the same rule as a gesture activation.
        self._pending_activation = bool(engaged)
        self._hold_start: float | None = None  # arming dwell or disarm fist
        self._armed_at: float | None = None
        self._hand_lost_since: float | None = None
        self._armed_absent_since: float | None = None
        self._last_t: float | None = None
        self._last_disarm_reason = ""
        # A disarm made outside update() (toggle, forced) is reported, with
        # its reason, on the next update -- same as any other disarm.
        self._pending_disarm: tuple[str, bool] | None = None

    # -- queries ----------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def state(self) -> ControlState:
        return self._state

    @property
    def engaged(self) -> bool:
        """True while real output is permitted (ACTIVE)."""
        return self._state is ControlState.ACTIVE

    @property
    def output_allowed(self) -> bool:
        return (not self._enabled) or self._state is ControlState.ACTIVE

    @property
    def last_disarm_reason(self) -> str:
        return self._last_disarm_reason

    # -- explicit controls ------------------------------------------------

    def toggle(self) -> None:
        """Keyboard shortcut: ACTIVE/ARMED -> DISARMED, otherwise -> ACTIVE.

        A key press is an explicit act outside the camera, so it activates
        directly -- but still through ``activated``, so a pinch held at that
        moment is consumed, never turned into a click.
        """
        if self._state in (ControlState.ACTIVE, ControlState.ARMED):
            was_active = self._state is ControlState.ACTIVE
            self._disarm("toggle")
            self._pending_disarm = ("toggle", was_active)
        else:
            self._state = ControlState.ACTIVE
            self._pending_activation = True
            self._reset_timers()

    def disengage(self) -> None:
        """Force DISARMED (shutdown, output failure)."""
        was_active = self._state is ControlState.ACTIVE
        self._disarm("forced")
        self._pending_disarm = ("forced", was_active)

    # -- per frame ----------------------------------------------------------

    def update(
        self,
        pose: Pose,
        speed: float,
        t: float,
        hand_present: bool,
        index_action: Action = Action.NONE,
        hand_changed: bool = False,
    ) -> GateStatus:
        """Advance the gate to time ``t`` and report the current status.

        ``hand_present`` must already account for the tracking-dropout bridge
        (Session passes ``cursor.active``); ``index_action`` is the control
        hand's index pinch action; ``hand_changed`` is a genuine control-hand
        ownership switch this frame.
        """
        if not self._enabled:
            return GateStatus(state=ControlState.ACTIVE, output_allowed=True, progress=0.0, hint="")

        if self._pending_disarm is not None:
            reason, was_active = self._pending_disarm
            self._pending_disarm = None
            self._last_t = t
            return self._disarmed_status(reason, just_changed=was_active)

        if self._last_t is not None and t < self._last_t:
            # A clock that runs backwards (a different trace spliced in)
            # cannot be trusted to time anything that already started. An
            # ARMED gate has no confirmation deadline left, so it disarms;
            # ACTIVE and DISARMED just restart their timers from here.
            self._last_t = t
            if self._state is ControlState.ARMED:
                return self._disarm_status("clock_reset", t)
            self._reset_timers()
        self._last_t = t

        if self._pending_activation:
            self._pending_activation = False
            if self._state is ControlState.ACTIVE:
                return self._status(t, just_changed=True, activated=True)

        if self._state is ControlState.ACTIVE:
            return self._update_active(pose, t, hand_present, hand_changed)
        if self._state is ControlState.ARMED:
            return self._update_armed(pose, t, hand_present, index_action, hand_changed)
        return self._update_disarmed(pose, speed, t, hand_present, hand_changed)

    # -- states ---------------------------------------------------------------

    def _update_disarmed(
        self, pose: Pose, speed: float, t: float, hand_present: bool, hand_changed: bool
    ) -> GateStatus:
        if not hand_present or hand_changed or pose is not Pose.OPEN_PALM or speed > self._max_speed:
            self._hold_start = None
            self._state = ControlState.DISARMED
            return self._status(t)
        if self._hold_start is None:
            self._hold_start = t
        if t - self._hold_start >= self._engage_seconds - _EPS:
            self._state = ControlState.ARMED
            self._armed_at = t
            self._hold_start = None
            return self._status(t)
        self._state = ControlState.ARMING
        return self._status(t)

    def _update_armed(
        self, pose: Pose, t: float, hand_present: bool, index_action: Action, hand_changed: bool
    ) -> GateStatus:
        assert self._armed_at is not None
        if not hand_present:
            # A dropout of a frame or two (not bridged here: nothing is held
            # yet) must not throw away a completed dwell; a real absence
            # still ends arming, after the same grace as the drag bridge.
            if self._armed_absent_since is None:
                self._armed_absent_since = t
            if t - self._armed_absent_since > config.HAND_DROPOUT_GRACE_SECONDS + _EPS:
                return self._disarm_status("armed_hand_lost", t)
            if t - self._armed_at >= self._confirm_seconds - _EPS:
                return self._disarm_status("confirm_timeout", t)
            return self._status(t)
        self._armed_absent_since = None
        if hand_changed:
            return self._disarm_status("armed_hand_changed", t)
        if index_action is Action.PINCH_START and t > self._armed_at:
            self._state = ControlState.ACTIVE
            self._reset_timers()
            return self._status(t, just_changed=True, activated=True)
        if pose is Pose.FIST:
            if self._hold_start is None:
                self._hold_start = t
            if t - self._hold_start >= self._disengage_seconds - _EPS:
                return self._disarm_status("armed_fist", t)
        else:
            self._hold_start = None
        if t - self._armed_at >= self._confirm_seconds - _EPS:
            return self._disarm_status("confirm_timeout", t)
        return self._status(t)

    def _update_active(
        self, pose: Pose, t: float, hand_present: bool, hand_changed: bool
    ) -> GateStatus:
        if hand_present and hand_changed:
            # Control was granted to the hand that armed and confirmed. A
            # genuinely different hand taking over (the ownership rules pick
            # it when the control hand leaves while another is visible) must
            # activate for itself; otherwise the hand-loss timeout would
            # never run and that hand would silently inherit the cursor.
            return self._disarm_status("hand_changed", t)
        if not hand_present:
            self._hold_start = None
            if self._hand_lost_since is None:
                self._hand_lost_since = t
            if t - self._hand_lost_since >= self._hand_loss_seconds - _EPS:
                return self._disarm_status("hand_lost", t)
            return self._status(t)
        self._hand_lost_since = None
        if pose is Pose.FIST:
            if self._hold_start is None:
                self._hold_start = t
            if t - self._hold_start >= self._disengage_seconds - _EPS:
                return self._disarm_status("fist", t)
        else:
            self._hold_start = None
        return self._status(t)

    # -- helpers ----------------------------------------------------------------

    def _reset_timers(self) -> None:
        self._hold_start = None
        self._armed_at = None
        self._hand_lost_since = None
        self._armed_absent_since = None

    def _disarm(self, reason: str) -> None:
        self._state = ControlState.DISARMED
        self._pending_activation = False
        self._pending_disarm = None
        self._last_disarm_reason = reason
        self._reset_timers()

    def _disarm_status(self, reason: str, t: float) -> GateStatus:
        was_active = self._state is ControlState.ACTIVE
        self._disarm(reason)
        return self._disarmed_status(reason, just_changed=was_active)

    @staticmethod
    def _disarmed_status(reason: str, *, just_changed: bool) -> GateStatus:
        return GateStatus(
            state=ControlState.DISARMED,
            output_allowed=False,
            progress=0.0,
            hint=f"disarmed: {reason.replace('_', ' ')}",
            just_changed=just_changed,
            disarm_reason=reason,
        )

    def _status(self, t: float, *, just_changed: bool = False, activated: bool = False) -> GateStatus:
        state = self._state
        progress = 0.0
        confirm_remaining = 0.0
        hand_lost_for = 0.0
        if state is ControlState.ARMING and self._hold_start is not None:
            progress = _fraction(t - self._hold_start, self._engage_seconds)
            hint = "hold still to arm"
        elif state is ControlState.ARMED and self._armed_at is not None:
            confirm_remaining = max(0.0, self._confirm_seconds - (t - self._armed_at))
            hint = f"pinch to activate ({confirm_remaining:.1f} s)"
        elif state is ControlState.ACTIVE:
            if self._hand_lost_since is not None:
                hand_lost_for = t - self._hand_lost_since
                hint = f"no hand ({hand_lost_for:.1f} s)"
            elif self._hold_start is not None:
                progress = _fraction(t - self._hold_start, self._disengage_seconds)
                hint = "hold fist to disarm"
            else:
                hint = ""
        else:
            hint = "hold an open palm still to arm"
        return GateStatus(
            state=state,
            output_allowed=state is ControlState.ACTIVE,
            progress=progress,
            hint=hint,
            just_changed=just_changed,
            activated=activated,
            confirm_remaining=confirm_remaining,
            hand_lost_for=hand_lost_for,
        )


def _fraction(elapsed: float, total: float) -> float:
    if total <= 0:
        return 1.0
    return min(1.0, max(0.0, elapsed / total))
