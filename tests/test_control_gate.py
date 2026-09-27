"""Unit tests for holocontrol.control_gate.ControlGate (DISARMED -> ARMED -> ACTIVE).

Session-level behaviour (what the button does around an activation) is in
tests/test_activation.py; these drive the pure state machine directly with
explicit timestamps.
"""

from __future__ import annotations

from holocontrol import config
from holocontrol.control_gate import ControlGate, ControlState
from holocontrol.gestures.types import Action, Pose

DT = 1.0 / 30.0


def _run(gate: ControlGate, seconds: float, *, t0: float = 0.0, dt: float = DT, **kwargs):
    """Feed identical frames for `seconds` (inclusive of t0); return (status, t)."""
    kwargs.setdefault("pose", Pose.OPEN_PALM)
    kwargs.setdefault("speed", 0.0)
    kwargs.setdefault("hand_present", True)
    t = t0
    status = None
    n = round(seconds / dt) + 1
    for _ in range(n):
        status = gate.update(t=t, **kwargs)
        t += dt
    return status, t


def _armed(gate: ControlGate) -> float:
    status, t = _run(gate, config.CONTROL_ENGAGE_HOLD_SECONDS)
    assert status.state is ControlState.ARMED
    return t


# --------------------------------------------------------------------- #
# Arming
# --------------------------------------------------------------------- #


def test_starts_disarmed_and_blocks_output():
    gate = ControlGate()
    assert gate.state is ControlState.DISARMED
    assert gate.output_allowed is False


def test_open_palm_alone_never_activates():
    """30 s of a perfectly still open palm: arms, times out, re-arms... but
    output is never allowed on a single frame."""
    gate = ControlGate()
    t = 0.0
    seen = set()
    while t < 30.0:
        status = gate.update(Pose.OPEN_PALM, 0.0, t, True)
        seen.add(status.state)
        assert status.output_allowed is False, f"activated at t={t:.2f}"
        t += DT
    assert ControlState.ARMED in seen


def test_open_palm_dwell_reports_arming_progress_then_armed():
    gate = ControlGate(engage_seconds=1.0)
    status = gate.update(Pose.OPEN_PALM, 0.0, 0.0, True)
    assert status.state is ControlState.ARMING
    status = gate.update(Pose.OPEN_PALM, 0.0, 0.5, True)
    assert status.state is ControlState.ARMING
    assert abs(status.progress - 0.5) < 1e-9
    status = gate.update(Pose.OPEN_PALM, 0.0, 1.0, True)
    assert status.state is ControlState.ARMED
    assert status.output_allowed is False


def test_moving_open_palm_never_arms():
    gate = ControlGate()
    status, _ = _run(gate, 10.0, speed=1.0)
    assert status.state is ControlState.DISARMED


def test_interrupting_the_dwell_restarts_it():
    gate = ControlGate(engage_seconds=1.0)
    gate.update(Pose.OPEN_PALM, 0.0, 0.0, True)
    gate.update(Pose.OPEN_PALM, 0.0, 0.8, True)
    gate.update(Pose.FIST, 0.0, 0.9, True)
    status = gate.update(Pose.OPEN_PALM, 0.0, 1.0, True)
    assert status.state is ControlState.ARMING
    assert status.progress == 0.0  # restarted at t=1.0, not 1.0 s into the dwell


def test_an_ownership_switch_restarts_the_dwell():
    gate = ControlGate(engage_seconds=1.0)
    gate.update(Pose.OPEN_PALM, 0.0, 0.0, True)
    gate.update(Pose.OPEN_PALM, 0.0, 0.9, True, hand_changed=True)
    status = gate.update(Pose.OPEN_PALM, 0.0, 1.05, True)
    assert status.state is ControlState.ARMING


# --------------------------------------------------------------------- #
# Confirmation
# --------------------------------------------------------------------- #


def test_a_fresh_pinch_after_arming_activates():
    gate = ControlGate()
    t = _armed(gate)
    status = gate.update(Pose.UNKNOWN, 0.0, t, True, index_action=Action.PINCH_START)
    assert status.state is ControlState.ACTIVE
    assert status.activated and status.just_changed and status.output_allowed


def test_a_pinch_start_on_the_arming_frame_does_not_confirm():
    """Only a PINCH_START strictly after the arming frame counts."""
    gate = ControlGate(engage_seconds=1.0)
    gate.update(Pose.OPEN_PALM, 0.0, 0.0, True)
    status = gate.update(Pose.OPEN_PALM, 0.0, 1.0, True, index_action=Action.PINCH_START)
    assert status.state is ControlState.ARMED


def test_a_held_pinch_does_not_confirm():
    gate = ControlGate()
    t = _armed(gate)
    status, _ = _run(gate, 1.0, t0=t, pose=Pose.UNKNOWN, index_action=Action.PINCH_HOLD)
    assert status.state is ControlState.ARMED


def test_pinches_while_disarmed_do_nothing():
    gate = ControlGate()
    status, _ = _run(gate, 5.0, pose=Pose.POINT, index_action=Action.PINCH_START)
    assert status.state is ControlState.DISARMED


def test_confirmation_window_counts_down_and_times_out():
    gate = ControlGate(confirm_seconds=2.0)
    t = _armed(gate)
    armed_at = t - DT  # _armed() returns the time of the NEXT frame
    status = gate.update(Pose.OPEN_PALM, 0.0, armed_at + 0.5, True)
    assert abs(status.confirm_remaining - 1.5) < 1e-6
    status = gate.update(Pose.OPEN_PALM, 0.0, t + 2.1, True)
    assert status.state is ControlState.DISARMED
    assert status.disarm_reason == "confirm_timeout"
    status = gate.update(Pose.UNKNOWN, 0.0, t + 2.2, True, index_action=Action.PINCH_START)
    assert status.state is not ControlState.ACTIVE


def test_switching_hands_cancels_arming():
    gate = ControlGate()
    t = _armed(gate)
    status = gate.update(Pose.OPEN_PALM, 0.0, t, True, hand_changed=True)
    assert status.state is ControlState.DISARMED
    assert status.disarm_reason == "armed_hand_changed"


def test_a_brief_dropout_keeps_armed_but_a_real_absence_cancels_it():
    gate = ControlGate()
    t = _armed(gate)
    status, t = _run(gate, config.HAND_DROPOUT_GRACE_SECONDS - DT, t0=t, pose=Pose.NONE, hand_present=False)
    assert status.state is ControlState.ARMED
    status = gate.update(Pose.OPEN_PALM, 0.0, t, True)
    assert status.state is ControlState.ARMED
    reasons = []
    t += DT
    for _ in range(int(config.HAND_DROPOUT_GRACE_SECONDS / DT) + 3):
        status = gate.update(Pose.NONE, 0.0, t, False)
        reasons += [status.disarm_reason] if status.disarm_reason else []
        t += DT
    assert status.state is ControlState.DISARMED
    assert reasons == ["armed_hand_lost"]


def test_a_fist_cancels_arming():
    gate = ControlGate()
    t = _armed(gate)
    status, _ = _run(gate, config.CONTROL_DISENGAGE_HOLD_SECONDS, t0=t, pose=Pose.FIST)
    assert status.state is ControlState.DISARMED
    assert status.disarm_reason == "armed_fist"


# --------------------------------------------------------------------- #
# Active
# --------------------------------------------------------------------- #


def _active() -> tuple[ControlGate, float]:
    gate = ControlGate()
    t = _armed(gate)
    gate.update(Pose.UNKNOWN, 0.0, t, True, index_action=Action.PINCH_START)
    return gate, t + DT


def test_fist_disarms_active_even_while_moving():
    gate, t = _active()
    status, _ = _run(gate, config.CONTROL_DISENGAGE_HOLD_SECONDS, t0=t, pose=Pose.FIST, speed=5.0)
    assert status.state is ControlState.DISARMED
    assert status.disarm_reason == "fist"
    assert status.just_changed


def test_short_absence_keeps_active_and_reports_the_timer():
    gate, t = _active()
    status, t = _run(gate, config.CONTROL_ACTIVE_HAND_LOSS_SECONDS * 0.5, t0=t,
                     pose=Pose.NONE, hand_present=False)
    assert status.state is ControlState.ACTIVE
    assert status.hand_lost_for > 0.0
    status = gate.update(Pose.OPEN_PALM, 0.0, t, True)
    assert status.state is ControlState.ACTIVE
    assert status.hand_lost_for == 0.0


def test_sustained_absence_disarms():
    gate, t = _active()
    status, _ = _run(gate, config.CONTROL_ACTIVE_HAND_LOSS_SECONDS, t0=t, pose=Pose.NONE, hand_present=False)
    assert status.state is ControlState.DISARMED
    assert status.disarm_reason == "hand_lost"


def test_durations_do_not_depend_on_the_frame_rate():
    """The same wall-clock timeline at 60, 30, 10 and 3 fps gives the same
    transition times (within one frame)."""
    for fps in (60.0, 30.0, 10.0, 3.0):
        dt = 1.0 / fps
        gate = ControlGate()
        t = 0.0
        armed_at = None
        while armed_at is None and t < 5:
            if gate.update(Pose.OPEN_PALM, 0.0, t, True).state is ControlState.ARMED:
                armed_at = t
            t += dt
        assert armed_at is not None
        assert abs(armed_at - config.CONTROL_ENGAGE_HOLD_SECONDS) <= dt + 1e-9
        timeout_at = None
        while timeout_at is None and t < 20:
            if gate.update(Pose.OPEN_PALM, 0.0, t, True).state is ControlState.DISARMED:
                timeout_at = t
            t += dt
        assert timeout_at is not None
        assert abs((timeout_at - armed_at) - config.CONTROL_ARM_CONFIRM_SECONDS) <= dt + 1e-9


# --------------------------------------------------------------------- #
# Explicit controls
# --------------------------------------------------------------------- #


def test_engage_on_start_reports_activation_once():
    gate = ControlGate(engaged=True)
    first = gate.update(Pose.NONE, 0.0, 0.0, True)
    second = gate.update(Pose.NONE, 0.0, DT, True)
    assert first.activated and first.state is ControlState.ACTIVE
    assert not second.activated


def test_toggle_activates_through_the_activation_path_and_disarms():
    gate = ControlGate()
    gate.toggle()
    status = gate.update(Pose.NONE, 0.0, 0.0, True)
    assert status.state is ControlState.ACTIVE and status.activated
    gate.toggle()
    assert gate.state is ControlState.DISARMED
    assert gate.last_disarm_reason == "toggle"


def test_disengage_forces_disarmed():
    gate, _ = _active()
    gate.disengage()
    assert gate.state is ControlState.DISARMED
    assert gate.last_disarm_reason == "forced"


def test_disabled_gate_always_allows_output():
    gate = ControlGate(enabled=False)
    status = gate.update(Pose.NONE, 0.0, 0.0, False)
    assert status.output_allowed is True


def test_a_clock_that_runs_backwards_while_armed_disarms_instead_of_crashing():
    gate = ControlGate()
    t = _armed(gate)
    status = gate.update(Pose.OPEN_PALM, 0.0, t - 1.0, True)
    assert status.state is ControlState.DISARMED
    assert status.disarm_reason == "clock_reset"
    status = gate.update(Pose.OPEN_PALM, 0.0, t - 0.9, True)  # and keeps working
    assert status.state is ControlState.ARMING


def test_a_clock_that_runs_backwards_while_active_restarts_its_timers():
    gate, t = _active()
    gate.update(Pose.NONE, 0.0, t, False)
    gate.update(Pose.NONE, 0.0, t + 2.0, False)  # 2 s without a hand
    status = gate.update(Pose.NONE, 0.0, t - 5.0, False)  # clock jumps back
    assert status.state is ControlState.ACTIVE
    assert status.hand_lost_for == 0.0


def test_a_different_hand_taking_control_disarms_active():
    gate, t = _active()
    status = gate.update(Pose.OPEN_PALM, 0.0, t, True, hand_changed=True)
    assert status.state is ControlState.DISARMED
    assert status.disarm_reason == "hand_changed"


def test_a_keyboard_disarm_is_reported_with_its_reason():
    gate, t = _active()
    gate.toggle()
    status = gate.update(Pose.OPEN_PALM, 0.0, t, True)
    assert status.state is ControlState.DISARMED
    assert status.disarm_reason == "toggle"
    assert status.just_changed
    assert gate.update(Pose.OPEN_PALM, 0.0, t + DT, True).disarm_reason == ""


def test_a_clock_that_runs_backwards_restarts_timers_instead_of_firing_them():
    gate = ControlGate(engage_seconds=1.0)
    gate.update(Pose.OPEN_PALM, 0.0, 10.0, True)
    status = gate.update(Pose.OPEN_PALM, 0.0, 0.5, True)  # clock jumped back
    assert status.state is ControlState.ARMING
    assert status.progress == 0.0
