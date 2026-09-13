"""Tests for holocontrol.control_gate.ControlGate."""

from __future__ import annotations

from holocontrol.control_gate import ControlGate, ControlState
from holocontrol.gestures.types import Pose


def test_starts_disengaged_and_blocks_output():
    gate = ControlGate()
    assert gate.engaged is False
    assert gate.output_allowed is False


def test_open_palm_held_still_engages_after_the_hold():
    gate = ControlGate(engage_seconds=1.0)
    status = None
    for _ in range(9):
        status = gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.1, hand_present=True)
        assert status.state == ControlState.ENGAGING
        assert gate.output_allowed is False
    status = gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.1, hand_present=True)
    assert status.state == ControlState.ENGAGED
    assert status.just_changed is True
    assert gate.output_allowed is True


def test_moving_open_palm_never_engages():
    gate = ControlGate(engage_seconds=0.5, max_speed=0.15)
    for _ in range(100):
        status = gate.update(Pose.OPEN_PALM, speed=1.0, dt=0.1, hand_present=True)
    assert status.state == ControlState.DISENGAGED
    assert gate.output_allowed is False


def test_progress_reports_the_fraction_of_the_hold():
    gate = ControlGate(engage_seconds=1.0)
    status = gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.3, hand_present=True)
    assert status.progress == 0.3
    status = gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.3, hand_present=True)
    assert abs(status.progress - 0.6) < 1e-9


def test_interrupting_the_hold_resets_progress():
    gate = ControlGate(engage_seconds=1.0)
    gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.5, hand_present=True)
    gate.update(Pose.FIST, speed=0.0, dt=0.1, hand_present=True)  # interrupts, still disengaged
    status = gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.1, hand_present=True)
    assert status.progress == 0.1  # restarted, not 0.6


def test_fist_held_disengages():
    gate = ControlGate(engaged=True, disengage_seconds=1.0)
    status = None
    for _ in range(9):
        status = gate.update(Pose.FIST, speed=0.0, dt=0.1, hand_present=True)
        assert status.state == ControlState.DISENGAGING
        assert gate.output_allowed is True
    status = gate.update(Pose.FIST, speed=0.0, dt=0.1, hand_present=True)
    assert status.state == ControlState.DISENGAGED
    assert status.just_changed is True
    assert gate.output_allowed is False


def test_fist_disengages_even_while_moving():
    """The asymmetry is deliberate: disengaging must not require stillness."""
    gate = ControlGate(engaged=True, disengage_seconds=0.3)
    for _ in range(5):
        gate.update(Pose.FIST, speed=5.0, dt=0.1, hand_present=True)
    assert gate.engaged is False


def test_hand_loss_cancels_a_hold_but_keeps_the_state_disengaged():
    gate = ControlGate(engage_seconds=1.0)
    gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.8, hand_present=True)
    status = gate.update(Pose.NONE, speed=0.0, dt=0.1, hand_present=False)
    assert status.hint == "no hand"
    assert status.state == ControlState.DISENGAGED
    status = gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.5, hand_present=True)
    assert status.progress == 0.5  # not 1.3; the hold was cancelled, not paused


def test_hand_loss_cancels_a_disengage_hold_but_keeps_engaged():
    gate = ControlGate(engaged=True, disengage_seconds=1.0)
    gate.update(Pose.FIST, speed=0.0, dt=0.8, hand_present=True)
    status = gate.update(Pose.NONE, speed=0.0, dt=0.1, hand_present=False)
    assert status.state == ControlState.ENGAGED
    assert status.output_allowed is True
    status = gate.update(Pose.FIST, speed=0.0, dt=0.5, hand_present=True)
    assert status.progress == 0.5


def test_toggle_flips_immediately():
    gate = ControlGate(engaged=False)
    gate.toggle()
    assert gate.engaged is True
    gate.toggle()
    assert gate.engaged is False


def test_disabled_gate_always_allows_output():
    gate = ControlGate(enabled=False)
    status = gate.update(Pose.FIST, speed=0.0, dt=1.0, hand_present=True)
    assert status.output_allowed is True
    assert gate.output_allowed is True


def test_just_changed_is_true_for_exactly_one_frame():
    gate = ControlGate(engage_seconds=0.2)
    flips = 0
    for _ in range(10):
        status = gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.1, hand_present=True)
        if status.just_changed:
            flips += 1
    assert flips == 1


def test_disengage_forces_disengaged_and_discards_a_partial_hold():
    """disengage() must not leave a stale disengage-hold that a later
    engage/disengage cycle could inherit."""
    gate = ControlGate(engaged=True, disengage_seconds=1.0, engage_seconds=1.0)
    gate.update(Pose.FIST, speed=0.0, dt=0.5, hand_present=True)  # 50% toward disengage
    gate.disengage()
    assert gate.engaged is False

    # Re-engage from scratch and confirm the hold is not shortened by the
    # discarded progress above.
    status = None
    for _ in range(9):
        status = gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.1, hand_present=True)
    assert status.state == ControlState.ENGAGING
    assert gate.engaged is False


def test_other_pose_while_disengaged_resets_the_engage_hold():
    gate = ControlGate(engage_seconds=1.0)
    gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.5, hand_present=True)
    gate.update(Pose.POINT, speed=0.0, dt=0.1, hand_present=True)
    status = gate.update(Pose.OPEN_PALM, speed=0.0, dt=0.1, hand_present=True)
    assert status.progress == 0.1


def test_other_pose_while_engaged_resets_the_disengage_hold():
    gate = ControlGate(engaged=True, disengage_seconds=1.0)
    gate.update(Pose.FIST, speed=0.0, dt=0.5, hand_present=True)
    gate.update(Pose.POINT, speed=0.0, dt=0.1, hand_present=True)
    status = gate.update(Pose.FIST, speed=0.0, dt=0.1, hand_present=True)
    assert status.progress == 0.1
