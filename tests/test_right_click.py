"""Tests for T19: right click from a thumb-to-middle pinch.

Covers the new middle-pinch channel end to end: geometry, the
HandGestureTracker mutual-exclusion arbitration, Session's second
ButtonController, RealOutput's channel-list safety paths, and the
macOS backend's event vocabulary.
"""

from __future__ import annotations

import dataclasses

import pytest

from holocontrol import config
from holocontrol.app.outputs import (
    DryRunButtonOutput,
    DryRunCursorOutput,
    DryRunRightButtonOutput,
    RealOutput,
)
from holocontrol.app.session import Session
from holocontrol.gestures.calibration import profile_from_json, profile_to_json
from holocontrol.gestures.state_machine import HandGestureTracker, resolve_simultaneous_pinch_owner
from holocontrol.gestures.types import Action, CalibrationProfile
from holocontrol.platform.base import ScreenGeometry
from holocontrol.synthetic import FingerStates, make_hand
from holocontrol.vision.landmarks import Point3D

_GEOMETRY = ScreenGeometry(origin_x=0.0, origin_y=0.0, width=1000.0, height=800.0)


def _profile_with_middle(**overrides) -> CalibrationProfile:
    defaults = dict(
        contact_enter_2d=0.35,
        contact_exit_2d=0.50,
        local_gap_enter=0.8,
        middle_contact_enter_2d=0.35,
        middle_contact_exit_2d=0.50,
        middle_local_gap_enter=0.8,
    )
    defaults.update(overrides)
    return CalibrationProfile(**defaults)


def _feed_to_right_pinch(tracker: HandGestureTracker, *, far_frames: int = 6, near_frames: int = 10):
    """Drive FAR (thumb near middle finger, wide open) then NEAR (touching)
    frames; returns the list of (action, middle_action) pairs for the NEAR
    phase."""
    open_hand = FingerStates()
    for _ in range(far_frames):
        hand = make_hand(open_hand, thumb_gap=0.60, thumb_anchor="middle")
        tracker.update(hand)
    results = []
    for _ in range(near_frames):
        hand = make_hand(open_hand, thumb_gap=0.05, thumb_anchor="middle")
        reading = tracker.update(hand)
        results.append((reading.action, reading.middle_action))
    return results


def test_middle_pinch_produces_right_down_and_up():
    tracker = HandGestureTracker(profile=_profile_with_middle())
    results = _feed_to_right_pinch(tracker)
    middle_actions = [m for _a, m in results]
    assert Action.PINCH_START in middle_actions
    assert Action.PINCH_HOLD in middle_actions

    # Now release: thumb moves back FAR.
    release_actions = []
    for _ in range(6):
        hand = make_hand(FingerStates(), thumb_gap=0.60, thumb_anchor="middle")
        reading = tracker.update(hand)
        release_actions.append(reading.middle_action)
    assert Action.PINCH_RELEASE in release_actions


def test_right_button_disabled_without_middle_calibration():
    # No middle_contact_enter_2d/exit_2d on the profile -> the channel never
    # runs, no matter how close the thumb gets to the middle fingertip.
    profile = CalibrationProfile(contact_enter_2d=0.35, contact_exit_2d=0.50)
    tracker = HandGestureTracker(profile=profile)
    results = _feed_to_right_pinch(tracker)
    assert all(m == Action.NONE for _a, m in results)


def test_index_and_middle_are_mutually_exclusive():
    # While the left (index) button is held, a middle-pinch contact must
    # produce nothing until the index channel releases.
    tracker = HandGestureTracker(profile=_profile_with_middle())
    open_hand = FingerStates()
    for _ in range(6):
        tracker.update(make_hand(open_hand, thumb_gap=0.60, thumb_anchor="index"))
    index_actions = []
    for _ in range(10):
        reading = tracker.update(make_hand(open_hand, thumb_gap=0.05, thumb_anchor="index"))
        index_actions.append(reading.action)
    assert Action.PINCH_START in index_actions

    # Left is now held (PINCHED/HOLD). Bring the thumb toward the middle
    # fingertip too (a physically impossible dual-contact, but exercises the
    # arbitration): the middle channel must stay inert.
    middle_actions = []
    for _ in range(10):
        reading = tracker.update(make_hand(open_hand, thumb_gap=0.05, thumb_anchor="middle"))
        middle_actions.append(reading.middle_action)
    assert all(m == Action.NONE for m in middle_actions)


def test_simultaneous_crossing_picks_the_closer_contact():
    """The documented tie-break: resolve_simultaneous_pinch_owner picks the
    channel with the smaller (closer to contact) normalized distance."""
    assert resolve_simultaneous_pinch_owner(0.05, 0.20) == "index"
    assert resolve_simultaneous_pinch_owner(0.20, 0.05) == "middle"

    # End-to-end: driving both channels toward contact in lockstep (see
    # module docstring) reaches PINCH_START on the same frame for both;
    # the middle channel (the closer contact, gap 0.05 vs the index side
    # effect of ~0.22) must win and the index channel is discarded.
    tracker = HandGestureTracker(profile=_profile_with_middle())
    results = _feed_to_right_pinch(tracker)
    assert Action.PINCH_START not in [a for a, _m in results]
    assert Action.PINCH_START in [m for _a, m in results]
    assert tracker._pinch_owner == "middle"


def test_right_button_released_on_hand_loss():
    session = Session(
        button_enabled=True,
        right_button_enabled=True,
        capabilities=None,
        profile=_profile_with_middle(),
    )
    open_hand = FingerStates()
    t = 0.0
    for _ in range(6):
        t += 1 / 30
        session.step([make_hand(open_hand, thumb_gap=0.60, thumb_anchor="middle")], t, 1 / 30)
    frame = None
    for _ in range(10):
        t += 1 / 30
        frame = session.step(
            [make_hand(open_hand, thumb_gap=0.05, thumb_anchor="middle")], t, 1 / 30,
            cursor_position=(100.0, 100.0),
        )
    assert frame is not None and frame.right_button_state == "DOWN"

    # Hand disappears -> emergency release once the dropout bridge
    # (config.HAND_DROPOUT_GRACE_SECONDS) is exhausted. Checked via the
    # controller's own is_down (not frame.right_button_state): on the frame
    # the emergency fires, the SessionFrame's state string is captured from
    # on_action() before force_up() runs -- the same pre-existing
    # characteristic the left button has (see test_session.py).
    emergencies = []
    for _ in range(10):
        t += 1 / 30
        frame = session.step([], t, 1 / 30)
        if frame.emergency:
            emergencies.append(frame.emergency)
    assert emergencies == ["hand lost"]
    assert session.right_button is not None
    assert session.right_button.is_down is False


def test_right_button_released_when_mouse_buttons_is_revoked():
    from holocontrol.capabilities import Capability, CapabilitySet

    caps = CapabilitySet(cursor_move=True)
    caps.request({Capability.MOUSE_BUTTONS: True}, confirmed=True)
    session = Session(
        button_enabled=True,
        right_button_enabled=True,
        capabilities=caps,
        profile=_profile_with_middle(),
    )
    open_hand = FingerStates()
    t = 0.0
    for _ in range(6):
        t += 1 / 30
        session.step([make_hand(open_hand, thumb_gap=0.60, thumb_anchor="middle")], t, 1 / 30)
    frame = None
    for _ in range(10):
        t += 1 / 30
        frame = session.step(
            [make_hand(open_hand, thumb_gap=0.05, thumb_anchor="middle")], t, 1 / 30,
            cursor_position=(100.0, 100.0),
        )
    assert frame is not None and frame.right_button_state == "DOWN"

    caps.request({Capability.MOUSE_BUTTONS: False})
    t += 1 / 30
    frame = session.step(
        [make_hand(open_hand, thumb_gap=0.05, thumb_anchor="middle")], t, 1 / 30,
        cursor_position=(100.0, 100.0),
    )
    assert frame.right_button_state == "UP"
    assert frame.emergency == "mouse_buttons disabled"


def test_right_button_released_on_shutdown():
    log: list[str] = []

    class _LoggingRight(DryRunRightButtonOutput):
        def right_up(self, click_state: int = 1) -> None:
            log.append("right_up")
            super().right_up(click_state)

    real = RealOutput(enabled=True, dry_run=True, button_enabled=True)
    right = _LoggingRight()
    real.install(
        real_cursor=DryRunCursorOutput(_GEOMETRY),
        real_button=DryRunButtonOutput(),
        real_right_button=right,
        drag_gate=None,
    )
    right.right_down()  # simulate a held right button
    real.close()
    assert "right_up" in log
    assert right.disabled


def test_no_right_drag_event_is_ever_created():
    import re

    with open("src/holocontrol/platform/macos_cursor.py") as f:
        src = f.read()
    events = set(re.findall(r"kCGEvent\w+", src))
    assert events == {
        "kCGEventLeftMouseDown",
        "kCGEventLeftMouseUp",
        "kCGEventLeftMouseDragged",
        "kCGEventRightMouseDown",
        "kCGEventRightMouseUp",
        "kCGEventSourceStateHIDSystemState",
    }


def test_movement_is_suppressed_while_the_right_button_is_down():
    from dataclasses import dataclass, field

    @dataclass
    class _CursorStub:
        movement_state: str = "MOVING"

    @dataclass
    class _FrameStub:
        cursor: _CursorStub = field(default_factory=_CursorStub)
        button_state: str = "UP"
        button_event: str = "NONE"
        click_state: int = 1
        emergency: str = ""
        snapped: bool = False
        snap_to: tuple[float, float] | None = None
        right_button_state: str = "DOWN"
        right_button_event: str = "NONE"
        scroll_lines_y: float = 0.0
        scroll_lines_x: float = 0.0
        seq: int = 0

    log: list[str] = []

    class _LoggingCursor(DryRunCursorOutput):
        def move_by(self, dx, dy, *, dragged=False):
            log.append("move")
            super().move_by(dx, dy, dragged=dragged)

    real = RealOutput(enabled=True, dry_run=True, button_enabled=False)
    real.install(
        real_cursor=_LoggingCursor(_GEOMETRY), real_button=None,
        real_right_button=DryRunRightButtonOutput(), drag_gate=None,
    )
    real_frame = type("F", (), {"emit": True, "delta_points": (10.0, 10.0)})()
    real.apply(_FrameStub(right_button_state="DOWN"), real_frame=real_frame)
    assert "move" not in log

    real.apply(_FrameStub(right_button_state="UP"), real_frame=real_frame)
    assert "move" in log


def test_the_middle_channel_keeps_the_conservative_timing():
    """Only the index channel got the fast onset/click release: the owner's
    real data shows long false-contact runs for the middle channel (thumb
    resting on a curled middle finger in POINT), so it keeps 3 + 3 frames."""
    tracker = HandGestureTracker(profile=_profile_with_middle())
    middle = tracker._middle_pinch_sm
    assert middle is not None
    assert (middle._arm_frames, middle._confirm_frames) == (
        config.PINCH_ACTION_CONFIRM_FRAMES,
        config.PINCH_ACTION_CONFIRM_FRAMES,
    )
    assert middle._click_exit_frames is None and middle._click_release_frames is None
    index = tracker._pinch_sm
    assert (index._arm_frames, index._confirm_frames) == (
        config.PINCH_INDEX_ARM_FRAMES,
        config.PINCH_INDEX_CONFIRM_FRAMES,
    )


def test_old_profile_without_middle_fields_still_loads():
    text = profile_to_json(CalibrationProfile(contact_enter_2d=0.3, contact_exit_2d=0.5, local_gap_enter=0.7))
    assert "middle_contact_enter_2d" not in text
    profile = profile_from_json(text)
    assert profile.middle_contact_enter_2d is None
    assert profile.middle_contact_exit_2d is None
    assert profile.middle_local_gap_enter is None
    # And the tracker built from it simply never runs the middle channel.
    tracker = HandGestureTracker(profile=profile)
    assert tracker._middle_pinch_sm is None


@pytest.mark.parametrize(("seen", "clicks"), [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (8, 1)])
def test_a_middle_pinch_is_not_confirmed_by_a_hand_that_is_gone(seen, clicks):
    """With two hands an open hand is remembered for a moment too; those frames must not
    count towards the six that a right click needs."""
    session, t, downs = Session(
        button_enabled=True, right_button_enabled=True, profile=_profile_with_middle(), two_hands=True
    ), 0.0, 0

    def hand(name, x, pinched=False):
        made = make_hand(thumb_gap=0.7, handedness=name)
        points = [Point3D(x + (p.x - 0.5) * 0.5, p.y * 0.5, p.z) for p in made.points]
        if pinched:  # the thumb's tip on the middle finger's
            points[4] = Point3D(points[12].x + 0.004, points[12].y, points[12].z)
        return dataclasses.replace(made, points=tuple(points))

    left = hand("LEFT", 0.7)
    for hands, frames in (
        ([hand("RIGHT", 0.3), left], 12), ([hand("RIGHT", 0.3, pinched=True), left], seen), ([left], 12)
    ):
        for _ in range(frames):
            t += 1 / 30
            frame = session.step(hands, t, 1 / 30, cursor_position=(100.0, 100.0))
            downs += frame.right_button_event == "LEFT_DOWN"
    assert downs == clicks and frame.right_button_state == "UP"
