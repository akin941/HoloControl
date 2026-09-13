"""Tests for T20: scrolling from a held thumb-to-ring pinch.

Covers the pure ScrollController (banking, arming, cap, reset, horizontal
gating, direction convention), the cursor-suppression wiring, Session-level
safety (never while a button is down or disengaged), and the backend's own
independent cap enforcement.
"""

from __future__ import annotations

from holocontrol.app.outputs import DryRunScrollOutput
from holocontrol.app.session import Session
from holocontrol.control_gate import ControlGate
from holocontrol.cursor.controller import CursorController
from holocontrol.gestures.state_machine import HandGestureTracker
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.platform.scroll import ScrollController
from holocontrol.synthetic import FingerStates, make_hand


def _profile_all_calibrated(**overrides) -> CalibrationProfile:
    defaults = dict(
        contact_enter_2d=0.35,
        contact_exit_2d=0.50,
        local_gap_enter=0.8,
        middle_contact_enter_2d=0.35,
        middle_contact_exit_2d=0.50,
        middle_local_gap_enter=0.8,
        ring_contact_enter_2d=0.35,
        ring_contact_exit_2d=0.50,
        ring_local_gap_enter=0.8,
    )
    defaults.update(overrides)
    return CalibrationProfile(**defaults)


# ------------------------------------------------------------------ #
# Pure ScrollController tests
# ------------------------------------------------------------------ #


def test_no_scroll_before_the_confirm_frames():
    sc = ScrollController(units_per_notch=0.1, max_per_frame=5.0, confirm_frames=4, horizontal=False)
    for _ in range(3):
        d = sc.update(True, 0.0, -1.0, 1 / 30)
        assert d.lines_y == 0.0
        assert d.state == "ARMING"


def test_movement_during_arming_is_discarded():
    sc = ScrollController(units_per_notch=0.01, max_per_frame=100.0, confirm_frames=3, horizontal=False)
    d = None
    for _ in range(3):
        d = sc.update(True, 0.0, -1.0, 1 / 30)
    assert d is not None
    # The exact frame arming completes must not scroll either, even though
    # large movement (dy=-1.0) happened on it.
    assert d.lines_y == 0.0
    assert d.state == "SCROLLING"
    # The next frame's movement is what actually counts.
    d2 = sc.update(True, 0.0, -1.0, 1 / 30)
    assert d2.lines_y > 0.0


def test_fractional_movement_accumulates_into_a_notch():
    sc = ScrollController(units_per_notch=0.1, max_per_frame=100.0, confirm_frames=1, horizontal=False)
    sc.update(True, 0.0, 0.0, 1 / 30)  # completes arming, emits nothing
    lines = []
    for _ in range(12):
        d = sc.update(True, 0.0, -0.01, 1 / 30)  # hand moves up 0.01/frame
        lines.append(d.lines_y)
    # Ten frames of 0.01 units (units_per_notch=0.1) sum to one whole notch;
    # nothing is emitted before the notch is actually crossed (float
    # summation may land it a frame later than the exact 10th), and the
    # whole notch appears in a single frame, not dribbled out early.
    first_nonzero = next(i for i, v in enumerate(lines) if v != 0.0)
    assert first_nonzero >= 8
    assert lines[first_nonzero] == 1.0
    assert sum(lines[:first_nonzero]) == 0.0


def test_remainder_is_carried_not_dropped():
    sc = ScrollController(units_per_notch=0.1, max_per_frame=100.0, confirm_frames=1, horizontal=False)
    sc.update(True, 0.0, 0.0, 1 / 30)
    total_dy = 0.0
    emitted = 0.0
    for _ in range(37):
        dy = -0.007
        total_dy += dy
        d = sc.update(True, 0.0, dy, 1 / 30)
        emitted += d.lines_y
    expected_notches = -total_dy / 0.1
    assert abs(emitted - expected_notches) < 1.0  # within one notch (remainder)


def test_per_frame_cap_limits_a_glitch():
    sc = ScrollController(units_per_notch=0.01, max_per_frame=5.0, confirm_frames=1, horizontal=False)
    sc.update(True, 0.0, 0.0, 1 / 30)  # arm
    d = sc.update(True, 0.0, -10.0, 1 / 30)  # a glitch: huge single-frame delta
    assert d.lines_y == 5.0
    assert d.capped is True


def test_releasing_the_pose_resets_the_accumulator():
    sc = ScrollController(units_per_notch=0.1, max_per_frame=100.0, confirm_frames=1, horizontal=False)
    sc.update(True, 0.0, 0.0, 1 / 30)
    sc.update(True, 0.0, -0.05, 1 / 30)  # bank half a notch, not yet emitted
    assert sc.pending_y != 0.0

    released = sc.update(False, 0.0, -0.05, 1 / 30)
    assert released.active is False
    assert sc.pending_y == 0.0
    assert sc.state == ScrollController.IDLE

    # Re-engage: the old half-notch must not reappear.
    sc.update(True, 0.0, 0.0, 1 / 30)  # re-arm
    d = sc.update(True, 0.0, -0.04, 1 / 30)  # below one notch on its own
    assert d.lines_y == 0.0


def test_horizontal_is_ignored_when_disabled():
    sc = ScrollController(units_per_notch=0.01, max_per_frame=100.0, confirm_frames=1, horizontal=False)
    sc.update(True, 0.0, 0.0, 1 / 30)
    for _ in range(20):
        d = sc.update(True, -1.0, 0.0, 1 / 30)  # large horizontal movement
        assert d.lines_x == 0.0
    # Not merely unreported: never banked either.
    assert sc.pending_x == 0.0


def _hand_thumb_near_ring(open_hand, *, close: bool, offset: tuple[float, float] = (0.0, 0.0)):
    """thumb_anchor only supports index/middle in the synthetic builder, so
    the ring channel is exercised by moving the thumb tip directly: the
    default (no-anchor) rest position is FAR from every fingertip (ring
    contact ~0.62, above the 0.50 exit threshold), and moving it beside the
    ring fingertip is a genuine TOUCH (~0.02, far below the 0.35 enter).
    ``offset`` translates every landmark, simulating the hand moving while
    the pinch is held (the thumb-to-ring gap is preserved since both move
    together)."""
    from holocontrol.vision.landmarks import RING_FINGER_TIP, THUMB_TIP

    hand = make_hand(open_hand, thumb_anchor=None)
    pts = list(hand.points)
    if close:
        ring_tip = pts[RING_FINGER_TIP]
        pts[THUMB_TIP] = type(ring_tip)(ring_tip.x + 0.01, ring_tip.y, ring_tip.z)
    ox, oy = offset
    if ox or oy:
        pts = [type(p)(p.x + ox, p.y + oy, p.z) for p in pts]
    return hand.__class__(tuple(pts), hand.handedness, hand.score, hand.world_landmarks)


def test_cursor_does_not_move_while_scrolling():
    controller = CursorController()
    profile = _profile_all_calibrated()
    tracker = HandGestureTracker(profile=profile)
    open_hand = FingerStates()

    # Arm the ring channel: FAR then TOUCH (thumb near ring finger).
    for _ in range(6):
        hand = _hand_thumb_near_ring(open_hand, close=False)
        controller.update([hand], {"RIGHT": tracker.update(hand)}, 1 / 30)

    reading = None
    snap = None
    for i in range(10):
        # Translate the whole hand a little each frame, simulating the user
        # moving their hand while holding the ring pinch -- this is exactly
        # the movement ScrollController needs, which must still reach it
        # via hand_dx/hand_dy even though the on-screen cursor must not move.
        hand = _hand_thumb_near_ring(open_hand, close=True, offset=(0.0, -0.01 * i))
        reading = tracker.update(hand)
        snap = controller.update([hand], {"RIGHT": reading}, 1 / 30)

    assert reading is not None and reading.scroll_pose_active
    assert snap is not None
    assert snap.movement_state == "SCROLL"
    assert snap.cursor_dx == 0.0
    assert snap.cursor_dy == 0.0
    # But the raw hand delta is still reported (Session needs it to scroll).
    assert snap.hand_dx != 0.0 or snap.hand_dy != 0.0


def test_no_scroll_while_a_button_is_held():
    session = Session(
        button_enabled=True,
        scroll_enabled=True,
        profile=_profile_all_calibrated(),
    )
    open_hand = FingerStates()
    t = 0.0
    frames = []
    # Hold the left button first.
    for _ in range(6):
        t += 1 / 30
        session.step([make_hand(open_hand, thumb_gap=0.60, thumb_anchor="index")], t, 1 / 30)
    for _ in range(10):
        t += 1 / 30
        f = session.step(
            [make_hand(open_hand, thumb_gap=0.05, thumb_anchor="index")], t, 1 / 30,
            cursor_position=(100.0, 100.0),
        )
        frames.append(f)
    assert session.button is not None and session.button.is_down

    # Now attempt the scroll gesture (thumb near ring) while the button
    # stays held.
    for _ in range(10):
        t += 1 / 30
        f = session.step(
            [_hand_thumb_near_ring(open_hand, close=True)], t, 1 / 30,
            cursor_position=(100.0, 100.0),
        )
        frames.append(f)

    assert all(f.scroll_lines_y == 0.0 and f.scroll_lines_x == 0.0 for f in frames)


def test_no_scroll_while_disengaged():
    gate = ControlGate(engaged=False)
    session = Session(scroll_enabled=True, gate=gate, profile=_profile_all_calibrated())
    open_hand = FingerStates()
    t = 0.0
    frames = []
    for _ in range(6):
        t += 1 / 30
        frames.append(session.step([_hand_thumb_near_ring(open_hand, close=False)], t, 1 / 30))
    for _ in range(20):
        t += 1 / 30
        frames.append(session.step([_hand_thumb_near_ring(open_hand, close=True)], t, 1 / 30))
    assert all(f.scroll_lines_y == 0.0 and f.scroll_lines_x == 0.0 for f in frames)
    # Whether the gate reports DISENGAGED or the still-not-output-allowed
    # ENGAGING (an open palm held still starts the engage countdown) is
    # incidental; what matters here is output_allowed stayed False the
    # whole time, since that alone is what must gate scrolling.
    assert all(not f.output_allowed for f in frames)


def test_backend_enforces_the_cap_independently():
    backend = DryRunScrollOutput(max_lines_per_frame=5.0)
    backend.scroll(1000.0, -1000.0)
    assert backend.calls == [(5.0, -5.0)]


def test_direction_sign_matches_natural_scrolling():
    """Moving the hand UP (negative image-space dy) scrolls content up,
    i.e. produces a POSITIVE lines_y -- see platform/scroll.py's docstring
    for the documented convention."""
    sc = ScrollController(units_per_notch=0.05, max_per_frame=100.0, confirm_frames=1, horizontal=False)
    sc.update(True, 0.0, 0.0, 1 / 30)
    up = sc.update(True, 0.0, -0.05, 1 / 30)
    assert up.lines_y > 0.0

    sc2 = ScrollController(units_per_notch=0.05, max_per_frame=100.0, confirm_frames=1, horizontal=False)
    sc2.update(True, 0.0, 0.0, 1 / 30)
    down = sc2.update(True, 0.0, 0.05, 1 / 30)
    assert down.lines_y < 0.0
