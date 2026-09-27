"""Unit tests for the gesture state machine (no camera required).

Phase 2.3: Pose/Action separation.

All tests feed synthetic Hand objects through HandGestureTracker.update()
to verify pose classification, pinch action state machine, debounce,
suppression, reset, and multi-hand independence.
"""

from __future__ import annotations

from holocontrol import config
from holocontrol.gestures.detector import resolve_gesture
from holocontrol.gestures.state_machine import GestureEngine, HandGestureTracker, _PinchStateMachine
from holocontrol.gestures.types import Action, Gesture, Pose
from holocontrol.vision.landmarks import Hand, Point3D
from tests.hand_factory import FingerStates, make_hand

CONFIRM = config.GESTURE_CONFIRM_FRAMES
ACTION_CONFIRM = config.PINCH_ACTION_CONFIRM_FRAMES


def feed(
    tracker: HandGestureTracker,
    count: int,
    fingers: FingerStates,
    *,
    thumb_gap: float = 0.6,
    thumb_anchor: str = "index",
) -> list[Gesture]:
    """Feed `count` frames of the same hand shape; return the gesture after each."""
    readings = []
    for _ in range(count):
        hand = make_hand(fingers, thumb_gap=thumb_gap, thumb_anchor=thumb_anchor)
        readings.append(tracker.update(hand).gesture)
    return readings


def feed_with_far_preamble(
    tracker: HandGestureTracker,
    far_frames: int,
    far_fingers: FingerStates,
    action_frames: int,
    action_fingers: FingerStates,
    *,
    far_gap: float = 0.60,
    action_gap: float = 0.05,
    action_anchor: str = "index",
) -> list[Gesture]:
    """Feed FAR preamble then action frames; return all gestures."""
    readings = []
    for _ in range(far_frames):
        hand = make_hand(far_fingers, thumb_gap=far_gap)
        readings.append(tracker.update(hand).gesture)
    for _ in range(action_frames):
        hand = make_hand(action_fingers, thumb_gap=action_gap, thumb_anchor=action_anchor)
        readings.append(tracker.update(hand).gesture)
    return readings


def feed_readings(
    tracker: HandGestureTracker,
    count: int,
    fingers: FingerStates,
    **kwargs,
):
    """Feed `count` frames; return full GestureReading list."""
    readings = []
    for _ in range(count):
        hand = make_hand(fingers, **kwargs)
        readings.append(tracker.update(hand))
    return readings


# ------------------------------------------------------------------ #
# PinchStateMachine unit tests
# ------------------------------------------------------------------ #

class TestPinchStateMachine:
    def test_unarmed_to_far_on_exit(self):
        sm = _PinchStateMachine()
        # Hand appears with ratio above EXIT -> FAR_ARMED.
        action = sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.FAR_ARMED
        assert action == Action.NONE

    def test_unarmed_stays_unarmed_below_exit(self):
        sm = _PinchStateMachine()
        for _ in range(10):
            action = sm.update(0.10, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.UNARMED
        assert action == Action.NONE

    def test_far_to_closing_to_pinched(self):
        sm = _PinchStateMachine()
        # UNARMED -> FAR_ARMED
        sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.FAR_ARMED
        # FAR_ARMED -> CLOSING (after confirm frames below enter)
        for _ in range(ACTION_CONFIRM):
            sm.update(0.10, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.CLOSING
        # CLOSING -> PINCHED (after confirm frames below enter)
        for _ in range(ACTION_CONFIRM):
            action = sm.update(0.10, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.PINCHED
        assert action == Action.PINCH_START

    def test_pinched_to_hold(self):
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.10, 0.0, Pose.POINT)  # -> CLOSING -> PINCHED
        action = sm.update(0.10, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.HOLD
        assert action == Action.PINCH_HOLD

    def test_hold_sustains(self):
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.10, 0.0, Pose.POINT)
        sm.update(0.10, 0.0, Pose.POINT)  # -> HOLD
        for _ in range(5):
            action = sm.update(0.10, 0.0, Pose.POINT)
            assert sm.state == _PinchStateMachine.HOLD
            assert action == Action.PINCH_HOLD

    def test_hold_to_releasing_on_release(self):
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.10, 0.0, Pose.POINT)
        sm.update(0.10, 0.0, Pose.POINT)  # -> HOLD
        # Need PINCH_HOLD_EXIT_CONFIRM_FRAMES consecutive above EXIT.
        for _ in range(config.PINCH_HOLD_EXIT_CONFIRM_FRAMES):
            action = sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.RELEASING
        assert action == Action.NONE

    def test_releasing_to_far_on_sustained_release(self):
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.10, 0.0, Pose.POINT)
        sm.update(0.10, 0.0, Pose.POINT)  # -> HOLD
        # Enter RELEASING: need exit confirm frames above EXIT.
        for _ in range(config.PINCH_HOLD_EXIT_CONFIRM_FRAMES):
            sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.RELEASING
        # Sustain above EXIT -> FAR_ARMED after confirm frames.
        for _ in range(ACTION_CONFIRM):
            sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.FAR_ARMED

    def test_releasing_resumes_on_contact(self):
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.10, 0.0, Pose.POINT)
        sm.update(0.10, 0.0, Pose.POINT)  # -> HOLD
        for _ in range(config.PINCH_HOLD_EXIT_CONFIRM_FRAMES):
            sm.update(0.60, 0.0, Pose.POINT)  # -> RELEASING
        action = sm.update(0.10, 0.0, Pose.POINT)  # resume contact
        assert sm.state == _PinchStateMachine.HOLD
        assert action == Action.PINCH_HOLD

    def test_fist_pose_blocks_arming(self):
        sm = _PinchStateMachine()
        # Must observe FAR first.
        sm.update(0.60, 0.0, Pose.POINT)
        # Strong contact but FIST pose -> should not leave FAR_ARMED.
        for _ in range(ACTION_CONFIRM * 3):
            action = sm.update(0.05, 0.0, Pose.FIST)
        assert sm.state == _PinchStateMachine.FAR_ARMED
        assert action == Action.NONE

    def test_two_finger_pose_blocks_arming(self):
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)
        for _ in range(ACTION_CONFIRM * 3):
            action = sm.update(0.05, 0.0, Pose.TWO_FINGER)
        assert sm.state == _PinchStateMachine.FAR_ARMED
        assert action == Action.NONE

    def test_3d_support_bonus_widens_effective_enter(self):
        """With 3D corroboration, effective enter threshold is wider."""
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED
        # Contact at 0.42 (above 0.35 default enter, but below boosted).
        # Without 3D support: should stay FAR_ARMED.
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.42, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.FAR_ARMED

        # With 3D support: effective_enter = min(0.35 + 0.15, 0.35*1.5) = 0.50
        sm2 = _PinchStateMachine()
        sm2.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED
        for _ in range(ACTION_CONFIRM):
            sm2.update(0.42, 1.0, Pose.POINT)
        assert sm2.state == _PinchStateMachine.CLOSING

    def test_between_thresholds_holds_far(self):
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED
        # Enter contact -> CLOSING
        for _ in range(ACTION_CONFIRM):
            sm.update(0.20, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.CLOSING
        # Move to between thresholds (above exit) -> back to FAR_ARMED
        for _ in range(ACTION_CONFIRM):
            sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.FAR_ARMED

    def test_reset(self):
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.10, 0.0, Pose.POINT)
        sm.update(0.10, 0.0, Pose.POINT)  # -> HOLD
        sm.reset()
        assert sm.state == _PinchStateMachine.UNARMED
        assert sm.active is False

    def test_exact_exit_does_not_release(self):
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.10, 0.0, Pose.POINT)
        sm.update(0.10, 0.0, Pose.POINT)  # -> HOLD
        # Exactly at exit threshold -> should not transition to RELEASING
        # (needs PINCH_HOLD_EXIT_CONFIRM_FRAMES consecutive frames above EXIT)
        sm.update(config.PINCH_CONTACT_EXIT_2D, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.HOLD
        # One more frame at EXIT is still not enough (need exit_confirm frames).
        sm.update(config.PINCH_CONTACT_EXIT_2D + 0.01, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.HOLD


# ------------------------------------------------------------------ #
# HandGestureTracker: finger pose tests
# ------------------------------------------------------------------ #

class TestTrackerPoses:
    def test_open_palm_after_debounce(self):
        t = HandGestureTracker()
        result = feed(t, CONFIRM + 1, FingerStates(True, True, True, True))
        assert result[-1] == Gesture.OPEN_PALM

    def test_point_after_debounce(self):
        t = HandGestureTracker()
        result = feed(t, CONFIRM + 1, FingerStates(index=True, middle=False, ring=False, pinky=False))
        assert result[-1] == Gesture.POINT

    def test_two_finger_after_debounce(self):
        t = HandGestureTracker()
        result = feed(t, CONFIRM + 1, FingerStates(index=True, middle=True, ring=False, pinky=False))
        assert result[-1] == Gesture.TWO_FINGER

    def test_fist_after_debounce(self):
        t = HandGestureTracker()
        result = feed(t, CONFIRM + 1, FingerStates(False, False, False, False))
        assert result[-1] == Gesture.FIST

    def test_unusual_combo_is_not_forced_into_a_pose(self):
        # Index + pinky extended (the "horns" sign) used to be reported as
        # POINT because POINT only required the other fingers "not extended".
        # POINT now requires middle, ring AND pinky genuinely curled
        # (docs/analysis/POSE_CLASSIFIER.md), so this is honestly UNKNOWN.
        t = HandGestureTracker()
        result = feed(t, CONFIRM + 1, FingerStates(index=True, middle=False, ring=False, pinky=True))
        assert result[-1] == Gesture.UNKNOWN

    def test_debounce_blocks_single_frame(self):
        t = HandGestureTracker()
        feed(t, CONFIRM + 2, FingerStates(True, True, True, True))
        t.update(make_hand(FingerStates(True, False, False, False)))
        result = feed(t, 2, FingerStates(True, True, True, True))
        assert result[-1] == Gesture.OPEN_PALM


# ------------------------------------------------------------------ #
# Phase 2.3: Pinch action through HandGestureTracker
# ------------------------------------------------------------------ #

class TestPinchAction:
    def test_pinch_arms_after_confirm_frames(self):
        t = HandGestureTracker()
        # Phase 2.4: must observe FAR first.
        results = feed_with_far_preamble(
            t, CONFIRM + 1, FingerStates(True, False, False, False),
            CONFIRM + ACTION_CONFIRM + 2, FingerStates(True, False, False, False),
            action_gap=0.05,
        )
        assert Gesture.PINCH in results

    def test_pinch_does_not_arm_on_single_frame(self):
        t = HandGestureTracker()
        feed(t, CONFIRM + 2, FingerStates(True, True, True, True))
        t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.05))
        results = feed(t, CONFIRM + 2, FingerStates(True, True, True, True))
        assert Gesture.PINCH not in results

    def test_pinch_releases_after_exit(self):
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble, then pinch, then release.
        feed_with_far_preamble(
            t, CONFIRM + 1, FingerStates(True, False, False, False),
            CONFIRM + ACTION_CONFIRM + 2, FingerStates(True, False, False, False),
            action_gap=0.05,
        )
        # Release: gap above exit.
        results = feed(t, CONFIRM + ACTION_CONFIRM + 2, FingerStates(True, False, False, False), thumb_gap=0.60)
        assert Gesture.PINCH not in results[-CONFIRM:]

    def test_above_threshold_does_not_arm(self):
        t = HandGestureTracker()
        results = feed(t, 10, FingerStates(True, False, False, False), thumb_gap=config.PINCH_EXIT_RATIO)
        assert Gesture.PINCH not in results

    def test_pose_and_action_separate(self):
        """During PINCH action, reading has both pose and action fields."""
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble first.
        far_readings = feed_readings(t, CONFIRM + 1, FingerStates(True, False, False, False))
        action_readings = feed_readings(t, CONFIRM + ACTION_CONFIRM + 3, FingerStates(True, False, False, False), thumb_gap=0.05)
        readings = far_readings + action_readings
        pinch_readings = [r for r in readings if r.action in (Action.PINCH_START, Action.PINCH_HOLD)]
        assert len(pinch_readings) > 0
        for r in pinch_readings:
            assert r.pose in (Pose.POINT, Pose.UNKNOWN)
            assert r.action in (Action.PINCH_START, Action.PINCH_HOLD)


# ------------------------------------------------------------------ #
# Suppression (Phase 2.3: pose-gated, no MIDDLE_PINCH)
# ------------------------------------------------------------------ #

class TestSuppression:
    def test_fist_suppresses_pinch_action(self):
        t = HandGestureTracker()
        results = feed(t, CONFIRM + ACTION_CONFIRM + 2, FingerStates(False, False, False, False), thumb_gap=0.05)
        assert results[-1] == Gesture.FIST
        assert Gesture.PINCH not in results

    def test_two_finger_suppresses_pinch_action(self):
        t = HandGestureTracker()
        results = feed(t, CONFIRM + ACTION_CONFIRM + 2,
                       FingerStates(True, True, False, False), thumb_gap=0.05, thumb_anchor="middle")
        assert results[-1] == Gesture.TWO_FINGER
        assert Gesture.PINCH not in results

    def test_point_with_tight_pinch_arms_pinch(self):
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble first.
        results = feed_with_far_preamble(
            t, CONFIRM + 1, FingerStates(True, False, False, False),
            CONFIRM + ACTION_CONFIRM + 2, FingerStates(True, False, False, False),
            action_gap=0.05,
        )
        assert Gesture.PINCH in results


# ------------------------------------------------------------------ #
# Reset and multi-hand
# ------------------------------------------------------------------ #

class TestResetAndMultiHand:
    def test_hand_loss_resets_state(self):
        t = HandGestureTracker()
        feed(t, CONFIRM + 2, FingerStates(True, False, False, False), thumb_gap=0.05)
        t.update(None)
        result = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.60))
        assert result.gesture == Gesture.UNKNOWN

    def test_multi_hand_independence(self):
        engine = GestureEngine()
        # Phase 2.4: FAR preamble first for RIGHT hand.
        for _ in range(CONFIRM + 1):
            engine.update([
                make_hand(FingerStates(True, False, False, False), handedness="RIGHT", thumb_gap=0.60),
                make_hand(FingerStates(True, True, True, True), handedness="LEFT"),
            ])
        for _ in range(CONFIRM + ACTION_CONFIRM + 3):
            right = make_hand(FingerStates(True, False, False, False), handedness="RIGHT", thumb_gap=0.05)
            left = make_hand(FingerStates(True, True, True, True), handedness="LEFT")
            readings = engine.update([right, left])
        assert readings["RIGHT"].gesture == Gesture.PINCH
        assert readings["LEFT"].gesture == Gesture.OPEN_PALM

    def test_new_hand_does_not_inherit_old_state(self):
        # The new hand appears well away from where the old one vanished: a
        # different physical hand, not a LEFT/RIGHT label flip of the same one
        # (a flip at the same spot deliberately DOES carry state over; see
        # tests/test_drag_reliability.py).
        engine = GestureEngine()
        for _ in range(CONFIRM + 3):
            engine.update([make_hand(FingerStates(True, False, False, False), handedness="RIGHT", thumb_gap=0.05)])
        left = make_hand(FingerStates(True, True, True, True), handedness="LEFT")
        left = Hand(tuple(Point3D(p.x - 0.3, p.y, p.z) for p in left.points), "LEFT", left.score)
        for _ in range(CONFIRM + 2):
            readings = engine.update([left])
        assert readings["LEFT"].gesture == Gesture.OPEN_PALM
        assert readings["RIGHT"].gesture == Gesture.NONE

    def test_two_hands_with_same_gesture(self):
        engine = GestureEngine()
        for _ in range(CONFIRM + 3):
            right = make_hand(FingerStates(True, True, True, True), handedness="RIGHT")
            left = make_hand(FingerStates(False, False, False, False), handedness="LEFT")
            readings = engine.update([right, left])
        assert readings["RIGHT"].gesture == Gesture.OPEN_PALM
        assert readings["LEFT"].gesture == Gesture.FIST


# ------------------------------------------------------------------ #
# resolve_gesture precedence (backward compat)
# ------------------------------------------------------------------ #

class TestPrecedence:
    def test_middle_pinch_wins_over_pinch(self):
        assert resolve_gesture(True, True, Gesture.POINT) == Gesture.MIDDLE_PINCH

    def test_pinch_wins_over_pose(self):
        assert resolve_gesture(False, True, Gesture.POINT) == Gesture.PINCH

    def test_pose_wins_when_no_pinch(self):
        assert resolve_gesture(False, False, Gesture.OPEN_PALM) == Gesture.OPEN_PALM

    def test_fist_wins_over_unknown(self):
        assert resolve_gesture(False, False, Gesture.FIST) == Gesture.FIST


# ------------------------------------------------------------------ #
# GestureReading fields (Phase 2.3)
# ------------------------------------------------------------------ #

class TestReadingFields:
    def test_reading_has_finger_flags(self):
        t = HandGestureTracker()
        hand = make_hand(FingerStates(index=True, middle=True, ring=False, pinky=False))
        for _ in range(CONFIRM + 1):
            r = t.update(hand)
        assert r.index_extended is True
        assert r.middle_extended is True
        assert r.ring_extended is False
        assert r.pinky_extended is False
        assert r.gesture == Gesture.TWO_FINGER

    def test_reading_none_hand(self):
        r = HandGestureTracker().update(None)
        assert r.gesture == Gesture.NONE
        assert r.raw_gesture == Gesture.NONE
        assert r.pose == Pose.NONE
        assert r.action == Action.NONE

    def test_reading_has_pose_and_action(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, True, True, True)))
        assert isinstance(r.pose, Pose)
        assert isinstance(r.action, Action)

    def test_reading_has_pinch_state(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.05))
        assert isinstance(r.pinch_state, str)
        assert r.pinch_state == "UNARMED"  # First frame, hand just appeared

    def test_reading_has_contact_2d(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.05))
        assert 0.0 <= r.pinch_contact_2d <= 1.0
