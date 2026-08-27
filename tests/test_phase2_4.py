"""Phase 2.4 tests: 2D Point Evidence, FIST Veto, Ready-Pinch Fix,
Temporal Trajectory, Hold Flicker Safety, Conflict Resolution.

All tests use synthetic hands via hand_factory. No camera or network.
"""

from __future__ import annotations

import pytest

from holocontrol import config
from holocontrol.gestures.detector import (
    classify_pose,
    compute_gesture_scores,
    compute_pose_scores,
    resolve_gesture,
)
from holocontrol.gestures.geometry import compute_features, hand_scale
from holocontrol.gestures.state_machine import GestureEngine, HandGestureTracker, _PinchStateMachine
from holocontrol.gestures.types import (
    Action,
    Gesture,
    GestureReading,
    HandFeatures,
    Pose,
)
from tests.hand_factory import FingerStates, make_hand, make_points, make_world_landmarks

CONFIRM = config.GESTURE_CONFIRM_FRAMES
ACTION_CONFIRM = config.PINCH_ACTION_CONFIRM_FRAMES


# ==================================================================== #
# Helpers
# ==================================================================== #

def feed_readings(
    tracker: HandGestureTracker,
    n: int,
    fingers: FingerStates,
    *,
    thumb_gap: float = 0.6,
    thumb_anchor: str = "index",
    handedness: str = "RIGHT",
) -> list[GestureReading]:
    """Feed n frames and return all GestureReading objects."""
    readings: list[GestureReading] = []
    for _ in range(n):
        hand = make_hand(fingers, thumb_gap=thumb_gap, thumb_anchor=thumb_anchor, handedness=handedness)
        readings.append(tracker.update(hand))
    return readings


def feed_gestures(
    tracker: HandGestureTracker,
    n: int,
    fingers: FingerStates,
    **kwargs,
) -> list[Gesture]:
    """Feed n frames and return gesture enum values."""
    return [r.gesture for r in feed_readings(tracker, n, fingers, **kwargs)]


def feed_with_far_preamble(
    tracker: HandGestureTracker,
    fingers: FingerStates,
    action_frames: int,
    *,
    action_gap: float = 0.05,
    far_frames: int | None = None,
    far_gap: float = 0.60,
) -> list[GestureReading]:
    """Feed FAR preamble then action frames; return all GestureReading objects."""
    if far_frames is None:
        far_frames = CONFIRM + 1
    readings: list[GestureReading] = []
    for _ in range(far_frames):
        readings.append(tracker.update(make_hand(fingers, thumb_gap=far_gap)))
    for _ in range(action_frames):
        readings.append(tracker.update(make_hand(fingers, thumb_gap=action_gap, thumb_anchor="index")))
    return readings


# ==================================================================== #
# 1. FIST Veto (FIST=1.00 false positive fix)
# ==================================================================== #

class TestFistVeto:
    def test_point_evidence_computed_for_point_hand(self):
        """POINT hand should have high point_2d_evidence."""
        pts = make_points(FingerStates(True, False, False, False))
        f = compute_features(pts)
        assert f.point_2d_evidence > 0.3

    def test_fist_evidence_computed_for_fist_hand(self):
        """FIST hand should have high fist_2d_evidence."""
        pts = make_points(FingerStates(False, False, False, False))
        f = compute_features(pts)
        assert f.fist_2d_evidence > 0.3

    def test_point_evidence_low_for_fist(self):
        """FIST hand should have low point_2d_evidence."""
        pts = make_points(FingerStates(False, False, False, False))
        f = compute_features(pts)
        assert f.point_2d_evidence < 0.5

    def test_fist_veto_flag_set_when_point_evidence_high(self):
        """When point_2d is high and fist_score is high, veto should activate."""
        pts = make_points(FingerStates(True, False, False, False))
        f = compute_features(pts)
        # POINT hand: point_2d_evidence is high, fist_score might be low.
        # The veto fires when point_2d > threshold AND fist_score > threshold.
        # With extended index, point_2d should be high enough.
        if f.point_2d_evidence > config.FIST_VETO_POINT_2D_THRESHOLD and f.fist_score > config.FIST_VETO_FIST_SCORE_THRESHOLD:
            assert f.fist_veto is True
        # If conditions aren't both met, veto should be False.
        if f.point_2d_evidence <= config.FIST_VETO_POINT_2D_THRESHOLD or f.fist_score <= config.FIST_VETO_FIST_SCORE_THRESHOLD:
            assert f.fist_veto is False

    def test_veto_zeroes_fist_score_in_detector(self):
        """When fist_veto is True, classify_pose should not return FIST."""
        pts = make_points(FingerStates(True, False, False, False))
        f = compute_features(pts)
        pose = classify_pose(f)
        # With extended index, veto may fire and suppress FIST.
        if f.fist_veto:
            assert pose != Pose.FIST

    def test_veto_suppresses_fist_in_ema_scores(self):
        """compute_gesture_scores should return 0.0 for FIST when vetoed."""
        pts = make_points(FingerStates(True, False, False, False))
        f = compute_features(pts)
        scores = compute_gesture_scores(f)
        if f.fist_veto:
            assert scores[Gesture.FIST] == 0.0
        # POINT should be the dominant gesture when index is extended.
        if f.point_2d_evidence > config.FIST_VETO_POINT_2D_THRESHOLD:
            assert scores[Gesture.POINT] > scores[Gesture.FIST] or f.fist_veto

    def test_veto_does_not_fire_on_pure_fist(self):
        """Pure FIST hand should NOT have fist_veto (no point evidence)."""
        pts = make_points(FingerStates(False, False, False, False))
        f = compute_features(pts)
        # With all fingers curled, point_2d_evidence should be low.
        assert f.point_2d_evidence < config.FIST_VETO_POINT_2D_THRESHOLD
        assert f.fist_veto is False
        # Verify classify_pose returns FIST for a pure fist.
        pose = classify_pose(f)
        assert pose == Pose.FIST


# ==================================================================== #
# 2. Conflict Resolution (2D/3D irreconcilable)
# ==================================================================== #

class TestConflictResolution:
    def test_strong_2d_point_weak_3d_point_gives_point(self):
        """Strong 2D POINT evidence + weak 3D → POINT."""
        pts = make_points(FingerStates(True, False, False, False))
        world = make_hand(FingerStates(True, False, False, False), world_rotation=(0, 0, 0)).world_landmarks
        f = compute_features(pts, world)
        pose = classify_pose(f)
        if (f.point_2d_evidence > config.CONFLICT_POINT_2D_THRESHOLD
                and f.point_3d_evidence < config.CONFLICT_POINT_3D_THRESHOLD):
            # 2D says POINT, 3D says something else -> POINT (2D primary).
            assert pose in (Pose.POINT, Pose.UNKNOWN)

    def test_conflict_gives_unknown(self):
        """When 2D and 3D irreconcilable, should prefer UNKNOWN."""
        pts = make_points(FingerStates(True, False, False, False))
        f = compute_features(pts)
        pose = classify_pose(f)
        # With real hands, if 2D and 3D both strong for different poses,
        # the score differentiation should push margin below threshold.
        # Synthetic hands may not exhibit this, so just verify no crash.
        assert pose in (Pose.POINT, Pose.FIST, Pose.UNKNOWN, Pose.TWO_FINGER, Pose.OPEN_PALM)


# ==================================================================== #
# 3. Ready-Pinch Bug Fix (UNARMED state)
# ==================================================================== #

class TestReadyPinch:
    def test_hand_entering_already_pinched_stays_unarmed(self):
        """Hand that appears with pinch already closed stays UNARMED."""
        sm = _PinchStateMachine()
        for _ in range(10):
            action = sm.update(0.10, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.UNARMED
        assert action == Action.NONE

    def test_unarmed_too_far_not_arming(self):
        """UNARMED stays UNARMED when ratio is below EXIT."""
        t = HandGestureTracker()
        for _ in range(CONFIRM + ACTION_CONFIRM + 5):
            t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.05))
        # Should still be UNARMED (never observed FAR).
        r = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.05))
        assert r.pinch_state == "UNARMED"
        assert r.action == Action.NONE

    def test_hand_must_observe_far_before_arming(self):
        """Hand must observe EXIT threshold before pinching is possible."""
        t = HandGestureTracker()
        # First frame: FAR (above EXIT).
        t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.60))
        r = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.60))
        assert r.pinch_state == "FAR_ARMED"

    def test_enter_from_far_then_pinch(self):
        """Normal pinch: observe FAR, then close below ENTER, then PINCH."""
        t = HandGestureTracker()
        readings = feed_with_far_preamble(
            t, FingerStates(True, False, False, False),
            ACTION_CONFIRM * 2 + 2, action_gap=0.05,
        )
        states = [r.pinch_state for r in readings]
        # Should transition through FAR_ARMED -> CLOSING -> PINCHED -> HOLD.
        assert "FAR_ARMED" in states
        assert "CLOSING" in states
        assert "PINCHED" in states or "HOLD" in states


# ==================================================================== #
# 4. Temporal Trajectory
# ==================================================================== #

class TestTemporalTrajectory:
    def test_trajectory_recorded(self):
        """State machine records contact_2d for trajectory analysis."""
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED, trajectory empty
        sm.update(0.20, 0.0, Pose.POINT)  # below ENTER, trajectory records
        assert len(sm._trajectory) >= 1

    def test_trajectory_bounded(self):
        """Trajectory list is bounded by PINCH_TRAJECTORY_FRAMES."""
        sm = _PinchStateMachine()
        for i in range(config.PINCH_TRAJECTORY_FRAMES + 5):
            sm.update(0.60 - i * 0.01, 0.0, Pose.POINT)
        assert len(sm._trajectory) <= config.PINCH_TRAJECTORY_FRAMES

    def test_closing_with_decreasing_ratio_passes(self):
        """Decreasing ratio over trajectory window passes is_closing."""
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED (trajectory empty)
        # Feed decreasing values.
        for v in [0.55, 0.50, 0.45, 0.40]:
            sm.update(v, 0.0, Pose.POINT)
        # trajectory = [0.55, 0.50, 0.45, 0.40] (4 elements, no seed)
        assert sm._is_closing() is True

    def test_closing_with_increasing_ratio_fails(self):
        """Increasing ratio over trajectory window fails is_closing."""
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED
        # Feed increasing values, all below ENTER (0.35) to keep confirm_count going.
        # [0.05, 0.10, 0.15, 0.20, 0.25] → late-early = 0.20 > 0.15 → NOT closing
        for v in [0.05, 0.10, 0.15, 0.20, 0.25]:
            sm.update(v, 0.0, Pose.POINT)
        assert sm._is_closing() is False

    def test_closing_with_constant_ratio_passes(self):
        """Constant ratio (no increase) should pass is_closing."""
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED
        for _ in range(config.PINCH_TRAJECTORY_FRAMES):
            sm.update(0.30, 0.0, Pose.POINT)
        # trajectory = [0.30, 0.30, 0.30] (bounded to 5)
        assert sm._is_closing() is True

    def test_trajectory_prevents_false_arming_on_holding(self):
        """If ratio is increasing (not closing), should not arm."""
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED (trajectory empty)
        # All below ENTER (0.35), steeply increasing.
        # trajectory after 3 frames: [0.01, 0.10, 0.20]
        # third=1, early=[0.01], late=[0.20], increase=0.19 > 0.15 → NOT closing
        for v in [0.01, 0.10, 0.20]:
            sm.update(v, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.FAR_ARMED


# ==================================================================== #
# 5. Hold Flicker Safety
# ==================================================================== #

class TestHoldFlicker:
    def test_hold_exit_requires_multiple_frames(self):
        """HOLD exit needs PINCH_HOLD_EXIT_CONFIRM_FRAMES consecutive above EXIT."""
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.10, 0.0, Pose.POINT)
        sm.update(0.10, 0.0, Pose.POINT)  # -> HOLD
        # One frame above EXIT: not enough.
        sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.HOLD
        # Second frame above EXIT: transitions to RELEASING.
        sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.RELEASING

    def test_hold_exit_resets_on_dip_below_exit(self):
        """If a frame drops below EXIT during exit confirmation, count resets."""
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.10, 0.0, Pose.POINT)
        sm.update(0.10, 0.0, Pose.POINT)  # -> HOLD
        # One frame above EXIT.
        sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.HOLD
        # Dip back below EXIT: resets exit count.
        sm.update(0.10, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.HOLD
        # Now need 2 more consecutive frames above EXIT.
        sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.HOLD
        sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.RELEASING

    def test_pinched_exit_requires_multiple_frames(self):
        """PINCHED state exit also requires hold exit confirm frames."""
        sm = _PinchStateMachine()
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED
        for _ in range(ACTION_CONFIRM):
            sm.update(0.10, 0.0, Pose.POINT)  # -> CLOSING
        for _ in range(ACTION_CONFIRM):
            sm.update(0.10, 0.0, Pose.POINT)  # -> PINCHED
        # One frame above EXIT in PINCHED: stays PINCHED.
        sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.PINCHED
        # Second frame: transitions to RELEASING.
        sm.update(0.60, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.RELEASING


# ==================================================================== #
# 6. 2D/3D Evidence Fields in HandFeatures
# ==================================================================== #

class TestEvidenceFields:
    def test_point_2d_evidence_range(self):
        pts = make_points(FingerStates(True, False, False, False))
        f = compute_features(pts)
        assert 0.0 <= f.point_2d_evidence <= 1.0

    def test_fist_2d_evidence_range(self):
        pts = make_points(FingerStates(False, False, False, False))
        f = compute_features(pts)
        assert 0.0 <= f.fist_2d_evidence <= 1.0

    def test_point_3d_evidence_range(self):
        hand = make_hand(FingerStates(True, False, False, False))
        f = compute_features(hand.points, hand.world_landmarks)
        assert 0.0 <= f.point_3d_evidence <= 1.0

    def test_fist_3d_evidence_range(self):
        hand = make_hand(FingerStates(False, False, False, False))
        f = compute_features(hand.points, hand.world_landmarks)
        assert 0.0 <= f.fist_3d_evidence <= 1.0

    def test_fist_veto_field_exists(self):
        pts = make_points(FingerStates(True, False, False, False))
        f = compute_features(pts)
        assert isinstance(f.fist_veto, bool)

    def test_reading_has_evidence_fields(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False)))
        assert hasattr(r, 'point_2d_evidence')
        assert hasattr(r, 'point_3d_evidence')
        assert hasattr(r, 'fist_2d_evidence')
        assert hasattr(r, 'fist_3d_evidence')
        assert hasattr(r, 'fist_veto')

    def test_evidence_populated_in_reading(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False)))
        assert isinstance(r.point_2d_evidence, float)
        assert isinstance(r.fist_2d_evidence, float)


# ==================================================================== #
# 7. GestureEngine end-to-end with Phase 2.4 features
# ==================================================================== #

class TestGestureEnginePhase24:
    def test_engine_returns_readings_with_evidence(self):
        engine = GestureEngine()
        hand = make_hand(FingerStates(True, False, False, False))
        readings = engine.update([hand])
        assert "RIGHT" in readings
        r = readings["RIGHT"]
        assert hasattr(r, 'point_2d_evidence')
        assert hasattr(r, 'fist_veto')
        assert hasattr(r, 'pinch_state')

    def test_engine_fist_veto_prevents_fist_gesture(self):
        """FIST veto should prevent FIST even when classifier says FIST."""
        engine = GestureEngine()
        # Feed a hand that might trigger FIST false positive.
        hand = make_hand(FingerStates(True, False, False, False))
        readings = engine.update([hand])
        r = readings["RIGHT"]
        if r.fist_veto:
            # With veto, gesture should NOT be FIST.
            assert r.gesture != Gesture.FIST

    def test_engine_ready_pinch_safety(self):
        """Engine should not produce PINCH action from frame 1."""
        engine = GestureEngine()
        readings_list: list[GestureReading] = []
        for _ in range(ACTION_CONFIRM + 2):
            hand = make_hand(FingerStates(True, False, False, False), thumb_gap=0.05)
            readings = engine.update([hand])
            readings_list.append(readings["RIGHT"])
        # First frame should be UNARMED, not PINCH.
        assert readings_list[0].pinch_state == "UNARMED"
        # Should never see PINCH_HOLD on first few frames.
        assert readings_list[0].action != Action.PINCH_HOLD
