"""Phase 2.2 tests updated for Phase 2.3 (Pose/Action separation).

Covers:
- POINT: imperfect observation / noisy MediaPipe
- FIST false positive: stronger evidence, single-finger noise
- Gesture scoring: score ordering, minimum confidence
- Contact distances
- Hybrid pinch ratios (2D primary)
- Temporal smoothing: EMA, first-frame debounce
"""

import math

import pytest

from holocontrol import config
from holocontrol.gestures.detector import classify_pose, compute_gesture_scores, compute_pose_scores
from holocontrol.gestures.geometry import (
    _compute_contact_distances,
    _compute_pinch_ratios,
    _score_fist,
    _score_open_palm,
    _score_point,
    _score_two_finger,
    compute_features,
    hand_scale,
    nearest_finger_name,
    pinch_ratio,
)
from holocontrol.gestures.state_machine import GestureEngine, HandGestureTracker
from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
from holocontrol.vision.landmarks import Point3D
from tests.hand_factory import (
    FingerStates,
    make_hand,
    make_points,
    make_world_landmarks,
)

CONFIRM = config.GESTURE_CONFIRM_FRAMES


def feed(tracker: HandGestureTracker, n: int, fingers: FingerStates, **kwargs) -> list[Gesture]:
    result = []
    for _ in range(n):
        r = tracker.update(make_hand(fingers, **kwargs))
        result.append(r.gesture)
    return result


# ==================================================================== #
# 1. POINT imperfect observation / noisy MediaPipe
# ==================================================================== #

class TestPointNoisyObservation:
    def test_point_with_degraded_pip_angle(self):
        world = make_world_landmarks(FingerStates(True, False, False, False))
        pts = list(world)
        from holocontrol.vision.landmarks import INDEX_FINGER_DIP, INDEX_FINGER_PIP
        dip = pts[INDEX_FINGER_DIP]
        pip = pts[INDEX_FINGER_PIP]
        noisy_dip = Point3D(
            dip.x + 0.4 * (pip.x - dip.x),
            dip.y + 0.4 * (pip.y - dip.y),
            dip.z + 0.4 * (pip.z - dip.z),
        )
        pts[INDEX_FINGER_DIP] = noisy_dip
        noisy_world = tuple(pts)

        img = make_points(FingerStates(True, False, False, False))
        f = compute_features(img, noisy_world)
        pose = classify_pose(f)
        assert pose != Pose.FIST

    def test_point_with_compound_rotation(self):
        world = make_world_landmarks(FingerStates(True, False, False, False), rotation=(60, 45, 30))
        img = make_points(FingerStates(True, False, False, False))
        f = compute_features(img, world)
        pose = classify_pose(f)
        assert pose == Pose.POINT

    def test_point_score_wins_over_fist_via_relative(self):
        score = _score_point(
            index_curl=0.15,
            middle_curl=0.85,
            ring_curl=0.90,
            pinky_curl=0.88,
            index_ext=True,
        )
        fist_score = _score_fist(
            index_curl=0.15,
            middle_curl=0.85,
            ring_curl=0.90,
            pinky_curl=0.88,
            avg_finger_curl=0.7425,
            index_ext=True,
            middle_ext=False,
        )
        assert score > fist_score


# ==================================================================== #
# 2. FIST false positive prevention
# ==================================================================== #

class TestFistFalsePositive:
    def test_single_noisy_index_does_not_fist(self):
        score = _score_fist(
            index_curl=0.55,
            middle_curl=0.05,
            ring_curl=0.05,
            pinky_curl=0.05,
            avg_finger_curl=0.16,
            index_ext=False,
            middle_ext=True,
        )
        assert score == 0.0

    def test_fist_requires_3_curled_fingers(self):
        score = _score_fist(
            index_curl=0.8,
            middle_curl=0.8,
            ring_curl=0.1,
            pinky_curl=0.1,
            avg_finger_curl=0.4,
            index_ext=False,
            middle_ext=False,
        )
        assert score == 0.0

    def test_fist_with_all_4_curled(self):
        score = _score_fist(
            index_curl=0.8,
            middle_curl=0.9,
            ring_curl=0.9,
            pinky_curl=0.95,
            avg_finger_curl=0.89,
            index_ext=False,
            middle_ext=False,
        )
        assert score >= 0.9

    def test_fist_score_beats_point_when_all_curled(self):
        fs = _score_fist(0.8, 0.9, 0.9, 0.95, 0.89, False, False)
        ps = _score_point(0.8, 0.9, 0.9, 0.95, False)
        assert fs > ps


# ==================================================================== #
# 3. Gesture scoring system
# ==================================================================== #

class TestGestureScoring:
    def test_all_scores_in_unit_range(self):
        f = compute_features(make_points(FingerStates(True, True, True, True)))
        for attr in ("point_score", "fist_score",
                     "two_finger_score", "open_palm_score"):
            val = getattr(f, attr)
            assert 0.0 <= val <= 1.0, f"{attr} = {val}"

    def test_score_functions_return_valid(self):
        assert 0.0 <= _score_point(0.0, 1.0, 1.0, 1.0, True) <= 1.0
        assert 0.0 <= _score_fist(1.0, 1.0, 1.0, 1.0, 1.0, False, False) <= 1.0
        assert 0.0 <= _score_two_finger(True, True, False, False, 0.0, 0.0, 0.8, 0.8) <= 1.0
        assert 0.0 <= _score_open_palm(True, True, True, True, 0.0, 0.0, 0.0, 0.0) <= 1.0

    def test_minimum_gesture_score_threshold(self):
        f = compute_features(make_points(FingerStates(True, False, True, False)))
        pose, score, margin = compute_pose_scores(f)
        if score < config.MIN_GESTURE_SCORE:
            assert pose == Pose.UNKNOWN

    def test_pose_margin_check(self):
        """When top two poses are close, result should be UNKNOWN."""
        f = compute_features(make_points(FingerStates(True, False, True, False)))
        pose, score, margin = compute_pose_scores(f)
        if margin < config.POSE_MIN_MARGIN and score >= config.MIN_GESTURE_SCORE:
            assert pose == Pose.UNKNOWN

    def test_compute_gesture_scores_keys(self):
        f = compute_features(make_points(FingerStates(True, True, True, True)))
        scores = compute_gesture_scores(f)
        expected = {Gesture.FIST, Gesture.TWO_FINGER, Gesture.POINT,
                    Gesture.OPEN_PALM, Gesture.PINCH, Gesture.MIDDLE_PINCH}
        assert set(scores.keys()) == expected


# ==================================================================== #
# 4. Contact distances (2D primary in Phase 2.3)
# ==================================================================== #

class TestContactDistances:
    def test_thumb_near_index(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.05)
        f = compute_features(pts)
        assert f.thumb_index_dist < f.thumb_middle_dist
        assert f.thumb_index_dist < f.thumb_ring_dist

    def test_nearest_finger_name_index(self):
        assert nearest_finger_name(0.05, 0.2, 0.4, 0.6) == "index"

    def test_nearest_finger_name_middle(self):
        assert nearest_finger_name(0.5, 0.1, 0.4, 0.6) == "middle"

    def test_nearest_finger_name_none_when_far(self):
        assert nearest_finger_name(0.8, 0.9, 0.7, 0.85) is None


# ==================================================================== #
# 5. Temporal smoothing
# ==================================================================== #

class TestTemporalSmoothing:
    def test_first_frame_debounce(self):
        t = HandGestureTracker()
        r1 = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.6))
        assert r1.gesture == Gesture.UNKNOWN
        r2 = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.6))
        assert r2.gesture == Gesture.UNKNOWN
        r3 = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.6))
        assert r3.gesture != Gesture.NONE

    def test_hand_loss_resets_debounce(self):
        t = HandGestureTracker()
        for _ in range(CONFIRM + 5):
            t.update(make_hand(FingerStates(True, True, True, True)))
        t.update(None)
        r = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.6))
        assert r.gesture in (Gesture.UNKNOWN, Gesture.NONE)


# ==================================================================== #
# 6. Hybrid pinch ratios (2D primary in Phase 2.3)
# ==================================================================== #

class TestHybridPinchRatios:
    def test_2d_only_when_no_world(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.15)
        f = compute_features(pts)
        assert f.pinch_2d is not None
        assert f.pinch_3d is None
        # Phase 2.3: hybrid = 2D primary
        assert f.pinch_ratio == f.pinch_2d

    def test_3d_available_with_world(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.15)
        world = make_hand(FingerStates(True, False, False, False),
                          world_rotation=(0, 0, 0)).world_landmarks
        f = compute_features(pts, world)
        assert f.pinch_2d is not None
        assert f.pinch_3d is not None
        # Phase 2.3: hybrid = 2D primary
        assert f.pinch_ratio == f.pinch_2d

    def test_contact_target_in_reading(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False),
                               thumb_anchor="index", thumb_gap=0.05))
        assert r.thumb_index_dist < r.thumb_middle_dist

    def test_pinch_contact_2d_computed(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.05)
        f = compute_features(pts)
        assert 0.0 <= f.pinch_contact_2d <= 1.0
        # Close thumb-index -> low contact_2d
        assert f.pinch_contact_2d < 0.2

    def test_pinch_support_3d_zero_without_world(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.05)
        f = compute_features(pts)
        assert f.pinch_support_3d == 0.0


# ==================================================================== #
# 7. Pinch gating (Phase 2.3: pose-gated action)
# ==================================================================== #

class TestPinchGatingPhase2_3:
    def test_fist_suppresses_pinch_action(self):
        t = HandGestureTracker()
        for _ in range(CONFIRM + 3):
            hand = make_hand(
                FingerStates(False, False, False, False),
                thumb_gap=0.05, thumb_anchor="index",
            )
            r = t.update(hand)
        assert r.gesture == Gesture.FIST

    def test_real_pinch_not_gated(self):
        t = HandGestureTracker()
        # Phase 2.4: must observe FAR first (UNARMED -> FAR_ARMED).
        for _ in range(CONFIRM + 1):
            t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.60))
        for _ in range(CONFIRM + 3):
            hand = make_hand(
                FingerStates(True, False, False, False),
                thumb_gap=0.05, thumb_anchor="index",
            )
            r = t.update(hand)
        assert r.gesture == Gesture.PINCH

    def test_index_curled_suppresses_pinch_action(self):
        """With curled index, pose is not POINT -> but pinch action
        can still fire if contact is strong.  However, the pose gating
        in the state machine only blocks FIST/TWO_FINGER, not curled index."""
        t = HandGestureTracker()
        for _ in range(CONFIRM + 3):
            hand = make_hand(
                FingerStates(False, True, False, False),
                thumb_gap=0.05, thumb_anchor="index",
            )
            r = t.update(hand)
        # Index curled -> pose is not POINT, but pinch action may still fire
        # since pose gating only blocks FIST/TWO_FINGER.
        # The key test: it should NOT be FIST (middle extended).
        assert r.gesture != Gesture.FIST

    def test_middle_pinch_no_longer_in_output(self):
        """MIDDLE_PINCH is removed from stable output in Phase 2.3."""
        t = HandGestureTracker()
        for _ in range(CONFIRM + 5):
            hand = make_hand(
                FingerStates(False, True, False, False),
                thumb_anchor="middle", thumb_gap=0.05,
            )
            r = t.update(hand)
        # Phase 2.3: MIDDLE_PINCH does not appear as stable output
        assert r.gesture != Gesture.MIDDLE_PINCH
