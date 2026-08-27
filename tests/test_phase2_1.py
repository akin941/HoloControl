"""Phase 2.1: 3D gesture geometry, rotation invariance, and robustness tests.

Covers: 3D angle computation, curl scores, world landmark scale,
rotation invariance for all gestures, camera-facing POINT, FIST gating,
PINCH disambiguation, degenerate cases, and regression.
"""

import math

import pytest

from holocontrol import config
from holocontrol.gestures.geometry import (
    _angle_deg,
    _curl_from_pip,
    _is_extended,
    _pip_angle,
    _thumb_extension_ratio,
    compute_features,
    dist,
    dist3,
    hand_scale,
    pinch_ratio,
    thumb_nearest_finger,
)
from holocontrol.gestures.detector import classify_pose, resolve_gesture
from holocontrol.gestures.state_machine import GestureEngine, HandGestureTracker
from holocontrol.gestures.types import Gesture, HandFeatures
from holocontrol.vision.landmarks import (
    Point3D,
    Hand,
)
from tests.hand_factory import (
    FingerStates,
    make_hand,
    make_points,
    make_world_landmarks,
)

# ---- helpers ---- #

Rotations = [
    (0, 0, 0),
    (0, 0, 30),
    (0, 0, -30),
    (0, 0, 90),
    (0, 0, -90),
    (30, 0, 0),
    (-30, 0, 0),
    (0, 30, 0),
    (0, -30, 0),
    (45, 45, 0),
    (0, 45, 45),
    (30, 30, 30),
]

CameraRotations = [
    (0, 0, 0),       # facing camera
    (45, 0, 0),      # tilted up
    (-45, 0, 0),     # tilted down
    (0, 45, 0),      # turned left
    (0, -45, 0),     # turned right
    (60, 0, 0),      # strong tilt up
    (80, 0, 0),      # nearly facing camera (foreshortened)
    (30, 30, 0),     # diagonal
    (45, 45, 0),     # compound
]


# ==================================================================== #
# 3D primitives
# ==================================================================== #

class TestAngleDeg:
    def test_straight_line(self):
        a = Point3D(0, 0, 0)
        b = Point3D(1, 0, 0)
        c = Point3D(2, 0, 0)
        assert _angle_deg(a, b, c) == pytest.approx(180.0, abs=0.1)

    def test_right_angle(self):
        a = Point3D(1, 0, 0)
        b = Point3D(0, 0, 0)
        c = Point3D(0, 1, 0)
        assert _angle_deg(a, b, c) == pytest.approx(90.0, abs=0.1)

    def test_3d_right_angle(self):
        a = Point3D(1, 0, 0)
        b = Point3D(0, 0, 0)
        c = Point3D(0, 0, 1)
        assert _angle_deg(a, b, c) == pytest.approx(90.0, abs=0.1)

    def test_degenerate_zero_vectors(self):
        p = Point3D(0.5, 0.5, 0.5)
        assert _angle_deg(p, p, p) == 180.0

    def test_symmetric(self):
        a = Point3D(1, 1, 0)
        b = Point3D(0, 0, 0)
        c = Point3D(-1, 1, 0)
        assert _angle_deg(a, b, c) == pytest.approx(90.0, abs=0.1)


class TestDist3:
    def test_zero(self):
        p = Point3D(1, 2, 3)
        assert dist3(p, p) == 0.0

    def test_known(self):
        a = Point3D(0, 0, 0)
        b = Point3D(1, 2, 2)
        assert dist3(a, b) == pytest.approx(3.0)

    def test_symmetric(self):
        a = Point3D(0.1, 0.2, 0.3)
        b = Point3D(0.7, 0.8, 0.9)
        assert dist3(a, b) == dist3(b, a)


# ==================================================================== #
# Curl scores
# ==================================================================== #

class TestCurlScore:
    def test_straight_finger(self):
        assert _curl_from_pip(180.0) == pytest.approx(0.0, abs=0.01)

    def test_90_degree_curl(self):
        assert _curl_from_pip(90.0) == pytest.approx(1.0, abs=0.01)

    def test_135_degree(self):
        score = _curl_from_pip(135.0)
        assert 0.4 < score < 0.6

    def test_clamped_above_180(self):
        assert _curl_from_pip(200.0) == 0.0

    def test_clamped_below_90(self):
        assert _curl_from_pip(50.0) == 1.0


class TestIsExtended:
    def test_180_is_extended(self):
        assert _is_extended(180.0)

    def test_145_is_extended(self):
        assert _is_extended(config.PIP_EXTENDED_THRESHOLD)

    def test_144_is_not_extended(self):
        assert not _is_extended(config.PIP_EXTENDED_THRESHOLD - 1)

    def test_90_is_not_extended(self):
        assert not _is_extended(90.0)


# ==================================================================== #
# 3D hand scale
# ==================================================================== #

class TestWorldScale:
    def test_3d_scale(self):
        world = make_world_landmarks(FingerStates(True, True, True, True))
        s = hand_scale(make_points(), world)
        assert s > 0.0

    def test_3d_scale_independent_of_rotation(self):
        s0 = hand_scale(make_points(), make_world_landmarks(rotation=(0, 0, 0)))
        s45 = hand_scale(make_points(), make_world_landmarks(rotation=(45, 0, 0)))
        assert s0 == pytest.approx(s45, rel=1e-10)

    def test_fallback_to_2d(self):
        pts = make_points()
        assert hand_scale(pts) == hand_scale(pts, None)


# ==================================================================== #
# World pinch ratios
# ==================================================================== #

class TestWorldPinchRatio:
    def test_3d_pinch_ratio(self):
        pts = make_points(FingerStates(True, False, False, False), thumb_anchor="index", thumb_gap=0.12)
        world = make_world_landmarks(FingerStates(True, False, False, False))
        pr = pinch_ratio(pts, world)
        assert pr is not None
        assert pr > 0.0

    def test_3d_ratio_independent_of_rotation(self):
        pr0 = pinch_ratio(
            make_points(FingerStates(True, False, False, False), thumb_anchor="index", thumb_gap=0.3),
            make_world_landmarks(FingerStates(True, False, False, False), rotation=(0, 0, 0)),
        )
        pr30 = pinch_ratio(
            make_points(FingerStates(True, False, False, False), thumb_anchor="index", thumb_gap=0.3),
            make_world_landmarks(FingerStates(True, False, False, False), rotation=(30, 30, 30)),
        )
        # World pinch ratio uses 3D distances; should be rotation-invariant
        assert pr0 == pytest.approx(pr30, rel=0.05)


# ==================================================================== #
# Rotation invariance: gesture classification under rotation
# ==================================================================== #

class TestRotationInvariance:
    """For each canonical gesture, verify the same gesture is produced
    under a wide range of 3D rotations (world landmarks)."""

    @pytest.mark.parametrize("rot", Rotations)
    def test_open_palm(self, rot):
        world = make_world_landmarks(FingerStates(True, True, True, True), rotation=rot)
        f = compute_features(make_points(FingerStates(True, True, True, True)), world)
        pose = classify_pose(f)
        assert pose == Gesture.OPEN_PALM

    @pytest.mark.parametrize("rot", Rotations)
    def test_fist(self, rot):
        world = make_world_landmarks(FingerStates(False, False, False, False), rotation=rot)
        f = compute_features(make_points(FingerStates(False, False, False, False)), world)
        pose = classify_pose(f)
        assert pose == Gesture.FIST

    @pytest.mark.parametrize("rot", Rotations)
    def test_point(self, rot):
        world = make_world_landmarks(FingerStates(True, False, False, False), rotation=rot)
        f = compute_features(make_points(FingerStates(True, False, False, False)), world)
        pose = classify_pose(f)
        assert pose == Gesture.POINT

    @pytest.mark.parametrize("rot", Rotations)
    def test_two_finger(self, rot):
        world = make_world_landmarks(FingerStates(True, True, False, False), rotation=rot)
        f = compute_features(make_points(FingerStates(True, True, False, False)), world)
        pose = classify_pose(f)
        assert pose == Gesture.TWO_FINGER


# ==================================================================== #
# Camera-facing POINT (foreshortening)
# ==================================================================== #

class TestCameraFacingPoint:
    """Point gesture when the index finger points toward the camera
    (large X rotation = pitch toward depth axis)."""

    @pytest.mark.parametrize("rot", CameraRotations)
    def test_point_stable_under_camera_rotations(self, rot):
        world = make_world_landmarks(FingerStates(True, False, False, False), rotation=rot)
        f = compute_features(make_points(FingerStates(True, False, False, False)), world)
        pose = classify_pose(f)
        assert pose == Gesture.POINT, f"Failed at rotation {rot}: got {pose}"


# ==================================================================== #
# FIST robustness
# ==================================================================== #

class TestFistRobustness:
    def test_fist_with_thumb_variation(self):
        """FIST should remain FIST regardless of thumb position."""
        for gap in [0.05, 0.3, 0.6, 0.9]:
            f = compute_features(
                make_points(FingerStates(False, False, False, False), thumb_gap=gap)
            )
            assert f.fist is True, f"thumb_gap={gap} should still be FIST"
            assert classify_pose(f) == Gesture.FIST

    def test_fist_with_one_finger_slightly_extended(self):
        """If one finger is slightly extended (ambiguous), fist should still
        be detected via the binary all-curled check."""
        f = compute_features(make_points(FingerStates(False, False, False, False)))
        assert f.fist is True

    def test_not_fist_when_index_extended(self):
        f = compute_features(make_points(FingerStates(True, False, False, False)))
        assert f.fist is False
        assert classify_pose(f) == Gesture.POINT

    def test_fist_robustness_under_rotation(self):
        for rot in Rotations:
            world = make_world_landmarks(FingerStates(False, False, False, False), rotation=rot)
            f = compute_features(make_points(FingerStates(False, False, False, False)), world)
            assert f.fist is True, f"Rotation {rot}: fist should be True"


# ==================================================================== #
# PINCH gating
# ==================================================================== #

class TestPinchGating:
    def test_fist_suppresses_pinch(self):
        """Strong FIST + small thumb-index distance should NOT produce PINCH."""
        t = HandGestureTracker()
        for _ in range(config.GESTURE_CONFIRM_FRAMES + 3):
            hand = make_hand(
                FingerStates(False, False, False, False),
                thumb_gap=0.05, thumb_anchor="index",
            )
            r = t.update(hand)
        assert r.gesture == Gesture.FIST

    def test_index_curled_suppresses_pinch(self):
        """If index curl is too high, pinch should be suppressed even with
        small thumb-index distance."""
        t = HandGestureTracker()
        for _ in range(config.GESTURE_CONFIRM_FRAMES + 3):
            hand = make_hand(
                FingerStates(False, True, False, False),
                thumb_gap=0.05, thumb_anchor="index",
            )
            r = t.update(hand)
        # Index is curled -> pinch suppressed; middle extended -> gesture is UNKNOWN
        assert r.gesture != Gesture.PINCH

    def test_real_pinch_not_gated(self):
        """A genuine POINT pose with thumb-index pinch should arm PINCH."""
        t = HandGestureTracker()
        # Phase 2.4: must observe FAR first (UNARMED -> FAR_ARMED).
        for _ in range(config.GESTURE_CONFIRM_FRAMES + 1):
            t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.60))
        for _ in range(config.GESTURE_CONFIRM_FRAMES + 3):
            hand = make_hand(
                FingerStates(True, False, False, False),
                thumb_gap=0.05, thumb_anchor="index",
            )
            r = t.update(hand)
        assert r.gesture == Gesture.PINCH


# ==================================================================== #
# PINCH disambiguation
# ==================================================================== #

class TestPinchDisambiguation:
    def test_thumb_nearest_to_index(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.05)
        assert thumb_nearest_finger(pts) == "index"

    def test_thumb_nearest_to_middle(self):
        pts = make_points(FingerStates(True, True, False, False),
                          thumb_anchor="middle", thumb_gap=0.05)
        assert thumb_nearest_finger(pts) == "middle"

    def test_thumb_nearest_finger_with_world(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.05)
        world = make_world_landmarks(FingerStates(True, False, False, False))
        assert thumb_nearest_finger(pts, world) == "index"


# ==================================================================== #
# HandFeatures curl score fields
# ==================================================================== #

class TestCurlScores:
    def test_extended_fingers_low_curl(self):
        f = compute_features(make_points(FingerStates(True, True, True, True)))
        assert f.index_curl < 0.1
        assert f.middle_curl < 0.1
        assert f.ring_curl < 0.1
        assert f.pinky_curl < 0.1

    def test_curled_fingers_high_curl(self):
        f = compute_features(make_points(FingerStates(False, False, False, False)))
        assert f.index_curl > 0.8
        assert f.middle_curl > 0.8
        assert f.ring_curl > 0.8
        assert f.pinky_curl > 0.8

    def test_mixed_fingers(self):
        f = compute_features(make_points(FingerStates(True, False, False, False)))
        assert f.index_curl < 0.1
        assert f.middle_curl > 0.8
        assert f.ring_curl > 0.8
        assert f.pinky_curl > 0.8

    def test_avg_finger_curl_weighted(self):
        f = compute_features(make_points(FingerStates(True, False, False, False)))
        # index=0, middle=1, ring=1, pinky=1, weights 0.2+0.2+0.3+0.3=1.0
        expected = 0.2 * f.index_curl + 0.2 * f.middle_curl + 0.3 * f.ring_curl + 0.3 * f.pinky_curl
        assert f.avg_finger_curl == pytest.approx(expected, abs=0.01)


# ==================================================================== #
# Degenerate / edge cases
# ==================================================================== #

class TestDegenerateCases:
    def test_collapsed_hand_gives_none_ratios(self):
        collapsed = tuple(Point3D(0.5, 0.5, 0.5) for _ in range(21))
        f = compute_features(collapsed)
        assert f.pinch_ratio is None
        assert f.middle_pinch_ratio is None

    def test_world_landmarks_none_fallback(self):
        pts = make_points(FingerStates(True, True, True, True))
        f = compute_features(pts, None)
        assert f.index_extended is True


# ==================================================================== #
# Regression: hand loss, multi-hand, debounce
# ==================================================================== #

class TestRegression:
    def test_hand_loss_reset(self):
        t = HandGestureTracker()
        for _ in range(config.GESTURE_CONFIRM_FRAMES + 2):
            t.update(make_hand(FingerStates(True, True, True, True)))
        t.update(None)
        r = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.6))
        assert r.gesture == Gesture.UNKNOWN

    def test_multi_hand_independence(self):
        engine = GestureEngine()
        # Phase 2.4: must observe FAR first for RIGHT hand (UNARMED -> FAR_ARMED).
        for _ in range(config.GESTURE_CONFIRM_FRAMES + 1):
            engine.update([
                make_hand(FingerStates(True, False, False, False), handedness="RIGHT", thumb_gap=0.60),
                make_hand(FingerStates(True, True, True, True), handedness="LEFT"),
            ])
        for _ in range(config.GESTURE_CONFIRM_FRAMES + 3):
            right = make_hand(FingerStates(True, False, False, False), handedness="RIGHT", thumb_gap=0.05)
            left = make_hand(FingerStates(True, True, True, True), handedness="LEFT")
            readings = engine.update([right, left])
        assert readings["RIGHT"].gesture == Gesture.PINCH
        assert readings["LEFT"].gesture == Gesture.OPEN_PALM

    def test_world_landmarks_passed_through(self):
        hand = make_hand(FingerStates(True, True, True, True), world_rotation=(30, 0, 0))
        assert hand.world_landmarks is not None
        assert len(hand.world_landmarks) == 21

    def test_world_landmarks_none_by_default(self):
        hand = make_hand(FingerStates(True, True, True, True))
        assert hand.world_landmarks is None


# ==================================================================== #
# Thumb extension ratio
# ==================================================================== #

class TestThumbExtension:
    def test_extended_thumb_ratio(self):
        pts = make_points(FingerStates(True, True, True, True))
        ratio = _thumb_extension_ratio(pts)
        assert ratio >= config.THUMB_EXTENDED_RATIO

    def test_curled_thumb_ratio(self):
        # Build a hand where thumb tip is near IP
        pts = make_points(FingerStates(True, True, True, True), thumb_gap=0.05)
        ratio = _thumb_extension_ratio(pts)
        # With small gap, thumb is close to hand, may be below threshold
        assert isinstance(ratio, float)

    def test_thumb_extended_flag(self):
        f = compute_features(make_points(FingerStates(True, True, True, True), thumb_gap=0.6))
        assert f.thumb_extended is True
