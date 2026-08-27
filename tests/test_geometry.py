"""Unit tests for pure gesture geometry (no camera required)."""

import math

import pytest

from holocontrol.gestures.geometry import (
    compute_features,
    dist,
    finger_extended,
    hand_scale,
    middle_pinch_ratio,
    pinch_ratio,
)
from holocontrol.vision.landmarks import (
    INDEX_FINGER_MCP,
    INDEX_FINGER_PIP,
    INDEX_FINGER_TIP,
    Point3D,
)
from tests.hand_factory import EXPECTED_SCALE, FingerStates, make_points


class TestDistance:
    def test_zero_distance(self):
        p = Point3D(0.3, 0.4, 0.0)
        assert dist(p, p) == 0.0

    def test_known_distance(self):
        a = Point3D(0.0, 0.0, 0.0)
        b = Point3D(3.0, 4.0, 0.0)
        assert dist(a, b) == 5.0

    def test_symmetric(self):
        a = Point3D(0.1, 0.2, 0.0)
        b = Point3D(0.7, 0.9, 0.0)
        assert dist(a, b) == dist(b, a)


class TestHandScale:
    def test_scale_is_wrist_to_middle_mcp(self):
        pts = make_points()
        expected = math.hypot(0.48 - 0.5, 0.50 - 0.90)
        assert hand_scale(pts) == expected

    def test_scale_independent_of_finger_pose(self):
        open_pts = make_points(FingerStates(True, True, True, True))
        fist_pts = make_points(FingerStates(False, False, False, False))
        assert hand_scale(open_pts) == hand_scale(fist_pts)

    def test_factory_expected_scale_matches(self):
        assert EXPECTED_SCALE == hand_scale(make_points())


class TestFingerExtension:
    def _extended(self, points):
        return finger_extended(
            points, INDEX_FINGER_MCP, INDEX_FINGER_PIP, INDEX_FINGER_TIP
        )

    def test_extended_index(self):
        assert self._extended(make_points(FingerStates(True, True, True, True)))

    def test_folded_index(self):
        assert not self._extended(make_points(FingerStates(False, True, True, True)))

    def test_rotation_invariance(self):
        """Rotating every landmark around the wrist must not change the
        extension verdict (the y-axis heuristic would break here)."""
        import random

        rng = random.Random(42)
        base = make_points(FingerStates(False, True, True, True))
        angle = rng.uniform(0, 2 * math.pi)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        wrist = base[0]

        def rotate(p):
            dx, dy = p.x - wrist.x, p.y - wrist.y
            return Point3D(wrist.x + dx * cos_a - dy * sin_a, wrist.y + dx * sin_a + dy * cos_a, p.z)

        rotated = tuple(rotate(p) for p in base)
        assert self._extended(rotated) == self._extended(base)


class TestPinchRatios:
    def test_pinch_ratio_equals_thumb_gap(self):
        pts = make_points(thumb_anchor="index", thumb_gap=0.12)
        assert pinch_ratio(pts) == pytest.approx(0.12, abs=1e-12)

    def test_middle_pinch_ratio_equals_thumb_gap(self):
        pts = make_points(thumb_anchor="middle", thumb_gap=0.35)
        assert middle_pinch_ratio(pts) == pytest.approx(0.35, abs=1e-12)

    def test_ratio_scales_with_camera_distance(self):
        """Doubling the apparent hand size must not change the ratio."""
        near = make_points(thumb_anchor="index", thumb_gap=0.2)
        scaled = tuple(Point3D(p.x * 2.0, p.y * 2.0, p.z) for p in near)
        assert pinch_ratio(scaled) == pinch_ratio(near)


class TestDegenerateScale:
    def test_collapsed_hand_gives_none(self):
        collapsed = tuple(Point3D(0.5, 0.5, 0.0) for _ in range(21))
        assert pinch_ratio(collapsed) is None
        assert middle_pinch_ratio(collapsed) is None


class TestComputeFeatures:
    def test_open_palm_features(self):
        f = compute_features(make_points(FingerStates(True, True, True, True)))
        assert (f.index_extended, f.middle_extended, f.ring_extended, f.pinky_extended) == (
            True,
            True,
            True,
            True,
        )
        assert not f.fist
        assert not f.middle_folded

    def test_fist_feature(self):
        f = compute_features(make_points(FingerStates(False, False, False, False)))
        assert f.fist
        assert f.middle_folded

    def test_point_features(self):
        f = compute_features(make_points(FingerStates(index=True, middle=False, ring=False, pinky=False)))
        assert f.index_extended and not f.middle_extended
        assert not f.fist
