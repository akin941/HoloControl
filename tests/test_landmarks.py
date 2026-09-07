"""Unit tests for landmark data types and pure coordinate helpers."""

import pytest

from holocontrol.vision.landmarks import (
    NUM_LANDMARKS,
    Hand,
    Point3D,
    clamp01,
    mirror_x,
    normalize_handedness,
)


def make_hand(handedness: str = "RIGHT", score: float = 0.9) -> Hand:
    points = tuple(Point3D(x=i / (NUM_LANDMARKS * 10), y=0.5, z=0.0) for i in range(NUM_LANDMARKS))
    return Hand(points=points, handedness=handedness, score=score)


class TestNormalizeHandedness:
    @pytest.mark.parametrize("raw", ["Left", "left", "LEFT", " LEFT "])
    def test_valid_labels(self, raw):
        assert normalize_handedness(raw) == "LEFT"

    def test_right(self):
        assert normalize_handedness("Right") == "RIGHT"

    @pytest.mark.parametrize("raw", [None, "", "unknown", "Ambiguous"])
    def test_invalid_returns_none(self, raw):
        assert normalize_handedness(raw) is None


class TestClamp01:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (-0.2, 0.0), (1.7, 1.0)],
    )
    def test_clamping(self, value, expected):
        assert clamp01(value) == expected


class TestMirrorX:
    def test_flips_x_only(self):
        points = (Point3D(0.2, 0.7, 0.1), Point3D(0.9, 0.1, 0.0))
        mirrored = mirror_x(points)
        assert mirrored[0] == Point3D(0.8, 0.7, 0.1)
        assert mirrored[1] == pytest.approx(Point3D(0.1, 0.1, 0.0))

    def test_involution(self):
        points = tuple(Point3D(x=i / 21, y=0.25, z=0.75) for i in range(NUM_LANDMARKS))
        twice = mirror_x(mirror_x(points))
        for a, b in zip(twice, points, strict=True):
            assert a.x == pytest.approx(b.x)
            assert (a.y, a.z) == (b.y, b.z)


class TestHandValidation:
    def test_wrong_landmark_count_rejected(self):
        with pytest.raises(ValueError):
            Hand(points=tuple(Point3D(0.0, 0.0, 0.0) for _ in range(20)), handedness="LEFT", score=0.9)

    def test_bad_handedness_rejected(self):
        with pytest.raises(ValueError):
            make_hand(handedness="MIDDLE")

    def test_score_out_of_range_rejected(self):
        with pytest.raises(ValueError):
            make_hand(score=1.5)
        with pytest.raises(ValueError):
            make_hand(score=-0.1)
