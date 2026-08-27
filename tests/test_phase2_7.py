"""Phase 2.7 tests: FIST VETO REGRESSION FIX.

Brings back a real FIST across all camera orientations after the switch to
MediaPipe 0.10.21 -- the previous hard-boolean veto suppressed TRUE FISTS
because a single 2D feature (index being the longest curled finger) drove
POINT2D above threshold.

New behavior under test:
  * POINT2D requires MULTIPLE independent index signals (extension, lead,
    others-folded, chain straightness) plus a hard A/D gate; a curled but
    longest index or a foreshortened end-on projection can never reach the
    veto threshold.
  * FIST suppression is margin-gated: veto only when POINT2D is strong AND
    clearly dominates FIST2D (FIST_VETO_MIN_POINT_ADVANTAGE).
  * strong contradictory POINT2D + strong FIST3D -> UNKNOWN.
  * weak/moderate POINT2D (not dominant) + strong FIST -> FIST.
  * a true POINT with erroneous FIST3D is never reported as confident FIST.

No camera or network. Synthetic hands via hand_factory.
"""

from __future__ import annotations

import dataclasses

import pytest

from holocontrol import config
from holocontrol.gestures.detector import classify_pose, compute_gesture_scores
from holocontrol.gestures.geometry import _compute_fist_veto, compute_features
from holocontrol.gestures.state_machine import HandGestureTracker
from holocontrol.gestures.types import Gesture, HandFeatures, Pose
from holocontrol.vision.landmarks import (
    Hand,
    INDEX_FINGER_MCP,
    INDEX_FINGER_TIP,
    MIDDLE_FINGER_MCP,
    MIDDLE_FINGER_TIP,
    PINKY_MCP,
    Point3D,
    THUMB_TIP,
)
from tests.hand_factory import FingerStates, make_points, make_world_landmarks

CONFIRM = config.GESTURE_CONFIRM_FRAMES
VETO_THRESHOLD = config.FIST_VETO_POINT_2D_THRESHOLD
MIN_ADVANTAGE = config.FIST_VETO_MIN_POINT_ADVANTAGE


# -------------------------------------------------------------------- #
# Helpers
# -------------------------------------------------------------------- #

def project_world(
    world: tuple[Point3D, ...],
    *,
    sx: float = 2.2,
    sy: float = 2.2,
    cx: float = 0.5,
    cy: float = 0.80,
) -> tuple[Point3D, ...]:
    """Orthographically project world landmarks into image space."""
    return tuple(Point3D(cx + p.x * sx, cy + p.y * sy, 0.0) for p in world)


def feed_tracker(
    img: tuple[Point3D, ...],
    world: tuple[Point3D, ...] | None,
    n: int = CONFIRM + 3,
):
    """Feed n frames of one hand and return the last GestureReading."""
    t = HandGestureTracker()
    reading = None
    for _ in range(n):
        reading = t.update(
            Hand(points=img, handedness="RIGHT", score=0.98, world_landmarks=world)
        )
    return reading


def fist_world(rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    """True 3D FIST world landmarks (curl angles read all-curled)."""
    return make_world_landmarks(FingerStates(False, False, False, False), rotation=rotation)


def projected_fist(rotation: tuple[float, float, float]):
    """Image projection + world landmarks for a FIST at the given rotation."""
    world = fist_world(rotation)
    return project_world(world), world


def canonical_fist_img() -> tuple[Point3D, ...]:
    return make_points(FingerStates(False, False, False, False))


def with_thumb_over(img: tuple[Point3D, ...], target_idx: int) -> tuple[Point3D, ...]:
    """Place the thumb tip over a target fingertip (thumb-on-top fist)."""
    pts = list(img)
    base = pts[target_idx]
    pts[THUMB_TIP] = Point3D(base.x + 0.004, base.y - 0.004, 0.0)
    return tuple(pts)


def with_index_tip_y(y: float) -> tuple[Point3D, ...]:
    """Canonical POINT image with the index tip pulled to the given y."""
    pts = list(make_points(FingerStates(True, False, False, False)))
    tip = pts[INDEX_FINGER_TIP]
    pts[INDEX_FINGER_TIP] = Point3D(tip.x, y, 0.0)
    return tuple(pts)


def with_index_nudge(dy: float) -> tuple[Point3D, ...]:
    """Canonical FIST image with the index tip nudged outward by dy."""
    pts = list(canonical_fist_img())
    tip = pts[INDEX_FINGER_TIP]
    pts[INDEX_FINGER_TIP] = Point3D(tip.x, tip.y - dy, 0.0)
    return tuple(pts)


def compact_point_img() -> tuple[Point3D, ...]:
    """Strong, unambiguous POINT image (long straight index)."""
    return with_index_tip_y(0.40)


# -------------------------------------------------------------------- #
# 1. True FIST is never vetoed across orientations.
# -------------------------------------------------------------------- #

class TestTrueFistOrientations:
    @pytest.mark.parametrize(
        "label,rotation",
        [
            ("front", (0.0, 0.0, 0.0)),
            ("left", (0.0, 40.0, 0.0)),
            ("right", (0.0, -40.0, 0.0)),
            ("camera_facing", (70.0, 0.0, 0.0)),
            ("camera_facing_other", (-70.0, 0.0, 0.0)),
            ("roll", (0.0, 0.0, 60.0)),
        ],
    )
    def test_true_fist_no_veto_any_orientation(self, label, rotation):
        """True FIST must keep pose FIST with NO veto in every orientation."""
        img, world = projected_fist(rotation)
        features = compute_features(img, world)
        reading = feed_tracker(img, world)

        assert reading.pose == Pose.FIST
        assert reading.gesture == Gesture.FIST
        assert reading.fist_veto is False, f"orientation={label}: unexpected VETO"
        assert features.fist_veto is False, f"orientation={label}: features vetoed"
        assert features.point_2d_evidence < VETO_THRESHOLD

    def test_true_fist_thumb_over_index(self):
        """Thumb lying across the index must not veto a FIST."""
        img = with_thumb_over(canonical_fist_img(), INDEX_FINGER_TIP)
        world = fist_world()
        features = compute_features(img, world)
        reading = feed_tracker(img, world)
        assert features.fist_veto is False
        assert reading.fist_veto is False
        assert reading.pose == Pose.FIST

    def test_true_fist_thumb_over_middle(self):
        """Thumb lying across the middle finger must not veto a FIST."""
        img = with_thumb_over(canonical_fist_img(), MIDDLE_FINGER_TIP)
        world = fist_world()
        features = compute_features(img, world)
        reading = feed_tracker(img, world)
        assert features.fist_veto is False
        assert reading.fist_veto is False
        assert reading.pose == Pose.FIST

    def test_curled_longest_index_never_vetoes(self):
        """A bent-but-long index (tip nudged outward) never accumulates
        enough POINT2D on its own to veto a real FIST."""
        for dy in (0.0, 0.03, 0.05, 0.07):
            img = with_index_nudge(dy)
            world = fist_world()
            features = compute_features(img, world)
            reading = feed_tracker(img, world)
            assert features.point_2d_evidence < VETO_THRESHOLD, f"dy={dy}"
            assert features.fist_veto is False, f"dy={dy}"
            assert reading.pose == Pose.FIST, f"dy={dy}"


# -------------------------------------------------------------------- #
# 2. Weak / moderate POINT2D vs strong FIST
# -------------------------------------------------------------------- #

class TestWeakPointAdvantage:
    def test_weak_false_point2d_strong_fist_gives_fist(self):
        """Weak false POINT2D (single noisy 2D feature) + strong FIST -> FIST."""
        # Canonical FIST: point_2d is well below threshold / negative margin.
        img = canonical_fist_img()
        world = fist_world()
        features = compute_features(img, world)
        reading = feed_tracker(img, world)

        assert features.point_2d_evidence < VETO_THRESHOLD
        assert features.fist_veto is False
        assert reading.pose == Pose.FIST

    def test_moderate_point2d_strong_fist2d_and_fist3d_gives_fist(self):
        """Moderate POINT2D that does NOT dominate FIST2D + strong FIST
        (2D and 3D agree on FIST) -> FIST."""
        img = with_index_tip_y(0.475)  # index partly out, still not dominant
        world = fist_world()
        features = compute_features(img, world)
        reading = feed_tracker(img, world)

        # Moderate: composite above the raw threshold but NOT dominant.
        assert features.point_2d_evidence >= VETO_THRESHOLD
        assert features.point_2d_evidence - features.fist_2d_evidence < MIN_ADVANTAGE
        assert features.fist_2d_evidence > 0.5
        assert features.fist_score > 0.5
        # Margin gate must therefore keep the veto OFF.
        assert features.fist_veto is False
        assert reading.fist_veto is False
        assert reading.pose == Pose.FIST


# -------------------------------------------------------------------- #
# 3. Strong contradictions resolve to UNKNOWN, never confident FIST.
# -------------------------------------------------------------------- #

class TestStrongConflict:
    def test_strong_contradictory_point2d_and_fist3d_gives_unknown(self):
        """Strong POINT2D that dominates FIST2D + strong FIST3D -> UNKNOWN."""
        img = compact_point_img()
        world = fist_world()  # 3D curl angles claim a FIST
        features = compute_features(img, world)
        reading = feed_tracker(img, world)

        assert features.point_2d_evidence >= VETO_THRESHOLD
        assert features.point_2d_evidence - features.fist_2d_evidence >= MIN_ADVANTAGE
        assert features.fist_veto is True
        assert features.fist_veto_reason == "POINT_ADVANTAGE"
        assert reading.pose == Pose.UNKNOWN

    def test_irreconcilable_2d_3d_prefers_unknown(self):
        """Direct exercise of the irreconcilable conflict path in
        compute_pose_scores, independent of synthetic-geometry limits."""
        base = compute_features(make_points(FingerStates(True, False, False, False)))
        conflicting = dataclasses.replace(
            base,
            point_2d_evidence=0.75,
            fist_2d_evidence=0.2,
            point_3d_evidence=0.1,
            fist_3d_evidence=0.9,
            fist_veto=True,
            fist_veto_reason="POINT_ADVANTAGE",
            fist_veto_margin=0.55,
        )
        assert classify_pose(conflicting) == Pose.UNKNOWN
        assert compute_gesture_scores(conflicting)[Gesture.FIST] == 0.0

    def test_true_point_erroneous_fist3d_never_confident_fist(self):
        """A true, unambiguous POINT whose 3D claims FIST must resolve to
        POINT or UNKNOWN -- never to a confident FIST."""
        # Strong POINT2D image + FIST world (erroneous 3D) -> UNKNOWN.
        features = compute_features(compact_point_img(), fist_world())
        assert features.fist_veto is True
        pose = classify_pose(features)
        assert pose in (Pose.POINT, Pose.UNKNOWN)
        assert pose != Pose.FIST

        # Clear POINT with no conflicting 3D -> POINT.
        plain = compute_features(make_points(FingerStates(True, False, False, False)))
        assert classify_pose(plain) == Pose.POINT

    def test_strong_point_veto_suppresses_fist_in_engine(self):
        """End-to-end: veto active on a true POINT must leave the EMA and
        engine reading free of a confident FIST."""
        img = compact_point_img()
        world = fist_world()
        reading = feed_tracker(img, world, n=CONFIRM + 3)
        assert reading.fist_veto is True
        assert reading.pose != Pose.FIST
        assert reading.gesture != Gesture.FIST


# -------------------------------------------------------------------- #
# 4. Margin-boundary and new-field plumbing
# -------------------------------------------------------------------- #

class TestVetoBoundary:
    def test_suppression_toggles_exactly_at_margin(self):
        """Veto is a deterministic function of the POINT2D-FIST2D margin."""
        suppressed, reason, margin = _compute_fist_veto(0.6, 0.30, 0.1, 0.8)
        assert suppressed is True
        assert reason == "POINT_ADVANTAGE"
        assert margin == (0.6 - 0.30)

        suppressed, reason, margin = _compute_fist_veto(0.6, 0.3001, 0.1, 0.8)
        assert suppressed is False
        assert reason == "POINT2D_STRONG"
        assert margin < config.FIST_VETO_MIN_POINT_ADVANTAGE

    def test_below_threshold_no_veto_no_strong_label(self):
        suppressed, reason, margin = _compute_fist_veto(0.49, 0.1, 0.1, 0.8)
        assert suppressed is False
        assert reason == "NONE"

    def test_strong_but_no_advantage_is_not_suppressed(self):
        suppressed, reason, margin = _compute_fist_veto(0.55, 0.40, 0.1, 0.8)
        assert suppressed is False
        assert reason == "POINT2D_STRONG"

    def test_new_fields_flow_into_reading(self):
        """HandFeatures and GestureReading expose reason + margin, and the
        margin matches point_2d - fist_2d exactly."""
        img, world = projected_fist((0.0, 0.0, 0.0))
        features = compute_features(img, world)
        reading = feed_tracker(img, world)

        assert features.fist_veto_reason in {"NONE", "POINT2D_STRONG", "POINT_ADVANTAGE"}
        assert reading.fist_veto_reason == features.fist_veto_reason
        assert reading.fist_veto_margin == pytest.approx(
            features.point_2d_evidence - features.fist_2d_evidence, abs=1e-9
        )
        assert isinstance(reading.fist_veto_margin, float)