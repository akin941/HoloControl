"""Pose classification rules.

Phase 2.4: 2D evidence veto and conflict resolution.
Phase 2.7: margin-gated veto (POINT_ADVANTAGE) with config thresholds.

  - classify_pose() returns a Pose enum.
  - When 2D strongly contradicts 3D FIST, veto the FIST score (margin-gated).
  - When 2D and 3D are irreconcilable, prefer UNKNOWN.
  - Winner margin check prevents oscillation.

Classification pipeline:
  1. Compute all pose scores (from HandFeatures).
  2. Apply 2D veto: if POINT2D is strong AND clearly dominates FIST2D,
     penalize FIST.
  3. Rank by score, check winner margin.
  4. If 2D/3D irreconcilable -> UNKNOWN.
"""

from __future__ import annotations

from holocontrol import config
from holocontrol.gestures.types import Gesture, HandFeatures, Pose


def classify_pose(features: HandFeatures) -> Pose:
    """Score-based pose classification with 2D veto.

    Returns the winning Pose (or UNKNOWN if confidence is too low,
    margin too small, or 2D/3D irreconcilable).
    """
    pose, _, _ = compute_pose_scores(features)
    return pose


def compute_pose_scores(
    features: HandFeatures,
) -> tuple[Pose, float, float]:
    """Score-based pose classification with 2D veto.

    Returns (winner_pose, winner_score, margin) where
    margin = winner_score - second_score.
    """
    # Apply 2D veto to FIST score.
    fist_score = features.fist_score
    if features.fist_veto:
        # Margin-gated suppression: 2D image strongly and unambiguously
        # shows an extended index (POINT_ADVANTAGE), so 3D-claimed FIST is
        # not trusted and the FIST score is fully suppressed.
        fist_score = 0.0

    # Also check for 2D/3D irreconcilable conflict.
    # If 2D says POINT strongly but 3D says FIST strongly, prefer UNKNOWN.
    if (features.point_2d_evidence >= config.CONFLICT_POINT_2D_THRESHOLD
            and features.fist_3d_evidence >= config.CONFLICT_FIST_3D_THRESHOLD
            and features.point_3d_evidence < config.CONFLICT_POINT_3D_THRESHOLD
            and features.fist_2d_evidence < config.CONFLICT_FIST_2D_THRESHOLD):
        return Pose.UNKNOWN, 0.0, 0.0

    scores = {
        Pose.FIST: fist_score,
        Pose.TWO_FINGER: features.two_finger_score,
        Pose.POINT: features.point_score,
        Pose.OPEN_PALM: features.open_palm_score,
    }
    sorted_scores = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    winner_pose, winner_score = sorted_scores[0]
    second_score = sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0
    margin = winner_score - second_score

    if winner_score < config.MIN_GESTURE_SCORE:
        return Pose.UNKNOWN, winner_score, margin
    if margin < config.POSE_MIN_MARGIN:
        return Pose.UNKNOWN, winner_score, margin
    return winner_pose, winner_score, margin


def compute_gesture_scores(features: HandFeatures) -> dict[Gesture, float]:
    """Return all gesture scores for EMA smoothing in the state machine."""
    # Apply veto to FIST score for EMA smoothing too.
    fist_score = features.fist_score
    if features.fist_veto:
        fist_score = 0.0
    return {
        Gesture.FIST: fist_score,
        Gesture.TWO_FINGER: features.two_finger_score,
        Gesture.POINT: features.point_score,
        Gesture.OPEN_PALM: features.open_palm_score,
        Gesture.PINCH: features.pinch_score,
        Gesture.MIDDLE_PINCH: features.middle_pinch_score,
    }


def resolve_gesture(
    middle_pinch_active: bool,
    pinch_active: bool,
    pose: Gesture,
) -> Gesture:
    """Apply precedence: MIDDLE_PINCH > PINCH > pose.

    Retained for backward compatibility with existing tests.
    """
    if middle_pinch_active:
        return Gesture.MIDDLE_PINCH
    if pinch_active:
        return Gesture.PINCH
    return pose
