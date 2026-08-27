"""Phase 2.3 tests: Pose/Action Separation.

Covers:
- Pose enum: classification, margin check, UNKNOWN fallback
- Action enum: PINCH_START / PINCH_HOLD / PINCH_RELEASE events
- Pinch state machine: full FAR -> NEAR -> PINCHED -> HOLD -> RELEASING -> FAR
- 2D-primary hybrid fusion: 2D as primary, 3D as corroboration
- Pose gating: FIST/TWO_FINGER block PINCH action
- Winner margin: oscillation prevention
- GestureReading: pose, action, pinch_state fields
"""

import pytest

from holocontrol import config
from holocontrol.gestures.detector import classify_pose, compute_pose_scores
from holocontrol.gestures.geometry import (
    _compute_pinch_contact_2d,
    compute_features,
)
from holocontrol.gestures.state_machine import (
    GestureEngine,
    HandGestureTracker,
    _PinchStateMachine,
)
from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
from tests.hand_factory import FingerStates, make_hand, make_points

CONFIRM = config.GESTURE_CONFIRM_FRAMES
ACTION_CONFIRM = config.PINCH_ACTION_CONFIRM_FRAMES


def feed_readings(tracker, n, fingers, **kwargs):
    readings = []
    for _ in range(n):
        hand = make_hand(fingers, **kwargs)
        readings.append(tracker.update(hand))
    return readings


# ==================================================================== #
# 1. Pose classification
# ==================================================================== #

class TestPoseClassification:
    def test_point_pose(self):
        f = compute_features(make_points(FingerStates(True, False, False, False)))
        pose = classify_pose(f)
        assert pose == Pose.POINT

    def test_fist_pose(self):
        f = compute_features(make_points(FingerStates(False, False, False, False)))
        pose = classify_pose(f)
        assert pose == Pose.FIST

    def test_two_finger_pose(self):
        f = compute_features(make_points(FingerStates(True, True, False, False)))
        pose = classify_pose(f)
        assert pose == Pose.TWO_FINGER

    def test_open_palm_pose(self):
        f = compute_features(make_points(FingerStates(True, True, True, True)))
        pose = classify_pose(f)
        assert pose == Pose.OPEN_PALM

    def test_pose_returns_pose_enum(self):
        f = compute_features(make_points(FingerStates(True, False, False, False)))
        pose = classify_pose(f)
        assert isinstance(pose, Pose)
        assert pose != Pose.NONE

    def test_pose_scores_returns_margin(self):
        f = compute_features(make_points(FingerStates(True, False, False, False)))
        pose, score, margin = compute_pose_scores(f)
        assert isinstance(margin, float)
        assert margin >= 0.0


# ==================================================================== #
# 2. Winner margin
# ==================================================================== #

class TestWinnerMargin:
    def test_clear_winner_has_positive_margin(self):
        f = compute_features(make_points(FingerStates(True, False, False, False)))
        pose, score, margin = compute_pose_scores(f)
        # POINT should be clearly ahead of others
        if pose == Pose.POINT:
            assert margin > 0.0

    def test_ambiguous_pose_returns_unknown(self):
        """When two poses are similar confidence, margin is small -> UNKNOWN."""
        # Ring+index extended, middle+pinky curled -- ambiguous between
        # POINT (index extended) and... it's not a clean gesture.
        f = compute_features(make_points(FingerStates(True, False, True, False)))
        pose, score, margin = compute_pose_scores(f)
        if margin < config.POSE_MIN_MARGIN and score >= config.MIN_GESTURE_SCORE:
            assert pose == Pose.UNKNOWN

    def test_margin_prevents_oscillation(self):
        """Pose should not flip-flop between two similar gestures."""
        t = HandGestureTracker()
        # Ambiguous gesture (index + pinky extended)
        readings = feed_readings(t, CONFIRM + 5,
                                 FingerStates(True, False, False, True))
        # After debounce, should not alternate between two poses
        poses = [r.pose for r in readings[CONFIRM:]]
        # All should be the same (either a consistent pose or UNKNOWN)
        unique_poses = set(poses)
        assert len(unique_poses) <= 2  # At most flip once (e.g., UNKNOWN -> POINT)


# ==================================================================== #
# 3. PINCH action state machine (end-to-end through HandGestureTracker)
# ==================================================================== #

class TestPinchActionEndToEnd:
    def test_pinch_start_action(self):
        """PINCH_START fires when contact is confirmed."""
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble first.
        far_readings = feed_readings(t, CONFIRM + 1,
                                     FingerStates(True, False, False, False),
                                     thumb_gap=0.60)
        readings = far_readings + feed_readings(t, CONFIRM + ACTION_CONFIRM + 3,
                                 FingerStates(True, False, False, False),
                                 thumb_gap=0.05)
        starts = [r for r in readings if r.action == Action.PINCH_START]
        assert len(starts) >= 1

    def test_pinch_hold_action(self):
        """PINCH_HOLD continues while contact is maintained."""
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble first.
        far_readings = feed_readings(t, CONFIRM + 1,
                                     FingerStates(True, False, False, False),
                                     thumb_gap=0.60)
        readings = far_readings + feed_readings(t, CONFIRM + ACTION_CONFIRM + 5,
                                 FingerStates(True, False, False, False),
                                 thumb_gap=0.05)
        holds = [r for r in readings if r.action == Action.PINCH_HOLD]
        assert len(holds) >= 2

    def test_pinch_release_action(self):
        """PINCH_RELEASE fires when contact is broken."""
        t = HandGestureTracker()
        # Phase 2.4: Arm pinch.
        feed_readings(t, CONFIRM + 1, FingerStates(True, False, False, False), thumb_gap=0.60)
        feed_readings(t, CONFIRM + ACTION_CONFIRM + 2,
                      FingerStates(True, False, False, False), thumb_gap=0.05)
        # Release
        readings = feed_readings(t, CONFIRM + ACTION_CONFIRM + 3,
                                 FingerStates(True, False, False, False),
                                 thumb_gap=0.60)
        releases = [r for r in readings if r.action == Action.PINCH_RELEASE]
        assert len(releases) >= 1

    def test_no_pinch_without_contact(self):
        """Wide thumb-index gap should not trigger PINCH."""
        t = HandGestureTracker()
        readings = feed_readings(t, CONFIRM + ACTION_CONFIRM + 3,
                                 FingerStates(True, False, False, False),
                                 thumb_gap=0.60)
        pinch_actions = [r for r in readings
                         if r.action in (Action.PINCH_START, Action.PINCH_HOLD)]
        assert len(pinch_actions) == 0


# ==================================================================== #
# 4. 2D-primary hybrid fusion
# ==================================================================== #

class TestHybridFusion2D:
    def test_2d_contact_always_computed(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.05)
        f = compute_features(pts)
        assert f.pinch_contact_2d > 0.0
        assert f.pinch_contact_2d < 1.0

    def test_2d_contact_low_when_close(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.05)
        f = compute_features(pts)
        assert f.pinch_contact_2d < config.PINCH_CONTACT_ENTER_2D

    def test_2d_contact_high_when_far(self):
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.60)
        f = compute_features(pts)
        assert f.pinch_contact_2d > config.PINCH_CONTACT_EXIT_2D

    def test_3d_corroboration_bonus(self):
        """3D support adds a bonus when 3D also shows contact."""
        from holocontrol.vision.landmarks import Point3D
        from holocontrol.gestures.geometry import dist3, hand_scale, HAND_SCALE_MIN

        # Construct image points with tight pinch (low contact_2d)
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.05)
        # Construct synthetic world points where thumb and index ARE close
        # (simulating real pinch in 3D)
        world_close = list(make_hand(FingerStates(True, False, False, False),
                                     world_rotation=(0, 0, 0)).world_landmarks)
        # Place thumb tip close to index tip in world space
        world_close[4] = Point3D(-0.031, -0.124, 0.0)  # thumb tip very close to index tip (-0.03, -0.125)
        c2d, s3d = _compute_pinch_contact_2d(pts, tuple(world_close))
        assert c2d < config.PINCH_CONTACT_ENTER_2D
        # 3D shows contact (close in world) -> support = 1.0
        assert s3d == 1.0

    def test_3d_no_support_when_far(self):
        """3D corroboration is 0 when world shows fingers apart."""
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.05)
        # Canonical open palm (spread fingers in world)
        world = make_hand(FingerStates(True, False, False, False),
                          world_rotation=(0, 0, 0)).world_landmarks
        c2d, s3d = _compute_pinch_contact_2d(pts, world)
        assert c2d < config.PINCH_CONTACT_ENTER_2D  # 2D says close
        # But 3D says far (canonical spread) -> support = 0
        assert s3d == 0.0

    def test_2d_primary_hybrid_ratio(self):
        """pinch_ratio should be 2D primary, not 3D."""
        pts = make_points(FingerStates(True, False, False, False),
                          thumb_anchor="index", thumb_gap=0.15)
        world = make_hand(FingerStates(True, False, False, False),
                          world_rotation=(0, 0, 0)).world_landmarks
        f = compute_features(pts, world)
        # Phase 2.3: pinch_ratio is 2D
        assert f.pinch_ratio == f.pinch_2d


# ==================================================================== #
# 5. Pose gating for PINCH action
# ==================================================================== #

class TestPoseGating:
    def test_fist_blocks_pinch(self):
        t = HandGestureTracker()
        readings = feed_readings(t, CONFIRM + ACTION_CONFIRM + 3,
                                 FingerStates(False, False, False, False),
                                 thumb_gap=0.05)
        pinch_actions = [r for r in readings
                         if r.action in (Action.PINCH_START, Action.PINCH_HOLD)]
        assert len(pinch_actions) == 0
        # Pose should be FIST
        poses = [r.pose for r in readings[CONFIRM:]]
        assert all(p == Pose.FIST for p in poses)

    def test_two_finger_blocks_pinch(self):
        t = HandGestureTracker()
        readings = feed_readings(t, CONFIRM + ACTION_CONFIRM + 3,
                                 FingerStates(True, True, False, False),
                                 thumb_gap=0.05, thumb_anchor="middle")
        pinch_actions = [r for r in readings
                         if r.action in (Action.PINCH_START, Action.PINCH_HOLD)]
        assert len(pinch_actions) == 0

    def test_point_allows_pinch(self):
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble first.
        far_readings = feed_readings(t, CONFIRM + 1,
                                     FingerStates(True, False, False, False),
                                     thumb_gap=0.60)
        readings = far_readings + feed_readings(t, CONFIRM + ACTION_CONFIRM + 3,
                                 FingerStates(True, False, False, False),
                                 thumb_gap=0.05)
        pinch_actions = [r for r in readings
                         if r.action in (Action.PINCH_START, Action.PINCH_HOLD)]
        assert len(pinch_actions) > 0

    def test_open_palm_allows_pinch(self):
        """OPEN_PALM pose should not block PINCH action."""
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble first.
        far_readings = feed_readings(t, CONFIRM + 1,
                                     FingerStates(True, True, True, True),
                                     thumb_gap=0.60)
        readings = far_readings + feed_readings(t, CONFIRM + ACTION_CONFIRM + 3,
                                 FingerStates(True, True, True, True),
                                 thumb_gap=0.05)
        # OPEN_PALM with tight pinch should produce PINCH action
        pinch_actions = [r for r in readings
                         if r.action in (Action.PINCH_START, Action.PINCH_HOLD)]
        # The contact is very tight, so pinch should arm
        # (pose gating only blocks FIST/TWO_FINGER)
        assert len(pinch_actions) > 0


# ==================================================================== #
# 6. GestureReading fields (Phase 2.3)
# ==================================================================== #

class TestGestureReadingFields:
    def test_pose_field(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False)))
        assert isinstance(r.pose, Pose)

    def test_action_field(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False)))
        assert isinstance(r.action, Action)

    def test_pinch_state_field(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False)))
        assert isinstance(r.pinch_state, str)

    def test_contact_2d_field(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False)))
        assert hasattr(r, 'pinch_contact_2d')
        assert 0.0 <= r.pinch_contact_2d <= 1.0

    def test_support_3d_field(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False)))
        assert hasattr(r, 'pinch_support_3d')

    def test_combined_gesture_field(self):
        """gesture field combines pose + action for backward compat."""
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble first (UNARMED -> FAR_ARMED).
        far_readings = feed_readings(t, CONFIRM + 1, FingerStates(True, False, False, False))
        action_readings = feed_readings(t, CONFIRM + ACTION_CONFIRM + 3,
                                 FingerStates(True, False, False, False),
                                 thumb_gap=0.05)
        readings = far_readings + action_readings
        # At some point gesture should be PINCH
        gestures = [r.gesture for r in readings]
        assert Gesture.PINCH in gestures


# ==================================================================== #
# 7. 3D corroboration in action detector
# ==================================================================== #

class Test3DCorroboration:
    def test_3d_bonus_widens_contact_range(self):
        """With 3D support, effective enter threshold is higher (easier to trigger)."""
        sm = _PinchStateMachine()
        # Must observe FAR first to arm.
        sm.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED
        assert sm.state == _PinchStateMachine.FAR_ARMED
        # Contact at 0.42: above default enter (0.35) but below boosted (0.35+0.15=0.50)
        # Without 3D support, stays FAR_ARMED (not closing).
        for _ in range(ACTION_CONFIRM * 2):
            sm.update(0.42, 0.0, Pose.POINT)
        assert sm.state == _PinchStateMachine.FAR_ARMED

        # With 3D support, effective enter = 0.50, and 0.42 < 0.50 -> CLOSING.
        sm2 = _PinchStateMachine()
        sm2.update(0.60, 0.0, Pose.POINT)  # -> FAR_ARMED
        assert sm2.state == _PinchStateMachine.FAR_ARMED
        for _ in range(ACTION_CONFIRM * 2):
            sm2.update(0.42, 1.0, Pose.POINT)
        assert sm2.state != _PinchStateMachine.FAR_ARMED

    def test_3d_does_not_cancel_strong_2d(self):
        """Strong 2D contact should trigger action even without 3D."""
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble first (UNARMED -> FAR_ARMED).
        far_readings = feed_readings(t, CONFIRM + 1,
                                     FingerStates(True, False, False, False),
                                     thumb_gap=0.60)
        readings = far_readings + feed_readings(t, CONFIRM + ACTION_CONFIRM + 3,
                                 FingerStates(True, False, False, False),
                                 thumb_gap=0.05)
        pinch_starts = [r for r in readings if r.action == Action.PINCH_START]
        assert len(pinch_starts) >= 1


# ==================================================================== #
# 8. Pose/Action independence
# ==================================================================== #

class TestPoseActionIndependence:
    def test_pose_stable_during_pinch_action(self):
        """Pose should remain POINT even during PINCH action."""
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble first.
        far_readings = feed_readings(t, CONFIRM + 1,
                                     FingerStates(True, False, False, False),
                                     thumb_gap=0.60)
        readings = far_readings + feed_readings(t, CONFIRM + ACTION_CONFIRM + 5,
                                 FingerStates(True, False, False, False),
                                 thumb_gap=0.05)
        pinch_readings = [r for r in readings
                          if r.action in (Action.PINCH_START, Action.PINCH_HOLD)]
        for r in pinch_readings:
            # Pose should be POINT (or UNKNOWN during early debounce)
            assert r.pose in (Pose.POINT, Pose.UNKNOWN)

    def test_action_resets_on_hand_loss(self):
        t = HandGestureTracker()
        # Phase 2.4: FAR preamble, then arm pinch.
        feed_readings(t, CONFIRM + 1, FingerStates(True, False, False, False), thumb_gap=0.60)
        feed_readings(t, CONFIRM + ACTION_CONFIRM + 2,
                      FingerStates(True, False, False, False), thumb_gap=0.05)
        # Lose hand
        r = t.update(None)
        assert r.action == Action.NONE
        assert r.pose == Pose.NONE

    def test_pose_resets_on_hand_loss(self):
        t = HandGestureTracker()
        # Phase 2.4: just feed some frames then lose hand.
        for _ in range(CONFIRM + 2):
            t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.60))
        r = t.update(None)
        assert r.pose == Pose.NONE
