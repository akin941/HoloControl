"""Gesture state machine: hysteresis, debounce, and per-hand tracking.

Phase 2.4: Ready-pinch bug fix + temporal trajectory + hold flicker safety.

State machine (pinch action):
  UNARMED    - hand just appeared, must observe FAR first
  FAR_ARMED  - hand observed FAR, ready to detect closing
  CLOSING    - ratio below enter threshold, waiting for confirmation
  PINCHED    - contact confirmed, action emitted
  HOLD       - contact maintained
  RELEASING  - contact lost, waiting for confirmation to release

Key behaviors:
  - UNARMED: hand appears with ratio already below ENTER -> no PINCH.
    Must observe ratio above EXIT first, then transitions to FAR_ARMED.
  - Temporal trajectory: closing must show decreasing ratio, not just
    hovering near threshold.
  - Hold flicker safety: HOLD exit requires multiple consecutive frames
    above EXIT threshold before transitioning to RELEASING.
  - PINCH_RELEASE emitted once, then ACTION NONE.
"""

from __future__ import annotations

from holocontrol import config
from holocontrol.gestures.detector import (
    compute_gesture_scores,
)
from holocontrol.gestures.geometry import compute_features
from holocontrol.gestures.types import (
    Action,
    CalibrationProfile,
    Gesture,
    GestureReading,
    HandFeatures,
    Pose,
)
from holocontrol.vision.landmarks import Hand


class _PinchStateMachine:
    """Temporal PINCH action detector with ready-pinch safety.

    States:
      UNARMED    - hand just appeared, must observe FAR first
      FAR_ARMED  - hand observed FAR, ready to detect closing
      CLOSING    - ratio below enter, waiting for confirmation
      PINCHED    - contact confirmed, action emitted
      HOLD       - contact maintained
      RELEASING  - contact lost, waiting for confirmation to release

    Ready-pinch safety: if hand appears with ratio already below ENTER,
    the state machine stays UNARMED until ratio rises above EXIT.  This
    prevents false PINCH_HOLD when a hand enters the frame already pinched.

    Phase 2.5 contact fusion:
      A frame only counts toward PINCH when BOTH the calibrated global 2D
      contact (contact_2d < ENTER) AND the local fingertip gap agree.  A
      NEAR-but-not-touching hand has a large tip gap even if the global
      ratio dips low, so LOCAL + GLOBAL must agree before arming.
    """

    UNARMED = "UNARMED"
    FAR_ARMED = "FAR_ARMED"
    CLOSING = "CLOSING"
    PINCHED = "PINCHED"
    HOLD = "HOLD"
    RELEASING = "RELEASING"

    def __init__(self, profile: CalibrationProfile | None = None) -> None:
        self._profile = profile or CalibrationProfile()
        self._state = self.UNARMED
        self._confirm_count = 0
        self._blocked = False
        self._hold_exit_count = 0
        self._primed = False
        # Temporal trajectory: recent contact_2d values.
        self._trajectory: list[float] = []

    def set_primed(self, primed: bool) -> None:
        """Shorten the confirmation counts for an expected follow-up pinch."""
        self._primed = bool(primed)

    @property
    def state(self) -> str:
        return self._state

    @property
    def active(self) -> bool:
        return self._state in (self.PINCHED, self.HOLD)

    @property
    def armed(self) -> bool:
        return self._state in (self.FAR_ARMED, self.CLOSING)

    def _record_trajectory(self, contact_2d: float) -> None:
        """Record contact_2d for temporal trajectory analysis."""
        self._trajectory.append(contact_2d)
        max_traj = config.PINCH_TRAJECTORY_FRAMES
        if len(self._trajectory) > max_traj:
            self._trajectory = self._trajectory[-max_traj:]

    def _is_closing(self) -> bool:
        """Check if the temporal trajectory shows a closing trend.

        Returns True if the ratio has been generally decreasing over the
        trajectory window (not just hovering near threshold).
        """
        traj = self._trajectory
        if len(traj) < 3:
            return True  # Not enough data, allow.

        # Check if the overall trend is decreasing.
        # Compare first third average to last third average.
        n = len(traj)
        third = max(1, n // 3)
        early_avg = sum(traj[:third]) / third
        late_avg = sum(traj[-third:]) / third

        # Late should be lower (closing) or not much higher.
        increase = late_avg - early_avg
        return increase <= config.PINCH_TRAJECTORY_MAX_INCREASE

    def update(
        self,
        contact_2d: float,
        support_3d: float,
        pose: Pose,
        local_gap: float = 0.0,
    ) -> Action:
        """Advance the state machine and return the current action event.

        `local_gap` (Phase 2.5) normalizes the tip-tip spacing by distal
        phalanx length; both global contact_2d AND local_gap must agree
        below their enter thresholds for a frame to count toward arming.
        """
        self._blocked = pose in (Pose.FIST, Pose.TWO_FINGER)
        self._record_trajectory(contact_2d)

        profile = self._profile
        effective_enter = profile.contact_enter_2d
        if support_3d > 0.0:
            effective_enter = min(
                effective_enter + config.PINCH_3D_SUPPORT_BONUS,
                effective_enter * 1.5,
            )
        exit_threshold = profile.contact_exit_2d

        def contact_frame() -> bool:
            """Both global ratio AND local gap agree on genuine contact."""
            # Global contact with a large local gap is NEAR, not a pinch.
            return contact_2d < effective_enter and local_gap < profile.local_gap_enter

        confirm = config.PINCH_ACTION_CONFIRM_FRAMES
        if self._primed and config.PINCH_PRIMING_ENABLED:
            confirm = min(confirm, config.PINCH_PRIMED_CONFIRM_FRAMES)
        exit_confirm = config.PINCH_HOLD_EXIT_CONFIRM_FRAMES

        if self._state == self.UNARMED:
            # Must observe ratio above EXIT before arming is possible.
            if contact_2d > exit_threshold:
                self._state = self.FAR_ARMED
                self._confirm_count = 0
                self._trajectory = []  # Don't seed from UNARMED transition.
                return Action.NONE
            # Still below EXIT -> stay UNARMED.
            return Action.NONE

        if self._state == self.FAR_ARMED:
            if self._blocked:
                return Action.NONE
            if contact_frame():
                self._confirm_count += 1
                if self._confirm_count >= confirm:
                    # Check temporal trajectory before arming.
                    if self._is_closing():
                        self._state = self.CLOSING
                        self._confirm_count = 0
                        return Action.NONE
                    # Not closing -> stay FAR_ARMED, reset.
                    self._confirm_count = 0
            else:
                self._confirm_count = 0
            return Action.NONE

        if self._state == self.CLOSING:
            if contact_frame():
                self._confirm_count += 1
                if self._confirm_count >= confirm:
                    self._state = self.PINCHED
                    self._confirm_count = 0
                    self._hold_exit_count = 0
                    return Action.PINCH_START
            elif contact_2d > exit_threshold:
                self._state = self.FAR_ARMED
                self._confirm_count = 0
                return Action.NONE
            else:
                self._confirm_count = 0
            return Action.NONE

        if self._state == self.PINCHED:
            if contact_2d > exit_threshold:
                self._hold_exit_count += 1
                if self._hold_exit_count >= exit_confirm:
                    self._state = self.RELEASING
                    self._confirm_count = 0
                    self._hold_exit_count = 0
                    return Action.NONE
                return Action.NONE  # Not confirmed yet.
            self._hold_exit_count = 0
            self._state = self.HOLD
            return Action.PINCH_HOLD

        if self._state == self.HOLD:
            if contact_2d > exit_threshold:
                self._hold_exit_count += 1
                if self._hold_exit_count >= exit_confirm:
                    self._state = self.RELEASING
                    self._confirm_count = 0
                    self._hold_exit_count = 0
                    return Action.NONE  # Transition frame.
                return Action.PINCH_HOLD  # Not confirmed yet.
            self._hold_exit_count = 0
            return Action.PINCH_HOLD

        if self._state == self.RELEASING:
            if contact_frame():
                self._state = self.HOLD
                self._confirm_count = 0
                self._hold_exit_count = 0
                return Action.PINCH_HOLD
            self._confirm_count += 1
            if self._confirm_count >= confirm:
                self._state = self.FAR_ARMED
                self._confirm_count = 0
                self._trajectory = [contact_2d]
                return Action.PINCH_RELEASE
            return Action.NONE

        # Should not reach here.
        self._state = self.UNARMED
        self._confirm_count = 0
        return Action.NONE

    def reset(self) -> None:
        self._state = self.UNARMED
        self._confirm_count = 0
        self._blocked = False
        self._hold_exit_count = 0
        self._primed = False
        self._trajectory = []


def resolve_simultaneous_pinch_owner(index_contact_2d: float, middle_contact_2d: float) -> str:
    """Tie-break for the rare frame where both pinch channels cross their
    ENTER threshold at once (T19).

    The thumb cannot genuinely touch both the index and middle fingertip at
    the same time, so a simultaneous crossing means one reading is wrong.
    The channel reporting the smaller (closer-to-contact) normalized
    distance is trusted; the other is discarded for this frame.
    """
    return "middle" if middle_contact_2d < index_contact_2d else "index"


class HandGestureTracker:
    """Full per-hand pipeline: features -> pose EMA + pinch action -> reading."""

    def __init__(self, profile: CalibrationProfile | None = None) -> None:
        self._profile = profile or CalibrationProfile()
        self._pinch_sm = _PinchStateMachine(profile=profile)
        # T19: the middle-pinch (right click) channel only exists when the
        # profile has its own calibration. Reusing the index thresholds
        # would open context menus at random on a differently-proportioned
        # finger, so the channel simply does not run without them.
        self._middle_calibrated = (
            profile is not None
            and profile.middle_contact_enter_2d is not None
            and profile.middle_contact_exit_2d is not None
        )
        self._middle_pinch_sm: _PinchStateMachine | None = None
        if self._middle_calibrated:
            assert profile is not None
            middle_profile = CalibrationProfile(
                contact_enter_2d=profile.middle_contact_enter_2d,  # type: ignore[arg-type]
                contact_exit_2d=profile.middle_contact_exit_2d,  # type: ignore[arg-type]
                local_gap_enter=(
                    profile.middle_local_gap_enter
                    if profile.middle_local_gap_enter is not None
                    else config.PINCH_LOCAL_GAP_ENTER_DEFAULT
                ),
            )
            self._middle_pinch_sm = _PinchStateMachine(profile=middle_profile)
        # Which channel currently owns the interaction ("index" | "middle" |
        # None). While one owns, the other channel is held at UNARMED so the
        # thumb cannot be read as touching both fingertips at once.
        self._pinch_owner: str | None = None
        self._smoothed: dict[Gesture, float] = {g: 0.0 for g in Gesture}
        self._has_history = False
        self._frames_since_appear = 0
        self._last_pinch_action = Action.NONE
        self._hold_count = 0

    def set_primed(self, primed: bool) -> None:
        # Priming (T10) applies to the index channel only: there is no
        # double right-click, so the middle channel always uses the
        # conservative confirmation count.
        self._pinch_sm.set_primed(primed)

    def _update_pinch_channels(self, features: HandFeatures, pose: Pose) -> tuple[Action, Action]:
        """Advance both pinch channels with mutual exclusion (T19).

        While one channel owns the interaction the other is reset to
        UNARMED every frame instead of being advanced, so it must observe a
        fresh FAR reading before it can arm again -- exactly the "forced
        back to its unarmed state" behavior the tie-break relies on.
        """
        run_index = self._pinch_owner in (None, "index")
        run_middle = self._middle_pinch_sm is not None and self._pinch_owner in (None, "middle")

        if run_index:
            index_action = self._pinch_sm.update(
                contact_2d=features.pinch_contact_2d,
                support_3d=features.pinch_support_3d,
                pose=pose,
                local_gap=features.thumb_index_local_gap,
            )
        else:
            self._pinch_sm.reset()
            index_action = Action.NONE

        if run_middle:
            assert self._middle_pinch_sm is not None
            middle_action = self._middle_pinch_sm.update(
                contact_2d=features.middle_pinch_contact_2d,
                support_3d=features.middle_pinch_support_3d,
                pose=pose,
                local_gap=features.thumb_middle_local_gap,
            )
        elif self._middle_pinch_sm is not None:
            self._middle_pinch_sm.reset()
            middle_action = Action.NONE
        else:
            middle_action = Action.NONE

        # Simultaneous crossing: both reached PINCH_START on the very same
        # frame (only possible when neither owned yet). Keep the one with
        # the closer contact distance; force the other back to UNARMED and
        # discard its START so it never reaches the OS.
        if index_action == Action.PINCH_START and middle_action == Action.PINCH_START:
            winner = resolve_simultaneous_pinch_owner(
                features.pinch_contact_2d, features.middle_pinch_contact_2d
            )
            if winner == "middle":
                self._pinch_sm.reset()
                index_action = Action.NONE
                self._pinch_owner = "middle"
            else:
                assert self._middle_pinch_sm is not None
                self._middle_pinch_sm.reset()
                middle_action = Action.NONE
                self._pinch_owner = "index"
        elif index_action == Action.PINCH_START:
            self._pinch_owner = "index"
        elif middle_action == Action.PINCH_START:
            self._pinch_owner = "middle"

        if index_action == Action.PINCH_RELEASE and self._pinch_owner == "index":
            self._pinch_owner = None
        if middle_action == Action.PINCH_RELEASE and self._pinch_owner == "middle":
            self._pinch_owner = None

        return index_action, middle_action

    def update(self, hand: Hand | None) -> GestureReading:
        if hand is None:
            return self._reset_and_report_none()

        features = compute_features(hand.points, hand.world_landmarks)

        # --- Pose pipeline: EMA-smoothed scores ---
        alpha = config.EMA_ALPHA
        new_scores = compute_gesture_scores(features)
        if not self._has_history:
            self._smoothed = dict(new_scores)
            self._has_history = True
        else:
            for gesture in new_scores:
                self._smoothed[gesture] = (
                    alpha * new_scores[gesture]
                    + (1 - alpha) * self._smoothed.get(gesture, 0.0)
                )

        self._frames_since_appear += 1
        pose = self._classify_pose_from_smoothed(features)

        # --- Action pipeline: PINCH state machines (index=left, middle=right) ---
        action, middle_action = self._update_pinch_channels(features, pose)

        # Track PINCH_HOLD continuity for the action field.
        if action == Action.PINCH_HOLD:
            self._hold_count += 1
        else:
            self._hold_count = 0

        # --- Build combined legacy Gesture ---
        gesture = self._combine_gesture(pose, action, middle_action)

        return GestureReading(
            gesture=gesture,
            raw_gesture=gesture,
            pose=pose,
            action=action,
            middle_action=middle_action,
            pinch_ratio=features.pinch_ratio,
            middle_pinch_ratio=features.middle_pinch_ratio,
            index_extended=features.index_extended,
            middle_extended=features.middle_extended,
            ring_extended=features.ring_extended,
            pinky_extended=features.pinky_extended,
            pinch_2d=features.pinch_2d,
            pinch_3d=features.pinch_3d,
            middle_pinch_2d=features.middle_pinch_2d,
            middle_pinch_3d=features.middle_pinch_3d,
            thumb_index_dist=features.thumb_index_dist,
            thumb_middle_dist=features.thumb_middle_dist,
            thumb_ring_dist=features.thumb_ring_dist,
            thumb_pinky_dist=features.thumb_pinky_dist,
            point_score=features.point_score,
            fist_score=features.fist_score,
            pinch_score=0.0,
            middle_pinch_score=0.0,
            two_finger_score=features.two_finger_score,
            open_palm_score=features.open_palm_score,
            index_curl=features.index_curl,
            middle_curl=features.middle_curl,
            ring_curl=features.ring_curl,
            pinky_curl=features.pinky_curl,
            pinch_contact_2d=features.pinch_contact_2d,
            pinch_support_3d=features.pinch_support_3d,
            pinch_state=self._pinch_sm.state,
            middle_pinch_contact_2d=features.middle_pinch_contact_2d,
            middle_pinch_support_3d=features.middle_pinch_support_3d,
            middle_pinch_state=(
                self._middle_pinch_sm.state if self._middle_pinch_sm is not None else ""
            ),
            thumb_middle_local_gap=features.thumb_middle_local_gap,
            point_2d_evidence=features.point_2d_evidence,
            point_3d_evidence=features.point_3d_evidence,
            fist_2d_evidence=features.fist_2d_evidence,
            fist_3d_evidence=features.fist_3d_evidence,
            fist_veto=features.fist_veto,
            fist_veto_reason=features.fist_veto_reason,
            fist_veto_margin=features.fist_veto_margin,
            thumb_index_local_gap=features.thumb_index_local_gap,
        )

    def _classify_pose_from_smoothed(self, features: HandFeatures) -> Pose:
        """Select pose from EMA-smoothed scores with winner margin check."""
        if self._frames_since_appear < config.GESTURE_CONFIRM_FRAMES:
            return Pose.UNKNOWN

        # Apply veto to FIST score in EMA smoothing.
        fist_score = self._smoothed.get(Gesture.FIST, 0.0)
        if features.fist_veto:
            fist_score = 0.0

        candidates = {
            Pose.FIST: fist_score,
            Pose.TWO_FINGER: self._smoothed.get(Gesture.TWO_FINGER, 0.0),
            Pose.POINT: self._smoothed.get(Gesture.POINT, 0.0),
            Pose.OPEN_PALM: self._smoothed.get(Gesture.OPEN_PALM, 0.0),
        }
        sorted_scores = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)

        winner_pose, winner_score = sorted_scores[0]
        second_score = sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0
        margin = winner_score - second_score

        min_score = (
            self._profile.min_pose_score
            if self._profile.min_pose_score is not None
            else config.MIN_GESTURE_SCORE
        )
        min_margin = (
            self._profile.pose_min_margin
            if self._profile.pose_min_margin is not None
            else config.POSE_MIN_MARGIN
        )
        if winner_score < min_score:
            return Pose.UNKNOWN
        if margin < min_margin:
            return Pose.UNKNOWN
        return winner_pose

    def _combine_gesture(self, pose: Pose, action: Action, middle_action: Action = Action.NONE) -> Gesture:
        """Combine pose and action into legacy Gesture enum.

        Precedence MIDDLE_PINCH > PINCH > pose, matching
        ``detector.resolve_gesture``; mutual exclusion upstream already
        guarantees action and middle_action are never both active.
        """
        if middle_action in (Action.PINCH_START, Action.PINCH_HOLD):
            return Gesture.MIDDLE_PINCH
        if action == Action.PINCH_START:
            return Gesture.PINCH
        if action == Action.PINCH_HOLD:
            return Gesture.PINCH
        if action == Action.PINCH_RELEASE:
            return Gesture.NONE
        return Gesture(pose.value)

    def reset(self) -> None:
        self._pinch_sm.reset()
        if self._middle_pinch_sm is not None:
            self._middle_pinch_sm.reset()
        self._pinch_owner = None
        self._smoothed = {g: 0.0 for g in Gesture}
        self._has_history = False
        self._frames_since_appear = 0
        self._last_pinch_action = Action.NONE
        self._hold_count = 0

    def _reset_and_report_none(self) -> GestureReading:
        self.reset()
        return GestureReading(
            gesture=Gesture.NONE,
            raw_gesture=Gesture.NONE,
            pose=Pose.NONE,
            action=Action.NONE,
            middle_action=Action.NONE,
            pinch_ratio=None,
            middle_pinch_ratio=None,
            pinch_state=self._pinch_sm.state,
            middle_pinch_state=(
                self._middle_pinch_sm.state if self._middle_pinch_sm is not None else ""
            ),
        )


class GestureEngine:
    """Evaluates every detected hand independently.

    Accepts an optional calibrated profile so ENTER/EXIT/local-gap
    thresholds come from real calibration data at runtime.
    """

    def __init__(self, profile: CalibrationProfile | None = None) -> None:
        self._profile = profile
        self._trackers: dict[str, HandGestureTracker] = {}
        self._primed = False

    def set_primed(self, primed: bool) -> None:
        """Prime every tracked hand for an expected follow-up pinch."""
        self._primed = bool(primed)
        for tracker in self._trackers.values():
            tracker.set_primed(self._primed)

    def update(self, hands: list[Hand]) -> dict[str, GestureReading]:
        readings: dict[str, GestureReading] = {}
        present = {hand.handedness for hand in hands}
        for hand in hands:
            tracker = self._trackers.setdefault(
                hand.handedness, HandGestureTracker(profile=self._profile)
            )
            tracker.set_primed(self._primed)
            readings[hand.handedness] = tracker.update(hand)
        for label, tracker in self._trackers.items():
            if label not in present:
                readings[label] = tracker.update(None)
        return readings
