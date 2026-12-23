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

from collections import deque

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
from holocontrol.vision.landmarks import Hand, Point3D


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

    Frame counts are per channel (docs/analysis/INTERACTION_MODEL.md):
    ``arm_frames`` contact frames arm CLOSING, ``confirm_frames`` more emit
    PINCH_START; ``exit_frames`` not-held frames enter RELEASING and
    ``release_frames`` more emit PINCH_RELEASE. The defaults are the
    conservative counts the middle and ring channels keep. The index channel
    is built with faster ``click_*`` release counts, which apply until the
    caller reports the held pinch has become a drag (``set_dragging``).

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

    def __init__(
        self,
        profile: CalibrationProfile | None = None,
        *,
        arm_frames: int = config.PINCH_ACTION_CONFIRM_FRAMES,
        confirm_frames: int = config.PINCH_ACTION_CONFIRM_FRAMES,
        exit_frames: int = config.PINCH_HOLD_EXIT_CONFIRM_FRAMES,
        release_frames: int = config.PINCH_ACTION_CONFIRM_FRAMES,
        click_exit_frames: int | None = None,
        click_release_frames: int | None = None,
        strict_onset: bool = False,
    ) -> None:
        for name, value in (
            ("arm_frames", arm_frames),
            ("confirm_frames", confirm_frames),
            ("exit_frames", exit_frames),
            ("release_frames", release_frames),
            ("click_exit_frames", click_exit_frames),
            ("click_release_frames", click_release_frames),
        ):
            if value is not None and value < 1:
                raise ValueError(f"{name} must be >= 1")
        self._profile = profile or CalibrationProfile()
        self._state = self.UNARMED
        self._confirm_count = 0
        self._blocked = False
        self._hold_exit_count = 0
        self._arm_frames = arm_frames
        self._confirm_frames = confirm_frames
        self._exit_frames = exit_frames
        self._release_frames = release_frames
        self._click_exit_frames = click_exit_frames
        self._click_release_frames = click_release_frames
        # strict_onset: CLOSING falls back to FAR_ARMED on any frame that is
        # not an unblocked contact frame, so PINCH_START needs arm + confirm
        # truly CONSECUTIVE contact frames. Without it a CLOSING entered by
        # one stray contact frame waits (while the ratio stays under EXIT)
        # for any later contact frame -- harmless at 3 + 3 frames, a false
        # click at 1 + 1: replaying the owner's real session, a hand opening
        # out of a fist armed CLOSING on one frame and completed a "pinch"
        # 230 ms later on a single frame that also read FIST.
        self._strict_onset = strict_onset
        self._dragging = False
        # Temporal trajectory: recent contact_2d values.
        self._trajectory: list[float] = []
        # Drag-reliability observability: whether this frame's hold was kept
        # only by the 3D rescue, and why the most recent pinch ended.
        self._hold_rescued_3d = False
        self._end_reason = ""

    def set_dragging(self, dragging: bool) -> None:
        """Whether the held pinch has become a drag (drag-grade release)."""
        self._dragging = bool(dragging)

    def _release_counts(self) -> tuple[int, int]:
        """(exit_frames, release_frames) for the pinch being held now."""
        if (
            self._dragging
            or self._click_exit_frames is None
            or self._click_release_frames is None
        ):
            return self._exit_frames, self._release_frames
        return self._click_exit_frames, self._click_release_frames

    @property
    def state(self) -> str:
        return self._state

    @property
    def active(self) -> bool:
        return self._state in (self.PINCHED, self.HOLD)

    @property
    def armed(self) -> bool:
        return self._state in (self.FAR_ARMED, self.CLOSING)

    @property
    def held(self) -> bool:
        """True while a pinch is established, including its release window."""
        return self._state in (self.PINCHED, self.HOLD, self.RELEASING)

    @property
    def hold_rescued_3d(self) -> bool:
        return self._hold_rescued_3d

    @property
    def end_reason(self) -> str:
        """Why the most recent pinch ended: "opened", "fist", or "" if none yet."""
        return self._end_reason

    def _hold_exit_threshold(self) -> float:
        profile = self._profile
        return max(
            profile.contact_exit_2d,
            profile.contact_enter_2d * config.PINCH_HOLD_EXIT_MIN_RATIO,
        )

    def _still_held(
        self,
        contact_2d: float,
        contact_3d: float | None,
        reach_3d: float | None,
        fist: bool,
    ) -> tuple[bool, bool, bool]:
        """Decide one held frame: (held, rescued_by_3d, fist_release).

        A fist always ends the hold, whatever the 2D reading says, when the
        world landmarks confirm the finger is curled in -- so closing the hand
        can never keep a drag alive. Otherwise the frame is held when the 2D
        ratio is under the (floored) hold threshold, or when the tilt-invariant
        3D reading says the tips touch AND the finger is reaching out.
        """
        if fist and reach_3d is not None and reach_3d <= config.PINCH_FIST_MAX_REACH_3D:
            return False, False, True
        if contact_2d <= self._hold_exit_threshold():
            return True, False, False
        if (
            contact_3d is not None
            and reach_3d is not None
            and contact_3d <= config.PINCH_HOLD_EXIT_3D
            and reach_3d >= config.PINCH_HOLD_MIN_REACH_3D
        ):
            return True, True, False
        return False, False, False

    def is_contact(self, contact_2d: float, support_3d: float, local_gap: float) -> bool:
        """This channel's calibrated contact test: global ratio AND local gap."""
        profile = self._profile
        enter = profile.contact_enter_2d
        if support_3d > 0.0:
            enter = min(enter + config.PINCH_3D_SUPPORT_BONUS, enter * 1.5)
        # Global contact with a large local gap is NEAR, not a pinch.
        return contact_2d < enter and local_gap < profile.local_gap_enter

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
        contact_3d: float | None = None,
        reach_3d: float | None = None,
        *,
        fist: bool | None = None,
        yield_start: bool = False,
    ) -> Action:
        """Advance the state machine and return the current action event.

        `local_gap` (Phase 2.5) normalizes the tip-tip spacing by distal
        phalanx length; both global contact_2d AND local_gap must agree
        below their enter thresholds for a frame to count toward arming.

        `contact_3d` / `reach_3d` (drag reliability) are the tilt-invariant
        world-space readings. They are consulted only while a pinch is
        already held, never to arm one.

        `fist` is the caller's fist signal (GestureReading.fist_now: smoothed
        or instantaneous FIST); it defaults to ``pose is Pose.FIST``. It blocks
        arming, and with a curled finger it ends a hold.

        `yield_start` withholds PINCH_START (the pinch stays CLOSING) while a
        sibling channel reads a closer contact: the thumb cannot touch two
        fingertips, so the closer one is trusted (see _update_pinch_channels).
        """
        if fist is None:
            fist = pose is Pose.FIST
        self._blocked = fist or pose is Pose.TWO_FINGER
        self._hold_rescued_3d = False
        self._record_trajectory(contact_2d)

        exit_threshold = self._profile.contact_exit_2d

        def contact_frame() -> bool:
            """Both global ratio AND local gap agree on genuine contact."""
            return self.is_contact(contact_2d, support_3d, local_gap)

        exit_confirm, release_confirm = self._release_counts()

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
                if self._confirm_count >= self._arm_frames:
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
            if self._strict_onset and (self._blocked or not contact_frame()):
                self._state = self.FAR_ARMED
                self._confirm_count = 0
                return Action.NONE
            if contact_frame() and yield_start:
                # A sibling channel is closer. A strict channel drops back so
                # that it needs fresh consecutive frames once the sibling's
                # reading falters, instead of starting on that very frame.
                if self._strict_onset:
                    self._state = self.FAR_ARMED
                    self._confirm_count = 0
                return Action.NONE
            if contact_frame():
                self._confirm_count += 1
                if self._confirm_count >= self._confirm_frames:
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

        # --- Held states: the release side uses its own, stickier test ---
        held, rescued, fist_release = self._still_held(contact_2d, contact_3d, reach_3d, fist)

        if self._state in (self.PINCHED, self.HOLD):
            if not held:
                self._hold_exit_count += 1
                if self._hold_exit_count >= exit_confirm:
                    self._state = self.RELEASING
                    self._confirm_count = 0
                    self._hold_exit_count = 0
                    return Action.NONE  # Transition frame.
                # Not confirmed yet: PINCHED has not emitted a HOLD yet, so it
                # keeps reporting nothing; HOLD keeps reporting HOLD.
                return Action.PINCH_HOLD if self._state == self.HOLD else Action.NONE
            self._hold_exit_count = 0
            self._hold_rescued_3d = rescued
            self._state = self.HOLD
            return Action.PINCH_HOLD

        if self._state == self.RELEASING:
            # Any frame that is still held -- including one in the band
            # between ENTER and EXIT -- cancels the release. Requiring a fresh
            # ENTER-level contact here (the old rule) let a reading hovering
            # just above ENTER count toward releasing, collapsing the
            # hysteresis band exactly when a moving hand is noisiest.
            if held:
                self._state = self.HOLD
                self._confirm_count = 0
                self._hold_exit_count = 0
                self._hold_rescued_3d = rescued
                return Action.PINCH_HOLD
            self._confirm_count += 1
            if self._confirm_count >= release_confirm:
                self._state = self.FAR_ARMED
                self._confirm_count = 0
                self._trajectory = [contact_2d]
                self._end_reason = "fist" if fist_release else "opened"
                return Action.PINCH_RELEASE
            return Action.NONE

        # Should not reach here.
        self._state = self.UNARMED
        self._confirm_count = 0
        return Action.NONE

    def reset(self) -> None:
        if self.held:
            # Ended without the fingers opening (hand lost, channel ownership
            # arbitration): the case the drag-reliability work is about.
            self._end_reason = "interrupted"
        self._state = self.UNARMED
        self._confirm_count = 0
        self._blocked = False
        self._hold_exit_count = 0
        self._dragging = False
        self._trajectory = []
        self._hold_rescued_3d = False


def _closest_contact_owner(candidates: list[tuple[str, float]]) -> str:
    """Given several channels that all reported PINCH_START on the same
    frame, return the name of the one with the smallest (closest-to-contact)
    normalized distance. Shared core of the tie-break used by
    ``resolve_simultaneous_pinch_owner`` and the N-channel arbitration in
    ``HandGestureTracker._update_pinch_channels``."""
    return min(candidates, key=lambda kv: kv[1])[0]


def resolve_simultaneous_pinch_owner(index_contact_2d: float, middle_contact_2d: float) -> str:
    """Tie-break for the rare frame where both pinch channels cross their
    ENTER threshold at once (T19).

    The thumb cannot genuinely touch both the index and middle fingertip at
    the same time, so a simultaneous crossing means one reading is wrong.
    The channel reporting the smaller (closer-to-contact) normalized
    distance is trusted; the other is discarded for this frame.
    """
    return _closest_contact_owner([("index", index_contact_2d), ("middle", middle_contact_2d)])


class HandGestureTracker:
    """Full per-hand pipeline: features -> pose EMA + pinch action -> reading."""

    def __init__(self, profile: CalibrationProfile | None = None) -> None:
        self._profile = profile or CalibrationProfile()
        # The index channel is the mouse button: fast onset and a fast release
        # until the pinch becomes a drag (config: PINCH_INDEX_*).
        self._pinch_sm = _PinchStateMachine(
            profile=profile,
            arm_frames=config.PINCH_INDEX_ARM_FRAMES,
            confirm_frames=config.PINCH_INDEX_CONFIRM_FRAMES,
            click_exit_frames=config.PINCH_INDEX_CLICK_EXIT_FRAMES,
            click_release_frames=config.PINCH_INDEX_CLICK_RELEASE_FRAMES,
            strict_onset=True,
        )
        # T19/T20: the middle-pinch (right click) and ring-pinch (scroll)
        # channels only exist when the profile has their own calibration.
        # Reusing the index thresholds would misfire on a differently-
        # proportioned finger, so a channel simply does not run without it.
        self._middle_pinch_sm = self._build_channel_sm(
            profile,
            enter=profile.middle_contact_enter_2d if profile else None,
            exit_=profile.middle_contact_exit_2d if profile else None,
            local_gap=profile.middle_local_gap_enter if profile else None,
        )
        self._ring_pinch_sm = self._build_channel_sm(
            profile,
            enter=profile.ring_contact_enter_2d if profile else None,
            exit_=profile.ring_contact_exit_2d if profile else None,
            local_gap=profile.ring_local_gap_enter if profile else None,
        )
        # Which channel currently owns the interaction ("index" | "middle" |
        # "ring" | None). While one owns, every other channel is held at
        # UNARMED so the thumb cannot be read as touching two fingertips at
        # once.
        self._pinch_owner: str | None = None
        self._smoothed: dict[Gesture, float] = {g: 0.0 for g in Gesture}
        self._has_history = False
        self._frames_since_appear = 0
        self._last_pinch_action = Action.NONE
        self._hold_count = 0
        # The exact per-pose scores the last classification compared against
        # min_pose_score / pose_min_margin (smoothed, veto applied). Pose
        # calibration measures these, so its thresholds are in the same units
        # as the runtime decision.
        self._decision_scores: dict[str, float] = {}
        # Landmark EMA feeding the pose classifier only (not the pinch FSMs).
        self._pose_points: tuple[Point3D, ...] | None = None
        self._pose_world: tuple[Point3D, ...] | None = None
        # Raw average finger curl of the previous few frames: a fist counts as
        # CLOSING only if the hand was open within this window.
        self._recent_curl: deque[float] = deque(maxlen=config.CURSOR_FIST_CLOSING_WINDOW_FRAMES)

    @property
    def decision_scores(self) -> dict[str, float]:
        return dict(self._decision_scores)

    def _smoothed_pose_landmarks(
        self, hand: Hand
    ) -> tuple[tuple[Point3D, ...], tuple[Point3D, ...] | None]:
        a = config.POSE_LANDMARK_EMA_ALPHA

        def ema(new: tuple[Point3D, ...], prev: tuple[Point3D, ...] | None) -> tuple[Point3D, ...]:
            if prev is None or len(prev) != len(new):
                return new
            return tuple(
                Point3D(a * n.x + (1 - a) * o.x, a * n.y + (1 - a) * o.y, a * n.z + (1 - a) * o.z)
                for n, o in zip(new, prev, strict=True)
            )

        self._pose_points = ema(hand.points, self._pose_points)
        if hand.world_landmarks is None:
            self._pose_world = None
        else:
            self._pose_world = ema(hand.world_landmarks, self._pose_world)
        return self._pose_points, self._pose_world

    @staticmethod
    def _build_channel_sm(
        profile: CalibrationProfile | None,
        *,
        enter: float | None,
        exit_: float | None,
        local_gap: float | None,
    ) -> _PinchStateMachine | None:
        if profile is None or enter is None or exit_ is None:
            return None
        channel_profile = CalibrationProfile(
            contact_enter_2d=enter,
            contact_exit_2d=exit_,
            local_gap_enter=(
                local_gap if local_gap is not None else config.PINCH_LOCAL_GAP_ENTER_DEFAULT
            ),
        )
        return _PinchStateMachine(profile=channel_profile)

    def set_dragging(self, dragging: bool) -> None:
        """Tell the index channel whether its held pinch is now a drag."""
        self._pinch_sm.set_dragging(dragging)

    def _update_pinch_channels(
        self, features: HandFeatures, pose: Pose, fist: bool
    ) -> dict[str, Action]:
        """Advance every pinch channel with mutual exclusion (T19/T20).

        While one channel owns the interaction every other channel is reset
        to UNARMED every frame instead of being advanced, so it must observe
        a fresh FAR reading before it can arm again -- exactly the "forced
        back to its unarmed state" behavior the tie-break relies on.
        """
        channels: dict[
            str,
            tuple[_PinchStateMachine | None, float, float, float, float | None, float | None],
        ] = {
            "index": (
                self._pinch_sm, features.pinch_contact_2d,
                features.pinch_support_3d, features.thumb_index_local_gap,
                features.pinch_contact_3d, features.index_reach_3d,
            ),
            "middle": (
                self._middle_pinch_sm, features.middle_pinch_contact_2d,
                features.middle_pinch_support_3d, features.thumb_middle_local_gap,
                features.middle_pinch_contact_3d, features.middle_reach_3d,
            ),
            "ring": (
                self._ring_pinch_sm, features.ring_pinch_contact_2d,
                features.ring_pinch_support_3d, features.thumb_ring_local_gap,
                features.ring_pinch_contact_3d, features.ring_reach_3d,
            ),
        }

        # The index channel starts in two frames, the middle and ring ones in
        # six, so the same-frame tie-break below can no longer catch a thumb
        # touching the middle or ring tip while the index tip, one finger
        # away, also passes its contact test. So while nothing owns yet, the
        # index START waits for as long as a sibling reads a closer contact
        # -- the same "trust the closer fingertip" rule, applied every frame.
        index_contact = features.pinch_contact_2d
        index_yield = self._pinch_owner is None and any(
            sm is not None
            and sm.is_contact(contact, support, local_gap)
            and contact < index_contact
            for name, (sm, contact, support, local_gap, _c3, _r3) in channels.items()
            if name != "index"
        )

        actions: dict[str, Action] = {}
        for name, (sm, contact, support, local_gap, contact_3d, reach_3d) in channels.items():
            if sm is None:
                actions[name] = Action.NONE
                continue
            if self._pinch_owner in (None, name):
                actions[name] = sm.update(
                    contact_2d=contact, support_3d=support, pose=pose, local_gap=local_gap,
                    contact_3d=contact_3d, reach_3d=reach_3d, fist=fist,
                    yield_start=index_yield if name == "index" else False,
                )
            else:
                sm.reset()
                actions[name] = Action.NONE

        # Simultaneous crossing: more than one channel reached PINCH_START on
        # the very same frame (only possible when nothing owned yet). Keep
        # the one with the closest contact distance; force the rest back to
        # UNARMED and discard their START so it never reaches the OS.
        starters = [name for name, action in actions.items() if action == Action.PINCH_START]
        if len(starters) > 1:
            winner = _closest_contact_owner([(name, channels[name][1]) for name in starters])
            for name in starters:
                if name != winner:
                    sm = channels[name][0]
                    assert sm is not None
                    sm.reset()
                    actions[name] = Action.NONE
            self._pinch_owner = winner
        elif len(starters) == 1:
            self._pinch_owner = starters[0]

        if self._pinch_owner is not None and actions.get(self._pinch_owner) == Action.PINCH_RELEASE:
            self._pinch_owner = None

        return actions

    def update(self, hand: Hand | None) -> GestureReading:
        if hand is None:
            return self._reset_and_report_none()

        features = compute_features(hand.points, hand.world_landmarks)
        # The pose classifier sees temporally smoothed landmarks; the pinch
        # channels below keep the raw ones so click timing is unchanged.
        pose_points, pose_world = self._smoothed_pose_landmarks(hand)
        pose_features = compute_features(pose_points, pose_world)

        # --- Pose pipeline: EMA-smoothed scores ---
        alpha = config.EMA_ALPHA
        new_scores = compute_gesture_scores(pose_features)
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
        pose = self._classify_pose_from_smoothed(pose_features)
        # The same classifier on this frame's raw landmarks, unsmoothed: a
        # closing fist reads FIST here about three frames before `pose` does.
        pose_instant = self._classify_pose_instant(compute_gesture_scores(features))
        # A thumb tip on the index tip with the index reaching out is a pinch,
        # whatever the pose classifier makes of the curled fingers around it
        # (config.PINCH_TIP_MIN_REACH_3D): it never counts as a fist.
        tip_pinch = (
            features.index_reach_3d is not None
            and features.index_reach_3d > config.PINCH_TIP_MIN_REACH_3D
            and self._pinch_sm.is_contact(
                features.pinch_contact_2d,
                features.pinch_support_3d,
                features.thumb_index_local_gap,
            )
        )
        fist_now = (pose is Pose.FIST or pose_instant is Pose.FIST) and not tip_pinch
        fist_closing = not tip_pinch and pose_instant is Pose.FIST and any(
            curl < config.FIST_AVG_CURL for curl in self._recent_curl
        )
        self._recent_curl.append(features.avg_finger_curl)

        # --- Action pipeline: PINCH state machines (index=left, middle=right,
        # ring=scroll mode, T20) ---
        channel_actions = self._update_pinch_channels(features, pose, fist_now)
        action = channel_actions["index"]
        middle_action = channel_actions["middle"]
        ring_action = channel_actions["ring"]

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
            index_extended=pose_features.index_extended,
            middle_extended=pose_features.middle_extended,
            ring_extended=pose_features.ring_extended,
            pinky_extended=pose_features.pinky_extended,
            pinch_2d=features.pinch_2d,
            pinch_3d=features.pinch_3d,
            middle_pinch_2d=features.middle_pinch_2d,
            middle_pinch_3d=features.middle_pinch_3d,
            thumb_index_dist=features.thumb_index_dist,
            thumb_middle_dist=features.thumb_middle_dist,
            thumb_ring_dist=features.thumb_ring_dist,
            thumb_pinky_dist=features.thumb_pinky_dist,
            point_score=pose_features.point_score,
            fist_score=pose_features.fist_score,
            pinch_score=0.0,
            middle_pinch_score=0.0,
            two_finger_score=pose_features.two_finger_score,
            open_palm_score=pose_features.open_palm_score,
            index_curl=pose_features.index_curl,
            middle_curl=pose_features.middle_curl,
            ring_curl=pose_features.ring_curl,
            pinky_curl=pose_features.pinky_curl,
            pinch_contact_2d=features.pinch_contact_2d,
            pinch_support_3d=features.pinch_support_3d,
            pinch_state=self._pinch_sm.state,
            middle_pinch_contact_2d=features.middle_pinch_contact_2d,
            middle_pinch_support_3d=features.middle_pinch_support_3d,
            middle_pinch_state=(
                self._middle_pinch_sm.state if self._middle_pinch_sm is not None else ""
            ),
            thumb_middle_local_gap=features.thumb_middle_local_gap,
            ring_pinch_contact_2d=features.ring_pinch_contact_2d,
            ring_pinch_support_3d=features.ring_pinch_support_3d,
            ring_pinch_state=(
                self._ring_pinch_sm.state if self._ring_pinch_sm is not None else ""
            ),
            thumb_ring_local_gap=features.thumb_ring_local_gap,
            scroll_pose_active=ring_action in (Action.PINCH_START, Action.PINCH_HOLD),
            point_2d_evidence=pose_features.point_2d_evidence,
            point_3d_evidence=pose_features.point_3d_evidence,
            fist_2d_evidence=pose_features.fist_2d_evidence,
            fist_3d_evidence=pose_features.fist_3d_evidence,
            fist_veto=pose_features.fist_veto,
            fist_veto_reason=pose_features.fist_veto_reason,
            fist_veto_margin=pose_features.fist_veto_margin,
            thumb_index_local_gap=features.thumb_index_local_gap,
            pinch_contact_3d=features.pinch_contact_3d,
            index_reach_3d=features.index_reach_3d,
            pinch_hold_rescued_3d=self._pinch_sm.hold_rescued_3d,
            pinch_end_reason=self._pinch_sm.end_reason,
            pinch_genuine_3d=(
                self._pinch_sm.held
                and features.pinch_contact_3d is not None
                and features.index_reach_3d is not None
                and features.pinch_contact_3d <= config.PINCH_HOLD_EXIT_3D
                and features.index_reach_3d >= config.PINCH_HOLD_MIN_REACH_3D
            ),
            any_pinch_held=self._any_channel_held(),
            pose_instant=pose_instant,
            fist_now=fist_now,
            fist_closing=fist_closing,
            tip_pinch=tip_pinch,
        )

    def _any_channel_held(self) -> bool:
        return any(
            sm is not None and sm.held
            for sm in (self._pinch_sm, self._middle_pinch_sm, self._ring_pinch_sm)
        )

    def _classify_pose_from_smoothed(self, features: HandFeatures) -> Pose:
        """Select pose from EMA-smoothed scores with winner margin check."""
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
        self._decision_scores = {pose.value: score for pose, score in candidates.items()}
        return self._decide(candidates)

    def _classify_pose_instant(self, raw_scores: dict[Gesture, float]) -> Pose:
        """Classify one frame's raw scores (FIST veto already applied)."""
        return self._decide({
            Pose.FIST: raw_scores.get(Gesture.FIST, 0.0),
            Pose.TWO_FINGER: raw_scores.get(Gesture.TWO_FINGER, 0.0),
            Pose.POINT: raw_scores.get(Gesture.POINT, 0.0),
            Pose.OPEN_PALM: raw_scores.get(Gesture.OPEN_PALM, 0.0),
        })

    def _decide(self, candidates: dict[Pose, float]) -> Pose:
        """Winner above the minimum score and margin, or UNKNOWN."""
        if self._frames_since_appear < config.GESTURE_CONFIRM_FRAMES:
            return Pose.UNKNOWN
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
            # Clamped: profiles written before the calibration fix could hold
            # an impossible margin (>= 1) that made every pose UNKNOWN.
            min(self._profile.pose_min_margin, config.POSE_MIN_MARGIN_MAX)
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
        if self._ring_pinch_sm is not None:
            self._ring_pinch_sm.reset()
        self._pinch_owner = None
        self._smoothed = {g: 0.0 for g in Gesture}
        self._has_history = False
        self._frames_since_appear = 0
        self._last_pinch_action = Action.NONE
        self._hold_count = 0
        self._pose_points = None
        self._pose_world = None
        self._recent_curl.clear()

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
            ring_pinch_state=(
                self._ring_pinch_sm.state if self._ring_pinch_sm is not None else ""
            ),
            scroll_pose_active=False,
            pinch_end_reason=self._pinch_sm.end_reason,
            pose_instant=Pose.NONE,
        )


class GestureEngine:
    """Evaluates every detected hand independently.

    Accepts an optional calibrated profile so ENTER/EXIT/local-gap
    thresholds come from real calibration data at runtime.
    """

    def __init__(self, profile: CalibrationProfile | None = None) -> None:
        self._profile = profile
        self._trackers: dict[str, HandGestureTracker] = {}
        # The hand label whose held index pinch has become a drag, if any.
        self._dragging_label: str | None = None
        # Wrist position of each label seen on the previous frame, used to
        # recognise a LEFT/RIGHT label flip of the same physical hand.
        self._last_wrist: dict[str, tuple[float, float]] = {}
        self._label_flips = 0

    def clear(self) -> None:
        """Forget every hand: per-label trackers and the label-flip memory."""
        self._trackers.clear()
        self._last_wrist.clear()

    def swap_hands(self) -> None:
        """LEFT and RIGHT turned out to be the other way round: what is known of each
        goes with the hand, not with the name."""
        other = {"LEFT": "RIGHT", "RIGHT": "LEFT"}
        self._trackers = {other[k]: v for k, v in self._trackers.items()}
        self._last_wrist = {other[k]: v for k, v in self._last_wrist.items()}
        if self._dragging_label is not None:
            self._dragging_label = other[self._dragging_label]

    @property
    def label_flips(self) -> int:
        """Label flips whose gesture state was carried over, since creation."""
        return self._label_flips

    def set_dragging(self, label: str | None) -> None:
        """Mark which hand's held index pinch is a drag (None: none is).

        A drag keeps the drag-grade release confirmation; every other held
        pinch releases on the fast click count.
        """
        self._dragging_label = label

    def _carry_over_label_flips(self, hands: list[Hand]) -> None:
        """Move a vanished label's state to a new label on the same hand.

        MediaPipe can relabel one physical hand LEFT<->RIGHT for a frame.
        Without this, the old label's tracker is reset (hand "lost") and the
        new label starts UNARMED -- which, with the fingers still touching,
        cannot re-arm until they open: a held drag silently ends.
        """
        present = {hand.handedness for hand in hands}
        vanished = [label for label in self._last_wrist if label not in present]
        if not vanished:
            return
        for hand in hands:
            if hand.handedness in self._last_wrist:
                continue  # Not a new label.
            wrist = hand.points[0]
            best: str | None = None
            best_dist = config.GESTURE_LABEL_FLIP_MAX_DIST
            for label in vanished:
                lx, ly = self._last_wrist[label]
                d = ((wrist.x - lx) ** 2 + (wrist.y - ly) ** 2) ** 0.5
                if d <= best_dist:
                    best, best_dist = label, d
            if best is not None and best in self._trackers:
                self._trackers[hand.handedness] = self._trackers.pop(best)
                vanished.remove(best)
                self._label_flips += 1
                if self._dragging_label == best:
                    self._dragging_label = hand.handedness

    def update(self, hands: list[Hand]) -> dict[str, GestureReading]:
        readings: dict[str, GestureReading] = {}
        self._carry_over_label_flips(hands)
        present = {hand.handedness for hand in hands}
        self._last_wrist = {hand.handedness: (hand.points[0].x, hand.points[0].y) for hand in hands}
        for hand in hands:
            tracker = self._trackers.setdefault(
                hand.handedness, HandGestureTracker(profile=self._profile)
            )
            tracker.set_dragging(hand.handedness == self._dragging_label)
            readings[hand.handedness] = tracker.update(hand)
        for label, tracker in self._trackers.items():
            if label not in present:
                readings[label] = tracker.update(None)
        return readings
