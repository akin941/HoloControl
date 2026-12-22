"""Virtual cursor pipeline controller.

Supports two tracking modes:

* ABSOLUTE (Phase 3, kept for comparison) : hand anchor -> active-region
  mapping -> One Euro filter -> catch-up shaping -> dead zone -> cursor.

* RELATIVE (Phase 3.1, default) : hand anchor (configurable) -> One Euro
  filter -> hand delta -> velocity -> pointer-acceleration gain -> cursor
  delta accumulation.  FIST / hand-loss act as clutch (freeze + baseline
  reset) so the hand can be recentered like lifting a finger off a trackpad.

Phase 3.2 robustness layer (shared by both modes):

* Input arbitration: an ACTIVE PINCH ACTION always beats FIST CLUTCH, which
  beats NORMAL TRACKING.  A transient classifier FIST during PINCH_HOLD must
  not freeze a drag (the gesture classifier itself is untouched; only the
  cursor layer interprets the conflict).
* FIST clutch debounce: clutch arms after N consecutive smoothed-FIST frames,
  or after K consecutive frames of a hand seen closing into a fist
  (``GestureReading.fist_closing``, the fast path), and disarms only after M
  consecutive frames with neither; the first frame after a disarm is a
  baseline so the cursor never jumps.  A single transient FIST frame never freezes the
  cursor.  FIST is only ever a clutch: it has no other meaning, however long
  it is held (docs/analysis/INTERACTION_MODEL.md).
* Outlier protection: a single-frame implausible raw anchor jump, implausible
  hand speed, or rapid high-amplitude direction alternation rejects that
  frame (cursor stays, filters are rebaselined, next valid frame resumes)
  instead of being magnified by the velocity gain into a zigzag.
* Control-hand continuity: transient MediaPipe LEFT/RIGHT label flips on the
  same physical hand are detected spatially and do not cause a rebaseline /
  ownership jump.
* Every frame reports a MOVEMENT STATE + SUPPRESS REASON so the "sometimes it
  just doesn't move" symptom is observable in --cursor-debug rather than
  mysterious.
"""

from __future__ import annotations

import math
from collections import deque
from math import hypot

from holocontrol import config
from holocontrol.cursor.anchor import get_anchor
from holocontrol.cursor.filters import DeadZone, OneEuroFilter
from holocontrol.cursor.mapping import ActiveRegionMapping
from holocontrol.cursor.motion import MotionShaper
from holocontrol.cursor.types import (
    AnchorMode,
    CursorSnapshot,
    NormalizedPoint,
    TrackingMode,
    VirtualScreenPoint,
    percentile,
)
from holocontrol.gestures.types import Action, GestureReading, Pose
from holocontrol.vision.landmarks import Hand

_DEFAULT_DT = 1.0 / 30.0
_MIN_DT = 1e-6
_MAX_DT = 0.25


def _clamp_dt(dt: float | None) -> float:
    if dt is None or not math.isfinite(dt) or dt <= _MIN_DT:
        return _DEFAULT_DT
    return min(dt, _MAX_DT)


def pre_emit_distance(a: VirtualScreenPoint | None, b: VirtualScreenPoint | None) -> float:
    if a is None or b is None:
        return 0.0
    return hypot(b.x - a.x, b.y - a.y)


def _pt_dist(a: NormalizedPoint | None, b: NormalizedPoint | None) -> float:
    if a is None or b is None:
        return float("inf")
    return hypot(b.x - a.x, b.y - a.y)


class CursorController:
    """Stateful virtual-cursor pipeline; one instance per session."""

    def __init__(
        self,
        mapping: ActiveRegionMapping | None = None,
        preferred_hand: str = config.CURSOR_PREFERRED_HAND,
        freeze_on_fist: bool = config.CURSOR_FREEZE_ON_FIST,
        dead_zone: float = config.CURSOR_DEAD_ZONE,
        min_cutoff: float = config.CURSOR_MIN_CUTOFF,
        beta: float = config.CURSOR_BETA,
        d_cutoff: float = config.CURSOR_D_CUTOFF,
        shaper: MotionShaper | None = None,
        switch_confirm_frames: int = config.CURSOR_HAND_SWITCH_CONFIRM_FRAMES,
        max_raw_jump: float = config.CURSOR_MAX_RAW_JUMP,
        tracking_mode: str = config.CURSOR_MODE,
        anchor_mode: str = config.CURSOR_ANCHOR_MODE,
        # Phase 3.2 robustness knobs (all overridable for tests).
        fist_confirm_frames: int = config.CURSOR_FIST_CLUTCH_CONFIRM_FRAMES,
        fist_fast_confirm_frames: int = config.CURSOR_FIST_FAST_CONFIRM_FRAMES,
        fist_release_frames: int = config.CURSOR_FIST_RELEASE_CONFIRM_FRAMES,
        outlier_max_jump: float = config.CURSOR_OUTLIER_MAX_JUMP,
        outlier_max_speed: float = config.CURSOR_OUTLIER_MAX_SPEED,
        flip_guard: bool = config.CURSOR_DIRECTION_FLIP_GUARD,
        flip_amp_threshold: float = config.CURSOR_FLIP_AMP_THRESHOLD,
        flip_max_alternations: int = config.CURSOR_FLIP_MAX_ALTERNATIONS,
        continuity_enabled: bool = config.CURSOR_HAND_CONTINUITY_ENABLED,
        continuity_dist: float = config.CURSOR_HAND_CONTINUITY_DIST,
        pinch_lock_enabled: bool = config.CURSOR_PINCH_LOCK_ENABLED,
        pinch_lock_ms: float = config.CURSOR_PINCH_LOCK_MS,
    ) -> None:
        if preferred_hand not in ("LEFT", "RIGHT"):
            raise ValueError("preferred hand must be LEFT or RIGHT")
        if switch_confirm_frames < 1:
            raise ValueError("switch_confirm_frames must be >= 1")
        if max_raw_jump <= 0:
            raise ValueError("max_raw_jump must be > 0")
        if fist_confirm_frames < 1:
            raise ValueError("fist_confirm_frames must be >= 1")
        if fist_fast_confirm_frames < 1:
            raise ValueError("fist_fast_confirm_frames must be >= 1")
        if fist_release_frames < 0:
            raise ValueError("fist_release_frames must be >= 0")
        if outlier_max_jump <= 0 or outlier_max_speed <= 0:
            raise ValueError("outlier thresholds must be > 0")
        if not math.isfinite(continuity_dist) or continuity_dist < 0:
            raise ValueError("continuity_dist must be >= 0 and finite")
        if flip_max_alternations < 1:
            raise ValueError("flip_max_alternations must be >= 1")
        # validate enums (case-insensitive)
        try:
            self._tracking_mode = TrackingMode(tracking_mode.upper())
        except ValueError as exc:
            raise ValueError(f"unknown tracking mode: {tracking_mode!r}") from exc
        try:
            self._anchor_mode = AnchorMode(anchor_mode.upper())
        except ValueError as exc:
            raise ValueError(f"unknown anchor mode: {anchor_mode!r}") from exc

        self._mapping = mapping or ActiveRegionMapping()
        self._preferred = preferred_hand
        self._freeze_on_fist = freeze_on_fist
        self._dead_zone_val = dead_zone
        self._dead_zone = DeadZone(dead_zone)
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._shaper = shaper or MotionShaper()
        self._frame_pinching = False
        # Set while a tracking dropout is being bridged; the first real frame
        # afterwards re-baselines so the returning hand causes no jump.
        self._rebaseline_after_dropout = False
        self._switch_confirm = switch_confirm_frames
        self._max_raw_jump = max_raw_jump

        self._fist_confirm = fist_confirm_frames
        self._fist_fast_confirm = fist_fast_confirm_frames
        self._fist_release_frames = fist_release_frames
        self._outlier_max_jump = outlier_max_jump
        self._outlier_max_speed = outlier_max_speed
        self._flip_guard = flip_guard
        self._flip_amp_threshold = flip_amp_threshold
        self._flip_max_alt = flip_max_alternations
        self._continuity_enabled = continuity_enabled
        self._continuity_dist = continuity_dist
        self._pinch_lock_enabled = pinch_lock_enabled
        self._pinch_lock_s = max(0.0, pinch_lock_ms / 1000.0)
        self._clock = 0.0
        self._pinch_lock_until = float("-inf")
        # Press lock (config.CURSOR_PRESS_LOCK_SLOP): where the hand was when
        # the held pinch started, and whether it has since moved far enough
        # to count as a drag.
        self._press_origin: NormalizedPoint | None = None
        self._press_unlocked = False

        self._control: str | None = None
        self._pref_seen = 0
        self._frozen = False
        self._emit: VirtualScreenPoint | None = None
        self._prev_raw: NormalizedPoint | None = None
        self._region = self._mapping.region
        self._prev_mapped: VirtualScreenPoint | None = None

        # RELATIVE state
        self._cursor_pos = VirtualScreenPoint(
            config.CURSOR_RELATIVE_INIT_X, config.CURSOR_RELATIVE_INIT_Y
        )
        self._prev_filtered_hand: NormalizedPoint | None = None
        if self._tracking_mode is TrackingMode.RELATIVE:
            self._emit = self._cursor_pos

        # Phase 3.2 robustness state
        self._fist_streak = 0
        self._fist_fast_streak = 0
        self._fist_release_streak = 0
        self._clutch_active = False
        self._clutch_resume_frames = 0
        self._outlier_count = 0
        self._flip_guard_count = 0
        self._hand_switch_count = 0
        self._last_switch_reason = ""
        self._prev_filtered_dx = 0.0
        self._prev_filtered_dy = 0.0
        self._flip_alt = 0
        self._last_ctrl_anchor: NormalizedPoint | None = None
        self._speed_hist: deque[float] = deque(maxlen=config.CURSOR_SPEED_HISTORY)

    # -- public helpers -------------------------------------------------

    @property
    def tracking_mode(self) -> str:
        return self._tracking_mode.value

    @property
    def anchor_mode(self) -> str:
        return self._anchor_mode.value

    @property
    def control_label(self) -> str | None:
        """Label of the hand currently in control, or None."""
        return self._control

    @property
    def clutch_active(self) -> bool:
        return self._clutch_active or self._frozen

    def set_anchor_mode(self, mode: str) -> None:
        self._anchor_mode = AnchorMode(mode.upper())
        # Changing anchor changes the hand position discontinuously -> re-baseline.
        self._prev_filtered_hand = None
        self._prev_raw = None
        self._fx.reset()
        self._fy.reset()

    def set_tracking_mode(self, mode: str) -> None:
        self._tracking_mode = TrackingMode(mode.upper())
        self._reset_signal()

    def reset(self) -> None:
        self._control = None
        self._pref_seen = 0
        self._frozen = False
        self._clutch_active = False
        self._clutch_resume_frames = 0
        self._fist_streak = 0
        self._fist_fast_streak = 0
        self._fist_release_streak = 0
        self._last_ctrl_anchor = None
        self._speed_hist.clear()
        self._clock = 0.0
        self._pinch_lock_until = float("-inf")
        self._reset_signal()

    def _reset_signal(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._dead_zone.reset()
        self._emit = None
        self._prev_raw = None
        self._prev_filtered_hand = None
        if self._tracking_mode is TrackingMode.RELATIVE:
            # Keep cursor where it was on full reset? For hand-loss we keep,
            # for explicit reset we recenter. Use init position for explicit reset.
            self._cursor_pos = VirtualScreenPoint(
                config.CURSOR_RELATIVE_INIT_X, config.CURSOR_RELATIVE_INIT_Y
            )
            self._emit = self._cursor_pos
        else:
            self._cursor_pos = VirtualScreenPoint(
                config.CURSOR_RELATIVE_INIT_X, config.CURSOR_RELATIVE_INIT_Y
            )

    def _reset_hand_baseline(self) -> None:
        """Clutch-like rebaseline: keep cursor, reset hand filters/baseline so
        the next tracked frame is a 0-delta baseline frame (no jump)."""
        self._fx.reset()
        self._fy.reset()
        self._prev_filtered_hand = None
        self._prev_raw = None

    def _select(self, hands: list[Hand]) -> Hand | None:
        by_label = {h.handedness: h for h in hands}
        if not by_label:
            return None
        pref = by_label.get(self._preferred)
        if pref is not None:
            if self._control is None or self._control == self._preferred:
                self._pref_seen = 0
                return pref
            if self._frame_pinching and self._control in by_label:
                # Never hand control to the preferred hand in the middle of a
                # pinch: that ownership switch force-releases the button, so a
                # second hand wandering into view would end the drag.
                self._pref_seen = 0
                return by_label[self._control]
            self._pref_seen += 1
            if self._pref_seen >= self._switch_confirm:
                self._pref_seen = 0
                return pref
            return by_label.get(self._control, next(iter(by_label.values())))
        self._pref_seen = 0
        if self._control is not None and self._control in by_label:
            return by_label[self._control]
        return next(iter(by_label.values()))

    # -- clutch debounce (cursor-layer arbitration) ---------------------

    def _update_clutch(self, pinch_active: bool, pose_fist: bool, fist_fast: bool = False) -> bool:
        """Return True when the cursor must remain frozen this frame.

        Arbitration priority: ACTIVE PINCH ACTION > FIST CLUTCH > NORMAL.
        An active pinch immediately disarms a stamped clutch.  The clutch
        engages after `fist_confirm` consecutive smoothed-FIST frames or
        `fist_fast_confirm` consecutive closing-fist frames; it releases
        after `fist_release_frames` consecutive frames with neither
        (0 = instant).
        """
        if pinch_active:
            if self._clutch_active:
                self._clutch_active = False
                self._frozen = False
                self._fist_streak = 0
                self._fist_fast_streak = 0
                self._fist_release_streak = 0
                self._reset_hand_baseline()
            return self._clutch_active
        if pose_fist or fist_fast:
            self._fist_release_streak = 0
            self._fist_streak = self._fist_streak + 1 if pose_fist else 0
            self._fist_fast_streak = self._fist_fast_streak + 1 if fist_fast else 0
            if not self._clutch_active and (
                self._fist_streak >= self._fist_confirm
                or self._fist_fast_streak >= self._fist_fast_confirm
            ):
                self._clutch_active = True
                self._reset_hand_baseline()
            return self._clutch_active
        # not pinch, not FIST
        self._fist_streak = 0
        self._fist_fast_streak = 0
        self._fist_release_streak += 1
        if self._clutch_active and self._fist_release_streak >= self._fist_release_frames:
            self._clutch_active = False
            self._frozen = False
            self._reset_hand_baseline()
        return self._clutch_active

    def _adopt_hand(self, hand: Hand, anchor: NormalizedPoint | None) -> str | None:
        """Take control of a different hand; return the suppress reason or None.

        If the new candidate's anchor is close to the previous control anchor
        and continuity is enabled, this is a transient label flip of the SAME
        physical hand: adopt the new label WITHOUT rebaselining (no jump).
        Otherwise it is a real ownership change: rebaseline as before.

        Returns "HAND_SWITCH" when the frame must be suppressed, else None.
        """
        if self._control is None:
            # First-ever control hand: plain adoption, natural baseline applies.
            self._control = hand.handedness
            self._last_switch_reason = ""
            return None
        near = (
            self._control is not None
            and anchor is not None
            and self._last_ctrl_anchor is not None
            and self._continuity_enabled
            and _pt_dist(self._last_ctrl_anchor, anchor) <= self._continuity_dist
        )
        self._control = hand.handedness
        if near:
            # Same physical hand wearing a different label: keep filter state.
            self._last_switch_reason = "LABEL_FLIP_CONTINUITY"
            return None
        self._hand_switch_count += 1
        self._last_switch_reason = "OWNERSHIP_SWITCH"
        if self._tracking_mode is TrackingMode.RELATIVE:
            self._reset_hand_baseline()
            self._dead_zone.reset()
        else:
            self._reset_signal()
            self._prev_mapped = None
        return "HAND_SWITCH"

    def _update_pinch_lock(self, pinch_state: str, action: Action) -> bool:
        if not self._pinch_lock_enabled:
            return False
        if pinch_state in ("CLOSING", "RELEASING"):
            self._pinch_lock_until = self._clock + self._pinch_lock_s
            return True
        if action is Action.PINCH_START:
            self._pinch_lock_until = self._clock + self._pinch_lock_s
            return True
        return self._clock < self._pinch_lock_until

    def _update_press_lock(
        self, pinch_state: str, hand: Hand, anchor: NormalizedPoint | None
    ) -> bool:
        """True while a held pinch has not yet moved far enough to be a drag.

        Reads config at call time so an offline sweep can change it.
        """
        slop = config.CURSOR_PRESS_LOCK_SLOP
        if slop > 0.0 and pinch_state == "RELEASING":
            # A release that may still be cancelled: keep the press's state,
            # so a noisy frame mid-drag cannot restart the lock.
            return not self._press_unlocked
        if slop <= 0.0 or pinch_state not in ("PINCHED", "HOLD"):
            self._press_origin = None
            self._press_unlocked = False
            return False
        if anchor is None:
            return not self._press_unlocked
        if self._press_origin is None:
            self._press_origin = anchor
            self._press_unlocked = False
        if self._press_unlocked:
            return False
        wrist, middle_mcp = hand.points[0], hand.points[9]
        scale = hypot(wrist.x - middle_mcp.x, wrist.y - middle_mcp.y)
        if scale <= 0.0:
            return True
        travel = hypot(anchor.x - self._press_origin.x, anchor.y - self._press_origin.y)
        if travel / scale > slop:
            # Lifts like the pinch lock: the filters kept running, so the
            # cursor resumes from here without a jump (the slop is not replayed).
            self._press_unlocked = True
            return False
        return True

    @staticmethod
    def _is_scroll_locked(ring_pinch_state: str, scroll_pose_active: bool) -> bool:
        """T20: true while the scroll (ring-pinch) channel is engaged.

        Unlike the click pinch lock this has no separate time window: the
        pointer must stay put for exactly as long as the scroll gesture is
        held, no more and no less, since scrolling itself can run for many
        seconds. ``CLOSING``/``RELEASING`` are included so the cursor
        freezes the moment the gesture starts closing, before the ring
        channel's own confirm-frames arm PINCHED, mirroring how the click
        pinch lock engages early.
        """
        return scroll_pose_active or ring_pinch_state in ("CLOSING", "RELEASING")

    def _on_hand_lost(self, *, keep_clutch: bool = False) -> CursorSnapshot:
        # Hand loss = clutch: keep cursor in RELATIVE, fully reset in ABSOLUTE.
        if self._tracking_mode is TrackingMode.RELATIVE:
            # A fist clutch outlives a silent camera, but not a frame that
            # really shows no hand (which may only come after the silence).
            if keep_clutch and self._clutch_active:
                self._clutch_resume_frames = config.GESTURE_CONFIRM_FRAMES
            else:
                self._clutch_resume_frames = 0
                self._clutch_active = False
                self._frozen = False
            if self._control is not None:
                self._control = None
                self._pref_seen = 0
                self._fist_streak = 0
                self._fist_fast_streak = 0
                self._fist_release_streak = 0
                self._last_ctrl_anchor = None
                self._speed_hist.clear()
                self._reset_hand_baseline()
            # Every later lost frame has nothing left to clear. This used to
            # fall through to reset(), which re-centred the virtual cursor on
            # the SECOND consecutive lost frame: a jump in virtual mode when
            # the hand came back (the real cursor, driven by deltas only,
            # never moved).
            return self._snapshot(
                active=False,
                movement_state="HAND_LOST",
                suppress_reason="HAND_LOST",
            )
        self.reset()
        return self._snapshot(
            active=False,
            movement_state="HAND_LOST",
            suppress_reason="HAND_LOST",
        )

    # -- main update ----------------------------------------------------

    def update(
        self,
        hands: list[Hand],
        readings: dict[str, GestureReading],
        dt: float | None = None,
        *,
        dropout_hold: bool = False,
        camera_silent: bool = False,
    ) -> CursorSnapshot:
        dt = _clamp_dt(dt)
        self._clock += dt

        if dropout_hold and self._control is not None:
            # The control hand is being bridged through a tracking dropout
            # (Session._bridge_dropouts): hold the cursor exactly still. The
            # filters are not advanced -- feeding them the stale landmarks
            # would let the smoothing keep easing the cursor, i.e. move it
            # (and drag with the button down) with no hand in view.
            self._rebaseline_after_dropout = True
            return self._snapshot(
                active=True,
                movement_state="DROPOUT_HOLD",
                suppress_reason="DROPOUT",
            )

        if not hands:
            return self._on_hand_lost(keep_clutch=camera_silent)

        if self._rebaseline_after_dropout:
            # First real frame after a bridge: start from a fresh baseline so
            # the hand's movement during the gap is not applied as one jump.
            self._rebaseline_after_dropout = False
            self._reset_hand_baseline()

        hand = self._select(hands)
        if hand is None:
            return self._on_hand_lost()

        reading = readings.get(hand.handedness)
        action = reading.action if reading is not None else Action.NONE
        pose = reading.pose if reading is not None else Pose.UNKNOWN
        # RELEASING counts as still pinching: the button stays down until
        # PINCH_RELEASE, so the fist clutch must not take the cursor (and no
        # other hand may take control) before the mouseUp.
        pinch_active = action in (Action.PINCH_START, Action.PINCH_HOLD) or (
            reading is not None and reading.pinch_state == "RELEASING"
        )
        self._frame_pinching = pinch_active
        # Slow path: the smoothed pose. Fast path: a hand seen CLOSING into a
        # fist on the unsmoothed classifier (GestureReading.fist_closing),
        # which stops the cursor about three frames before the smoothed pose
        # can (config: CURSOR_FIST_*).
        # A tip-to-tip pinch is never a fist (GestureReading.tip_pinch), even
        # when the curled fingers around it make the smoothed pose read FIST.
        tip_pinch = reading is not None and reading.tip_pinch
        pose_fist = self._freeze_on_fist and pose is Pose.FIST and not tip_pinch
        fist_fast = self._freeze_on_fist and reading is not None and reading.fist_closing
        if self._clutch_resume_frames > 0:
            # Back from a silent camera with the clutch kept: the classifier
            # calls every newly seen hand UNKNOWN for its first frames, which
            # is not evidence that the fist opened.
            self._clutch_resume_frames -= 1
            pose_fist = True
        pinch_override = pinch_active and (pose_fist or fist_fast)

        pinch_state = reading.pinch_state if reading is not None else ""
        pinch_locked = self._update_pinch_lock(pinch_state, action)

        ring_pinch_state = reading.ring_pinch_state if reading is not None else ""
        scroll_pose_active = reading.scroll_pose_active if reading is not None else False
        scroll_locked = self._is_scroll_locked(ring_pinch_state, scroll_pose_active)

        anchor = get_anchor(hand.points, self._anchor_mode.value)
        if self._update_press_lock(pinch_state, hand, anchor):
            pinch_locked = True

        # Ownership / continuity.
        switch_suppress: str | None = None
        if hand.handedness != self._control:
            switch_suppress = self._adopt_hand(hand, anchor)

        # Clutch debounce (arbitration) -- must run after ownership is settled
        # so a pinch released during a switch keeps working.
        self._update_clutch(pinch_active, pose_fist, fist_fast)

        # Comfort-zone check (uses the original active region as comfort zone).
        comfort_warning = False
        if anchor is not None:
            x_min, x_max, y_min, y_max = self._region
            comfort_warning = not (x_min <= anchor.x <= x_max and y_min <= anchor.y <= y_max)
            self._last_ctrl_anchor = anchor

        # FIST clutch active (armed, including the release-debounce window).
        if self._clutch_active:
            state = "PINCH_OVERRIDE" if pinch_override else "FIST_CLUTCH"
            reason = "ACTIVE_PINCH" if pinch_override else "FIST_CLUTCH"
            return self._snapshot(
                active=True,
                raw=anchor,
                frozen=True,
                comfort_warning=comfort_warning,
                movement_state=state,
                suppress_reason=reason,
            )

        if anchor is None:
            return self._snapshot(
                active=True,
                movement_state="ANCHOR_UNAVAILABLE",
                suppress_reason="ANCHOR_UNAVAILABLE",
                comfort_warning=comfort_warning,
            )

        # Glitch/outlier guard on the raw anchor jump (per-frame).
        if (
            self._prev_raw is not None
            and _pt_dist(self._prev_raw, anchor) > self._outlier_max_jump
        ):
            self._outlier_count += 1
            self._reset_hand_baseline()
            self._prev_raw = anchor
            if self._tracking_mode is TrackingMode.RELATIVE:
                # Reject + park: cursor stays, next valid frame resumes.
                return self._snapshot(
                    active=True,
                    raw=anchor,
                    comfort_warning=comfort_warning,
                    movement_state="OUTLIER_REJECTED",
                    suppress_reason="RAW_JUMP",
                    outlier_rejected=True,
                )
            # ABSOLUTE: continue; the reset filters re-anchor to the new raw
            # this frame (no intermediate drag positions).

        self._prev_raw = anchor

        if self._tracking_mode is TrackingMode.ABSOLUTE:
            return self._update_absolute(
                anchor,
                dt,
                comfort_warning,
                override_state=switch_suppress,
                suppress_reason=switch_suppress or "",
                # ABSOLUTE is a legacy/comparison path with no hand-delta
                # tracking at all, so scroll (which needs the hand delta)
                # only ever freezes it exactly like a click pinch lock; it
                # does not distinguish the two the way RELATIVE mode does.
                pinch_locked=pinch_locked or scroll_locked,
            )
        override = "PINCH_OVERRIDE" if pinch_override else switch_suppress
        return self._update_relative(
            anchor,
            dt,
            comfort_warning,
            override_state=override,
            suppress_reason=switch_suppress or "",
            pinch_locked=pinch_locked,
            scroll_locked=scroll_locked,
        )

    # -- ABSOLUTE path (Phase 3, kept for comparison) -------------------

    def _update_absolute(
        self,
        anchor: NormalizedPoint,
        dt: float,
        comfort_warning: bool,
        override_state: str | None = None,
        suppress_reason: str = "",
        pinch_locked: bool = False,
    ) -> CursorSnapshot:
        if pinch_locked:
            return self._snapshot(
                active=True,
                raw=anchor,
                comfort_warning=comfort_warning,
                movement_state="PINCH_LOCK",
                suppress_reason="PINCH_LOCK",
            )
        raw_mapped = self._mapping.map(anchor)
        velocity = 0.0
        if self._prev_mapped is not None:
            velocity = hypot(raw_mapped.x - self._prev_mapped.x, raw_mapped.y - self._prev_mapped.y) / dt
        self._prev_mapped = raw_mapped

        target = VirtualScreenPoint(
            self._fx.update(raw_mapped.x, dt),
            self._fy.update(raw_mapped.y, dt),
        )
        shaped = self._shaper.apply(self._emit, target, dt, velocity)
        stepped = self._dead_zone.update(shaped)
        if stepped is None:
            return self._snapshot(
                active=True,
                raw=NormalizedPoint(raw_mapped.x, raw_mapped.y),
                velocity=velocity,
                comfort_warning=comfort_warning,
                movement_state=override_state or "DEAD_ZONE",
                suppress_reason=suppress_reason or "DEAD_ZONE",
            )
        prev_emit = self._emit
        self._emit = stepped
        self._cursor_pos = stepped
        delta = pre_emit_distance(prev_emit, self._emit)
        base_state = "MOVING" if delta > 0 else "STATIC"
        return self._snapshot(
            active=True,
            raw=NormalizedPoint(raw_mapped.x, raw_mapped.y),
            velocity=velocity,
            delta=delta,
            comfort_warning=comfort_warning,
            hand_dx=0.0,
            hand_dy=0.0,
            gain=self._shaper.gain(velocity),
            cursor_dx=0.0,
            cursor_dy=0.0,
            movement_state=override_state or base_state,
            suppress_reason=suppress_reason,
        )

    # -- RELATIVE path (Phase 3.1) --------------------------------------

    def _reject_frame(
        self,
        anchor: NormalizedPoint,
        comfort_warning: bool,
        reason: str,
    ) -> CursorSnapshot:
        """Outlier/zigzag rejection: keep cursor, rebaseline, resume next frame."""
        if reason == "DIRECTION_FLIP":
            self._flip_guard_count += 1
        else:
            self._outlier_count += 1
        self._reset_hand_baseline()
        self._prev_raw = anchor
        return self._snapshot(
            active=True,
            raw=anchor,
            comfort_warning=comfort_warning,
            movement_state="OUTLIER_REJECTED",
            suppress_reason=reason,
            outlier_rejected=True,
        )

    def _update_relative(
        self,
        anchor: NormalizedPoint,
        dt: float,
        comfort_warning: bool,
        override_state: str | None = None,
        suppress_reason: str = "",
        pinch_locked: bool = False,
        scroll_locked: bool = False,
    ) -> CursorSnapshot:
        # One Euro filter the hand anchor.
        fx_out = self._fx.update(anchor.x, dt)
        fy_out = self._fy.update(anchor.y, dt)
        filtered = NormalizedPoint(fx_out, fy_out)

        if self._prev_filtered_hand is None:
            self._prev_filtered_hand = filtered
            self._prev_filtered_dx = 0.0
            self._prev_filtered_dy = 0.0
            self._flip_alt = 0
            state = "HAND_SWITCH" if suppress_reason == "HAND_SWITCH" else "REBASELINE"
            return self._snapshot(
                active=True,
                raw=anchor,
                velocity=0.0,
                delta=0.0,
                comfort_warning=comfort_warning,
                hand_dx=0.0,
                hand_dy=0.0,
                gain=self._shaper.relative_gain(0.0),
                cursor_dx=0.0,
                cursor_dy=0.0,
                movement_state=state,
                suppress_reason=suppress_reason or "BASELINE",
            )

        if scroll_locked:
            # Unlike the click pinch lock, the real hand delta is still
            # reported (Session's ScrollController needs it to compute scroll
            # amount); only the on-screen cursor movement is zeroed, so the
            # pointer stays put while the hand drives scrolling instead.
            dx = filtered.x - self._prev_filtered_hand.x
            dy = filtered.y - self._prev_filtered_hand.y
            self._prev_filtered_hand = filtered
            self._prev_filtered_dx = dx
            self._prev_filtered_dy = dy
            return self._snapshot(
                active=True,
                raw=anchor,
                comfort_warning=comfort_warning,
                hand_dx=dx,
                hand_dy=dy,
                cursor_dx=0.0,
                cursor_dy=0.0,
                movement_state="SCROLL",
                suppress_reason="SCROLL",
            )

        if pinch_locked:
            # Keep tracking the hand so the filters stay current, but emit no
            # cursor movement: when the lock lifts there is no accumulated
            # jump because the baseline moved with the hand.
            self._prev_filtered_hand = filtered
            self._prev_filtered_dx = 0.0
            self._prev_filtered_dy = 0.0
            return self._snapshot(
                active=True,
                raw=anchor,
                comfort_warning=comfort_warning,
                movement_state="PINCH_LOCK",
                suppress_reason="PINCH_LOCK",
            )

        if self._prev_filtered_hand is None:
            # First frame after clutch/baseline -> no delta, establish baseline.
            self._prev_filtered_hand = filtered
            self._prev_filtered_dx = 0.0
            self._prev_filtered_dy = 0.0
            self._flip_alt = 0
            state = "HAND_SWITCH" if suppress_reason == "HAND_SWITCH" else "REBASELINE"
            return self._snapshot(
                active=True,
                raw=anchor,
                velocity=0.0,
                delta=0.0,
                comfort_warning=comfort_warning,
                hand_dx=0.0,
                hand_dy=0.0,
                gain=self._shaper.relative_gain(0.0),
                cursor_dx=0.0,
                cursor_dy=0.0,
                movement_state=state,
                suppress_reason=suppress_reason or "BASELINE",
            )

        hand_dx = filtered.x - self._prev_filtered_hand.x
        hand_dy = filtered.y - self._prev_filtered_hand.y
        hand_delta = hypot(hand_dx, hand_dy)
        speed_raw = hand_delta / dt if dt > _MIN_DT else 0.0

        # Implausible filtered-hand speed -> reject (not magnified by gain).
        if speed_raw > self._outlier_max_speed:
            return self._reject_frame(anchor, comfort_warning, "HAND_SPEED")

        # Direction-flip / zigzag guard: rapid high-amplitude alternation.
        if (
            self._flip_guard
            and abs(hand_dx) >= self._flip_amp_threshold
            and abs(self._prev_filtered_dx) >= self._flip_amp_threshold
            and (hand_dx > 0) != (self._prev_filtered_dx > 0)
        ) or (
            self._flip_guard
            and abs(hand_dy) >= self._flip_amp_threshold
            and abs(self._prev_filtered_dy) >= self._flip_amp_threshold
            and (hand_dy > 0) != (self._prev_filtered_dy > 0)
        ):
            self._flip_alt += 1
        else:
            self._flip_alt = 0
        if self._flip_alt >= self._flip_max_alt:
            self._flip_alt = 0
            return self._reject_frame(anchor, comfort_warning, "DIRECTION_FLIP")

        # Dead zone on hand delta (jitter suppression).
        dead_zone_active = hand_delta < self._dead_zone_val
        if dead_zone_active:
            hand_dx = 0.0
            hand_dy = 0.0
            hand_delta = 0.0

        speed = hand_delta / dt if dt > _MIN_DT else 0.0
        gain = self._shaper.relative_gain(speed)
        cursor_dx, cursor_dy = self._shaper.relative_delta(hand_dx, hand_dy, speed)

        # Subpixel accumulation + clamp.
        new_x = max(0.0, min(1.0, self._cursor_pos.x + cursor_dx))
        new_y = max(0.0, min(1.0, self._cursor_pos.y + cursor_dy))
        self._cursor_pos = VirtualScreenPoint(new_x, new_y)
        self._emit = self._cursor_pos
        self._prev_filtered_hand = filtered
        self._prev_filtered_dx = hand_dx
        self._prev_filtered_dy = hand_dy
        delta = hypot(cursor_dx, cursor_dy)

        self._speed_hist.append(speed)
        if dead_zone_active:
            movement_state = "DEAD_ZONE"
            suppress_reason = "DEAD_ZONE"
        elif delta > 0:
            movement_state = override_state or "MOVING"
            suppress_reason = ""
        else:
            movement_state = "STATIC"
            suppress_reason = ""

        return self._snapshot(
            active=True,
            raw=anchor,
            velocity=speed,
            delta=delta,
            comfort_warning=comfort_warning,
            hand_dx=hand_dx,
            hand_dy=hand_dy,
            gain=gain,
            cursor_dx=cursor_dx,
            cursor_dy=cursor_dy,
            movement_state=movement_state,
            suppress_reason=suppress_reason,
            dead_zone_active=dead_zone_active,
        )

    # -- snapshot -------------------------------------------------------

    def _snapshot(
        self,
        active: bool,
        raw: NormalizedPoint | None = None,
        velocity: float = 0.0,
        delta: float = 0.0,
        frozen: bool = False,
        comfort_warning: bool = False,
        hand_dx: float = 0.0,
        hand_dy: float = 0.0,
        gain: float = 1.0,
        cursor_dx: float = 0.0,
        cursor_dy: float = 0.0,
        movement_state: str = "STATIC",
        suppress_reason: str = "",
        dead_zone_active: bool = False,
        outlier_rejected: bool = False,
    ) -> CursorSnapshot:
        pinching = self._frame_pinching
        pos = self._emit if active else None
        if active and pos is None and self._tracking_mode is TrackingMode.RELATIVE:
            pos = self._cursor_pos

        speeds = list(self._speed_hist)

        if pinching:
            clutch_label = "DISABLED_PINCH"
        elif self._clutch_active:
            clutch_label = "ACTIVE"
        elif self._fist_fast_streak > 0:
            clutch_label = f"ARMING(fast {self._fist_fast_streak})"
        elif self._fist_streak > 0:
            clutch_label = f"ARMING({self._fist_streak})"
        else:
            clutch_label = "RELEASED"

        return CursorSnapshot(
            active=active,
            control_hand=self._control,
            raw=raw,
            position=pos,
            velocity=velocity,
            delta=delta,
            frozen=frozen or self._clutch_active,
            dt=0.0,
            region=self._region,
            tracking_mode=self._tracking_mode.value,
            anchor_mode=self._anchor_mode.value,
            hand_dx=hand_dx,
            hand_dy=hand_dy,
            gain=gain,
            cursor_dx=cursor_dx,
            cursor_dy=cursor_dy,
            comfort_warning=comfort_warning,
            movement_state=movement_state,
            suppress_reason=suppress_reason,
            base_scale=self._shaper.relative_scale,
            dead_zone_active=dead_zone_active,
            clutch_state=clutch_label,
            outlier_rejected=outlier_rejected,
            outlier_count=self._outlier_count,
            flip_guard_count=self._flip_guard_count,
            hand_switch_count=self._hand_switch_count,
            last_switch_reason=self._last_switch_reason,
            speed_p50=percentile(speeds, 0.50),
            speed_p90=percentile(speeds, 0.90),
            speed_max=percentile(speeds, 1.0),
        )
