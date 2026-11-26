"""Gesture vocabulary and value types shared across the gesture engine.

Pure Python: no OpenCV, no MediaPipe, no platform APIs.  Consumes the
project's own Hand/Landmark types rather than MediaPipe objects.

Phase 2.4: 2D evidence fields, 2D/3D conflict resolution.

  Pose (static hand shape): POINT / FIST / TWO_FINGER / OPEN_PALM / UNKNOWN
  Action (temporal contact event): PINCH_START / PINCH_HOLD / PINCH_RELEASE / NONE
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Pose(str, Enum):
    """Static hand shape classification."""

    NONE = "NONE"
    UNKNOWN = "UNKNOWN"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    POINT = "POINT"
    TWO_FINGER = "TWO_FINGER"


class Action(str, Enum):
    """Temporal contact events (detected by action state machine)."""

    NONE = "NONE"
    PINCH_START = "PINCH_START"
    PINCH_HOLD = "PINCH_HOLD"
    PINCH_RELEASE = "PINCH_RELEASE"


# Backward-compat combined gesture (used by old tests and overlay).
class Gesture(str, Enum):
    """Combined gesture output.  Deprecated for new code; prefer Pose+Action."""

    NONE = "NONE"
    UNKNOWN = "UNKNOWN"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    POINT = "POINT"
    TWO_FINGER = "TWO_FINGER"
    PINCH = "PINCH"
    MIDDLE_PINCH = "MIDDLE_PINCH"


@dataclass(frozen=True)
class HandFeatures:
    """Per-frame geometric measurements extracted from one hand's landmarks.

    Phase 2.4: adds2D/3D evidence scores for point and fist, and a
    fist_veto flag for conflict resolution.
    """

    # Binary extension flags (from PIP joint angle >= threshold).
    index_extended: bool
    middle_extended: bool
    ring_extended: bool
    pinky_extended: bool

    # Hybrid pinch ratios.
    pinch_ratio: float | None
    middle_pinch_ratio: float | None

    # Separate 2D and 3D pinch ratios.
    pinch_2d: float | None
    pinch_3d: float | None
    middle_pinch_2d: float | None
    middle_pinch_3d: float | None

    # Normalized thumb-to-fingertip contact distances [0,1].
    thumb_index_dist: float
    thumb_middle_dist: float
    thumb_ring_dist: float
    thumb_pinky_dist: float

    # Continuous curl scores [0=extended, 1=curled].
    index_curl: float
    middle_curl: float
    ring_curl: float
    pinky_curl: float

    avg_finger_curl: float
    thumb_extended: bool
    fist: bool

    # Per-gesture scores (all [0, 1]).
    point_score: float
    fist_score: float
    pinch_score: float
    middle_pinch_score: float
    two_finger_score: float
    open_palm_score: float

    # 2D pinch contact score for action detector (0=far, 1=touching).
    pinch_contact_2d: float = 0.0
    # 3D support: 1.0 if 3D also close, 0.0 if 3D disagrees.
    pinch_support_3d: float = 0.0

    # T19: thumb<->middle contact score for the right-click channel, mirroring
    # pinch_contact_2d / pinch_support_3d above.
    middle_pinch_contact_2d: float = 0.0
    middle_pinch_support_3d: float = 0.0

    # T20: thumb<->ring contact score for the scroll-mode channel.
    ring_pinch_contact_2d: float = 0.0
    ring_pinch_support_3d: float = 0.0

    # Phase 2.4: 2D image-space evidence for POINT and FIST.
    # Computed from fingertip-to-palm distances in image coordinates.
    point_2d_evidence: float = 0.0  # [0,1] how much 2D image says POINT
    fist_2d_evidence: float = 0.0   # [0,1] how much 2D image says FIST
    point_3d_evidence: float = 0.0  # [0,1] how much 3D world says POINT
    fist_3d_evidence: float = 0.0   # [0,1] how much 3D world says FIST

    # Phase 2.4: veto flag -- when 2D strongly contradicts 3D FIST.
    fist_veto: bool = False

    # Phase 2.7: margin-gated veto detail for the debug overlay.
    # reason is "POINT_ADVANTAGE" when suppressed, else "NONE";
    # margin = point_2d_evidence - fist_2d_evidence.
    fist_veto_reason: str = ""
    fist_veto_margin: float = 0.0

    # Phase 2.5: local fingertip gap feature (normalized by distal phalanx).
    thumb_index_local_gap: float = 0.0
    # T19: thumb<->middle local fingertip gap, for the right-click channel.
    thumb_middle_local_gap: float = 0.0
    # T20: thumb<->ring local fingertip gap, for the scroll-mode channel.
    thumb_ring_local_gap: float = 0.0

    # Drag reliability: tilt-invariant world-space readings per pinch
    # channel, used only to keep an ALREADY-held pinch held (never to arm
    # one). None when the hand has no world landmarks.
    # contact_3d = thumb tip to fingertip distance / wrist-to-middle-MCP.
    # reach_3d   = fingertip to its own MCP / wrist-to-middle-MCP (high for
    #              a pinch "O", low for a finger curled into a fist).
    pinch_contact_3d: float | None = None
    index_reach_3d: float | None = None
    middle_pinch_contact_3d: float | None = None
    middle_reach_3d: float | None = None
    ring_pinch_contact_3d: float | None = None
    ring_reach_3d: float | None = None

    @property
    def middle_folded(self) -> bool:
        return not self.middle_extended

    @property
    def thumb_curled(self) -> bool:
        return not self.thumb_extended


@dataclass(frozen=True)
class GestureReading:
    """Engine output for one hand in one frame.

    Phase 2.4: adds 2D/3D evidence fields for debug overlay.
    """

    gesture: Gesture
    """Combined legacy output. Downstream should prefer pose+action."""
    raw_gesture: Gesture
    """Single-frame legacy classification before debouncing."""

    # Phase 2.3: separated pose and action.
    pose: Pose = Pose.UNKNOWN
    """Static hand shape."""
    action: Action = Action.NONE
    """Temporal contact event (index/thumb pinch -> left click)."""
    middle_action: Action = Action.NONE
    """Temporal contact event (middle/thumb pinch -> right click, T19)."""

    pinch_ratio: float | None = None
    middle_pinch_ratio: float | None = None
    index_extended: bool = False
    middle_extended: bool = False
    ring_extended: bool = False
    pinky_extended: bool = False

    # Separate 2D/3D pinch ratios for debug overlay.
    pinch_2d: float | None = None
    pinch_3d: float | None = None
    middle_pinch_2d: float | None = None
    middle_pinch_3d: float | None = None

    # Contact distances for debug overlay.
    thumb_index_dist: float = 1.0
    thumb_middle_dist: float = 1.0
    thumb_ring_dist: float = 1.0
    thumb_pinky_dist: float = 1.0

    # Per-gesture scores.
    point_score: float = 0.0
    fist_score: float = 0.0
    pinch_score: float = 0.0
    middle_pinch_score: float = 0.0
    two_finger_score: float = 0.0
    open_palm_score: float = 0.0

    # Curl scores.
    index_curl: float = 0.0
    middle_curl: float = 0.0
    ring_curl: float = 0.0
    pinky_curl: float = 0.0

    # Pinch action debug.
    pinch_contact_2d: float = 0.0
    pinch_support_3d: float = 0.0
    pinch_state: str = ""

    # T19: middle-pinch (right click) debug.
    middle_pinch_contact_2d: float = 0.0
    middle_pinch_support_3d: float = 0.0
    middle_pinch_state: str = ""
    thumb_middle_local_gap: float = 0.0

    # T20: ring-pinch (scroll mode) debug.
    ring_pinch_contact_2d: float = 0.0
    ring_pinch_support_3d: float = 0.0
    ring_pinch_state: str = ""
    thumb_ring_local_gap: float = 0.0
    scroll_pose_active: bool = False
    """True while the ring channel is PINCHED/HOLD (thumb+ring held)."""

    # Phase 2.4: 2D/3D evidence for debug overlay.
    point_2d_evidence: float = 0.0
    point_3d_evidence: float = 0.0
    fist_2d_evidence: float = 0.0
    fist_3d_evidence: float = 0.0
    fist_veto: bool = False

    # Phase 2.7: margin-gated veto detail for the debug overlay.
    fist_veto_reason: str = ""
    fist_veto_margin: float = 0.0

    # Phase 2.5: local fingertip gap feature for debug overlay.
    thumb_index_local_gap: float = 0.0

    # Drag reliability (docs/analysis/DRAG_RELIABILITY.md).
    pinch_contact_3d: float | None = None
    index_reach_3d: float | None = None
    pinch_hold_rescued_3d: bool = False
    """This frame's index hold was kept only by the tilt-invariant 3D test."""
    pinch_end_reason: str = ""
    """Why the index pinch last ended: "opened", "fist", "interrupted", or ""."""
    pinch_genuine_3d: bool = False
    """The world landmarks confirm a held index pinch (tips touch, finger
    reaching out) -- i.e. whatever the pose classifier says, this is not a fist."""
    any_pinch_held: bool = False
    """Some channel (index/middle/ring) is PINCHED/HOLD/RELEASING."""

    # Fist clutch fast path (docs/analysis/INTERACTION_MODEL.md).
    pose_instant: Pose = Pose.UNKNOWN
    """This frame's pose from the raw landmarks, classified with the same
    scores, veto and thresholds as ``pose`` but without its temporal
    smoothing. ``pose`` trails a change of hand shape by about three frames;
    this one does not."""
    fist_now: bool = False
    """FIST by the smoothed OR the instantaneous classification. Pinch arming
    is blocked and a curled-finger hold released on it (both safe-side
    uses)."""
    fist_closing: bool = False
    """The instantaneous classification reads FIST AND this hand was open
    (average curl under config.FIST_AVG_CURL) within the last
    config.CURSOR_FIST_CLOSING_WINDOW_FRAMES frames: a hand that is closing
    into a fist right now, as opposed to one sitting in a fist-like pose.
    The clutch's fast path reads this."""
    tip_pinch: bool = False
    """Thumb tip on the index tip with the index reaching out
    (config.PINCH_TIP_MIN_REACH_3D): a pinch, so neither fist signal is set
    on this frame even if the pose classifier reads FIST."""


@dataclass(frozen=True)
class CalibrationProfile:
    """Calibrated pinch thresholds, overridden at runtime from real data.

    Defaults mirror the static config so that a profile is always usable,
    but when real calibration data exists these are replaced with
    data-derived values (ENTER separates TOUCH from NEAR; EXIT is derived
    from the NEAR distribution with hysteresis ENTER < EXIT preserved).
    """

    contact_enter_2d: float = 0.35
    contact_exit_2d: float = 0.50
    local_gap_enter: float = 0.8

    # T18: pose classification thresholds, derived from a real per-user
    # confusion matrix rather than the fixed config defaults. Optional so an
    # existing pinch-only profile keeps loading unchanged.
    min_pose_score: float | None = None
    pose_min_margin: float | None = None
    pose_confusion: dict[str, dict[str, int]] | None = None
    """Rows are the pose the user was asked to hold, columns what was
    classified. Diagnostic only; the engine never reads it."""

    # T19: middle-finger pinch (right click) thresholds. The middle finger
    # is longer than the index, so its contact distances need their own
    # calibration; absent means "not calibrated" and right click stays off.
    middle_contact_enter_2d: float | None = None
    middle_contact_exit_2d: float | None = None
    middle_local_gap_enter: float | None = None

    # T20: ring-finger pinch (scroll mode) thresholds. Absent means "not
    # calibrated" and scroll stays off, same fail-closed default as T19.
    ring_contact_enter_2d: float | None = None
    ring_contact_exit_2d: float | None = None
    ring_local_gap_enter: float | None = None
