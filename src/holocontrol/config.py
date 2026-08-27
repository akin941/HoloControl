"""Runtime configuration for HoloControl.

Every tunable lives here as a plain constant. No environment variable
parsing yet -- fixed profile so behavior is fully predictable and auditable.

Security note: this module must never grow secrets, network endpoints other
than the pinned MediaPipe model URL, or user-identifying data.

Phase 2.4: Added 2D evidence thresholds, temporal trajectory, and hold safety.
"""

from __future__ import annotations

# Camera capture profile (AVFoundation via OpenCV on macOS).
CAMERA_DEVICE: int = 0
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
TARGET_FPS: int = 30

# Hand tracking.
MAX_NUM_HANDS: int = 2
MIN_DETECTION_CONFIDENCE: float = 0.5
MIN_PRESENCE_CONFIDENCE: float = 0.5
MIN_TRACKING_CONFIDENCE: float = 0.5

# Debug overlay.
WINDOW_NAME: str = "HOLOCONTROL - VISION DEBUG"
OVERLAY_LINE_SPACING: int = 22

# Gesture engine.  All ratios are distances divided by hand scale
# (wrist <-> middle MCP), so they are camera-distance invariant.
PINCH_ENTER_RATIO: float = 0.30
PINCH_EXIT_RATIO: float = 0.45
MIDDLE_PINCH_ENTER_RATIO: float = 0.30
MIDDLE_PINCH_EXIT_RATIO: float = 0.45

# Consecutive frames required to confirm any gesture edge.
GESTURE_CONFIRM_FRAMES: int = 3

# 3D curl score thresholds (degrees at PIP joint).
PIP_EXTENDED_THRESHOLD: float = 145.0
PIP_CURLED_THRESHOLD: float = 120.0

# Thumb: extended threshold based on tip-vs-IP wrist distance ratio.
THUMB_EXTENDED_RATIO: float = 0.9

# FIST: average curl score of 4 non-thumb fingers must exceed this.
FIST_AVG_CURL: float = 0.55

# PINCH gating: index finger must not be too curled for pinch.
INDEX_MAX_CURL_FOR_PINCH: float = 0.7

# Contact distance threshold.
CLOSE_FINGER_RATIO: float = 0.45

# Minimum gesture score after smoothing.
MIN_GESTURE_SCORE: float = 0.35

# EMA alpha for temporal score smoothing.
EMA_ALPHA: float = 0.4

# ------------------------------------------------------------------ #
# Phase 2.3: Pose / Action Separation
# ------------------------------------------------------------------ #

# Pose classification: minimum margin between winner and second-place.
POSE_MIN_SCORE: float = 0.25
POSE_MIN_MARGIN: float = 0.15

# 2D contact thresholds for pinch action state machine.
PINCH_CONTACT_ENTER_2D: float = 0.35
PINCH_CONTACT_EXIT_2D: float = 0.50

# Frames to hold contact before arming PINCH action.
PINCH_ACTION_CONFIRM_FRAMES: int = 3

# 3D corroboration bonus.
PINCH_3D_SUPPORT_BONUS: float = 0.15

# Pose gating: PINCH action cannot arm from these poses.
PINCH_POSE_GATING: bool = True

# ------------------------------------------------------------------ #
# Phase 2.4: Real Camera Calibration + 2D Pose Veto
# ------------------------------------------------------------------ #

# 2D evidence thresholds for FIST veto.
# When point_2d_evidence > this AND fist_score > this -> veto FIST.
FIST_VETO_POINT_2D_THRESHOLD: float = 0.5
FIST_VETO_FIST_SCORE_THRESHOLD: float = 0.5

# 2D/3D irreconcilable conflict: prefer UNKNOWN.
CONFLICT_POINT_2D_THRESHOLD: float = 0.6
CONFLICT_FIST_3D_THRESHOLD: float = 0.6
CONFLICT_POINT_3D_THRESHOLD: float = 0.3
CONFLICT_FIST_2D_THRESHOLD: float = 0.3

# ------------------------------------------------------------------ #
# Phase 2.7: Multi-evidence 2D POINT vs FIST veto correctness
# ------------------------------------------------------------------ #

# POINT2D sub-evidence denominators (distances in hand-scale units).
# The index must satisfy BOTH independent "genuinely pointing" gates
# before any other component can build strong POINT evidence, so a single
# noisy 2D feature (e.g. the index being the longest curled finger inside
# a real FIST) can never veto a real FIST.
POINT2D_INDEX_EXT_DENOM: float = 0.6
POINT2D_CHAIN_DENOM: float = 0.6
POINT2D_INDEX_LEAD_DENOM: float = 0.2
POINT2D_OTHERS_FOLD_DENOM: float = 0.4
# Minimum independent index-extension (A) and index-chain straightness (D).
POINT2D_MIN_INDEX_EXT: float = 0.25
POINT2D_MIN_CHAIN_EXT: float = 0.20
# When the A/D gates fail, POINT2D is damped so "others curled" alone flatlines.
POINT2D_GATE_DAMP: float = 0.35

# Projection-reliability gate: when the projected finger axis is short
# relative to the projected palm width (hand pointing toward/away from the
# camera), normalized tip-to-MCP distances inflate and 2D extension evidence
# becomes meaningless.  POINT2D is damped below this ratio so an end-on FIST
# can never be vetoed by a foreshortened projection.
POINT2D_MIN_FINGER_AXIS_RATIO: float = 0.6

# FIST suppression margin: FIST is only vetoed when POINT2D is strong AND
# clearly exceeds FIST2D by at least this margin.  Without the margin gate
# a single elevated 2D feature could suppress a true FIST.
FIST_VETO_MIN_POINT_ADVANTAGE: float = 0.30

# Temporal trajectory: closing trend must show ratio decreasing.
# Number of frames to check for decreasing trajectory.
PINCH_TRAJECTORY_FRAMES: int = 5
# Maximum allowed increase in contact_2d over trajectory window.
# If contact_2d increased by more than this, it's not closing.
PINCH_TRAJECTORY_MAX_INCREASE: float = 0.15

# Hold flicker safety: EXIT must be confirmed over multiple frames
# while in HOLD state before transitioning to RELEASING.
PINCH_HOLD_EXIT_CONFIRM_FRAMES: int = 2

# ------------------------------------------------------------------ #
# Phase 2.5: Pinch Contact Calibration Correctness
# ------------------------------------------------------------------ #

# Local fingertip gap: normalized by mean distal phalanx length.
# A fingertip-pair at genuine contact produces a local gap well below 1.0
# (gap is a small fraction of the distal phalanx).  This is the default
# upper bound used by the contact detector when calibration is unavailable.
# Real calibration replaces this with a data-derived threshold.
PINCH_LOCAL_GAP_ENTER_DEFAULT: float = 0.8

# When local gap is below this, it is considered "contact-like" regardless
# of the global ratio (used by the calibrated decision fusion).
PINCH_LOCAL_GAP_CONTACT_CAP: float = 1.0

# Min frames a hand must be continuously present before its trajectory is
# trusted for pinch arming (calibration warm-up discard uses its own count).
PINCH_CALIB_WARMUP_FRAMES: int = 20
PINCH_CALIB_SAMPLE_FRAMES: int = 90

# Sample acceptance: minimum hand scale (in normalized image units) below
# which landmark geometry is unreliable.
PINCH_CALIB_MIN_HAND_SCALE: float = 0.03

# Maximum frame-to-frame landmark jump (normalized image units) before a
# sample is rejected as a tracking glitch.
PINCH_CALIB_MAX_JUMP: float = 0.25

# Minimum tracking confidence required to accept a calibration sample.
PINCH_CALIB_MIN_TRACKING_CONFIDENCE: float = 0.5

# Outlier filtering: samples beyond this multiple of the IQR are rejected.
PINCH_CALIB_OUTLIER_K: float = 1.5

# Separability: when this fraction of NEAR samples fall below the candidate
# ENTER threshold, the calibration is flagged POOR.
PINCH_CALIB_MAX_NEAR_FP_RATE: float = 0.02  # 2%

# Minimum TOUCH recall required for a recommended ENTER.  A threshold that
# keeps false positives at 0 but misses most real touches is unusable, so
# below this the calibration is also reported NOT SEPARABLE.
PINCH_CALIB_MIN_TOUCH_RECALL: float = 0.90

# Threshold optimizer cost weights (false positives are far worse than
# false negatives because a false positive becomes a mouse click).
PINCH_CALIB_FP_COST: float = 10.0
PINCH_CALIB_FN_COST: float = 1.0
