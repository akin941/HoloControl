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
# The debug overlay is drawn on a display-only canvas at least this tall. At
# the 640x480 capture size the cursor panel alone (~33 lines x 22 px, ~50 with
# the button sections) was taller than the frame, and because it is anchored
# to the bottom its first lines were drawn above the top edge and never seen.
# 900 px fits ~40 lines per column and a 1200x900 window on a 13" MacBook.
# Panels that still do not fit wrap into extra columns instead of clipping.
OVERLAY_CANVAS_MIN_HEIGHT: int = 900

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

# EMA alpha for the landmarks the POSE classifier sees (not the pinch
# detector, which keeps raw landmarks for click latency). Smoothing the
# landmarks before the extended/curled gates averages noise out before it
# can cross a gate; the score EMA above can only average gate outcomes (0/1),
# which is what turned noisy open palms into UNKNOWN/POINT. 0.4 halves
# independent per-frame noise (sd factor sqrt(a / (2 - a)) = 0.5) for about
# one extra frame of pose latency (docs/analysis/POSE_CLASSIFIER.md). An
# average of two poses of a rigid straight finger is still straight, so the
# lag during rotation does not bend fingers.
POSE_LANDMARK_EMA_ALPHA: float = 0.4

# ------------------------------------------------------------------ #
# Phase 2.3: Pose / Action Separation
# ------------------------------------------------------------------ #

# Pose classification: minimum margin between winner and second-place.
POSE_MIN_SCORE: float = 0.25
POSE_MIN_MARGIN: float = 0.15
# Upper bound on a calibrated POSE_MIN_MARGIN (T18 profiles). The margin is
# winner minus runner-up, both in [0, 1], so a value >= 1 can never be met and
# turns every pose into UNKNOWN -- which is what a real calibration produced
# (1.05) when some frames were CONFIDENTLY misclassified: OPEN_PALM and FIST
# then never registered. A margin
# threshold only resolves ambiguous frames; a confidently wrong one means the
# classifier cannot tell those poses apart, which calibration reports instead.
# 0.5 already demands the runner-up score under half the winner's.
POSE_MIN_MARGIN_MAX: float = 0.5
# ...and the calibrated margin may not reject more than this fraction of the
# frames the classifier got RIGHT during calibration.
POSE_CALIB_MAX_CORRECT_REJECTION: float = 0.10

# 2D contact thresholds for pinch action state machine.
PINCH_CONTACT_ENTER_2D: float = 0.35
PINCH_CONTACT_EXIT_2D: float = 0.50

# Frames to hold contact before arming PINCH action -- used as-is by the
# middle (right-click) and ring (scroll) channels, whose contact noise has not
# been measured; the index channel uses the PINCH_INDEX_* counts below.
PINCH_ACTION_CONFIRM_FRAMES: int = 3

# Index (left button) pinch timing (docs/analysis/INTERACTION_MODEL.md).
# A pinch is a mouse button: contact -> mouseDown, open -> mouseUp, so a fast
# double pinch must become two DOWN/UP cycles. The old 3 + 3 contact frames
# before PINCH_START and 2 + 3 open frames before PINCH_RELEASE made that
# impossible: replaying the owner's real landmarks at 30 fps, any pinch with
# under 200 ms of contact produced no click at all, and a 67 ms opening merged
# two pinches into one (at 15 fps even a 267 ms pinch never clicked).
#
# Onset: FAR_ARMED -> CLOSING on the first contact frame, PINCH_START on the
# second consecutive one. Measured basis: in 840 real non-pinch frames (the
# 4 x 110-frame pose calibration + a 23 s live session) a frame that passes
# the calibrated contact test outside a real pinch only ever happened inside
# a fist, in runs of at most ONE frame when not blocked -- and a fist now
# blocks arming on the frame it is seen (GestureReading.fist_now). Two
# consecutive frames therefore keep a 2x margin over the longest false run.
PINCH_INDEX_ARM_FRAMES: int = 1
PINCH_INDEX_CONFIRM_FRAMES: int = 1
# Release of a pinch that has NOT become a drag: RELEASING on the first frame
# that is neither 2D- nor 3D-held, PINCH_RELEASE on the second. In the same
# real session no held pinch ever produced a single not-held frame before the
# fingers really opened, and a real opening reads fully open (contact 1.0,
# 3D contact >= 0.78 vs <= 0.49 held) within one or two frames.
PINCH_INDEX_CLICK_EXIT_FRAMES: int = 1
PINCH_INDEX_CLICK_RELEASE_FRAMES: int = 1
# Once the held pinch has become a DRAG -- the cursor has travelled more than
# a clean click may (CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS, the same line the
# double-click logic draws between a click and a drag) -- release keeps the
# unchanged drag-grade confirmation: PINCH_HOLD_EXIT_CONFIRM_FRAMES in HOLD,
# then PINCH_ACTION_CONFIRM_FRAMES in RELEASING. A moving hand is where
# tracking noise lives, and a dropped drag is the failure the owner reported
# first (docs/analysis/DRAG_RELIABILITY.md), so drags are not made faster.
#
# A pinch held longer than this also counts as a drag. The 150 ms pinch lock
# freezes the cursor right after mouseDown, so a slow drag builds no travel
# at first, and a still press-and-hold never does; both deserve the drag's
# release protection. Every click cadence measured on the owner's landmarks
# (contact 67-267 ms, docs/analysis/INTERACTION_MODEL.md) stays below 0.3 s,
# so quick clicks and double-clicks keep the fast release.
PINCH_INDEX_CLICK_MAX_HOLD_SECONDS: float = 0.3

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
# Drag reliability: keeping an established pinch held
# (docs/analysis/DRAG_RELIABILITY.md)
# ------------------------------------------------------------------ #
# Everything in this section only affects a pinch that is ALREADY held
# (PINCHED / HOLD / RELEASING). Arming a new pinch is unchanged, so none of
# it can create a click that the calibrated ENTER threshold would not.

# Floor for the release threshold of an established hold, as a multiple of
# ENTER. Calibration measures EXIT on a still hand; a moving, tilting hand is
# noisier, and the calibrated band can be very narrow (the user's profile:
# ENTER 0.1857 / EXIT 0.2006, an 8% band). 1.25 keeps a touching pinch held up
# to ~50 degrees of palm pitch in the tilt experiment (contact_2d 0.144 -> 0.217
# at 50 degrees) while a genuinely opened pinch (0.51+) still clears it by 2x.
# Reasoned from synthetic geometry, not yet from a real-camera trace.
PINCH_HOLD_EXIT_MIN_RATIO: float = 1.25

# 3D rescue: while held, a frame whose 2D reading has drifted above the hold
# threshold still counts as touching when the metric world landmarks say the
# fingertips touch. The 3D ratio (tip distance / wrist-to-middle-MCP, both in
# world space) is invariant to hand tilt, unlike the 2D one: in the tilt
# experiment a touching pinch read 0.144 and an opened one 0.513 at every
# pitch. 0.35 is the value the 3D "support" signal already uses for "3D agrees
# close" (PINCH_CONTACT_ENTER_2D), roughly the midpoint of those two readings.
PINCH_HOLD_EXIT_3D: float = 0.35

# The 3D rescue alone would also accept a closed fist (tip-to-tip read 0.216 in
# the same experiment), so it additionally requires the pinching finger to be
# reaching out: its tip-to-MCP distance over palm length (3D, tilt-invariant)
# was 0.856 for a pinch and 0.457 for a fist. The rescue needs >= 0.65; a held
# pinch is released outright when the pose is FIST and reach is <= 0.55, so
# closing the hand into a fist always ends a drag. Between the two, neither
# rule applies and the plain 2D decision stands.
PINCH_HOLD_MIN_REACH_3D: float = 0.65
PINCH_FIST_MAX_REACH_3D: float = 0.55

# Tip contact overrides FIST (docs/analysis/REAL_SESSION_2026_10.md). Many
# people pinch with the other three fingers curled; the pose classifier then
# reads the hand as FIST, and in the owner's real 182 s session that ended 6
# held pinches as "fist", turned held pinches into 1-4 s clutches and blocked
# new pinches from arming. What separates that pinch from a real fist is the
# index: in a pinch its tip meets the thumb tip (the calibrated contact test
# passes) while the finger still reaches out. Across every real fist frame
# recorded (78 live + 110 calibration) a frame passing the contact test had
# reach <= 0.45; the curled-finger pinches had median reach 0.51-0.53. So a
# frame passing the calibrated (arming) contact test -- the test those real
# fist frames were measured with, also while a pinch is held -- AND reach
# above this is a pinch, never a
# fist. 0.50 keeps a margin over the highest reach any real fist frame with
# tip contact showed (0.45; the synthetic kinematic fist reads 0.457), because
# a wrong call costs a click from a fist, or a fist that does not end a drag.
# At 0.45 the rule would rescue 189 of 280 mis-clutched frames; at 0.50 it
# rescues 107. The labelled gesture bench (holocontrol.bench) is what can
# justify moving it.
PINCH_TIP_MIN_REACH_3D: float = 0.50

# Tracking dropout bridge: MediaPipe routinely loses a fast-moving hand for a
# frame or two. While a pinch is held, a hand that vanishes is bridged by
# re-using its last landmarks for the gesture state (button kept, cursor held
# exactly still and re-baselined when the hand returns) for at most this
# long; past it, the ordinary hand-loss emergency release runs. 0.15 s is
# ~4-5 frames at 30 fps: longer than a typical 1-3 frame dropout, short enough
# that a hand genuinely leaving the frame still releases the button promptly.
HAND_DROPOUT_GRACE_SECONDS: float = 0.15

# No picture for this long: a mouse button that is held is released, as nobody can see
# whether the fingers still are. Nine pictures at 30 per second; at the 10 per second of a
# camera in a dark room one may still be missing. CHOICE. It holds while the loop waits for
# pictures: if finding the hands itself takes long, the button is released after that.
CAMERA_SILENT_SECONDS: float = 0.3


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

# ------------------------------------------------------------------ #
# Phase 3: Virtual Cursor (no OS input)
# ------------------------------------------------------------------ #

# Active camera region (normalized frame coords).  This inner rectangle maps
# onto the ENTIRE virtual screen; values outside clamp to the edges so all
# four screen corners stay reachable.
CURSOR_ACTIVE_X_MIN: float = 0.20
CURSOR_ACTIVE_X_MAX: float = 0.80
CURSOR_ACTIVE_Y_MIN: float = 0.15
CURSOR_ACTIVE_Y_MAX: float = 0.85

# Control-hand selection.
CURSOR_PREFERRED_HAND: str = "RIGHT"
# Frames a reappearing preferred hand must be continuously present before it
# takes ownership back from the fallback hand (anti-flap hysteresis).
CURSOR_HAND_SWITCH_CONFIRM_FRAMES: int = 5

# FIST -> cursor freeze (parked).  Keeps gesture layer untouched; just a
# read-only pose feed.  Useful later as a "pause" gesture.
CURSOR_FREEZE_ON_FIST: bool = True

# One Euro Filter (independent implementation, Casiez et al. 2010).
# Reference-style starting values: low min cutoff suppresses tremor at rest;
# small beta gives a modest pass-band widening with velocity.
CURSOR_MIN_CUTOFF: float = 1.0
CURSOR_BETA: float = 0.007
CURSOR_D_CUTOFF: float = 1.0

# Dead zone: ignore filtered cursor steps smaller than this (normalized
# virtual-screen units).  Derived deterministically from the real-camera
# Phase 3.2.1 calibration: STILL p98 displacement 0.00030 x 1.25 safety
# multiplier = 0.000375.  Small enough to pass real PRECISION movement
# (measured PRECISION displacement p50 = 0.00364) while suppressing tremor.
CURSOR_DEAD_ZONE: float = 0.000375

# Motion gain / acceleration: the velocity-dependent gain curve lives in
# src/holocontrol/cursor/motion.py and reads its anchors from the Phase 3.2.1
# block below.  CURSOR_MOTION_MODE / VELOCITY_LO / VELOCITY_HI are kept here as
# defaults for the legacy Phase 3 ABSOLUTE catch-up path, which is still
# reachable via tracking_mode == "ABSOLUTE" (kept for comparison).
CURSOR_MOTION_MODE: str = "ACCELERATED"
CURSOR_VELOCITY_LO: float = 0.3
CURSOR_VELOCITY_HI: float = 2.5

# Tracking-glitch guard: a single-frame raw jump above this (normalized
# virtual-screen units) resets the signal instead of dragging the cursor.
CURSOR_MAX_RAW_JUMP: float = 0.6

# Cursor trail length for --cursor-debug (memory-bounded deque).
CURSOR_TRAIL_LENGTH: int = 20

# ------------------------------------------------------------------ #
# Phase 3.1: Relative trackpad cursor (no OS input)
# ------------------------------------------------------------------ #

# Tracking mode: ABSOLUTE (camera->screen 1:1, debug/comparison) vs
# RELATIVE (trackpad-style delta accumulation, recommended default).
CURSOR_MODE: str = "RELATIVE"

# Anchor selection: PALM_CENTER (stable, Phase 3 default), INDEX_MCP,
# INDEX_MCP_HYBRID (recommended Phase 3.1 default: index MCP +
# middle MCP + small wrist contribution).
CURSOR_ANCHOR_MODE: str = "INDEX_MCP_HYBRID"

# Relative pointer acceleration (velocity-sensitive).
# Very slow -> CURSOR_MIN_GAIN (precision), very fast -> CURSOR_MAX_GAIN.
# Between ACCEL_START and ACCEL_FULL speed a power curve interpolates;
# CURSOR_BASE_GAIN scales the overall sensitivity (nominal 1:1 multiplier).
CURSOR_BASE_GAIN: float = 1.4
CURSOR_MIN_GAIN: float = 0.6
CURSOR_MAX_GAIN: float = 4.5
# Accel curve anchor points, derived deterministically from the Phase 3.2.1
# real-camera calibration (normalized units / second):
#   ACCEL_START = p90(PRECISION speed) = 0.1726 -> 0.17
#   ACCEL_FULL  = p90(FAST speed)      = 0.6615 -> 0.66
# The old defaults (0.35 / 3.0) were outside the measured working range
# (FAST p50 = 0.179, FAST max = 1.05), so the curve's fast region was never
# reached and the user could not feel acceleration.
CURSOR_ACCEL_START_SPEED: float = 0.17  # normalized units / second
CURSOR_ACCEL_FULL_SPEED: float = 0.66
CURSOR_ACCEL_EXPONENT: float = 1.8

# Comfort zone is the same rectangle as the former active region.
# In RELATIVE mode it does NOT clamp the cursor; it only drives a
# debug warning so the user can clutch (FIST) and recenter.
CURSOR_COMFORT_ZONE_X_MIN: float = CURSOR_ACTIVE_X_MIN
CURSOR_COMFORT_ZONE_X_MAX: float = CURSOR_ACTIVE_X_MAX
CURSOR_COMFORT_ZONE_Y_MIN: float = CURSOR_ACTIVE_Y_MIN
CURSOR_COMFORT_ZONE_Y_MAX: float = CURSOR_ACTIVE_Y_MAX

# Initial virtual-cursor position for RELATIVE mode (unit screen).
CURSOR_RELATIVE_INIT_X: float = 0.5
CURSOR_RELATIVE_INIT_Y: float = 0.5

# ------------------------------------------------------------------ #
# Phase 3.2: Cursor robustness + motion calibration (no OS input)
# ------------------------------------------------------------------ #

# Base sensitivity multiplier, separate from velocity acceleration.
# Finite cursor displacement is modeled as:
#   cursor_delta = hand_delta * CURSOR_RELATIVE_SCALE * relative_gain(speed)
# so total travel distance and velocity gain can be tuned independently.
CURSOR_RELATIVE_SCALE: float = 1.0

# FIST clutch (docs/analysis/INTERACTION_MODEL.md). FIST is only ever a
# clutch. Two ways in, one way out:
#
# * Slow path (unchanged): CURSOR_FIST_CLUTCH_CONFIRM_FRAMES consecutive
#   frames of the smoothed pose reading FIST.
# * Fast path: CURSOR_FIST_FAST_CONFIRM_FRAMES consecutive frames of a
#   CLOSING fist (GestureReading.fist_closing): the unsmoothed classifier
#   reads FIST and the same hand was open -- average curl under
#   FIST_AVG_CURL -- within the last CURSOR_FIST_CLOSING_WINDOW_FRAMES.
# * Out: CURSOR_FIST_RELEASE_CONFIRM_FRAMES consecutive frames with neither
#   signal; the first frame after release is a baseline (no cursor jump).
#
# Measured on the owner's real landmarks, a closing fist reads FIST on the
# unsmoothed classifier from its very first closed frame, while the smoothed
# pose lags by 3 frames: with the slow path alone the cursor kept moving 6
# frames (200 ms at 30 fps, 400 ms at 15 fps) after the hand had closed.
# Unsmoothed FIST frames outside a fist in the same session came singly
# (a fast-moving open hand, a pinch opening), so the fast path needs 2.
# The "was open" condition is what keeps the fast path off a pose that merely
# resembles a fist: an index bent ~50 degrees over three folded fingers sits
# on the FIST/POINT line and flickers, but its average curl never drops
# below the fist line, so it only ever reaches the slow path -- exactly as
# before (tests/test_fist_clutch.py measures both).
CURSOR_FIST_CLUTCH_CONFIRM_FRAMES: int = 4
CURSOR_FIST_FAST_CONFIRM_FRAMES: int = 2
# A real closure took 1-3 frames from open to closed in every real episode
# at 30 fps; 5 frames also bridges the fast signal to the moment the
# smoothed pose (3 frames behind) takes over holding the clutch.
CURSOR_FIST_CLOSING_WINDOW_FRAMES: int = 5
CURSOR_FIST_RELEASE_CONFIRM_FRAMES: int = 2

# Press lock (candidate, OFF until the labelled gesture bench sets it): while
# the index pinch is held, keep the cursor frozen until the hand has moved
# more than this far from where the pinch started, in hand-scale units
# (wrist-to-middle-MCP length). The 150 ms pinch lock alone let a still
# press drift 30-60 pt in the owner's real session (holo_real.jsonl), which
# made 12 of 29 first clicks too dirty to pair into a double-click. But that
# session's clicks also jittered 0.14-0.53 hand-scales right at contact
# while drags start slowly, so the value must come from labelled data, not
# from this unlabelled trace. 0 disables it.
CURSOR_PRESS_LOCK_SLOP: float = 0.0

# Outlier protection (tuned to be consistent with the calibration data, see
# docs/reports/PHASE_3_2_REPORT.md; PINCH_CALIB_MAX_JUMP uses the same 0.25 norm.
# jump).
# A single-frame raw anchor displacement above this is physically implausible
# (>= 0.25 of the normalized frame in one 1/30 s step) -> reject the frame,
# keep the cursor, rebaseline, resume next frame.  A filtered-hand speed above
# CURSOR_OUTLIER_MAX_SPEED (12 units/s = crossing ~40% of frame width in one
# frame) is likewise rejected instead of being blown up by the max gain.
CURSOR_OUTLIER_MAX_JUMP: float = 0.25
CURSOR_OUTLIER_MAX_SPEED: float = 12.0

# Direction-flip / zigzag guard: rapid high-amplitude alternation
# (+large, -large, +large ...) in the filtered hand delta indicates landmark
# instability.  A frame is rejected once CURSOR_FLIP_MAX_ALTERNATIONS
# consecutive alternations are observed.  Small precision reversals are below
# CURSOR_FLIP_AMP_THRESHOLD and never trigger this guard.
CURSOR_DIRECTION_FLIP_GUARD: bool = True
CURSOR_FLIP_AMP_THRESHOLD: float = 0.06   # normalized hand delta per frame
CURSOR_FLIP_MAX_ALTERNATIONS: int = 2

# Control-hand continuity: when the currently controlling hand's handedness
# label disappears/changes (transient MediaPipe LEFT/RIGHT flip), the control
# hand is NOT switched away as long as the new candidate's anchor is within
# this distance of the previous control anchor.  When continuity matches, the
# hand filters are preserved (no rebaseline, no jump); real ownership changes
# beyond this distance still rebaseline as before.  A label flip of the same
# physical hand displaces the anchor by at most one frame's movement
# (typically <0.05), while two physically distinct hands are usually >0.10
# apart (palm width ~0.1-0.15 normalized), so 0.08 separates the two cases.
CURSOR_HAND_CONTINUITY_ENABLED: bool = True
CURSOR_HAND_CONTINUITY_DIST: float = 0.08
# MediaPipe's LEFT/RIGHT label can flip for a frame on the same physical hand.
# The gesture engine keys its per-hand state by label, so a flip used to reset
# an in-progress pinch. A newly labelled hand within this distance of a hand
# that just vanished inherits that hand's gesture state. Deliberately the SAME
# value as the cursor's continuity test above: with a larger one, a flip in
# between would keep the pinch but be a cursor ownership switch, which
# force-releases the button anyway -- the drag would still drop.
GESTURE_LABEL_FLIP_MAX_DIST: float = CURSOR_HAND_CONTINUITY_DIST

# Rolling hand-speed statistics window for --cursor-debug (speed p50/p90/max).
CURSOR_SPEED_HISTORY: int = 60

# Cursor motion calibration mode (--cursor-calibrate) sampling.
CURSOR_CALIB_WARMUP_FRAMES: int = 30    # discard transition frames per stage
CURSOR_CALIB_SAMPLE_FRAMES: int = 120   # validated numeric samples per stage
CURSOR_CALIB_MIN_SAMPLES: int = 40      # fewer valid samples -> stage rejected
# Dead-zone recommendation = this percentile of the STILL hand-delta
# distribution (suppress natural jitter but keep real precision motion),
# multiplied by a modest safety factor on top of the raw p98.
CURSOR_CALIB_STILL_DEADZONE_PCT: float = 0.98
CURSOR_CALIB_DEADZONE_SAFETY_MULTIPLIER: float = 1.25
# Acceleration recommendations:
#   start = PRECISION speed at this percentile (p90 = 0.1726 /s measured)
#   full  = FAST speed at this percentile over the FULL FAST distribution.
# The full-distribution percentile is robust to the natural low-speed tail
# produced by direction reversals during side-to-side flicks (no active-motion
# cherry-picking). p90 = 0.6615 /s measured.
CURSOR_CALIB_ACCEL_START_PCT: float = 0.90
CURSOR_CALIB_ACCEL_FULL_PCT: float = 0.90
# Dead zone: recommend only when the PRECISION p10 displacement clears the
# jitter-derived dead zone by at least this fraction (else the two stages are
# not separable and the dead zone would block real precision movement).
CURSOR_CALIB_MIN_SEPARATION_RATIO: float = 0.10
# Acceleration: require the FAST upper working percentile to be at least
# (1 + ACCEL_MIN_SEPARATION_RATIO) x ACCEL_START so the gain curve has a real
# working band, and require at least this fraction of FAST frames to actually
# exceed ACCEL_START (guards a mostly-stationary FAST stage without rejecting
# the turnaround tail of genuine flicks).
CURSOR_CALIB_ACCEL_MIN_SEPARATION_RATIO: float = 1.0
CURSOR_CALIB_ACCEL_MIN_ACTIVE_FRACTION: float = 0.25

# ------------------------------------------------------------------ #
# Phase 4.0: Real macOS cursor MOVEMENT ONLY (no click/key/drag/scroll)
# ------------------------------------------------------------------ #

# Whether real cursor output is even permitted.  Off by default; the only way
# to turn it on is the explicit --real-cursor CLI flag.  The debug session
# starts SAFE/VIRTUAL and never moves the real cursor otherwise.
CURSOR_REAL_ENABLED: bool = False

# Logical points the unit virtual screen maps onto (the explicit normalized
# -> logical-screen scaling layer).  A full unit (1.0) of accumulated
# RELATIVE cursor delta maps to this many logical points on the desktop.
CURSOR_REAL_POINTS_PER_UNIT: float = 1600.0

# Number of consecutive valid MOVING frames required before the real cursor
# arms (never jumps on the first hand frame).
CURSOR_REAL_ARM_STABLE_FRAMES: int = 2

# Mapping safety guard: if a single frame's mapped point-delta magnitude
# exceeds this many logical points (screen-relative, > any plausible flick),
# the delta is treated as a coordinate/units error and real output is safely
# disabled instead of warping the cursor wildly (spec §16).
CURSOR_REAL_MAX_DELTA_POINTS: float = 4000.0

# ------------------------------------------------------------------ #
# Phase 4.2: Real LEFT MOUSE BUTTON (native click/hold/drag semantics)
# ------------------------------------------------------------------ #

# Debug-only: how long the "LAST EVENT" (DOWN/UP/EMERGENCY_UP) stays visible
# in the panel (the underlying button state machine is unaffected).
CURSOR_BUTTON_LAST_EVENT_DISPLAY_SECONDS: float = 1.5

# ------------------------------------------------------------------ #
# Phase 4.2.3: Gesture-aware double-click compensation
# ------------------------------------------------------------------ #

# HoloControl gesture double-click recognition window: if a second pinch begins
# within this many seconds of a clean first click, its clickState is set to 2
# so macOS promotes it to a double-click.  This is a GESTURE window (not the
# macOS system double-click interval): two natural pinch cycles are slower than
# physical mouse clicks, so a generous window is applied at the input layer.
CURSOR_DOUBLE_CLICK_WINDOW_SECONDS: float = 0.8

# Maximum spatial distance (logical points) between the first and second click
# for them to be treated as a double-click.  Beyond this they are two separate
# single clicks.  Phase 4.2.3 widened this to 60 pt because the second click
# is snapped back onto the first (see CURSOR_DOUBLE_CLICK_SNAP_ENABLED) so a
# generous radius is safe and lets the user move a little between two pinches.
CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS: float = 60.0

# A completed interaction only qualifies for future double-click history if the
# cursor moved less than this many logical points while the button was down
# (i.e. it was a clean click, not a drag).  Small hand jitter must still count
# as clean.  Phase 4.2.3 widened this to 25 pt because the pinch lock + drag
# slop reduce typical click travel well below the old 12 pt and a generous
# figure covers drag-like tremor.
CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS: float = 25.0

# ------------------------------------------------------------------ #
# Pinch-onset cursor stabilization
# ------------------------------------------------------------------ #

# While the pinch state machine is CLOSING or RELEASING the fingers are
# moving, which drags the palm/index anchor and therefore the cursor.  The
# cursor is held still through those states and for a short window after
# PINCH_START, so a click lands where the user aimed and the second pinch of
# a double-click starts near the first.  The hand filters keep running during
# the lock, so there is no jump when it lifts.
CURSOR_PINCH_LOCK_ENABLED: bool = True

# How long the cursor stays locked after PINCH_START, in milliseconds.
# Long enough to cover the finger-contact transient (measured pinch closure
# takes roughly 3-5 frames at 30 fps), short enough that a deliberate drag
# still feels immediate.
CURSOR_PINCH_LOCK_MS: float = 150.0

# Drag slop: while the button is held, movement is not sent to the OS until
# the cursor would have travelled this many logical points in total.  Below
# it the interaction is a click; above it, a drag begins and every subsequent
# frame is sent.  Set from the measured cursor travel during a click (see
# the T07 double-click report) plus a margin.
CURSOR_DRAG_SLOP_POINTS: float = 8.0

# ------------------------------------------------------------------ #
# Phase 4.2.3 / T09: snap the second click onto the first
# ------------------------------------------------------------------ #

# Snap the promoted second click back to the first click's exact position so
# macOS sees two clicks at one point.  Without this the two clicks can be up
# to the promotion radius apart, which some applications reject.
CURSOR_DOUBLE_CLICK_SNAP_ENABLED: bool = True

# ------------------------------------------------------------------ #
# Phase 4.2.3 / T11: noise-aware calibration hysteresis
# ------------------------------------------------------------------ #

# Hysteresis safety: the EXIT threshold must sit at least this multiple of
# the measured frame-to-frame noise above ENTER.  With a smaller gap the
# contact signal's own jitter can carry a held pinch across EXIT, which the
# user sees as a click that lets go by itself.  1.5 leaves headroom above the
# p90 of the measured jitter.
PINCH_CALIB_MIN_HYSTERESIS_NOISE_FACTOR: float = 1.5

# ------------------------------------------------------------------ #
# T20: Scrolling
# ------------------------------------------------------------------ #

# Gesture choice (T20 Step 0): no real per-user pose confusion matrix exists
# yet -- T18's calibration flow needs a physical camera session the user has
# not run since T18 landed in this same pass, so TWO_FINGER's real-world
# reliability is unmeasured. Rather than gate a new OS-input event type on
# an unproven pose, scroll reuses a thumb-to-RING-finger pinch: the exact
# same two-signal (global ratio + local tip gap) contact architecture
# already hardened through T05-T11 (index/left-click) and T19 (middle/right-
# click), with its own calibration stages, its own hysteresis, and its own
# "refuses to run without calibration" fail-closed default. If a future T18
# re-run shows TWO_FINGER is RELIABLE, switching the trigger is a
# self-contained change in Session/HandGestureTracker, not a rewrite of
# ScrollController (which only ever sees a boolean "pose held" signal).
#
# Master kill switch, independent of --real-scroll and calibration presence:
# both of those are still required, but this additionally lets the feature
# be turned off repo-wide (e.g. mid-incident) without touching CLI flags or
# deleting a profile's calibration. Checked once in app/cli.py.
SCROLL_ENABLED: bool = True

# Hand travel (normalized units) to one notch of scroll. Same order of
# magnitude as a deliberate pinch-close movement; not yet calibrated against
# real usage (no camera session for this either) -- expect this to move
# after the first real-camera scroll test.
SCROLL_UNITS_PER_NOTCH: float = 0.06

# Hard cap on scroll emitted per frame. A tracking glitch that produced a
# large delta would otherwise fling a document hundreds of lines; the cap
# turns the worst case into a small jump. Enforced in both the pure
# controller and the backend (defence in depth).
SCROLL_MAX_LINES_PER_FRAME: float = 8.0

# Frames the scroll pose must be held before scrolling starts, so passing
# through the pose on the way to something else does not scroll.
SCROLL_CONFIRM_FRAMES: int = 4

# Horizontal scrolling is off by default: it is rarely wanted and easy to
# trigger by accident while scrolling vertically.
SCROLL_HORIZONTAL_ENABLED: bool = False

# ------------------------------------------------------------------ #
# T29: Face perception (optional, off by default)
# ------------------------------------------------------------------ #

# Face inference runs on every Nth frame. Expressions change far more slowly
# than hand contact, and the face pipeline is heavier (three MediaPipe
# graphs vs the hand model's one), so matching the camera rate would cost
# frame rate on the path that actually needs it. 6 gives about 5 Hz at
# 30 fps, well above the rate at which an expression changes.
FACE_DETECT_EVERY_N_FRAMES: int = 6

# Confidence thresholds for the face model itself (mirrors the hand
# tracker's MIN_DETECTION_CONFIDENCE / MIN_PRESENCE_CONFIDENCE /
# MIN_TRACKING_CONFIDENCE naming and defaults).
FACE_MIN_DETECTION_CONFIDENCE: float = 0.5
FACE_MIN_PRESENCE_CONFIDENCE: float = 0.5
FACE_MIN_TRACKING_CONFIDENCE: float = 0.5

# After this many consecutive skipped/stale frames with no fresh detection,
# `present` is forced False rather than continuing to report a held reading
# for a face that may no longer be there. At FACE_DETECT_EVERY_N_FRAMES=6,
# 18 frames of staleness is 3 detection cycles.
FACE_MAX_STALE_FRAMES: int = 18

# ------------------------------------------------------------------ #
# T30: Context signals (attention / fatigue / expression) -- advisory only
# ------------------------------------------------------------------ #

CONTEXT_ATTENTION_MAX_YAW_DEGREES: float = 25.0
CONTEXT_ATTENTION_MAX_PITCH_DEGREES: float = 20.0
CONTEXT_ATTENTION_MIN_EYE_OPENNESS: float = 0.35
# Seconds of continuous away-looking before attention is reported as lost.
# Long enough that glancing at the keyboard does not count.
CONTEXT_ATTENTION_AWAY_SECONDS: float = 2.0

CONTEXT_FATIGUE_WINDOW_SECONDS: float = 180.0
CONTEXT_BLINK_THRESHOLD: float = 0.5
CONTEXT_BLINK_RATE_ELEVATED: float = 26.0  # blinks per minute

# Expression classification mirrors the pose classifier's margin rule (T18):
# an ambiguous reading produces NEUTRAL, not a coin flip.
CONTEXT_EXPRESSION_MIN_SCORE: float = 0.4
CONTEXT_EXPRESSION_MIN_MARGIN: float = 0.15

# How long a proposed transition (fatigue level, expression) must hold
# before it is committed and an event is logged, so a single noisy frame
# does not produce a pair of events.
CONTEXT_EVENT_DEBOUNCE_SECONDS: float = 1.0

# ------------------------------------------------------------------ #
# T27/T28: control-server camera preview (off unless toggled via the API)
# ------------------------------------------------------------------ #

# Downscaled width for the preview JPEG; height follows the source aspect
# ratio.  This is a debug aid for a browser tab, not a video feed -- small
# and infrequent is the point, not fidelity.
PREVIEW_WIDTH: int = 320

# The preview only re-encodes this often regardless of the camera's own
# frame rate, so enabling it does not meaningfully compete with the
# gesture/cursor pipeline for CPU.
PREVIEW_FPS: float = 5.0

# JPEG quality (0-100) for the preview encode.
PREVIEW_JPEG_QUALITY: int = 60

# ------------------------------------------------------------------ #
# Environment perception: people, animals, vehicles (off by default)
# docs/superpowers/specs/2026-12-22-environment-perception-design.md
# ------------------------------------------------------------------ #

# At most one detection per this many seconds, on a separate thread. Measured
# 2026-12-22 on 4 cloud CPU cores with the hand tracker running at 30 fps:
# hand latency was p50 24.6 ms alone, 24.5 ms at 0.2 s and 26.0 ms at 0.1 s,
# where single frames also reached 95 ms. Not yet measured on the owner's Mac.
ENVIRONMENT_DETECT_INTERVAL_SECONDS: float = 0.2

# A detection at or above START may begin a track; one at or above KEEP only
# continues it. PROVISIONAL: the correct detections in the two sample photos
# tried scored 0.50-0.79, which is a sanity check and not a measurement.
ENVIRONMENT_START_SCORE: float = 0.5
ENVIRONMENT_KEEP_SCORE: float = 0.35

# Most boxes the detector returns for one frame.
ENVIRONMENT_MAX_DETECTIONS: int = 20

# Overlap needed to match a detection to a track. Low because detections are
# 0.2 s apart: a box as wide as a quarter of the frame, crossing it in 2 s,
# still overlaps its previous position by about 0.43.
ENVIRONMENT_MATCH_MIN_IOU: float = 0.2

# Two boxes of the same group overlapping more than this are one object the
# model named twice (a dog also reported as "cat").
ENVIRONMENT_DUPLICATE_IOU: float = 0.7

# An object is reported as entered after this many detections spread over at
# least this long, so a one-frame ghost is never announced.
ENVIRONMENT_ENTER_DETECTIONS: int = 3
ENVIRONMENT_ENTER_SECONDS: float = 0.4

# Missing for this long means it left. Seven detection intervals, so a few
# missed detections in a row do not read as leaving and coming back.
ENVIRONMENT_EXIT_SECONDS: float = 1.5

# Events kept for the overlay and the control page (memory only).
ENVIRONMENT_RECENT_EVENTS: int = 8

# Watched places (zones.py). Looks at which somebody is inside before it counts, so that
# a box that trembles across the line for one look says nothing; at 5 looks a second this
# is 0.6 s. And how long they must be seen outside before they have gone out.
# PROVISIONAL like all of the environment's thresholds.
ZONE_LOOKS: int = 3
ZONE_LEAVE_SECONDS: float = 1.0

# ------------------------------------------------------------------ #
# Spatial perception: distance and obstacles (off by default)
# docs/superpowers/specs/2026-12-22-spatial-perception-design.md
# ------------------------------------------------------------------ #

# An obstacle nearer than this is "near". The distance compared is the measured
# one minus the sensor's expected error (below). A desk-scale default; a rig
# file sets its own.
SPATIAL_NEAR_METRES: float = 1.5

# "near" ends only beyond NEAR * this, held for CLEAR_SECONDS: warn at once,
# clear slowly.
SPATIAL_CLEAR_FACTOR: float = 1.2
SPATIAL_CLEAR_SECONDS: float = 1.0

# Expected relative error per kind of sensor. CAMERA is measured: on NYUv2
# indoor photos with one scale number per camera, warning at 1.25 x the wanted
# distance (1 / 1.25 = 1 - 0.2) caught 69 of 72 obstacles nearer than 1.5 m;
# warning at 1.0 x caught 46. The other two are PLACEHOLDERS until a real
# sensor and its datasheet exist.
SPATIAL_CAMERA_ERROR: float = 0.2
SPATIAL_LIDAR_ERROR: float = 0.03
SPATIAL_DISTANCE_SENSOR_ERROR: float = 0.05

# A reading older than this no longer counts, so a dead sensor turns into
# "unknown". Cameras are slower (one depth frame per interval, taken in turn),
# so theirs is extended with the number of cameras.
SPATIAL_CAMERA_VALID_SECONDS: float = 2.0
SPATIAL_RANGE_VALID_SECONDS: float = 0.5

# Beyond this the reading counts as open space. 10 m is the NYUv2 sensor's
# limit, so nothing further was measured.
SPATIAL_MAX_RANGE_METRES: float = 10.0

# Points outside this height band (metres above the ground) are floor or
# ceiling, not obstacles. Applies to cameras and point clouds only.
SPATIAL_MIN_HEIGHT_METRES: float = 0.3
SPATIAL_MAX_HEIGHT_METRES: float = 1.8

# Share of a camera's depth pixels that must agree before a distance counts, so
# a few stray pixels are not an obstacle.
SPATIAL_CAMERA_SUPPORT: float = 0.01

# Weak evidence of something near: an eighth of a sensor's usual support (at
# least one point), at less than this share of the distance otherwise reported.
# The share keeps the near end of one slanted surface from counting. NOT
# measured beyond the NYUv2 check in the design document.
SPATIAL_WEAK_SUPPORT_DIVISOR: int = 8
SPATIAL_WEAK_DISTANCE_SHARE: float = 0.7

# Share of a direction that must be seen to be free before it may be called
# clear. It is counted in nine 5-degree slices, so this allows one unseen slice.
SPATIAL_CLEAR_COVERAGE: float = 0.85

# Failed lidar rays are ignored while the measured rays beside them are at most
# this far apart, seen from the sensor: 9 cm at 1 m. Any wider gap makes the
# direction unknown. A CHOICE, to be revisited with a real scanner.
SPATIAL_FAILED_GAP_DEG: float = 5.0

# Used for the main camera when no rig file describes it. GUESSES: neither has
# been measured on the owner's camera. A wrong field of view shifts directions,
# not distances; a rig file replaces both.
SPATIAL_DEFAULT_HFOV_DEG: float = 65.0
SPATIAL_DEFAULT_CAMERA_HEIGHT: float = 1.0

# Two calibration distances may disagree by this much. Twice the 12 % median
# error measured on NYUv2, so an ordinary spread passes and a wrong distance
# (standing at 1.5 m instead of 2 m is 33 %) does not.
SPATIAL_CALIBRATION_MAX_DISAGREEMENT: float = 0.25

# A correction outside this range means a mistake. NYUv2 needed about 0.63.
SPATIAL_SCALE_RANGE: tuple[float, float] = (0.1, 5.0)

# One camera's depth per this many seconds; several cameras take turns.
# Measured on 4 cloud CPU cores with the hand tracker at 30 fps: hand latency
# p50 26.3 ms alone, 26.5 ms with depth every 0.5 s on 2 threads (293 ms a run).
SPATIAL_DEPTH_INTERVAL_SECONDS: float = 0.5
SPATIAL_DEPTH_THREADS: int = 2

# Pixels in the model's input. 252 x 336 gave the same obstacle error as
# 392 x 518 on NYUv2 (median 9 % against 10 %) in 40 % of the time; 196 x 252
# was clearly worse (18 %).
SPATIAL_DEPTH_INPUT_PIXELS: int = 252 * 336

# ------------------------------------------------------------------ #
# Vehicle layer (simulator only so far)
# docs/superpowers/specs/2026-12-22-vehicle-layer-design.md
# These are CHOICES checked in simulation, not measurements of a vehicle.
# ------------------------------------------------------------------ #

# The remembered surroundings: a square this wide around the vehicle. Half of
# it must exceed the sensors' useful range (SPATIAL_MAX_RANGE_METRES).
VEHICLE_GRID_SIZE_METRES: float = 24.0
VEHICLE_GRID_CELL_METRES: float = 0.1

# Free space older than this is unknown again. Before that its age already counts
# as reaction time, so old knowledge allows only slow driving. At 2 s a vehicle
# with cameras could never set off: at creeping speed, what it had seen from a
# distance was too old by the time it got there.
VEHICLE_FREE_VALID_SECONDS: float = 5.0

# The smallest thing, metres across, that a sensor's failed rays are expected to
# hide: the leg of a chair. It decides how near such a thing could be. With 0.04 a
# simulated rover ran into posts of 2 cm.
VEHICLE_SMALLEST_THING_METRES: float = 0.025
# At creeping speed only things from this size on have to be ruled out. Otherwise a
# vehicle that has not moved yet could never tell a thin post beside it from a
# thicker one further away; a little motion tells them apart.
VEHICLE_SMALLEST_CREEPING_METRES: float = 0.04

# A place loses its "free" when rays towards it failed in this many readings in
# a row, in directions at most FAILED_DRIFT_DEG apart. A thin post that swallows
# light falls between the rays from afar and only fails them closer up. Three,
# because 1 % of a scanner's rays fail at random.
VEHICLE_FAILED_IN_A_ROW: int = 3
VEHICLE_FAILED_DRIFT_DEG: float = 3.0

# A sensor that has measured nothing for this long no longer vouches for free
# space, however long its readings would otherwise count. Longer than a camera's
# half-second interval plus its delay.
VEHICLE_SENSOR_SILENT_SECONDS: float = 1.0

# Turning where only the space beside the body is in doubt is allowed, creeping,
# if that space was seen free at most this long ago.
VEHICLE_CREEP_MEMORY_SECONDS: float = 10.0

# Older commands and positions are ignored, which stops the vehicle. 0.5 s is
# also how long PX4's obstacle-avoidance interface waited for its companion.
VEHICLE_COMMAND_VALID_SECONDS: float = 0.5
VEHICLE_ODOMETRY_VALID_SECONDS: float = 0.3

# Slower than this is treated as standing still, metres per second.
VEHICLE_MIN_SPEED: float = 0.02

# Things that move (docs/superpowers/specs/2026-12-22-motion-prediction-design.md).
# All CHOICES, tried in simulation only.

# How long a group is watched before its speed is believed.
VEHICLE_MOVER_WATCH_SECONDS: float = 0.8
# Share of its cells that must have been free space a moment ago. A boat 3 m long
# moving lengthwise at 0.4 m/s enters only a fifth of its own length in that time.
VEHICLE_MOVER_FRESH_SHARE: float = 0.1
# Slower than this, metres per second, it is treated as standing.
VEHICLE_MOVER_MIN_SPEED: float = 0.15
# Larger groups, metres, are walls and furniture pushed together.
VEHICLE_MOVER_MAX_SIZE: float = 4.0
# With more cells or groups than this in one reading nothing is followed and the
# vehicle behaves as without prediction: the stop command must not wait.
VEHICLE_MOVER_MAX_CELLS: int = 3000
VEHICLE_MOVER_MAX_GROUPS: int = 100
# Furthest, metres, from where it was expected that it still counts as the same.
VEHICLE_MOVER_MAX_JUMP: float = 0.6
# Without a new sighting for this long its place is no longer predicted.
VEHICLE_MOVER_FORGET_SECONDS: float = 1.0
# How fast the doubt about its place grows, metres per second: it may speed up,
# slow down or turn a little.
VEHICLE_MOVER_DOUBT: float = 0.2

# How far around the vehicle walls are remembered for choosing the way (vehicle/memory.py),
# metres to each side: a flat, a garden, a small yard.
VEHICLE_MEMORY_METRES: float = 40.0

# Getting out of where there is no way ahead (vehicle/maneuver.py). It begins to look for
# a way after standing this long with somewhere to go: longer than a person needs to step
# aside or the governor to see the ground again, shorter than anybody's patience.
VEHICLE_MANEUVER_AFTER_SECONDS: float = 3.0
# Metres per second at most while it does; a car backing out of a parking space does about
# this.
VEHICLE_MANEUVER_SPEED: float = 1.0
# Places looked at in one control step, and before giving up. MEASURED in the simulator's
# container: 80 take 15 to 45 ms of the 50 there are, more for a larger vehicle.
VEHICLE_MANEUVER_PLACES_A_STEP: int = 80
VEHICLE_MANEUVER_PLACES: int = 6000
# A way that is not allowed for this long is given up for another one. After a search that
# found nothing it waits as long: the surroundings must have a chance to change.
VEHICLE_MANEUVER_AGAIN_SECONDS: float = 2.0

# ------------------------------------------------------------------ #
# Fire watch (off by default)
# docs/superpowers/specs/2026-12-22-fire-watch-design.md
# ------------------------------------------------------------------ #

# One look per this many seconds. A fire that matters lasts longer than that.
FIRE_LOOK_INTERVAL_SECONDS: float = 1.0

# A sign becomes a warning when at least CONFIRM_LOOKS of the last LOOKS showed it,
# all within SPAN (so that a slow machine still warns, but looks minutes apart do
# not add up). CHOICES: single pictures were measured, sequences were not.
FIRE_LOOKS: int = 6
FIRE_CONFIRM_LOOKS: int = 5
FIRE_SPAN_SECONDS: float = 15.0

# Without a look for this long nothing is known.
FIRE_STALE_SECONDS: float = 6.0

# A warning ends after looking for this long without any sign. Time in which
# nothing was looked at does not count.
FIRE_CLEAR_SECONDS: float = 10.0

# Finding the position again
# (docs/superpowers/specs/2026-12-22-localization-design.md). CHOICES, tried in
# simulation only.

# A scan is kept for the map after this much travel or turning since the last one.
LOCALIZE_KEEP_METRES: float = 0.5
LOCALIZE_KEEP_DEG: float = 20.0
# Kept scans; the oldest go first. 400 are at least 200 m of new ground.
LOCALIZE_MAX_SCANS: int = 400
# Points further than this from their partner on the map do not count, metres. The
# first is for finding the match, the second for the last refinement.
LOCALIZE_REACH_METRES: float = 0.6
LOCALIZE_FINE_METRES: float = 0.15
# Share of the points that must find a partner within the fine distance.
LOCALIZE_MIN_SHARE: float = 0.5
LOCALIZE_MIN_POINTS: int = 25
# A single step may not correct more than this: larger ones are more likely wrong
# matches than drift since the last scan.
LOCALIZE_MAX_STEP_METRES: float = 0.4
LOCALIZE_MAX_STEP_DEG: float = 8.0
# The worst the vehicle's own count is expected to be, as a share of its way and
# turning. Larger corrections than this explains are not believed.
LOCALIZE_WORST_DRIFT: float = 0.2
# How well the surroundings must fix a direction, 0 to 1: the share of points
# whose surface faces it. Below this the vehicle's own count is used there.
LOCALIZE_MIN_HOLD: float = 0.04

# Satellite positions (docs/superpowers/specs/2026-12-22-localization-design.md).
# CHOICES, tried in simulation only.

# How well place and heading are known at the start: a compass indoors or near a
# motor is easily 10 degrees off.
ANCHOR_START_METRES: float = 0.5
ANCHOR_START_RAD: float = 0.2
# Error of the vehicle's own count per metre, alone and when the lidar recognized
# the surroundings.
ANCHOR_DRIFT: float = 0.08
ANCHOR_DRIFT_RECOGNIZED: float = 0.01
# Fixes are weighted as if they were this much worse than reported.
ANCHOR_FIX_CAUTION: float = 3.0
# Fixes further off than this many sigmas are not believed, unless this many in a
# row say so.
ANCHOR_GATE_SIGMAS: float = 4.0
ANCHOR_REJECT_IN_A_ROW: int = 15

# People and animals near a vehicle
# (docs/superpowers/specs/2026-12-22-mindful-driving-design.md).

# How fast someone may walk towards it: the figure of ISO 13855.
BEING_WALKING_SPEED: float = 1.6
# Up to this speed, metres per second, it may pass closer than walking speed would
# allow: the reduced speed of ISO 10218-1.
BEING_REDUCED_SPEED: float = 0.25
# Never nearer than this, metres. CHOICE: an arm's length.
BEING_KEEP_METRES: float = 0.5
# Half the width of a body, at least and at most (a horse from the side).
BEING_RADIUS_METRES: float = 0.3
BEING_MAX_RADIUS_METRES: float = 1.2
# Someone is minded for this long after the last sighting: detectors blink, and one
# who stepped behind a sofa is still there. CHOICE.
BEING_MEMORY_SECONDS: float = 3.0
# After this long an older sighting within walking distance of a new one counts as
# the same person, unless the two were once in one picture. A shorter time lets
# distance errors leave fewer ghosts, a longer one is safer.
BEING_BLINK_SECONDS: float = 0.7
# What two cameras see at about the same place within this time is one person.
BEING_SAME_MOMENT_SECONDS: float = 0.15
# A distance can be this much too far, metres, at most: beyond that a sighting would
# stop the vehicle wherever it is.
BEING_MAX_DOUBT_METRES: float = 1.0

# ------------------------------------------------------------------ #
# Two hands (off unless --two-hands)
# docs/superpowers/specs/2026-12-23-two-hands-design.md
# All CHOICES: no recording of two hands exists yet. A --trace of one is what they
# have to be measured on.
# ------------------------------------------------------------------ #

# While the helper hand is in view the lead's pinch waits this long for the helper's:
# three frames at 30 fps. It delays a click by as much, and only then.
TWO_HANDS_WAIT_SECONDS: float = 0.1

# Stretching starts when the distance between the hands has changed by this share.
# Carrying something with both hands does not keep them exactly as far apart.
TWO_HANDS_STRETCH_START: float = 0.08

# Growth in a single frame is bounded by this factor, up and down.
TWO_HANDS_MAX_STEP: float = 1.15

# A hand that seems to move faster than this, picture widths per second, was found in
# the wrong place. A quick arm crosses the picture about one and a half times a second.
TWO_HANDS_MAX_SPEED: float = 4.0

# Hands nearer than this, in hand sizes, count as this far apart: touching hands
# would otherwise make every tremble a large change.
TWO_HANDS_MIN_APART: float = 0.8

# Two detections whose landmarks are on average less than this many hand sizes apart
# are one hand seen twice. CHOICE: half a hand.
TWO_HANDS_ONE_HAND: float = 0.5

# If the detector names two hands the other way round for this many frames in a row, it
# is right and we are wrong: a third of a second at 30 fps. Meanwhile nothing is pressed.
TWO_HANDS_BELIEVE_FRAMES: int = 10

# How long the place and the part of a hand that went out of view are remembered.
TWO_HANDS_MEMORY_SECONDS: float = 0.5

# Hands keep the names of where they were if that fits better by this much, in
# picture widths. Less: they are crossing, and the detector's names count.
TWO_HANDS_LABEL_MARGIN: float = 0.1

# Turning like a wheel starts at this angle, radians (8 degrees): nobody carries or
# stretches something perfectly level. CHOICE. Hands nearer than this, in hand sizes, have
# no direction to speak of.
TWO_HANDS_TURN_START: float = 0.14
TWO_HANDS_TURN_APART: float = 1.0

# Throwing: the helper lets go while the lead swings. CHOICES, no recording of a throw
# exists yet.
# The lead has to swing this fast. In hand sizes per second, wrist to knuckles, about 9 cm;
# but sizes are measured up the picture and this across, so 4.5 is 8 sizes, 0.7 m/s.
# Carrying something with care is a third of that.
TWO_HANDS_THROW_SPEED: float = 4.5
# ... on average over this long, so that one badly placed frame is no throw,
TWO_HANDS_THROW_SECONDS: float = 0.06
# ... with two steps running of at least this share of it,
TWO_HANDS_THROW_STEP_SHARE: float = 0.6
# ... and no longer than this before the helper's fingers began to open.
TWO_HANDS_THROW_LOOK_BACK: float = 0.12
# As the fingers begin to open it must still go at this share of its fastest. In somebody
# who stops dead only what the camera smears is left, a fifth or so.
TWO_HANDS_THROW_GOING_SHARE: float = 0.4
# So many times further along than across, or it is not clear where to.
TWO_HANDS_THROW_STRAIGHT: float = 1.5
# The picture is wider than tall (16:9), so the same motion counts for more upwards.
TWO_HANDS_UPRIGHT_SHARE: float = 0.5625

# Real windows (--real-windows).

# Longest one call to another program's window may take. macOS waits six seconds.
WINDOW_CALL_SECONDS: float = 0.25
# A window is not made smaller than this, points.
WINDOW_MIN_WIDTH: float = 240.0
WINDOW_MIN_HEIGHT: float = 160.0
# So much of its top edge always stays on the screen, points.
WINDOW_KEEP_POINTS: float = 80.0

# Finding someone again in a scan (docs/superpowers/specs/2026-12-23-search-design.md).
# CHOICES unless a source is named.

# A level scan at this height or lower meets the legs of everyone who stands or walks.
BEING_LEG_HEIGHT_METRES: float = 0.45
# Two scans of one sensor further apart than this do not confirm each other: 10 Hz, one
# of them missing.
BEING_SCAN_SECONDS: float = 0.25
# The camera's direction, radians, and its distance, as a share: the depth model was off
# by 14 % typically, so this leaves out one wrong distance in two hundred.
BEING_BEARING_ERROR: float = 0.06
BEING_DISTANCE_ERROR: float = 0.4
# How far arms and shoulders reach beyond the cells in which a scan meets the legs.
BEING_BODY_METRES: float = 0.25
# Someone whom no scan finds where the camera saw them is minded this long, unless seen
# again: a detector that invents people rarely does it twice at one place.
BEING_UNCONFIRMED_SECONDS: float = 1.0

# ------------------------------------------------------------------ #
# Holographic desktop (docs/superpowers/specs/2026-12-23-holo-desk-design.md)
# ------------------------------------------------------------------ #

# Pixels it is drawn in. The window can be larger; this is what a frame's time allows.
HOLO_SIZE: tuple[int, int] = (1280, 720)
HOLO_WINDOW_NAME: str = "HOLOCONTROL"
# The solid turns by itself this fast, radians per second, and a spin given by a throw
# starts at HOLO_SPIN and is down to a third of it after HOLO_SPIN_SECONDS. CHOICES.
HOLO_IDLE_SPIN: float = 0.35
HOLO_SPIN: float = 9.0
HOLO_SPIN_SECONDS: float = 1.2
# Depth, with --face-tracking: the scene moves as if the screen were a window.
# The screen is taken to be this wide, centimetres: a MacBook's.
HOLO_SCREEN_CM: float = 31.0
# Centimetres behind the screen: each panel behind the one in front of it, at most this
# many of them, and the far end of the room. CHOICES.
HOLO_PANEL_STEP_CM: float = 5.0
HOLO_PANEL_STEPS: int = 4
HOLO_ROOM_CM: float = 60.0
# How one usually sits is learnt over this long, and is where nothing is shifted; and
# where the head is follows within this long: it is looked for 15 times a second.
HOLO_REST_SECONDS: float = 20.0
HOLO_HEAD_SECONDS: float = 0.08
HOLO_FACE_EVERY_N_FRAMES: int = 2

# ------------------------------------------------------------------ #
# Steering a (simulated) vehicle with the hand (vehicle/hand_steering.py)
# ------------------------------------------------------------------ #

# Nothing heard for this long: stop. Nine pictures; the same as for a mouse button.
STEERING_SILENT_SECONDS: float = 0.3
# Widths of the pointer's world from the middle of the stick to where it begins to act,
# and to full speed. CHOICES.
STEERING_DEAD: float = 0.03
STEERING_FULL: float = 0.25
# Of the vehicle's fastest turn: a hand is not exact enough for all of it.
STEERING_TURN_SHARE: float = 0.6
