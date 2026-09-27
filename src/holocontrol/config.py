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
# (1.05) when some frames were CONFIDENTLY misclassified: the engage gesture
# (OPEN_PALM) and the disengage gesture (FIST) then never registered. A margin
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

# Tracking dropout bridge: MediaPipe routinely loses a fast-moving hand for a
# frame or two. While a pinch is held, a hand that vanishes is bridged by
# re-using its last landmarks for the gesture state (button kept, cursor held
# exactly still and re-baselined when the hand returns) for at most this
# long; past it, the ordinary hand-loss emergency release runs. 0.15 s is
# ~4-5 frames at 30 fps: longer than a typical 1-3 frame dropout, short enough
# that a hand genuinely leaving the frame still releases the button promptly.
HAND_DROPOUT_GRACE_SECONDS: float = 0.15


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

# FIST clutch debounce (cursor layer only; gesture classifier untouched).
# Clutch arms only after this many CONSECUTIVE FIST frames (~4-6 = 133-200 ms
# @30 fps) so a single-frame transient FIST never freezes a drag.  It
# disarms only after CURSOR_FIST_RELEASE_CONFIRM_FRAMES consecutive non-FIST
# frames; the first frame after disarm is a baseline (no cursor jump).
CURSOR_FIST_CLUTCH_CONFIRM_FRAMES: int = 4
CURSOR_FIST_RELEASE_CONFIRM_FRAMES: int = 2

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
# Phase 4.2.3 / T10: prime the pinch detector briefly after a clean click
# ------------------------------------------------------------------ #

# Confirmation frames used while "primed": the short period after a clean
# click during which a second pinch is expected.  A pinch normally needs
# PINCH_ACTION_CONFIRM_FRAMES in FAR_ARMED and again in CLOSING, which is six
# frames (~200 ms at 30 fps) before PINCH_START; two cycles of that rarely fit
# inside the double-click window.  Priming saves roughly 70 ms per edge.
# It applies ONLY inside CURSOR_DOUBLE_CLICK_WINDOW_SECONDS after a clean
# click; every other pinch keeps the conservative count.
PINCH_PRIMED_CONFIRM_FRAMES: int = 2

# Whether priming is enabled at all (a single switch to turn the behaviour
# off if it ever produces a false click).
PINCH_PRIMING_ENABLED: bool = True

# ------------------------------------------------------------------ #
# Control gate: DISARMED -> ARMED -> ACTIVE for real OS output
# (docs/analysis/ACTIVATION.md)
# ------------------------------------------------------------------ #

# When real output is enabled the session starts DISARMED and the user must
# activate deliberately.  Without a gate the mouse is taken over the moment
# tracking arms, and once the user clicks into another application the
# HoloControl window loses focus, so the quit key no longer works and only
# Ctrl-C in the terminal remains.
CONTROL_GATE_ENABLED: bool = True

# Arm: an open palm held nearly still for this long. Unchanged from T17.
# Stillness is required because ordinary cursor control moves an open hand
# constantly. Since arming alone no longer grants control, this dwell only
# has to reject a moving hand; the confirmation pinch below carries the
# "was this deliberate?" decision.
CONTROL_ENGAGE_HOLD_SECONDS: float = 1.5
CONTROL_ENGAGE_MAX_SPEED: float = 0.15  # normalized units/sec, CursorSnapshot.velocity

# Confirm: once ARMED, a NEW index pinch (one that starts after arming) must
# arrive within this window, or the gate falls back to DISARMED. Budget: the
# user sees ARMED (~0.25-1 s visual reaction), closes the pinch (~0.3 s), and
# the pinch detector confirms it (3 frames: 0.1 s at 30 fps, 0.2 s at the
# 15 fps this user's camera drops to). About 1.5 s is comfortable; 2.5 s adds
# margin for a first-time user. It is kept short because an accidental arm
# (a resting open palm) followed by a spontaneous pinch inside the window is
# the only way left to activate by accident, and the window bounds it.
CONTROL_ARM_CONFIRM_SECONDS: float = 2.5

# Disarm: a fist held for this long, with no stillness requirement (turning
# control off must stay the easy direction). Deliberately NOT shortened to
# "instant": a brief fist is the cursor clutch (CURSOR_FIST_CLUTCH_CONFIRM_
# FRAMES) used to reposition the hand, which typically lasts under ~1 s, so a
# short disarm hold would turn every clutch into a disarm. The emergency
# effects of a fist are immediate anyway: the clutch freezes the cursor
# within ~4 frames and the pinch detector's fist rule releases a held button
# within ~5 frames (docs/analysis/DRAG_RELIABILITY.md); only the loss of
# control authority waits for the full hold.
CONTROL_DISENGAGE_HOLD_SECONDS: float = 1.5

# Auto-disarm: ACTIVE falls back to DISARMED once the control hand has been
# genuinely absent this long. "Absent" is after the 0.15 s dropout bridge
# (HAND_DROPOUT_GRACE_SECONDS), so a MediaPipe dropout never counts; this is
# the separate "user left the camera" case. 3 s is 20x the bridge, and longer
# than re-activating costs (1.5 s dwell + a pinch, ~2 s), so a hand that
# briefly leaves the frame and comes back does not usually pay more than it
# saves. It bounds how long control stays ACTIVE with no hand in view. (A
# different hand that takes over while visible is handled separately: the
# gate disarms on that ownership switch, so it must activate for itself.)
# A held button is
# released long before this, 0.15 s after the hand is lost, by the existing
# hand-loss emergency release.
CONTROL_ACTIVE_HAND_LOSS_SECONDS: float = 3.0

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
