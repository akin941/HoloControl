# Interaction model: open hand moves, pinch is the button, fist is the clutch

Status: implemented 2026-09-27. Measured on the owner's real landmarks
(`~/holo_activation.jsonl`, a 23 s live dry-run session, and
`~/holo_pose.jsonl`, the 4 x 110-frame pose calibration) replayed through the
pipeline, and on kinematic synthetic hands. Not yet exercised on the real
camera.

## Owner decision

After a real dry run, the owner rejected the DISARMED -> ARMING -> ARMED ->
ACTIVE activation model (the 23 s session: 2 pinches, both consumed as
activation confirmations, 0 clicks). The product's interaction model is now:

1. A visible hand that is not a fist moves the cursor.
2. A fist is **only** a clutch: the cursor stops the moment the fist starts,
   the hand can move anywhere, and opening it continues from where the cursor
   stopped. A fist has no other meaning however long it is held; it never
   disarms anything.
3. The thumb-index pinch is the left mouse button: contact = mouseDown,
   release = mouseUp. Click, drag and double-click are the OS's reading of
   those edges, with no special gesture.

## What was removed

- `control_gate.py` (`ControlGate`, `ControlState`, `GateStatus`) and every
  use of it: Session's gate argument, the consumed-confirmation-pinch masking,
  the `gate` trace record and header, replay's gate reconstruction and
  keyboard-toggle replay, the SPACE toggle, `--engage-on-start`,
  `--no-control-gate`, the scenario `"gate"` option and its three scenarios,
  the overlay `GATE` lines, the summary's armed/activated/disarmed section,
  the HUD progress bar, and the web page's engage banner.
- Config `CONTROL_*`, and T10's pinch priming (`PINCH_PRIMED_CONFIRM_FRAMES`,
  `PINCH_PRIMING_ENABLED`, `set_primed`): with the new onset every pinch is
  faster than a primed one was.
- `docs/analysis/ACTIVATION.md`, `tests/test_control_gate.py`,
  `tests/test_activation.py`, `tests/test_priming.py`.

What stops output while running, now that there is no gate:

- **Take the hand out of view** -- always available: movement stops at once
  and a held button is released 0.15 s later (the dropout grace).
- Quit: `q` / Esc in the preview window, or Ctrl-C in the terminal (once a
  pinch has focused another app, the window no longer has the keyboard).
- With `--control-server`: switch off `cursor_move` / `mouse_buttons` /
  `scroll` on the page; turning a capability off never needs confirmation.

Real output still starts unarmed and baselines first, so launching never
moves the pointer.

## Interaction state

`SessionFrame.interaction` is derived fresh every frame, so there is no
state machine for the user to track:

| State | Meaning |
|---|---|
| `NO_HAND` | no control hand (after the 0.15 s dropout bridge) |
| `TRACKING` | a non-fist hand moves the cursor |
| `CLUTCH` | fist: the cursor is frozen |
| `PRESSED` | the index pinch is held: the left button is down |
| `TRACKING_OFF` | the `hand_tracking` capability is off |

The overlay banner (real or dry-run mode), the HUD, the headless status line
and the web page show it. The overlay adds `HAND` (state, drag, fist),
`CLUTCH` (count, freeze latency) and `PINCH TIME` (contact -> DOWN,
open -> UP) lines; the session summary adds the same numbers; the trace
records `interaction`, and per hand `pose_instant` and `fist_now`.

## Fist clutch latency

### Root cause

The clutch waited for the **smoothed** pose. The pose classifier runs on an
EMA of the landmarks and an EMA of the scores (both alpha 0.4), which is what
made it reliable (all four poses 90/90 on the owner's camera), but it trails
a change of shape by 3 frames. The clutch then required 4 consecutive
smoothed-FIST frames. On the owner's real session the unsmoothed classifier
already read FIST (score 1.00) on the first closed frame, yet the cursor kept
moving 6 more frames: 10.301 s -> 10.635 s and 13.869 s -> 14.201 s, about
333 ms each.

### Fix: a fast path for a hand that is closing

`HandGestureTracker` also classifies each frame's raw landmarks with the
same scores, veto and calibrated thresholds (`GestureReading.pose_instant`);
the classifier itself is unchanged. The clutch now engages on either:

- **slow path** (unchanged): 4 consecutive smoothed-FIST frames;
- **fast path**: 2 consecutive frames of `fist_closing`, which means the unsmoothed pose is FIST
  **and** the same hand was open (average curl under `FIST_AVG_CURL`, 0.55)
  within the last 5 frames.

The clutch releases after 2 consecutive frames with neither signal. The
first frame after release is a baseline, so there is no cursor delta and no jump.

Why "was open": the unsmoothed classifier's fist score cannot tell a fist
from an index bent ~50 degrees over three folded fingers (both saturate at
1.00). What differs is time. A real closure goes from curl ~0.25 to ~0.95 in
1-3 frames (every real episode), whereas the bent pose sits at ~0.94 the
whole time. Without the "was open" condition, the fast path clutched a noisy
bent pose 13 times per 1650 frames against 5 for the old clutch. With it,
the count is 5, identical to before.

Why 2 frames: in the real session, unsmoothed FIST frames outside a fist
came singly (a fast-moving open hand at 3.767 s, a pinch opening at
9.168 s), never twice in a row.

### Measured

These are the owner's real frames, re-timed. An open hand moves at
0.25 image widths/s, closes through one half-closed frame and keeps moving
closed. Latency counts from the first frame the hand is seen closed.

| fps | before: frames / ms / cursor travel | after: frames / ms / cursor travel |
|---|---|---|
| 30 | 6 / 200 ms / 65.4 pt | 1 / 33 ms / 9.7 pt |
| 15 | 6 / 400 ms / 169.5 pt | 1 / 67 ms / 23.6 pt |
| 60 | 6 / 100 ms / 23.9 pt | 1 / 17 ms / 4.4 pt |

Replaying the real session: the first clutch engages at 10.334 s instead of
10.635 s, and the second at 13.935 s instead of 14.201 s. With the fist
held, cursor travel is 0.0 pt, and the first open frame has a 0.0 pt delta.

The frames in which the fingers are physically closing but not yet read as
closed (1-3 frames in the real episodes) are before any classifier can see a
fist. That remainder cannot be removed without predicting the gesture.

## Pinch = mouse button; the double-click root cause

### Measured before

The owner's real open, closing, contact and opening frames were
re-timed into two-pinch sequences and fed through the real Session with the
button on:

- **30 fps:** any pinch with less than 200 ms of contact produced **no click at all**, and a
  67 ms opening merged two pinches into one. Contact to mouseDown took
  167 ms; open to mouseUp took 133 ms.
- **15 fps:** no pinch up to 267 ms of contact clicked at all.
- **Real session:** the first contact frame to `PINCH_START` took 434 ms and
  234 ms. In the 434 ms case, a single local-gap reading of 1.06 against a
  1.00 threshold reset CLOSING.

### Root cause

The root cause was in the detector timing, not in the macOS metadata and
not in the 0.8 s window:

1. **Onset:** 3 consecutive contact frames arm CLOSING, and 3 more emit `PINCH_START`.
   That is 6 frames: 200 ms at 30 fps, 400 ms at 15 fps. A natural quick
   pinch is shorter, so it never became a mouseDown.
2. **Release:** 2 open frames in HOLD, then 3 in RELEASING, which is 5 frames.
   Any held frame during RELEASING cancels the release. When the second
   pinch closed before the first release was confirmed, the two pinches
   became one long press.
3. The minimum DOWN-to-DOWN interval was 11 frames (367 ms at 30 fps). It
   also required at least 200 ms of contact and 167 ms of opening per pinch.

The macOS side was already correct, and is now tested:
- The Quartz backend sets `kCGMouseEventClickState` on both the DOWN and
  the UP.
- Session gives a pair the same click state.
- `ClickSequenceTracker` promotes a DOWN to click state 2 when it comes
  within 0.8 s and 60 pt of a clean first click.

Synthetic events carry whatever click state they are given. The age that
tracker measures (detected UP to detected DOWN) is close to the physical
gap, because both edges are delayed alike.

### Fix, index channel only

- **Onset:** CLOSING on the first contact frame, `PINCH_START` on the
  second **consecutive** one (`PINCH_INDEX_ARM_FRAMES`,
  `PINCH_INDEX_CONFIRM_FRAMES`).
  - Measured basis: in 840 real non-pinch frames, contact frames outside a
    real pinch occurred only inside fists, in runs of at most 1 when
    unblocked.
  - **Strict:** any non-contact or fist frame during CLOSING returns to
    FAR_ARMED. Replaying the real session without that rule produced a
    false click at 11.201 s: a hand opening out of a fist read one contact
    frame, and 230 ms later a single further contact frame completed it.
  - A fist blocks arming on the frame it is seen (`fist_now`: smoothed or
    unsmoothed FIST).
- **Release of a click:** RELEASING on the first frame that is neither 2D-
  nor 3D-held, `PINCH_RELEASE` on the second. In the real session no held
  pinch had a single not-held frame before the fingers really opened.
- **Release of a drag is unchanged:** 2 frames in HOLD and 3 in RELEASING.
  "Drag" means the cursor has moved more than
  `CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS` (25 pt) since the pinch took
  hold, the same line the double-click logic draws between a click and a
  drag, **or** the pinch has been held for 0.3 s
  (`PINCH_INDEX_CLICK_MAX_HOLD_SECONDS`). The time rule covers a still
  press-and-hold and the start of a slow drag, while the 150 ms pinch lock
  keeps the cursor from building travel. Every click cadence measured above
  (contact 67-267 ms) stays under it. A moving hand is where tracking noise
  is, and a dropped drag was the owner's first complaint
  (`DRAG_RELIABILITY.md`). A LEFT/RIGHT label flip carries the drag status
  over; a genuine ownership switch starts it fresh.
- **Middle and ring channels are unchanged:** 3 + 3 and 2 + 3 frames. The
  owner's calibration shows long false-contact runs for them: in POINT the
  thumb rests on the curled middle finger (runs of 34, 15 and 31 frames),
  and in FIST the middle channel reads contact for all 110 frames. They
  must not get faster. This is a pre-existing risk for `--real-right-button`
  and `--real-scroll` users, noted here and not changed.
- **The index yields to a closer sibling:** because the index now starts in
  2 frames and the middle in 6, the old same-frame tie-break could no longer
  keep a middle pinch from being read as an index one. While nothing owns
  the thumb, a middle or ring channel reading a closer contact sends the
  index back to FAR_ARMED. It then needs two fresh consecutive frames, so a
  one-frame falter in the sibling's reading cannot become a left click. In
  the real session the middle and ring channels never read contact during
  either real index pinch.
- **The clutch waits for the mouseUp.** The cursor layer counts RELEASING
  as still pinching, so a fist closing during a drag's release engages the
  clutch only after the button is up.

### Measured after

On the same real frames:

| | 30 fps | 15 fps |
|---|---|---|
| contact -> mouseDown | 33 ms (was 167) | 67 ms (was none up to 267 ms of contact) |
| open -> mouseUp (click) | 33 ms (was 133) | 67 ms |
| shortest contact that clicks | 67 ms, 2 frames (was 200 ms) | 100-133 ms, 2 frames |
| shortest opening that separates two pinches | 67 ms (was 167 ms) | 133 ms |
| minimum DOWN -> DOWN | 4 frames, 133 ms (was 11 frames, 367 ms) | 267 ms |
| recognizer re-armed after mouseUp | immediately (FAR_ARMED) | immediately |

At 30 fps, every combination of 67-267 ms contact and 67-267 ms gap
produces `DOWN(1) UP(1) DOWN(2) UP(2)`. At 15 fps every combination from
100 ms up does; a 67 ms contact is one frame there, and one observation
cannot pass a two-observation rule.

Replaying the full real session gives:
- 2 clicks, for the 2 real pinches.
- 3 clutches, for the 3 real fists.
- 0 false clicks.
- For the pinch followed by a fist, mouseUp came 267 ms earlier than before.

## Safety invariants

| Invariant | Pinned by |
|---|---|
| A visible non-fist hand moves the cursor; nothing to activate | `test_fist_clutch`, `test_interaction_model::test_a_pinch_clicks_with_no_activation_step_first` |
| A fist is only a clutch; 10 s of fist still means nothing else | `test_a_fist_held_for_ten_seconds_is_still_only_a_clutch`, `test_there_is_no_activation_state_left_to_disarm` |
| Clutch stops the cursor one frame after the hand is seen closed, at 15/30/60 fps | `test_closing_a_fist_mid_motion_stops_the_cursor_one_frame_after_it_closes` |
| Zero cursor delta while clutched; fresh anchor and zero delta on release | `test_movement_during_a_held_fist_produces_zero_cursor_delta`, `test_opening_the_fist_takes_a_fresh_anchor_and_never_jumps` |
| The fast path makes no fist-like pose clutch more easily | `test_the_fast_path_never_fires_on_a_bent_pointing_index`, `test_other_non_fist_poses_never_clutch` |
| One DOWN per pinch, one UP per release; fast double pinch = two cycles, the second with clickState 2 | `test_click_cadence` |
| What Quartz posts: DOWN(1) UP(1) DOWN(2) UP(2) | `test_macos_receives_two_click_cycles_with_click_state_2_on_the_second` |
| No click from one contact frame, a stale CLOSING, or a fist frame | `test_a_single_contact_frame_never_clicks`, `test_a_stray_contact_frame_cannot_be_completed_by_a_later_one`, `test_a_fist_frame_during_closing_cancels_the_pinch` |
| A drag keeps its release confirmation; a 2-frame glitch does not drop it | `test_a_two_frame_glitch_mid_drag_does_not_drop_it`, `test_a_drag_releases_after_the_unchanged_drag_confirmation` |
| A fist during a drag releases the button before the clutch takes over | `test_a_fist_during_a_drag_releases_before_the_clutch_takes_over`, `test_drag_reliability` |
| 150 ms dropout bridge; sustained loss releases after the grace, on the clock | `test_a_brief_dropout_keeps_the_drag`, `test_sustained_hand_loss_releases_the_button_after_the_grace` (15/30/60 fps) |
| A camera that stops delivering frames counts as hand loss after 0.25 s: a held button is released once, the cursor does not jump and a half-closed pinch does not press when the picture returns; shorter gaps change nothing | `test_camera_silence` |
| A returning hand never jumps the cursor, even after a long loss | `test_a_hand_coming_back_elsewhere_does_not_jump_the_cursor` |
| A second hand cannot steal a drag | `test_a_second_hand_cannot_steal_a_drag_from_the_preferred_hand`, `test_drag_reliability` |
| A frame that emergency-releases can never also press (no UP-then-DOWN left held) | `test_an_ownership_switch_on_the_frame_a_pinch_starts_never_leaves_the_os_button_down`, `test_a_disabled_driver_never_turns_a_pinch_into_a_press` |
| A still press or a slow drag start keeps the drag-grade release | `test_a_long_still_press_keeps_the_drag_grade_release`, `test_a_label_flip_mid_drag_keeps_the_drag_grade_release`, `test_the_drag_status_does_not_pass_to_a_hand_taking_over` |
| Frame rate and jitter do not change the event sequence | `test_frame_rate_does_not_change_the_event_sequence`, `test_jittered_frame_times_do_not_change_the_event_sequence` |

Two pre-existing defects were found and fixed on the way:

1. **The virtual cursor re-centred on the second consecutive hand-lost
   frame.** `_on_hand_lost` fell through to a full `reset()`. The real
   cursor, driven by deltas only, never moved, but in virtual mode the
   cursor jumped to the centre when the hand came back.
2. **The emergency-release frame reported the button still DOWN.**

Replay also now reads the calibrated pose thresholds from the trace header.
Before, it classified poses with the defaults, which would have made the fist
signals differ from the live run.

## Safety review

The input-safety review of this change (2026-09-27) **blocked** it on one
finding, now fixed.

- **The stuck button.** A PINCH_START on the same frame as an emergency
  release produced a frame that carried both, and `RealOutput` posted UP
  then DOWN. The OS button then stayed held while Session believed it was
  up. It is reachable in two ways:
  - **Two hands:** the new control hand's pinch starts on the very frame
    ownership switches. The old gate had masked this by disarming on an
    ownership switch. The reviewer's two-hand fuzz hit it in 104 of 3000
    runs.
  - **A disabled driver:** every frame is an emergency frame, so every pinch
    was posted as UP then DOWN. This variant was already reachable at
    f281508.
- **The fix, in three layers:**
  - Session drops a START on an emergency frame.
  - `RealOutput.apply` never presses on an emergency frame.
  - Replay flags any LEFT_DOWN on an emergency frame.

  The fuzz now gives 0 of 3000.
- **Medium and low notes, all applied:**
  - The 0.3 s drag rule.
  - The yield drops the index back to FAR_ARMED.
  - The clutch waits for the mouseUp.
  - The label-flip rename in the gesture engine.
  - Drag status is cleared on an ownership switch.
  - The docs name "take the hand out of view" as the stop.
- **Declined:** using only the smoothed pose for the fist release of a
  click-grade hold. The release also needs the index to be curled in
  (3D reach at most 0.55). Real pinches measured at least 0.64 and real
  fists at most 0.47, and the unsmoothed signal is what makes a fist end a
  drag promptly.

## Known limits

- The frame counts are observations, not times: at 15 fps each edge takes
  twice as long as at 30 fps. The dropout grace remains time-based, measured
  on the caller's clock.
- The onset and release counts rest on one 23 s live session and one pose
  calibration. The next real trace with ten quick double-pinches is the
  first real check of the fast release on a still hand.
- That Finder opens a folder on a `clickState=2` pair from HoloControl is
  verified in code and tests, not yet on the owner's Mac.
