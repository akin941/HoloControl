# Activation: DISARMED → ARMED → ACTIVE

## Why the old gate was not enough

Before this change, the control gate (T17) made real output ACTIVE after an
open palm was held still for 1.5 s. It made output inactive again after a
fist was held for 1.5 s. Output meant cursor movement, mouse buttons and
scroll. The real gate code was run through the real `Session`, commit
`ab560d7`, with synthetic hands. It showed three problems:

- **An open palm alone activated.** Output was allowed at t = 1.53 s with no
  other gesture. An open hand resting still in view is the most natural pose
  there is, and the pose-classifier fix made it register *more* reliably.
- **The next pinch was a real click.** Immediately after that palm-only
  activation, the first pinch produced `LEFT_DOWN`/`LEFT_UP`.
- **Hand loss never disarmed.** After 10 s with no hand in view, the gate
  still read ENGAGED with output allowed. The next hand to appear, anyone's,
  had the cursor.

## Where the fix lives

The gate is the pure state machine in `control_gate.py`. `Session.step`
feeds it and applies its decision. It never did UI work, so the fix stays in
those two places. The overlay, HUD, web page, trace and summary only display
what `Session` decided.

- **Virtual mode** (no `--real-cursor*`) has no OS output and constructs no
  gate. The same pipeline reports `ACTIVE` and nothing is gated. This is
  unchanged.
- **`--real-cursor-dry-run`** runs the *same* gate and button decisions but
  posts no events. That makes it the safe way to practise and verify the
  flow.

## State machine

```
DISARMED ──open palm, hand still, CONTROL_ENGAGE_HOLD_SECONDS──▶ ARMED
  │ (reported as ARMING, with progress, while the dwell runs)
  │
ARMED ──a NEW index PINCH_START, after the arming frame──▶ ACTIVE
  │     the confirming pinch is CONSUMED
  ├──CONTROL_ARM_CONFIRM_SECONDS pass without it──▶ DISARMED "confirm_timeout"
  ├──control hand absent (past the dropout bridge)──▶ DISARMED "armed_hand_lost"
  ├──genuine control-hand ownership switch──▶ DISARMED "armed_hand_changed"
  └──fist held CONTROL_DISENGAGE_HOLD_SECONDS──▶ DISARMED "armed_fist"

ACTIVE ──fist held CONTROL_DISENGAGE_HOLD_SECONDS──▶ DISARMED "fist"
   ├──control hand absent CONTROL_ACTIVE_HAND_LOSS_SECONDS──▶ DISARMED "hand_lost"
   └──a different hand takes control (ownership switch)──▶ DISARMED "hand_changed"
```

Three edge rules apply on top of this diagram:

- **Brief absence while ARMED.** In ARMED, a hand absence of up to
  `HAND_DROPOUT_GRACE_SECONDS` (0.15 s) is tolerated before
  `armed_hand_lost`. Nothing is held yet, so the drag bridge does not cover
  this state; without the tolerance, one missed frame at 15 fps would throw
  away a completed dwell.
- **A clock that runs backwards.** ARMED disarms (`clock_reset`). ACTIVE
  and DISARMED only restart their timers.
- **Toggle and forced disarms.** They are reported on the next update like
  any other disarm: the emergency label becomes `disarmed (toggle)`, the log
  records the event, and `just_changed` is set.

- **Freshness is structural.** The pinch detector only emits `PINCH_START`
  for a pinch that closed from open. The gate only accepts a `PINCH_START`
  on a frame whose time is after the arming frame. A pinch held while
  arming, or one that started on the arming frame itself, therefore never
  confirms.
- **Consumption.** On the activation frame, `Session` records every pinch
  channel (index, middle, ring) that is held, or already CLOSING, at that
  moment. Those channels'
  actions are masked from the button, right-button and scroll logic until
  each pinch ends. A release-and-re-close wobble (RELEASING → HOLD) is still
  the same pinch, so it stays masked. The first click is the next,
  separate pinch. `frame.action` keeps the true gesture event, so traces and
  scenarios still show it.
- **Time, not frames.** Every duration is measured on the caller's clock
  `t`, never by counting frames. A clock that runs backwards restarts timers
  rather than firing them.
- **Keyboard SPACE toggle and `--engage-on-start`.** These are explicit
  non-camera acts, so they activate directly. They go through the same
  `activated` path, so a pinch held (or closing) at that moment is consumed
  too. Each toggle is written to the next frame's trace record, and replay
  applies it at the same point.

## Chosen durations

All values are in `config.py`, next to their rationale.

| constant | value | reasoning |
|---|---|---|
| `CONTROL_ENGAGE_HOLD_SECONDS` | 1.5 s (unchanged) | Only has to reject a *moving* open palm now. The confirmation pinch carries the "was it deliberate?" decision. |
| `CONTROL_ARM_CONFIRM_SECONDS` | **2.5 s** | Seeing ARMED takes ~0.25–1 s (visual reaction), closing a pinch ~0.3 s, and the detector's 3 confirm frames 0.1 s at 30 fps or 0.2 s at the 15 fps this camera drops to. ~1.5 s is comfortable; 2.5 s adds margin for a first-time user. Short, because a false arm followed by a spontaneous pinch inside this window is the only accidental activation left. |
| `CONTROL_DISENGAGE_HOLD_SECONDS` | 1.5 s (unchanged, **deliberately not "instant"**) | A brief fist is the cursor **clutch**, used to reposition the hand and typically held under ~1 s. A short disarm hold would turn every clutch into a disarm. The emergency *effects* of a fist are already fast: the clutch freezes the cursor within ~4 frames, and the pinch detector's fist rule releases a held button. The test measures the button up within 0.4 s. Only losing control authority waits the full hold. |
| `CONTROL_ACTIVE_HAND_LOSS_SECONDS` | **3.0 s** | 20× the 0.15 s dropout bridge, so a MediaPipe dropout never counts. Longer than re-activating costs (~2 s: dwell plus pinch), so a hand that briefly leaves the frame is not punished more than the wait saves. It bounds how long an unattended ACTIVE lasts for whichever hand appears next. A held button is released after 0.15 s by the existing hand-loss emergency, long before this timeout. |

**Two distinct notions of hand loss:**

- **Tracking dropout** (≤ 0.15 s, `HAND_DROPOUT_GRACE_SECONDS`): bridged.
  The hand counts as present, the drag continues, nothing disarms.
- **The user left the camera** (≥ 3 s while ACTIVE): disarm. A button was
  already released at 0.15 s.

**One frame-based latency remains, in the pose classifier, not the gate.** A
pose is only reported after 3 frames plus score smoothing. That is ~0.1 s at
30 fps and ~0.3 s at 10 fps, and it passes before the dwell clock can start.
The classifier was left untouched, as asked. The tests measure the gate's
durations from the first ARMING frame, and those are frame-rate independent
within one frame.

## Safety invariants and the tests that pin them

The tests are `tests/test_activation.py` (Session-level, asserting on the
button events that would reach the OS), `tests/test_control_gate.py` (the
pure machine) and three `tests/scenarios/activation_*.json` files.

| # | invariant | test(s) |
|---|---|---|
| 1 | Open palm alone never activates (20 s held, not one frame of output) | `test_open_palm_alone_never_activates` (both files), `activation_open_palm_alone.json` |
| 2 | Dwell arms; a separate pinch activates | `test_open_palm_dwell_enters_armed_with_progress`, `test_a_fresh_pinch_after_arming_activates` |
| 3 | A stale pinch cannot confirm | `test_a_pinch_made_before_arming_cannot_confirm`, `test_a_pinch_start_on_the_arming_frame_does_not_confirm`, `test_a_held_pinch_does_not_confirm` |
| 4 | The confirming pinch produces zero click events, even held and moved | `test_the_confirmation_pinch_produces_zero_click_events`, `test_holding_and_moving_the_confirmation_pinch_produces_no_click_or_drag`, `activation_confirm_then_click.json` |
| 5 | The first click needs a full release plus a new pinch; a wobble is not a release | `test_release_then_a_fresh_pinch_is_a_normal_click`, `test_the_first_click_needs_a_full_release_of_the_confirmation_pinch` |
| 6 | Fist disarms, without stillness, and ends a drag first | `test_fist_disarms_active_after_the_configured_hold_without_stillness`, `test_fist_while_dragging_releases_the_button` |
| 7 | Sustained hand loss disarms | `test_sustained_hand_loss_disarms`, `activation_hand_lost_disarms.json` |
| 8 | A short dropout neither disarms nor drops the drag | `test_a_short_dropout_does_not_disarm_or_drop_the_drag` |
| 9 | Any disarm with a button down guarantees UP | `test_sustained_hand_loss_with_the_button_down_guarantees_up`, `test_disarming_by_the_gate_while_the_button_is_down_releases_it` |
| 10 | A second hand cannot take an ACTIVE drag; a hand that takes over after the control hand leaves must activate for itself | `test_a_second_hand_cannot_take_ownership_during_an_active_drag`, `test_a_different_hand_taking_over_an_active_session_disarms` |
| — | A pinch closing, or a right-click pinch held, at a keyboard activation is consumed | `test_a_keyboard_activation_mid_closing_pinch_does_not_click`, `test_a_right_click_or_scroll_pinch_held_at_activation_is_consumed_too` |
| 12 | Durations are frame-rate independent (10, 15 ± 60%, 30, 60 ± 30% fps) | `test_low_and_variable_frame_rates_keep_the_same_timings`, `test_durations_do_not_depend_on_the_frame_rate` |
| — | Replay rebuilds the gate, including keyboard toggles | `test_replay_rebuilds_the_gate_so_a_confirmation_is_not_replayed_as_a_click`, `test_replay_applies_recorded_keyboard_toggles` |
| — | An emergency release leaves a healthy button backend usable | `tests/test_real_output.py::test_an_emergency_release_leaves_the_button_usable` |

**Run against the old gate (`ab560d7`)**, the same Session probe showed:

| check | before | after |
|---|---|---|
| open palm alone | output allowed at 1.53 s | never |
| next pinch after activation | `LEFT_DOWN`/`LEFT_UP` | consumed, zero events |
| 10 s without a hand | ENGAGED, output allowed | DISARMED `hand_lost` |

The Session-level tests all fail on the old code: behaviourally for
invariant 1, and because the old gate has no ARMED state at all for the
rest.

## Input-safety review

Verdict: approve with notes. Every note was fixed and has a test.

- **Clock running backwards while ARMED.** This could crash the gate. It now
  disarms with `clock_reset`.
- **Keyboard activation during a closing pinch.** The pinch could still
  click a few frames later. CLOSING channels are now consumed.
- **Toggle disarm not reported.** It now carries its reason into the next
  update.
- **Replay ignored keyboard toggles.** They are now recorded and replayed.
- **A different hand could inherit an ACTIVE session.** When the control
  hand left while another hand stayed visible, that hand took over with no
  hand-loss timeout. The gate now disarms on that ownership switch.
- **One missed frame cancelled ARMED.** It now gets the 0.15 s grace.
- **Pre-existing, and now much more visible: every emergency release
  disabled the real button backend for the rest of the session.** That
  covers hand lost, disarm, and `mouse_buttons` being revoked. After any of
  them, clicks were silently dropped until restart. Disarm and re-activate
  is now a normal cycle, so this is fixed in `RealOutput.force_release_all`:
  it releases, and disables a backend only if the release itself fails.

## What changes for the user

| | before | now |
|---|---|---|
| **Taking control** | Hold an open palm still for 1.5 s. | Hold an open palm still for 1.5 s: the banner turns amber, **ARMED**. Then pinch within 2.5 s: **ACTIVE**. That pinch never clicks; open the fingers, then pinch again to click. |
| **Giving up control** | Hold a fist for 1.5 s. | Hold a fist for 1.5 s. Unchanged. |
| **Leaving the camera** | Control stays on indefinitely. | Control turns off after 3 s without a hand, or as soon as a different hand takes over. |
| **Clicks after an emergency release** | Dead until restart. | Keep working. |
| **State names** | ENGAGED / ENGAGING / DISENGAGING / DISENGAGED | ACTIVE / ARMING / ARMED / DISARMED |

## Observability

- **Banner** (overlay, HUD, web): state, progress bar, and a hint showing
  the confirmation countdown or the no-hand timer. Colours: green ACTIVE,
  amber ARMING/ARMED, red DISARMED.
- **`--cursor-debug` panel:**
  - `GATE`: state, dwell %, confirmation seconds left, no-hand seconds, and
    consumed channels.
  - `GATE LOG`: arms, activations, disarms, and the last disarm reason.
- **Trace `gate` record:** `state`, `progress`, `hint`, `activated`,
  `confirm_remaining`, `hand_lost_for`, `disarm_reason`, `consumed`. The
  header records `gate.enabled`, so replay rebuilds the gate.
- **Structured log:** `gate armed`, `gate activated` (consumed channels),
  `gate disarmed` (reason).
- **Session summary:** armed, activated, consumed confirmations, and
  disarms by reason. Printed only when a gate ran.
