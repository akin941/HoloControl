# Drag reliability: why a held pinch dropped, and what keeps it held now

> Update 2026-09-27: the activation gate this note mentions (the fist
> "disengage" hold, fix 6) no longer exists; a fist is only a clutch
> (`INTERACTION_MODEL.md`). A click (a pinch that has not moved more than
> 25 pt) now releases on its 2nd open frame; a drag keeps the release
> confirmation described here.

## The report

In virtual mode, the user pinched to "grab" and moved their hand to drag.
Sometimes the pinch stopped being recognised part-way through and the drag
ended, even though their fingers never opened.

No trace was recorded for that session, so the causes below come from reading
the code and from a camera-free geometric experiment, not from the user's
own landmarks. Each cause has a regression test in
`tests/test_drag_reliability.py` that fails on the pre-fix code (checked by
running the new tests against the pre-fix commit `005375a`).

## Five causes

### 1. Tilting the hand pushes a touching pinch over EXIT

The 2D contact ratio is `|thumb_tip - index_tip| / |wrist - middle_MCP|`,
both measured in the image. When the palm pitches toward or away from the
camera — which happens naturally while dragging — the palm-length denominator
foreshortens (roughly by `cos(pitch)`), but the fingertip gap does not shrink
the same way. The ratio grows even though the fingers still touch.

Measured with `holocontrol.synthetic.make_hand_3d`: one rigid 3D hand is
rotated and projected, so the 2D and 3D readings agree the way a camera's do.

| pitch | 0° | 20° | 35° | 50° | 65° |
|---|---|---|---|---|---|
| touching: 2D ratio | 0.144 | 0.152 | 0.173 | **0.217** | **0.326** |
| touching: 3D ratio | 0.144 | 0.144 | 0.144 | 0.144 | 0.144 |
| opened: 2D ratio | 0.513 | 0.546 | 0.626 | 0.797 | 1.000 |
| opened: 3D ratio | 0.513 | 0.513 | 0.513 | 0.513 | 0.513 |

The user's calibrated profile is ENTER 0.1857 / EXIT 0.2006. A touching pinch
crosses EXIT at about 45° of pitch. The world-landmark ratio does not move at
all, because world landmarks are a 3D model of the hand, not a projection.

### 2. The RELEASING state had no hysteresis

Once a held pinch went over EXIT for two frames it entered RELEASING. Before
the fix, it only returned to HOLD when a frame met the ENTER condition (plus
the local-gap check). A reading in the band between ENTER and EXIT, such as
0.19 with this profile, counted toward releasing. So the hysteresis band
collapsed exactly while a moving hand is noisiest. This profile's band is
also very narrow: 8% (0.1857 → 0.2006), measured on a still hand.

### 3. A one-frame tracking dropout reset the pinch

MediaPipe routinely loses a fast-moving hand for a frame or two. An empty
frame reset the hand's pinch state machine to UNARMED. UNARMED must see the
fingers apart (above EXIT) before it can arm again. So when the hand came
back still pinching, the pinch could not resume until the user opened their
fingers.

### 4. A LEFT/RIGHT label flip did the same

The gesture engine keeps per-hand state keyed by MediaPipe's handedness label.
A one-frame relabel of the same hand reset the old label's state and started
the new label UNARMED, with the same outcome as cause 3. The cursor
controller already recognised label flips; the gesture engine did not.

### 5. A second hand could take control mid-pinch

The cursor prefers the RIGHT-labelled hand. When the control hand was the
other label and a RIGHT hand came into view, control switched after five
frames. That ownership switch force-releases the button.

A sixth, related risk affects real-button mode rather than the virtual
report. Curled middle/ring/pinky fingers during a pinch can make the pose
classifier read FIST. A drag longer than 1.5 s would then count as the
disengage gesture and release the button.

## Fixes

Every threshold is in `config.py` under "Drag reliability", with its
derivation. None of the changes affects how a new pinch is **armed**: the
calibrated ENTER test is untouched, so these fixes cannot create a click that
would not have happened before.

| Cause | Fix | Where |
|---|---|---|
| 1 | While held, a frame is still pinched if the 2D ratio ≤ the hold threshold, **or** the world-space ratio ≤ 0.35 **and** the finger reaches out (tip-to-MCP / palm ≥ 0.65). | `_PinchStateMachine._still_held` |
| 1 | The hold threshold is floored at 1.25 × ENTER, so a narrow calibrated band is not used as-is while moving. The default profile is unchanged (0.50 > 1.25 × 0.35). | `PINCH_HOLD_EXIT_MIN_RATIO` |
| 1 (safety) | A FIST pose with finger reach ≤ 0.55 releases the hold outright. The 3D tip distance alone would also accept a fist (0.216 in the experiment), and so would this profile's 2D ratio (0.196). Reach separates the two cleanly (pinch 0.856, fist 0.457). | `PINCH_FIST_MAX_REACH_3D` |
| 2 | In RELEASING, any "still held" frame returns to HOLD. | `_PinchStateMachine.update` |
| 3 | A hand that was holding a pinch, or whose button was down, is bridged for up to 0.15 s by re-using its last landmarks for the gesture state. The cursor is told to hold exactly still (`DROPOUT_HOLD`), rather than being fed the stale landmarks, and it re-baselines when the hand returns. After 0.15 s, measured on the caller's clock, the normal "hand lost" emergency release runs. | `Session._bridge_dropouts`, `CursorController.update(dropout_hold=)` |
| 4 | A new label whose wrist is within 0.08 of a label that just vanished inherits its gesture state. This is the same distance the cursor uses for label-flip continuity, so both layers agree on what counts as the same hand. | `GestureEngine._carry_over_label_flips` |
| 5 | Control never moves to the preferred hand while the current control hand is pinching. | `CursorController._select` |
| 6 | When the world landmarks prove a held pinch is genuine, a FIST reading does not advance the disengage timer. A real fist fails that check, so disengaging still works. | `Session.step` |

Without world landmarks (for example, an old trace or another landmark
source), the 3D rescue, the fist rule and the gate exception all switch off,
and behaviour falls back to the 2D decision. The 1.25× floor and the
RELEASING fix still apply.

## Safety

This change went through the `input-safety-reviewer` agent, which approved it
with notes. Every note was fixed and has a test: cursor drift during a
bridge, scrolling from a bridged hand, dt-summed grace, mismatched label-flip
distances, and engine state surviving `hand_tracking` being switched off.

- **No frames counts as no hand.** The rules here run once per new frame. If
  the camera itself goes silent, `Session.on_camera_silence` runs the same
  hand-loss step once the newest frame is older than `CAMERA_SILENCE_SECONDS`
  (0.25 s), whether or not a button is held: a held button is released, a
  half-closed pinch is forgotten, a scroll ends, and the cursor re-baselines.
  Fingers still touching when the picture returns have to open before they
  click or scroll again. A fist clutch is kept, because nobody saw the fist
  open. A hand already being bridged at that moment is released within 0.40 s.
- **While frames arrive, the button outlives its hand by at most 0.15 s.** A bridged hand
  stops being bridged when the grace period expires. The hand is then
  reported lost, and the unchanged emergency path releases the button.
  CLAUDE.md invariant #3 now defines hand loss this way.
- **The cursor never moves during a bridge.** Feeding it the stale landmarks
  would not be enough: the smoothing filter would keep easing it toward the
  last real position, and with the button down that is a drag. The safety
  review measured about 0.007 of travel over a 4-frame gap. So the cursor
  holds exactly still (`DROPOUT_HOLD`, which also means no scrolling). On
  the hand's return it re-baselines, so movement during the gap is dropped
  rather than applied as one jump.
- **A frozen clock or a zero `dt` ends the bridge; it can never extend it.**
- **A fist always ends a drag, even when the 2D ratio would not.** This is
  stricter than before: previously, this profile kept a pinch held when the
  hand closed into a fist.

## Observability

- **Overlay (`--cursor-debug`):** `PINCH ST` shows the state, `(3D)` when the
  3D check is what keeps it held, and `BRIDGING` during a dropout. `PINCH END`
  shows the last end reason plus counts of opened / fist / interrupted.
  `TRACK KEEP` shows the bridge, label-flip and 3D-frame counts.
- **Gesture debug overlay (`--gesture-debug`):** hold threshold, 3D contact,
  reach, last end reason.
- **Session summary:** `pinches`, `ended: opened / fist / interrupted`, hold
  duration, 3D-kept frames, dropouts bridged, label flips kept. These are
  gesture-level counts, so they work in virtual mode, where there is no
  button and therefore no click counts at all.
- **Trace:** `contact_3d`, `reach_3d`, `hold_rescued_3d`, `end_reason` per
  hand.
- **Web panel:** the same pinch state, end counts and tracking-kept counts.

**`interrupted` is the number that describes a dropped drag.** It counts
pinches that ended without the fingers opening. If it stays above zero in
real use, record a trace (`--trace`) and replay it. The per-frame
`contact_3d` / `reach_3d` values show which of the thresholds above needs
real data.

## What is not known yet

All of the thresholds above were reasoned from synthetic geometry, not from
the user's camera:

- how noisy MediaPipe's world landmarks are in practice;
- the real reach values of this user's pinch and fist;
- how often dropouts last longer than 0.15 s.

The retest checklist is in the README's "Daily use" section. A trace of a
few real drags answers all three questions.
