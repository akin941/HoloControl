# TASK T19 — Right click with a thumb-to-middle pinch

## Goal

Add a second click channel: touching the thumb to the **middle** finger posts
a real right mouse button click, the same way thumb-to-index posts a left one.
This is the first new OS event type since the left button, so it needs its own
calibration, its own opt-in flag and its own safety review.

Depends on T16 (the button logic must live in `Session` before a second
button is added, or it will be duplicated twice over).

## Step 1 — Confirm the feature already has its geometry

`compute_features` already produces `middle_pinch_2d`, `middle_pinch_3d` and
`middle_pinch_ratio`. Read `geometry.py` and report:

- how the middle-pinch distances are computed and whether there is a local
  tip-gap equivalent to `thumb_index_local_gap` for the middle finger
- whether `middle_pinch_score` is ever populated (in the current code it is
  hard-coded to `0.0` in `compute_features` — confirm)

If the local gap for the middle finger does not exist, add it exactly the
way `thumb_index_local_gap` is computed, normalized by the middle finger's
distal phalanx, and name it `thumb_middle_local_gap`. The contact rule for
the left button requires the global ratio **and** the local gap to agree; the
right button must use the same two-signal rule, not a weaker one.

## Step 2 — Calibrate the middle pinch

The middle finger is longer than the index, so its contact distances differ.
Reusing the index thresholds would give a badly tuned right click.

Extend the pinch calibration with two stages, after the existing three:

```python
    ("MIDDLE_NEAR", "Thumb CLOSE to the middle fingertip but NOT touching"),
    ("MIDDLE_TOUCH", "Thumb and MIDDLE fingertips TOUCHING"),
```

Reuse `FAR` from the existing flow as the far distribution — the user should
not hold their hand open twice. Run the same pipeline (`calibrate`, outlier
filtering, separability, the T11 noise-aware hysteresis widening) on the
middle-finger samples.

`CalibrationProfile` gains three optional fields with fallbacks:

```python
    middle_contact_enter_2d: float | None = None
    middle_contact_exit_2d: float | None = None
    middle_local_gap_enter: float | None = None
```

When absent, right-click stays **disabled** rather than falling back to the
index thresholds. A wrongly tuned right click opens context menus at random;
refusing to run is the safer default. Print a clear message saying the
profile has no middle-pinch calibration and how to produce one.

## Step 3 — A second action channel

`GestureReading` gains:

```python
    middle_action: Action = Action.NONE
    middle_pinch_state: str = ""
```

`HandGestureTracker` gains a second `_PinchStateMachine` fed with the
middle-pinch contact values and its own thresholds from the profile.

**Mutual exclusion.** The thumb cannot genuinely touch both fingertips at
once, so simultaneous activity means one of them is wrong. Implement:
whichever channel reaches `PINCHED` first owns the interaction, and the other
is forced back to its unarmed state until the owner releases. Add a test for
the case where both cross their thresholds on the same frame — pick the one
with the smaller normalized contact distance and document that tie-break in
the code.

Priming (T10) applies to the index channel only. Do not prime the middle
channel: there is no double right-click.

## Step 4 — The backend

In `platform/macos_cursor.py`, add `MacOSRightButtonOutput`, modelled exactly
on `MacOSLeftButtonOutput` but using `kCGEventRightMouseDown`,
`kCGEventRightMouseUp` and `kCGMouseButtonRight`.

Do **not** add a right-drag path. There is no `kCGEventRightMouseDragged`
usage in this project and no reason for one: a right click is a press and a
release at one point. While the right button is down, movement stays
suppressed exactly like the drag-slop case, so a context menu opens where the
user aimed.

This is a new event type. Update the allowed-events list in `CLAUDE.md`, in
the `platform/__init__.py` docstring and in the README safety section, and
run the `input-safety-reviewer` agent before committing.

## Step 5 — Button controller and gate

Add a second `ButtonController` instance for the right button in `Session`.
Everything that protects the left button must protect this one identically:

- no duplicate down or up
- an emergency release on hand loss, ownership switch, mapping guard,
  output disable and disengage
- a release on shutdown, in the same `finally` path
- suppression while the control gate is disengaged

The safest way to get this right is to make the emergency and teardown code
iterate over a list of button channels rather than naming the left one. Do
that; do not copy the block.

## Step 6 — CLI

```
--real-right-button   REAL macOS RIGHT mouse button via a thumb-to-middle
                      pinch. Requires --real-cursor and a profile containing
                      middle-pinch calibration.
```

Reject it with a clear message when either requirement is missing.

## Step 7 — Overlay and trace

Add a `RIGHT BUTTON` block to the panel mirroring the left one (state, last
event, counts), and add the right-button fields to the trace record and to
the replay event timeline.

## Step 8 — Tests

Create `tests/test_right_click.py`:

1. `test_middle_pinch_produces_right_down_and_up`
2. `test_right_button_disabled_without_middle_calibration`
3. `test_index_and_middle_are_mutually_exclusive` — while the left button is
   held, a middle-pinch contact produces nothing.
4. `test_simultaneous_crossing_picks_the_closer_contact` — the documented
   tie-break.
5. `test_right_button_released_on_hand_loss`
6. `test_right_button_released_on_disengage`
7. `test_right_button_released_on_shutdown`
8. `test_no_right_drag_event_is_ever_created` — assert
   `kCGEventRightMouseDragged` does not appear anywhere in `src/`.
9. `test_movement_is_suppressed_while_the_right_button_is_down`
10. `test_priming_does_not_apply_to_the_middle_channel`
11. `test_old_profile_without_middle_fields_still_loads`

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
grep -rn "kCGEvent" src/holocontrol/platform/macos_cursor.py
```

The last command must show only: left down, left up, left dragged, right
down, right up, and the event source constant. Paste it.

## DONE WHEN

- [ ] Right click works from a calibrated thumb-to-middle pinch
- [ ] Without middle calibration the feature refuses to run
- [ ] The two channels are mutually exclusive with a documented tie-break
- [ ] Every safety path covers both buttons through one shared list
- [ ] The allowed-event list is updated in all three documents
- [ ] Eleven tests pass, full suite passes
- [ ] `input-safety-reviewer` returns APPROVE or APPROVE WITH NOTES

## FORBIDDEN

- Do not fall back to the index thresholds for the middle finger.
- Do not add a right-drag event.
- Do not copy the emergency-release block; make it iterate over channels.

## Commit

```bash
git add -A
git commit -m "feat: right click from a thumb-to-middle pinch

A second, separately calibrated pinch channel posts the real right mouse
button. The middle finger is longer than the index, so it gets its own
ENTER/EXIT/local-gap thresholds from two new calibration stages, and without
them the feature refuses to run rather than guessing. The two channels are
mutually exclusive, movement is suppressed while the right button is held so
a context menu opens where the user aimed, and every emergency and teardown
path now iterates over both button channels instead of naming the left one."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --pinch-calibrate --save-profile pinch_profile_v4.json
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --real-right-button --pinch-profile pinch_profile_v4.json
```

1. Başparmak ve orta parmağı birleştir: sağ tık menüsü açılıyor mu?
2. Menü imlecin olduğu yerde mi açıldı, kayarak başka yerde mi?
3. Sol tık hâlâ çalışıyor mu, sağ tıkla karışıyor mu? Özellikle hızlı
   geçişlerde dene.
4. Sağ tık yaparken elini gezdir: menü hareket ediyor mu? Etmemeli.
5. 5 dakika normal kullanım: istemsiz sağ tık oldu mu?
