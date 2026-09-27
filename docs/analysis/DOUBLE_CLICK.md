# Double-click via two pinches: analysis and fix plan

> **Resolved 2026-09-27** -- see `INTERACTION_MODEL.md`. Replaying the owner's
> real landmarks showed the cause was the timing in "Where the time goes",
> not H1-H4: the pinch detector's frame counts (6 contact frames to mouseDown, 5 open
> frames to mouseUp, a release cancelled by the next closing) meant a pinch
> under 200 ms never clicked at all at 30 fps. The clickState metadata was
> already correct. Priming (step 4 below) was removed; the index pinch now
> needs 2 frames on each edge.

Status: analysis from code reading; needs confirmation with a recorded trace
(roadmap M1). Applies to the uncommitted Phase 4.2.3 code in the main
checkout (`platform/button.py`, `main.run_loop`).

## Symptom

A single pinch clicks reliably. Two pinches in a row do not open a file in
Finder; they behave as two separate single clicks (or the second one does
nothing).

## How the current mechanism works

1. First pinch: `PINCH_START -> LEFT_DOWN(clickState=1)`,
   `PINCH_RELEASE -> LEFT_UP(1)`. If the cursor travelled
   <= `CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS` (12 pt) while DOWN, the
   click is recorded as a "clean first click" with its UP time and position.
2. Second pinch: at `LEFT_DOWN`, `ClickSequenceTracker.begin_down` gives
   `clickState=2` only if (a) now - first UP time <= 0.8 s **and** (b) the
   current cursor position is within 20 pt of the first UP position.
   Otherwise `clickState=1` and the history is consumed.
3. macOS is expected to treat DOWN(2)/UP(2) as the second click of a
   double-click regardless of its own timing rules.

## Where the time goes

Pinch FSM (`gestures/state_machine.py`), 30 fps assumed:

| Edge | Requirement | Frames | ms |
|------|-------------|--------|----|
| contact -> `PINCH_START` | 3 contact frames in FAR_ARMED + closing trajectory, then 3 in CLOSING | 6 | ~200 |
| open -> `PINCH_RELEASE` | 2 frames above EXIT (HOLD) + 3 non-contact frames (RELEASING) | 5 | ~170 |

The tracker measures detected-UP to detected-DOWN, so the two detection
delays almost cancel (net +1 frame). The 0.8 s window is therefore
*probably* not the primary failure, unless the pipeline runs well below
30 fps (unknown: fps is shown in the overlay but never recorded).

## Ranked hypotheses

### H1 (most likely): the spatial gates reject the second click

Cursor gain chain: `hand_delta * CURSOR_BASE_GAIN (1.4) * relative_gain
(0.6–4.5) * CURSOR_REAL_POINTS_PER_UNIT (1600)`. A hand-anchor shift of only
0.005 normalized units (about 3 px of a 640 px frame) moves the real cursor
~11 pt at unity gain. Closing the thumb and index changes the silhouette
MediaPipe sees, and the INDEX_MCP_HYBRID anchor (index MCP weighted 0.55)
typically shifts 0.005–0.02 during a pinch, i.e. 11–45 pt.

Consequences:

- The first click is often not "clean" (> 12 pt travel while DOWN), so no
  history is stored and the second pinch is `clickState=1`.
- Even when it is clean, the second DOWN is often > 20 pt from the first UP
  position (cursor moved while re-opening and re-closing), so it fails gate (b).
- Side effect the user already feels: the cursor moves *while* clicking, so
  single clicks land off-target.

### H2: hand-loss or ownership flicker during the pinch

When the thumb occludes the index, MediaPipe can drop the hand or flip the
handedness label for a frame. Hand loss -> `cursor_snapshot.active == False`
-> emergency `LEFT_UP` + `click_seq.invalidate()`. A drop between the two
pinches erases the pending first click. The overlay shows `EMERG UP` counts;
the user should check whether it increments during attempts.

### H3: narrow calibrated hysteresis causes early release or re-entry

`pinch_profile_mp01021.json`: ENTER 0.1857, EXIT 0.2006, a gap of 0.015 in
normalized units. With landmark jitter of similar magnitude a held pinch can
oscillate HOLD <-> RELEASING; a spurious release + re-pinch inside one
physical pinch would look like a fast double click at a random place, and
the pending-history logic would then be out of phase with the user's real
second pinch. The calibration accepted this because separability was judged
on medians, not on frame-to-frame noise.

### H4: macOS does not honor `clickState=2` for a slow synthetic pair

Automation tools set `kCGMouseEventClickState` and Finder honors it in
common practice, but a DOWN(2) arriving >500 ms after UP(1) has not been
verified here. If the overlay shows `CLICK STATE 2` for the second pinch and
the file still does not open, this is the cause.

## Evidence to collect (before changing thresholds)

Add to the overlay and to the M1 trace, per DOWN:

- `DBL REASON`: `OK`, `NO_HISTORY(first not clean: N pt)`, `TIME(N ms)`,
  `DIST(N pt)`, `RESET(emergency|drag|switch)`.
- The click-state actually posted.
- fps at the time, `EMERG UP` delta during the attempt.

Ten attempts with this instrumentation tell us which hypothesis holds.

## Fix plan (ordered; each step independently valuable)

1. **Observability** (small): the `DBL REASON` field above; also log the
   per-frame FSM state to the trace. Adds no risk.
2. **Pinch-onset cursor stabilization** (medium, fixes H1 for single clicks
   too): in `CursorController`, when the pinch FSM is in `CLOSING` or the
   button has been DOWN for less than `CURSOR_PINCH_LOCK_MS` (start at
   150 ms), suppress cursor deltas (movement_state `PINCH_LOCK`). While DOWN,
   require cumulative hand travel above a slop radius
   (`CURSOR_DRAG_SLOP_POINTS`, start at 8 pt) before emitting any
   `LeftMouseDragged`; once exceeded, drag normally. The FSM state must be
   exposed on `GestureReading` (it already is: `pinch_state`).
3. **Second-click snap** (small): if the second DOWN is inside the window and
   within a generous radius (`CURSOR_DOUBLE_CLICK_SNAP_POINTS`, 60 pt), warp
   the cursor to the first UP position, then post DOWN(2)/UP(2) there. The
   "clean" threshold can then rise to ~25 pt.
4. **Primed fast confirm** (medium, addresses timing): after a clean click,
   for the window duration, use `PINCH_ACTION_CONFIRM_FRAMES_PRIMED = 2` in
   both FAR_ARMED and CLOSING (saves ~70 ms) and shorten the release
   confirm. Justification: FP risk immediately after a deliberate click is
   low and the cost of a missed double is user-visible.
5. **Window from data**: replace the 0.8 s guess with the measured p90 of
   detected-UP -> detected-DOWN over the user's traces, capped at 1.2 s.
6. **Calibration guard for H3**: the pinch calibrator should reject a
   profile whose EXIT - ENTER gap is below the measured frame-to-frame noise
   (p90 of |Δcontact_2d| in the TOUCH stage) and widen EXIT accordingly.
7. **Fallback for H4** (ADR): if `clickState=2` is ignored, post the second
   click as a synthetic fast pair (UP(1) is already sent; post DOWN(2)/UP(2)
   within 50 ms of each other at the snapped point). If that is also
   ignored, adopt a distinct double-pinch gesture that emits
   DOWN(1)UP(1)DOWN(2)UP(2) itself and delays the first click by the
   window (trade-off: single-click latency).

## Tests to add

- `ClickSequenceTracker`: boundary at window and radius (exist); snap
  position returned; reason codes.
- `CursorController`: `PINCH_LOCK` suppresses deltas during CLOSING and for
  N ms after DOWN; slop radius gates drag; no lock when no pinch.
- Trace replay (M1): a recorded "10 double-pinch attempts" trace reproduces
  the observed success count before the fix and >= 9/10 after.

## Retest checklist for the user (after steps 1–3)

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_mp01021.json --trace ~/holo_dbl.jsonl
```

1. Ten double-pinches on a Finder file; note how many open.
2. For each failure read `DBL REASON` in the panel (or the trace).
3. Confirm `EMERG UP` did not increase during attempts.
4. Single click on a small button ten times: does the cursor stay put while
   pinching?
5. Pinch-drag a file: does the drag start after a small deliberate move, not
   from finger closure alone?
