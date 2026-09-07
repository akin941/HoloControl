# PHASE 4.1.1 — Click Timing + Debug Result Visibility Fix

Dry-run real-camera testing showed normal, deliberate short pinches were being
reported `CANCELLED_LONG_HOLD`, and the debug `RESULT` line flashed too briefly
to read.  Fix: move the click-vs-drag decision off duration and onto movement,
and add a debug last-result latch.

---

## 1 — Why normal pinch was becoming CANCELLED_LONG_HOLD

`CURSOR_CLICK_MAX_HOLD_SECONDS = 0.4` was used both as the click-vs-drag gate
and as the ageing limit.  A real pinch's candidate age includes the pinch
state-machine confirm frames plus release hysteresis, so a normal human click
(readily ~0.4–0.8 s end-to-end) crossed 0.4 s before release and was cancelled
as "long hold".  The threshold was measuring *pipeline latency*, not user
intent, and silently eating normal clicks.

## 2 — Measured/expected timing explanation

Candidate age is `monotonic(RELEASE) − monotonic(START)`.  MediaPipe/manual
pinch already inserts confirm frames between physical contact and
`PINCH_START`, and the release edge has its own EXIT hysteresis.  A nominal
0.2 s "tap" therefore lands at candidate age ≈ 0.4–0.6 s.  Any fixed sub-second
cutoff sits inside the noise of that pipeline and cannot be a reliable intent
signal.

## 3 — Duration is no longer the primary click-vs-drag criterion

Normal mouse behavior lets a 0.8–1.0 s button hold still resolve to a click.
The real click-vs-drag signal is **BUTTON HELD + MEANINGFUL MOVEMENT**.  So the
state machine now separates on movement only:

* small/no movement + release → click
* meaningful movement → no click (future drag path)

Duration is demoted to a pure safety timeout (stale candidate), not an intent
gate.

## 4 — Exact stale timeout

`CURSOR_CLICK_STALE_TIMEOUT_SECONDS = 2.0` (replaces `MAX_HOLD=0.4`).  This
only cancels a candidate left dangling far longer than any deliberate
pinch-hold-click, and releases the `ClickCancelReason.STALE` on exceed.  A 2 s
stationary pinch still clicks.

## 5 — Movement threshold

`CURSOR_CLICK_MAX_MOVEMENT_POINTS = 15.0` — unchanged, now the sole intent
criterion.  Measured in macOS logical points (never normalized camera coords,
never Retina physical pixels).  `> 15 pt` → `CANCELLED_MOVEMENT`.

## 6 — Debug result latch duration

`CURSOR_CLICK_LAST_RESULT_DISPLAY_SECONDS = 1.5`.  A new `ClickDebugLatch`
holds the last resolved result (and its duration/move) for 1.5 s so the
operator can read it; it is display-only and never affects the state machine.

## 7 — New debug fields

The `--- CLICK OUTPUT ---` panel now separates current state from last result:

```
STATE       IDLE/CANDIDATE/COOLDOWN
AGE         current candidate age (ms)
MOVE        current candidate displacement (pt)
LAST RESULT NONE/WOULD_CLICK/CLICKED/CANCELLED_MOVEMENT/CANCELLED_STALE/CANCELLED_SAFETY/ERROR
LAST DUR    resolved candidate duration (ms)
LAST MOVE   resolved candidate displacement (pt)
RESOLVED    N  OS M          # resolved count vs real OS click count
```

`STATE=IDLE` no longer hides the last result.

## 8 — Dry-run semantics

Dry-run never posts `CGEventPost`/`LEFT_DOWN`/`LEFT_UP`.  A valid release
latches `LAST RESULT = WOULD_CLICK` for the display duration and increments
`RESOLVED` (so success is numerically verifiable), while `OS` (real click
count) stays 0.

## 9 — Test changes

`tests/test_phase4_1.py` grew 25 → 35 tests.  Updated duration tests now assert
0.2 / 0.4 / 0.8 / 1.2 s pinches all click, just-below-stale clicks, and only
above-2 s cancels as `STALE`.  Added: long stationary pinch below stale clicks,
long pinch + movement cancels, movement-cancellation never resurrects, and a
`ClickDebugLatch` suite (WOULD_CLICK/CLICKED/CANCELLED latch hold, deterministic
1.5 s expiry, resolved-count increments in dry-run).

## 10 — Total tests

**536 passed** (526 + 10), `uv run pytest tests/`.

## 11 — Security verification

No change to the OS surface: only left-mouse DOWN+UP (atomic click) and cursor
movement.  Grep confirms no right-click, scroll, keyboard, global hooks,
network, telemetry, frame storage, persistence, or credentials in `platform/`.
Real mouse is never moved nor clicked during tests.

## 12 — Exact real-camera retest procedure

Run `--real-cursor-dry-run --real-left-click`:

1. normal short pinch → `LAST RESULT = WOULD_CLICK` (not CANCELLED_LONG_HOLD)
2. hold pinch ~0.8–1.0 s stationary → still `WOULD_CLICK`
3. pinch + move > ~15 pt → `CANCELLED_MOVEMENT`
4. `LAST RESULT` stays readable ~1.5 s
5. `RESOLVED` increments; `OS` stays 0 (dry-run)
6. repeat the same checks with `--real-cursor --real-left-click` against a
   low-risk target (one click per clean pinch, no double-click).

## 13 — Phase 4.2 compatibility

The machine now has a clean, future-proof split: `small-movement release →
click` vs `meaningful-movement → cancelled today, drag in 4.2`.  No
`mouseDown` persistence, no drag, no `mouseUp`-between-frames was added.

---

**STOP.**  Phase 4.2 was NOT started.  Nothing committed, nothing pushed.
Awaiting real-camera validation before commit approval.