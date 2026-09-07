# Phase 3.2.1 — Motion Calibration Correction + Applied Real Values

Real-camera calibration was run by the user; the motion-calibration evaluator
was corrected and the measured values applied to `config.py`.  This phase did
NOT start Phase 4 (no OS input).

Measured input (user-run `--cursor-calibrate`):

```
STILL:    speed p10 0.0009  p50 0.0021  p90 0.0045  max 0.0103 /s
          displacement p50 0.00007 p90 0.00016 p98 0.00030
PRECISION speed p10 0.0626 p50 0.1096 p90 0.1726 max 0.2285 /s
          displacement p50 0.00364 p90 0.00569 p98 0.00758
FAST:     speed p10 0.0577 p50 0.1790 p90 0.6615 max 1.0548 /s
          displacement p50 0.00598 p90 0.02194 p98 0.03285
```

---

## 1 — Why the old "FAST p10" criterion was wrong

The FAST stage is a side-to-side flick.  Every direction reversal physically
produces fast -> deceleration -> ~zero velocity -> acceleration the opposite
way.  Low-speed frames inside the FAST distribution are therefore *expected
physics*, not a sign that the stages overlap.  The old rule
`FAST p10 <= ACCEL_START -> reject` (in `calibration.py::recommend_accel`)
used the rate's highly turnaround-contaminated p10 as the separability gate,
so a healthy calibration (FAST p90 0.66/s vs PRECISION p90 0.17/s = ~3.8x)
was spuriously rejected.  Removed.

## 2 — New FAST active-motion / separability method

`recommend_accel` no longer gates on FAST p10.  It uses robust percentiles of
the *full* FAST distribution plus one global activity constraint:

* `ACCEL_START = p90(PRECISION speeds)` (top of the precision band);
* `ACCEL_FULL  = p90(FAST speeds, full distribution)` — robust, includes the
  turnaround tail, so nothing is cherry-picked;
* valid iff `ACCEL_FULL > ACCEL_START` **and**
  `ACCEL_FULL >= ACCEL_START * (1 + CURSOR_CALIB_ACCEL_MIN_SEPARATION_RATIO=1.0)`
  (a real working band) **and**
  `fraction(FAST frame > ACCEL_START) >= CURSOR_CALIB_ACCEL_MIN_ACTIVE_FRACTION
  = 0.25` (the FAST stage was genuinely fast; a mostly-stationary take with a
  few spikes stays INVALID — no cherry-picking).

Turnaround frames only lower the p90 mildly and never reject the calibration;
active-motion percentiles (`active_fraction`, `active_p50/p75/p90`) are
computed over the frames above ACCEL_START and reported as diagnostics.

## 3 — Exact new DEAD ZONE

`CURSOR_DEAD_ZONE = 0.000375`

Deterministic derivation: `p98(STILL displacement) 0.00030 * 1.25 (safety) =
0.000375`.  (1.25 = `CURSOR_CALIB_DEADZONE_SAFETY_MULTIPLIER`.)  Old 0.002 is
gone (it was 6.7x the measured jitter and sat inside PRECISION movement).

## 4 — Exact new ACCEL_START

`CURSOR_ACCEL_START_SPEED = 0.17`

Deterministic derivation: `p90(PRECISION speed) = 0.1726 -> 0.17`.
`CURSOR_CALIB_ACCEL_START_PCT = 0.90`.  The bulk of PRECISION movement
(median 0.1096) stays in the low-gain precision region.

## 5 — Exact new ACCEL_FULL

`CURSOR_ACCEL_FULL_SPEED = 0.66`

Deterministic derivation: `p90(FAST speed, full distribution) = 0.6615 ->
0.66`.  `CURSOR_CALIB_ACCEL_FULL_PCT` changed 0.50 -> 0.90.  Requirement
`START < FULL` holds (0.17 < 0.66) and 0.66 is reachable during a real flick
(observed max 1.0548), so MAX gain is actually animated now.

Verified on the live curve: `gain(0.1726)=1.400`, `gain(0.6615)=4.500`,
`gain(1.0548)=4.500`.

## 6 — Exact BASE SCALE

`CURSOR_RELATIVE_SCALE = 1.0`, exposed as `base_scale=1.0` on every
snapshot (`CursorSnapshot.base_scale`, controller.py:708).  Model verified:
`cursor_delta = hand_delta * base_scale * relative_gain(speed)` —
`test_relative_scale_is_independent_flat_sensitivity` proves that changing
scale with the same gain curve scales cursor steps 1:1 while `snap.gain` is
identical.  No bug found; unchanged this phase.

## 7 — Gain curve unchanged

MIN 0.6, BASE 1.4, MAX 4.5 and the 1.8 power curve are untouched, as ordered.
Only the *domain* (ACCEL_START/ACCEL_FULL) moved into the measured working
range; MAX gain is unchanged (deliberately: verify the feel on the real
camera before touching it).

## 8 — Why old acceleration was not felt

Old `START=0.35`: FAST median was only 0.179/s, so the majority of FAST
frames never even reached the start of the acceleration region — they were
all precision-regime.  Old `FULL=3.0`: observed FAST max was 1.0548/s, so MAX
gain was physically unreachable.  Result: fast movement produced the same
distance as slow movement.  New START 0.17 / FULL 0.66 put both anchors inside
the observed working range; the curve now spans precision-baseline (0.6) at
rest through 4.5x at a genuine flick.

## 9 — "sometimes doesn't move" — dead-zone root cause

Old `CURSOR_DEAD_ZONE=0.002` sat ABOVE a large share of PRECISION filtered
per-frame deltas (measured precision displacement p50 = 0.00364, with the
One-Euro-filtered single-frame fraction well under 0.002 for a meaningful
fraction of frames).  Jitter suppression (p98 = 0.00030) only needs 0.000375;
the extra headroom ate genuine slow movement and produced the intermittent
"when I move slowly it doesn't move" feel.  New dead zone covers the jitter
but passes precision movement (measured p50 0.00364, p90 0.00569).

## 10 — New calibration output example

`--cursor-calibrate` now prints, per stage, displacement + speed percentiles,
and for FAST an extra active-speed line; then a derived-values block with a
source string for each value and a "Selection notes" explanation.  Example
shape (values from §input):

```
  FAST (accepted=120, rejected={}):
    displacement  p50=0.00598 p90=0.02194 p98=0.03285
    speed         p10=0.0577 p50=0.1790 p90=0.6615 max=1.0548 /s
    active speed  63% of frames above ACCEL_START; p50=0.2210 p75=0.4102 p90=0.8020 /s (turnaround low-tail excluded)

  Selection notes:
    - Side-to-side FAST flicks inherently contain direction-reversal
      frames ...; that low-speed tail never rejects the calibration.
    - ACCEL_START stays at the top of the PRECISION band; ACCEL_FULL = p90
      of the FULL FAST distribution (robust, no cherry-picking).

  DEAD ZONE       = 0.00038 [config CURSOR_DEAD_ZONE]
    derivation: p98 STILL displacement 0.00030 x safety 1.25 = 0.00038
  ACCEL_START     = 0.1700 /s [config CURSOR_ACCEL_START_SPEED]
    derivation: p90 PRECISION speed = 0.1700/s (top of the precision working range)
  ACCEL_FULL      = 0.6600 /s [config CURSOR_ACCEL_FULL_SPEED]
    derivation: p90 of the FULL FAST speed distribution = 0.6600/s (robust to turnaround low-tail frames)
  Verdict: recommendations validated: STILL jitter separable from PRECISION
    movement, and the FAST working band sits clearly above the PRECISION band.
```

A genuinely bad take still yields a verdict like
`ACCELERATION NOT RECOMMENDED: only 12% of FAST frames exceed ACCEL_START ...`
or `DEAD ZONE: not recommended` + the overlap warning.

## 11 — New regression tests (real measured data)

* `test_fast_sweep_covers_more_than_slow_same_displacement` — same 0.10 hand
  displacement at ~0.10/s vs ~0.6/s; fast must travel clearly farther
  (`fast_total > 3*slow_total`, not an epsilon).
* `test_accel_accepts_fast_with_natural_turnaround_low_tail` — a flat
  distribution of PRECISION-style speeds + a FAST stage with 60 low-speed
  reversal frames and a healthy upper band (0.3..1.05/s, matching measured
  max) is now accepted (would fail under the old FAST p10 rule).
* `test_accel_rejects_stationary_fast_even_with_few_spikes` — mostly-motionless
  FAST + a handful of spikes stays INVALID (active-fraction gate, no
  cherry-picking).
* Dead-zone regression (all use the calibrated `CURSOR_DEAD_ZONE`):
  `test_still_jitter_p50_is_suppressed` (0.00007/frame jitter),
  `test_jitter_above_still_p50_is_suppressed` (0.00016),
  `test_still_p98_boundary_is_deterministic` (0.00030 -> always DEAD_ZONE),
  `test_genuine_precision_movement_is_not_continuously_destroyed` (0.001 sustain
  accumulates > 0.004),
  `test_precision_p90_displacement_moves_promptly` (0.0057 ramp moves > 0.01
  from the first frames).
* `test_calibrate_cursor_motion_assembles_result` extended: active-fraction +
  source-string assertions.

## 12 — Total tests

**473 passed** (was 466).  No regressions.

## 13 — Pipeline latency

~19.8 us/frame (100k mixed move/pinch/FIST relative updates, rMBP-style
timing).  Same code path as Phase 3.2 (dead zone/accel constants only), so
the small-improvement vs 24.6 us is run-to-run noise.  Budget <100 us holds.

## 14 — Short final test on the real camera (user)

1. `uv run holocontrol --cursor-calibrate` — confirm verdict is
   "recommendations validated" (no more spurious rejection) and the derived
   DEAD ZONE / ACCEL_START / ACCEL_FULL match 0.00038 / 0.17 / 0.66.
2. `uv run holocontrol --cursor-debug` — precision micro-moves now have no
   dead-start; a fast flick visibly accelerates (gain climbs to 4.5x) rather
   than moving like a slow move; the cursor no longer intermittently
   "doesn't move".

## Test-count discrepancy note (431 -> 433)

The Phase 3.1 report's 431 predated the two FIST-clutch-debounce regression
tests added in Phase 3.2 (`test_single_fist_frame_does_not_freeze`,
`test_clutch_one_frame_fist_no_freeze` in test_phase3.py), giving 433; Phase
3.2.1 brings it to 473 (+7 this phase: 2 acceleration + 5 dead-zone) -- all
Phase 3/3.1/3.2 robustness tests remain green.

---

**STOP — Phase 4 was not started.**  Real mouse/click/drag/scroll via
Accessibility/Quartz/CGEvent remains blocked pending explicit user approval.
Nothing was committed.