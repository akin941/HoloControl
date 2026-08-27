# PHASE 2.5 REPORT — Pinch Contact Calibration Correctness

## Context

The real-camera calibration data from the phase 2.4 prototype was mathematically
unsafe:

```
FAR   median=1.0000  p10=0.0731  p90=1.0000
NEAR  median=0.3534  p10=0.3187  p90=1.0000
TOUCH median=0.1562  p10=0.1451  p90=0.3287

Old suggested thresholds:  ENTER=0.3787  EXIT=0.4787
```

Because NEAR median (0.3534) sat below the suggested ENTER (0.3787), any NEAR
(non-touching) pose that dipped even slightly triggered PINCH_HOLD — confirmed in
real use as PINCH_HOLD while the fingertips were visibly apart. This phase
replaces the naive `TOUCH_p90 + 0.05 / max(ENTER+0.10, NEAR_p10-0.05)` math with
a validated, false-positive-first calibration pipeline and a two-signal contact
decision.

## 1. Calibration validation: separability must be verified

New pure-Python pipeline (`src/holocontrol/gestures/calibration.py`) checks
separability before any threshold is recommended:

- `rank_separation(touch, near)` grades **GOOD / MARGINAL / POOR** from the
  filtered gap `NEAR p10 − TOUCH p90` (≥ 0.10 / ≥ 0.02 / overlapping).
- TOUCH and NEAR distributions are overlap-tested on **outlier-filtered**
  samples so a stray glitch cannot manufacture or hide a gap.
- When distributions are not cleanly separable the tool refuses to recommend
  thresholds: it reports `CALIBRATION NOT SEPARABLE` with the measured FPR,
  rather than outputting arbitrary numbers (see §6).

## 2. Stage transition contamination is eliminated

Each FAR / NEAR / TOUCH stage is now guarded so moving-between-pose frames can
never enter the statistics:

- **User-ready gate:** sampling begins only after an explicit SPACE/ENTER press
  per stage (no silent countdown auto-start while the user is still moving).
- **Warm-up discard:** the first `PINCH_CALIB_WARMUP_FRAMES` (20) frames after
  the gate are discarded.
- `StageCollector` (`calibration.py`) encapsulates the rule “the first N frames
  are transition frames and are rejected as `warmup`; only subsequently
  validated frames count toward the 90-sample window”. It is unit-tested frame
  by frame without a camera.

## 3. Sample quality filter

Every candidate frame must pass `validate_sample` before entering the window:

- hand detected, tracking confidence ≥ 0.5;
- reliable finite hand scale ≥ 0.03 (normalized image units);
- global contact ratio finite; local tip-gap finite;
- thumb-tip landmark jump ≤ 0.25 since the previous frame (rejects glitches);
- clearly separated scales/jumps rejected before they ever affect stats.

The live report shows **accepted / rejected** counts with per-reason buckets
(`no_hand`, `low_confidence`, `small_scale`, `nonfinite_ratio`,
`nonfinite_local`, `large_jump`, `warmup`).

## 4. Robust outlier filter

- IQR with `PINCH_CALIB_OUTLIER_K = 1.5`, fences clamped to the observed range.
- Reports **raw vs filtered** median / p10 / p90 per stage plus the number of
  outliers removed.
- All decisioning (separability, ENTER/EXIT, local-gap threshold) uses the
  filtered samples; the report keeps both raw and filtered statistics.

## 5. False-positive priority

A false PINCH becomes a mouse click, so false positives are treated as vastly
worse than false negatives:

- cost weight `FP = 10.0` vs `FN = 1.0` (`PINCH_CALIB_FP_COST` /
  `PINCH_CALIB_FN_COST`).
- The optimizer is forced to keep NEAR false positives at or below 2%
  (`PINCH_CALIB_MAX_NEAR_FP_RATE`); it has a hard cap, not a soft preference.
- The user is told to pinch more clearly; but no threshold is offered that
  produces clicks before real touch.

## 6. Threshold optimization

`optimize_enter(touch, near)` evaluates candidate ENTER values across the merged
range (observed values **plus gap midpoints** so ENTER lands inside a clean gap,
not snapped onto a cluster edge):

- FPR = fraction of NEAR samples below ENTER; recall = fraction of TOUCH samples
  below ENTER.
- cost = `10·FPR + 1·FN`, tie-broken toward the TOUCH/NEAR midpoint (drift
  tolerance), then safety, then recall.
- Two gates must both pass or the calibration is `CALIBRATION NOT SEPARABLE`
  and no profile is emitted:
  1. FPR ≤ 2% (`is_safe`), and
  2. TOUCH recall ≥ 90% (`PINCH_CALIB_MIN_TOUCH_RECALL`) — a threshold that
     kills false positives only by missing most real touches is unusable.
- Applying the real-world bug distributions to this optimizer returns
  **NOT SEPARABLE** (the best FP=0 threshold only reaches ~83% recall), which is
  exactly the correct refusal the old math failed to produce.

## 7. ENTER vs EXIT have separate purposes

- **ENTER** sits at physical-contact recognition: TOUCH below, NEAR above,
  placed in the middle of the filtered gap. It is what arms the pinch.
- **EXIT** is derived from the NEAR distribution as the midpoint between ENTER
  and `NEAR p10`, so that returning to NEAR pushes the ratio above EXIT and
  fires RELEASE, while always enforcing hysteresis **ENTER < EXIT**. The old
  `EXIT = 0.50` was too loose and left clearly separated fingers stuck in HOLD.
- A test asserts `ENTER < EXIT` on every recommended profile.

## 8. Local fingertip gap feature

New local contact signal, computed in 2D image space in `geometry.py`:

```
tip_gap_local = dist2(thumb_tip, index_tip)
              / mean(dist2(index_DIP, index_TIP), dist2(thumb_IP, thumb_TIP))
```

- Normalized by the distal phalanx length, so it stays meaningful as the hand
  moves toward/away from the camera; returns +inf on a degenerate denominator.
- Carried through `HandFeatures` → `GestureReading` → debug overlay.
- Measured on synthetic hands: touch ≈ 0.19, NEAR ≈ 0.96, FAR ≈ 1.28 — monotonic
  and scale-relative.
- Collected per stage during calibration (FAR/NEAR/TOUCH local-gap
  distributions) and a calibrated `local_gap_enter` is derived from the TOUCH
  samples (p90 plus margin). No single new magic threshold: it is a *second,
  fused* signal with its own calibrated bound.

## 9. Contact decision fusion

A frame counts toward PINCH only when **all** of these agree
(`contact_frame()` in `state_machine.py`):

1. global 2D contact below ENTER,
2. local tip gap below `local_gap_enter`,
3. temporal trajectory shows closing (FAR → CLOSING),
4. N-frame confirmation (`PINCH_ACTION_CONFIRM_FRAMES = 3`).

3D support only **widens** ENTER as corroboration; it can never create contact on
its own. NEAR-but-not-touching fails the local-gap check even when the global
ratio dips under ENTER (tested). Static closeness alone never starts a pinch.

## 10. HOLD / RELEASE use calibrated EXIT

- HOLD persists stably while touching (test asserts repeated PINCH_HOLD).
- RELEASING requires `PINCH_HOLD_EXIT_CONFIRM_FRAMES = 2` consecutive frames
  above the calibrated EXIT (flicker safety retained).
- PINCH_RELEASE is emitted **once**, after confirm, transitioning to
  FAR_ARMED with the trajectory re-seeded.
- Test verified end-to-end: pinch → HOLD → fingers separate to a calibrated
  NEAR ratio → PINCH_RELEASE → FAR_ARMED.

## 11. Ready-pinch (UNARMED) regression preserved

A hand that first appears already closed stays UNARMED — it must rise above EXIT
before any pinch can arm. Covered both with the default profile and with a
custom calibrated profile (regression test).

## 12. Debug label modernization

- Per-hand label changed from the legacy combined `RIGHT 0.97 PINCH` to
  `RIGHT 0.97 | POSE=OPEN_PALM | ACTION=PINCH_HOLD` (handedness/confidence/
  pose/action).
- Test verifies no `score PINCH` legacy suffix can appear even when the deprecated
  combined `Gesture.PINCH` field disagrees.
- The debug overlay now shows the *effective* thresholds (profile ENTER/EXIT)
  instead of the static config values when a calibrated profile is loaded.

## 13. Calibration output & reuse

`holocontrol --pinch-calibrate [--save-profile profile.json]` prints:

- per-stage raw/filtered **median, p10, p90** (GLOBAL GAP) and **LOCAL GAP**
  distributions with accepted/rejected counts per reason;
- separability **rank**, gap, and overlap flag;
- estimated ENTER **FPR on NEAR** and **TOUCH recall**;
- suggested **ENTER / EXIT / LOCAL** thresholds with a plain-language reason; or
  an explicit `CALIBRATION NOT SEPARABLE` block with no numbers offered.

Thresholds are applied at runtime via `--pinch-profile profile.json` (numeric
data only, persisted only on explicit request). Security posture unchanged: no
network, no telemetry, no frame recording, no CGEvent/Accessibility/mouse
control, no new dependencies.

---

## Verification

- Full suite: **339 tests pass** (291 pre-existing + 48 new Phase 2.5 tests).
- Required 17 test types all present: stage-transition frames not sampled,
  warm-up discard, invalid-hand rejection, outlier filtering, TOUCH/NEAR
  overlap detected, unsafe threshold refused, optimizer penalizes FP, safe
  threshold FPR/recall computed, ENTER < EXIT, NEAR-not-touch never enters,
  real contact enters, local-gap normalization, global-FP+local-noncontact no
  pinch, global+local contact pinch, HOLD exits on calibrated NEAR return,
  legacy label removed, ready-pinch regression.
- Gesture latency: **avg 17.3 µs / median 15.6 µs / p99 57.8 µs** per
  hand-update — well under the 0.2 ms budget (~11× margin, unchanged from
  2.4).

## Real-world usage

```
# 1. Calibrate (FAR / NEAR / TOUCH, SPACE per stage)
uv run python -m holocontrol.main --pinch-calibrate --save-profile profile.json

# 2. Run the vision loop with the calibrated thresholds
uv run python -m holocontrol.main --pinch-profile profile.json
```

If steps 1–2 report `CALIBRATION NOT SEPARABLE`, slow the approach, keep the
hand steadier, and re-run — never accept overlapping thresholds.