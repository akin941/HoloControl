# Phase 2.7 — FIST VETO REGRESSION FIX (MediaPipe 0.10.21)

Status: **COMPLETE** — implementation done, 358 tests pass, real-camera re-test
list in §11. Pinch subsystem untouched (`pinch_profile.json` byte-identical,
`pinch_profile_mp01021.json` preserved as-is). No Phase 3 work started.

---

## 1. Exact root cause

The FIST VETO regression reproduced by the real camera after switching to
MediaPipe 0.10.21 is in `gestures/geometry.py::_compute_fist_veto()`:

```python
if point_2d > 0.5 and fist_score > 0.5:
    return True      # <-- hard boolean, one condition, zero margin
```

The overlay showed `FIST VETO ACTIVE` for real FISTs in nearly all orientations.
A **hard zero** (`fist_score = 0.0`) was then applied in both
`detector.compute_pose_scores()` and `compute_gesture_scores()`; the pose became
`UNKNOWN` instead of `FIST`.

## 2. Which 2D feature was the false positive

In `_compute_2d_point_evidence()` the POINT composite was:

```
point_2d = relative_ratio*0.3   (index tip-palm / others tip-palm)
         + absolute_score*0.2   (index_tip_palm / 0.8)
         + index_ext_score*0.2  (index tip→own MCP / 0.6)
         + others_curled*0.3    (1 - others_tip_palm / 0.6)
```

Two of the four terms **reward "other fingertips close to the palm center"** as
*POINT evidence*. But a tight real FIST packs middle/ring/pinky maximally close
to the palm and leaves the index — anatomically the longest finger, often
thumb-pinned — visibly more distal. Result: `relative_ratio` and `others_curled`
both saturate on a FIST, and the composite crossed `> 0.5`:
**non-discriminating "others are curled" signals were the false-positive
features.** Verified on synthetic hands: same curled-palm packing pushed
`point_2d` from ~0.07 (true fist) toward/over the veto line as soon as a
single index-prominence artifact was present.

A second, related FP surfaced during regression tests: **camera-facing pitch
(rx≈±50–70°)** collapses the projected wrist→middle-MCP scale, inflating
normalized index tip→MCP distances until the extension/chain gates passed
(`point_2d=0.521`, veto fired on a FIST). 2D extension evidence is meaningless
when the finger axis is foreshortened end-on.

## 3. New POINT2D logic (multi-evidence, `geometry.py`)

`point_2d` now requires **multiple independent** index signals and a hard gate:

| Term | Signal | Denom (config) |
|------|--------|----------------|
| A | index own projected extension (tip far from *its own MCP*) | `POINT2D_INDEX_EXT_DENOM 0.6` |
| B | index extension clearly leading middle/ring/pinky | `POINT2D_INDEX_LEAD_DENOM 0.2` |
| C | others folded onto their OWN MCPs (genuine curl, not palm offset) | `POINT2D_OTHERS_FOLD_DENOM 0.4` |
| D | index MCP→PIP→DIP→TIP chain straight + long (`_chain_extension_2d`) | `POINT2D_CHAIN_DENOM 0.6` |

```
point_2d = 0.30*A + 0.25*B + 0.20*C + 0.25*D
```

- **A/D gate:** if `A < POINT2D_MIN_INDEX_EXT (0.25)` or
  `D < POINT2D_MIN_CHAIN_EXT (0.20)`, the composite is damped by
  `POINT2D_GATE_DAMP (0.35)` — a curled-but-longest index can never accumulate
  strong POINT evidence (max damped value ≈ 0.07).
- **Projection-reliability gate:** if the projected finger axis is short vs
  palm width — `hand_scale / palm_width < POINT2D_MIN_FINGER_AXIS_RATIO (0.6)` —
  the image cannot judge extension and `point_2d` is damped (end-on FIST safe).

## 4. New FIST2D logic

`fist_2d` rewards **uniform tightness** and penalizes index-lead:

```
fist_2d = close_palm*0.2 + low_ext*0.3 + folded*0.3 + index_not_lead*0.2
```

- `close_palm`: all four tips near palm center (avg tip-palm / 0.5).
- `low_ext`: all tips near their OWN MCPs (avg tip-MCP / 0.4) — projected
  extension, not palm offsets.
- `folded`: all four MCP→PIP→DIP→TIP chains bent in projection (chain score).
- `index_not_lead`: index is NOT markedly more extended than the others.

Net effect for a FIST: high and ~orientation-invariant; for a POINT it drops
(the extended index lowers `low_ext`, `folded`, and `index_not_lead`).

## 5. How the veto changed (hard boolean → margin-gated decision)

Old: `if point_2d > 0.5 and fist_score > 0.5: force True` → hard zero everywhere.
New: `_compute_fist_veto()` returns `(suppress: bool, reason: str, margin: float)`;
FIST score is **only** suppressed when the 2D hand is genuinely pointing:

```python
margin = point_2d - fist_2d
if point_2d <  FIST_VETO_POINT_2D_THRESHOLD (0.5): reason = "NONE"
elif margin >= FIST_VETO_MIN_POINT_ADVANTAGE (0.30): suppress, reason = "POINT_ADVANTAGE"
else: reason = "POINT2D_STRONG"        # strong 2D but NOT dominant → no suppress
```

`reason` ∈ {`NONE`, `POINT2D_STRONG` (informational), `POINT_ADVANTAGE` (suppress)}.
The same gate feeds the EMA path (`state_machine._classify_pose_from_smoothed`)
and `compute_gesture_scores` via `features.fist_veto`, so no hard-zero exists
for real FISTs.

## 6. Margin / conflict-resolution system

- **Weak/moderate POINT2D** (below threshold, or above but not dominant):
  no veto → **FIST** when fist 2D/3D are strong.
- **Moderate POINT2D + strong FIST2D + strong FIST3D** → **FIST**
  (verified: `point_2d=0.518`, `fist_2d=0.567`, margin −0.049 → FIST).
- **Strong contradictory POINT2D + strong FIST3D** (margin ≥ 0.30 and
  POINT2D strong): veto fires → **UNKNOWN**. The pre-existing irreconcilable
  branch in `detector.compute_pose_scores()` also returns `UNKNOWN` when
  `point_2d ≥ 0.6`, `fist_3d ≥ 0.6`, `point_3d < 0.3`, `fist_2d < 0.3`
  (now sourced from `CONFLICT_*` config constants).
- **True POINT + erroneous FIST3D** → **POINT or UNKNOWN, never a confident
  FIST** (FIST score fully suppressed under `POINT_ADVANTAGE`, so FIST can
  never win). Guarantee kept from Phase 2.4.

## 7. Exact threshold / config changes (`config.py`, Phase 2.7 block)

New constants added:

```
POINT2D_INDEX_EXT_DENOM      = 0.6
POINT2D_CHAIN_DENOM          = 0.6
POINT2D_INDEX_LEAD_DENOM     = 0.2
POINT2D_OTHERS_FOLD_DENOM    = 0.4
POINT2D_MIN_INDEX_EXT        = 0.25
POINT2D_MIN_CHAIN_EXT        = 0.20
POINT2D_GATE_DAMP            = 0.35
POINT2D_MIN_FINGER_AXIS_RATIO= 0.6
FIST_VETO_MIN_POINT_ADVANTAGE= 0.30
```

Reused unchanged: `FIST_VETO_POINT_2D_THRESHOLD = 0.5`,
`FIST_VETO_FIST_SCORE_THRESHOLD = 0.5` (now informational), and the four
`CONFLICT_*_THRESHOLD` constants (hard-coded 0.6/0.6/0.3/0.3 in detector.py
replaced with these config references). No pinch thresholds touched.

## 8. New regression tests (`tests/test_phase2_7.py`, 19 tests)

1. True FIST, pose FIST + no veto, in: front, left, right, camera-facing
   (±70° pitch), roll (60°) — orthographically projected rotated fists.
2. True FIST with thumb-over-index and thumb-over-middle → FIST, no veto.
3. Bent-but-long index (tip nudged outward, dy=0.03/0.05/0.07) with true FIST →
   POINT2D stays below threshold, no veto, FIST (the "single feature FP" case).
4. Weak false POINT2D + strong FIST → FIST.
5. Moderate POINT2D + strong FIST2D + strong FIST3D → FIST (margin < 0.30).
6. Strong contradictory POINT2D + strong FIST3D → UNKNOWN (veto active,
   reason `POINT_ADVANTAGE`).
7. Irreconcilable 2D/3D conflict path → UNKNOWN (direct, crafted evidence).
8. True POINT + erroneous FIST3D → POINT or UNKNOWN, never confident FIST;
   engine/EMA also never emits confident FIST under an active veto.
9. Margin boundary: veto toggles **exactly** at
   `point_2d − fist_2d == FIST_VETO_MIN_POINT_ADVANTAGE`; reason strings and
   below-threshold behavior asserted (#NONE vs #POINT2D_STRONG).
10. New fields (`fist_veto_reason`, `fist_veto_margin`) flow from
    `HandFeatures` into `GestureReading`; margin equals `point_2d − fist_2d`.

## 9. Total test result

```
339 pre-existing tests (Phases 1, 2.1–2.6)  : PASS (all retained, zero edits)
+ 19 new Phase 2.7 tests                    : PASS
= 358 passed, 0 failed, 0 skipped   (0.50 s)
```
Verified also that no bearing of the 2.4/2.5 pinch tests changed (the pinch
module was not imported into any edited function path).

## 10. Gesture latency

Measured on Apple Silicon (mediapipe 0.10.21 runtime unloaded; pure geometry):

```
GestureEngine.update() per hand : 30.1 µs
compute_features()              : 20.3 µs
Phase 2.7 budget                : < 200 µs  ->  OK (6.6× headroom)
```

## 11. Real-camera motions to re-test

Please re-run in the granted camera session (CLI capture is TCC-blocked):

1. FIST directly facing the camera (fist raised toward lens) — expect `FIST`,
   `FIST VETO INACTIVE`.
2. FIST turned left / right (yaw) — expect `FIST`, no veto.
3. FIST palm-up / palm-down, fingers bending at 30–70° toward camera — expect
   `FIST`; the 2D/3D evidence panel should show `MARGIN` negative.
4. FIST with thumb wrapped over the index and over the middle finger — expect
   `FIST`, `FIST VETO INACTIVE`.
5. POINT pose — expect `POINT` (or `UNKNOWN` with 3D noise), `FIST VETO ACTIVE
   (POINT_ADVANTAGE)` and `MARGIN` ≥ +0.30.
6. POINT–FIST transition — confirm no flicker to `FIST` during the loose fist
   mid-transition frames (weak/moderate POINT2D path).
7. Confirm debug panel now shows `POINT_2D / POINT_3D / FIST_2D / FIST_3D /
   MARGIN / VETO ACTIVE|INACTIVE (reason)`.

---

## Files changed (Phase 2.7 only)

- `src/holocontrol/config.py` — Phase 2.7 threshold/margin block.
- `src/holocontrol/gestures/geometry.py` — POINT2D/FIST2D multi-evidence
  rewrite, `_chain_extension_2d`, `_cos_similarity_2d`, axis-reliability gate,
  margin-gated `_compute_fist_veto`.
- `src/holocontrol/gestures/detector.py` — conflict thresholds → config.
- `src/holocontrol/gestures/state_machine.py` — propagate reason/margin.
- `src/holocontrol/gestures/types.py` — `fist_veto_reason`, `fist_veto_margin`.
- `src/holocontrol/vision/debug_view.py` — `MARGIN` line, `VETO ACTIVE/INACTIVE
  (reason)`.
- `tests/test_phase2_7.py` — new.
- `pinch_profile.json` — untouched (byte-identical).
- `pinch_profile_mp01021.json` — untouched (preserved).
- No changes to `mediapipe==0.10.21`, opencv, numpy pins.