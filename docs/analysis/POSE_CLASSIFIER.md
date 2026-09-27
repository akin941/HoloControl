# Pose classifier: root cause of OPEN_PALM/POINT/FIST confusion

> Update 2026-09-27: OPEN_PALM and FIST no longer engage or disengage real
> output; the activation gate is gone and a fist is only a clutch
> (`INTERACTION_MODEL.md`). The classifier described here is unchanged; the
> engage/disengage reasoning below is historical.

## The report

The user's second pose calibration (2026-09-27), after the margin fix:

| held | correct | main confusion | verdict |
|---|---|---|---|
| OPEN_PALM | 51/90 (57%) | 20 POINT, 19 UNKNOWN | UNRELIABLE |
| FIST | 88/90 (98%) | — | RELIABLE |
| POINT | 68/90 (76%) | 13 FIST | UNRELIABLE |
| TWO_FINGER | 86/90 (96%) | — | RELIABLE |

All 33 misclassified frames were "confidently" wrong (their margin was above
any usable threshold).

**What data exists.** The calibration keeps only per-frame score vectors, in
memory. The saved profile keeps only the confusion counts. **No raw landmarks
from the user's hand were recorded**, so nothing below is measured on the
user's hand. The mechanisms are reproduced on a kinematic hand model
(`holocontrol.synthetic.make_posed_hand`): real phalanx proportions, per-joint
flexion, whole-hand rotation, and a pinhole camera. The model can also add
millimetre landmark noise. `--pose-calibrate --trace FILE` now records real
landmarks, so the next session can measure this directly (see the last
section).

## How the classifier works (before this change)

For each of the four fingers (the thumb takes no part in pose):

- **PIP angle.** The angle MCP→PIP→DIP, from world landmarks when present,
  otherwise from image landmarks. It is measured from one pair of short
  segments, PIP→DIP being about 2 cm.
- **Extended.** The PIP angle is at least 145° (`PIP_EXTENDED_THRESHOLD`).
- **Curl.** A linear map of the PIP angle: 180° gives 0.0, 90° gives 1.0.

Pose scores (`geometry._score_*`):

| pose | hard gate | score when the gate passes |
|---|---|---|
| OPEN_PALM | **all four** fingers extended | 0.5 + 0.5·(1 − mean curl) |
| POINT | index extended | 0.4·(others' mean curl − index curl) + 0.3·(1 − index curl) + 0.3·min(others' curl) |
| TWO_FINGER | index and middle extended, ring and pinky **not extended** | 0.5 + 0.5·mean(ring, pinky curl) |
| FIST | ≥ 3 fingers with curl > 0.5, index and middle **not extended** | min(1, 1.3·weighted curl) + 0.2 if all four are curled |

Two more pieces act on these scores:

- **2D veto.** Evidence from the image can zero the FIST score when the
  index clearly points in 2D. The veto is itself damped in end-on views.
- **Decision.** Scores are EMA-smoothed (α 0.4). The winner must reach
  `min_pose_score` and lead the runner-up by `pose_min_margin`.

A second threshold, `PIP_CURLED_THRESHOLD` (120°), existed in `config.py` but
was never used.

## Root cause: two mechanisms

### 1. Definition cliffs

A finger was either "extended" (145° or more) or "not extended". Nothing sat
in between:

- **OPEN_PALM needed all four fingers past 145°.** Ring and pinky naturally
  rest more flexed than index and middle. An ordinary relaxed open hand
  (index 10°, middle 15°, ring 35°, pinky 40° of PIP flexion) scored
  OPEN_PALM = 0 exactly, while POINT (index extended, others "not
  extended") or TWO_FINGER got a positive score. With every other score at
  0, the margin looked "confident". This is the user's OPEN_PALM → POINT
  pattern, and it happens **without any noise**.
- **FIST only required index/middle to be "not extended".** A pointing index
  bent 45–50° is not extended, so with the other three curled the hand
  became a FIST unless the 2D veto fired. This is the POINT → FIST pattern.

### 2. Landmark noise on a single-joint angle

Gaussian noise added to the world landmarks, ring finger of a relaxed open
hand (true PIP angle 160°):

| noise σ | PIP angle mean ± sd | frames < 145° | whole-finger estimate sd |
|---|---|---|---|
| 2 mm | 158° ± 8° | 6% | ± 0.014 straightness |
| 4 mm | 151° ± 14° | 32% | ± 0.037 straightness |
| 6 mm | 142° ± 20° | 51% | ± 0.070 straightness |

Noise swings the angle and also biases it downward: a noisy near-straight
chain always looks more bent. OPEN_PALM needs four fingers to pass at once,
so the per-finger error rate multiplies. FIST benefits from the downward
bias. With noise σ 2 / 4 mm, the old classifier scored OPEN_PALM 83% / 7% but
FIST 100% / 100%. That is the same ordering as the user's calibration (OPEN
worst, FIST best). The score EMA cannot repair this, because it averages gate
outcomes that are either 0 or 1.

**Rotation alone is not a cause** when world landmarks are exact. The old
classifier was 200/200 over 50 orientations of each canonical pose, because
3D joint angles are rotation-invariant. Compressing world depth by 0.5 (a
landmark model that underestimates depth) cost only 2/50 on relaxed open
hands. Foreshortening matters for the 2D veto and the 2D fallback, not for
the 3D angle. What rotation plausibly does in reality is change how noisy
MediaPipe's world estimate is. That cannot be measured without real data.

## The fix: three changes, no threshold retuning

All of it is in `gestures/geometry.py` and `gestures/state_machine.py`.

| | change | why it is minimal |
|---|---|---|
| **F1** | Each finger's angle is now the PIP angle *equivalent* to the whole finger's straightness, `\|TIP−MCP\| / chain length`. It is mapped back through an anatomical finger model (DIP ≈ 0.6 × PIP, as in natural flexion). | On a clean finger it reproduces the PIP angle to within 1°, so 145°, 120° and the curl formula keep their meaning. It uses four points instead of three, and is measured over ~8 cm instead of ~2 cm. |
| **F2** | The pose classifier sees landmarks smoothed by EMA (`POSE_LANDMARK_EMA_ALPHA` 0.4). The pinch channels keep raw landmarks. | Noise is averaged *before* the gates instead of averaging 0/1 gate outcomes, which halves independent noise. The average of two rotated poses of a straight finger is still straight, so rotation lag bends nothing. Click timing is unchanged; there is a test for this. |
| **F3** | Two gates change, both using the existing, previously unused `PIP_CURLED_THRESHOLD` (120°, "genuinely curled"). **POINT** needs middle, ring *and* pinky genuinely curled, not merely "not extended". **FIST** is refused when the index is half-bent (120–145°) while the other three are curled: that is a bent point. | Only these two gates change; the score formulas do not. |

### What deliberately did *not* change

A first version of F3 also relaxed the OPEN_PALM gate: ring and pinky could
be "relaxed" rather than extended. It also required index and middle to be
genuinely curled for FIST. The input-safety review measured both, and both
were reverted:

- **Relaxed OPEN_PALM gate.** A half-folded V (ring and pinky bent 40–55°)
  then read OPEN_PALM instead of TWO_FINGER. That **widens the engage
  gesture**, which is unacceptable.
- **FIST requiring genuinely curled index and middle.** A fist whose flexion
  the landmark model under-reads (all fingers bent only 55–60°) then read
  UNKNOWN instead of FIST, in 30/30 orientations. That **weakens the
  disengage escape** and the fist release of a held drag.

So:

- **OPEN_PALM keeps its strict definition:** all four fingers extended. A
  relaxed open hand that misses it now reads UNKNOWN (the safe failure)
  instead of a confident POINT.
- **TWO_FINGER keeps its old gate.**
- **FIST changes only for the bent-point pattern.** A fist is under-read
  evenly across all fingers, while a bent point has only the index
  half-bent over three folded fingers, so the two stay separable.

Non-regression tests pin all three: the lazy V is never OPEN_PALM; an
under-read fist is still FIST in ≥ 28/30 orientations, as before; loose-fist
and TWO_FINGER results are unchanged.

### Before / after

The old and new code were run through the same script, with the same noise
and seeds, across 30 orientations and default thresholds. Each cell is the
share of frames labelled with the pose actually held (OPEN / FIST / POINT /
TWO), plus false OPEN_PALM and FIST frames across the other poses.

| condition | before | after | false OPEN (before → after) | false FIST (before → after) |
|---|---|---|---|---|
| exact landmarks | 100 / 100 / 100 / 100% | 100 / 100 / 100 / 100% | 0 → 0 | 0 → 0 |
| 3 mm, correlated noise | 53 / 100 / 92 / 86% | **85 / 100 / 98 / 98%** | 0 → 0 | 2 → 0 |
| 4 mm, correlated noise | 10 / 100 / 70 / 52% | **45 / 100 / 86 / 86%** | 0 → 0 | 19 → 0 |
| 3 mm, independent noise | 52 / 100 / 96 / 86% | **100 / 100 / 100 / 100%** | 0 → 0 | 1 → 0 |

With the user's current (old-pipeline) thresholds, 0.641 / 0.355:

| condition | before | after |
|---|---|---|
| 3 mm, correlated noise | 27 / 100 / 76 / 68% | 73 / 100 / 94 / 94% |
| 4 mm, correlated noise | 2 / 100 / 42 / 27% | 25 / 100 / 72 / 70% |

Clean hard hands, 30 orientations:

| hand | before | after |
|---|---|---|
| relaxed open (ring 35°, pinky 40°) | POINT 19, TWO 11 | UNKNOWN 30 |
| pointing, index bent 50° | UNKNOWN 26, FIST 4 | UNKNOWN 30 |
| lazy V (ring/pinky 40–55°) | TWO_FINGER 30 | TWO_FINGER 30 |
| under-read fist (all fingers ×0.55–0.8) | FIST 28 | FIST 28 |
| loose fist | FIST 26 | FIST 26 (the same 4 misses at 60° pitch) |

Under noise:

| measure | before | after |
|---|---|---|
| bent point, longest continuous FIST run, 3 mm | **53 frames** (above the 45-frame / 1.5 s disengage hold) | 10 |
| bent point, longest continuous FIST run, 4 mm | 36 | 14 |
| pose latency, OPEN → FIST | 2 frames | 3 frames (+33 ms) |
| pose cost | — | 0.068 ms per hand per frame (measured) |

The remaining weak spot is honest and visible in the table: OPEN_PALM
recall at 4 mm correlated noise, and relaxed open hands, which now read
UNKNOWN. That is the price of keeping the engage gesture strict.

**Deliberate behaviour change.** Index plus pinky extended (the "horns" sign)
used to read POINT. It now reads UNKNOWN, because POINT needs the other three
fingers folded.

## Calibration thresholds

The old calibration measured single-frame raw scores. The runtime compares
EMA-smoothed scores. That put `min_pose_score` / `pose_min_margin` in
different units from the decision they gate.

- **Fix.** Calibration now reads `HandGestureTracker.decision_scores`: the
  exact values the runtime compares, after landmark EMA, score EMA and the
  veto.
- **Shared per-frame step.** The live calibration and `holocontrol-pose-eval`
  share `pose_eval.observe_pose_frame`, so a recording evaluates to the same
  report as the live run.
- **The user's current thresholds should be recalibrated.** They still work
  (second table above), but they were measured on a different quantity.

## Safety

Unwanted engage (OPEN_PALM) and unwanted disengage (FIST) are both
unacceptable.

- **Engage.** False OPEN_PALM from other poses was 0 frames before and
  after, in every condition. The OPEN_PALM definition is unchanged, and a
  lazy V is still TWO_FINGER; a test pins this.
- **Disengage, false positives.** False FIST fell from 1–19 frames to 0. The
  bent-point continuous-FIST run that used to exceed the disengage hold now
  stays under a quarter of it.
- **Disengage, reachability.** A real fist, including one the landmark model
  under-reads, is recognised exactly as before (FIST 28/30 at every
  under-read level tested). The drag code's FIST release and the gate's
  disengage are therefore as reachable as before.
- **Timing side effect.** Every consumer of the *pose* (pinch arming block,
  drag fist release, fist clutch) sees a pose change about one frame later
  (33 ms). The pinch channels themselves still use raw landmarks.
- **Recording privacy.** The new recording holds numbers only (landmarks,
  stage, time) and is written through the trace privacy guard. It is written
  only when `--trace` is given, the same rule as the session trace. If the
  path is not writable, the command fails before the camera or model opens.

## Is OPEN_PALM / FIST the right engage / disengage mechanism?

**Update:** B and E were implemented, then the owner rejected the whole
activation step after a real dry run; there is no engage/disengage mechanism
any more (`INTERACTION_MODEL.md`). This section is kept as the original
analysis.

**Behaviour at the time** (the since-removed `control_gate.py`):

- DISENGAGED → hold OPEN_PALM with the hand nearly still (speed ≤ 0.15/s)
  for 1.5 s → ENGAGED.
- ENGAGED → hold FIST for 1.5 s → DISENGAGED.
- Losing the hand changes neither state.

**Weaknesses:**

1. **Engage uses the most natural pose there is.** An open hand resting in
   view, still for 1.5 s (reading, thinking), meets the engage condition by
   design. Noise robustness makes a genuinely open hand pass more reliably,
   so this happens *more* often, not less. The classifier cannot fix this;
   only the gesture design can.
2. **Engagement survives the hand leaving.** Control stays ENGAGED
   indefinitely. The next hand that appears, possibly someone else's, has
   the cursor immediately.
3. **Disengage is a pose the hand also adopts at rest.** A loosely curled
   "claw" still reads FIST most of the time (88% under noise). Turning
   control off is the safe direction, but an unintended disengage is still
   an annoyance.
4. **An open hand with the thumb touching a straight index** (a pinch
   posture) passes OPEN_PALM, because the thumb is not part of the pose.
   This is pre-existing and unchanged.

**Options:**

| option | accidental engage | effort for the user | cost to build |
|---|---|---|---|
| A. Keep the dwell, raise hold time or stillness | lower, not structurally | slower to engage | trivial |
| B. **Arm + confirm:** the OPEN_PALM dwell only *arms* (HUD: "ARMED — pinch to confirm"); a deliberate pinch within 2 s engages | requires two unlikely events in order | one extra pinch | small: reuses the gate and the pinch FSM |
| C. Distinct sequence (open → fist → open within 1 s) | low | awkward, easily mis-timed | medium: new sequence FSM |
| D. Non-gesture toggle (key, menu bar, M4) | none | leaves the hands | depends on M4 |
| E. **Auto-disengage after N s without a hand** (independent of A–D) | removes weakness 2 | none | trivial |

**Recommendation: B + E.** Keep FIST-hold as the easy "off", since turning
control off must stay the easy direction.

- **B** turns engagement into a deliberate two-step act, using gestures the
  system already detects best: the pinch is calibrated and has the most
  diagnostics.
- **E** closes the "someone else's hand" gap.

Both need the owner's decision. They also need one real-camera measurement
first: how often a normal session meets the current engage condition
without intending to.

## Limits

- The anatomical constants (phalanx proportions, DIP ≈ 0.6 PIP) and the
  noise models are assumptions. The real σ of MediaPipe's world landmarks,
  and how it varies with orientation, is unknown.
- The loose-fist misses at 60° pitch toward the camera pre-date this change
  and are unchanged. The likely suspect is the 2D veto, not yet
  investigated.
- The 2D fallback (no world landmarks) uses the same estimator on image
  points. It is still subject to foreshortening, as before.

## Real-camera validation

Record the pose stages' landmarks (numbers only, no images) while
recalibrating:

```bash
uv run holocontrol --pose-calibrate --pinch-profile pinch_profile_v2.json --save-profile pinch_profile_v3.json --trace ~/holo_pose.jsonl
uv run holocontrol-pose-eval ~/holo_pose.jsonl
```

The first command prints the new classifier's live confusion matrix and
saves thresholds measured in runtime units. The recording lets any version
of the classifier be evaluated on the same frames, which is the first real
before/after measurement.
