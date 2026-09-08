# TASK T18 — Calibrate the poses and measure how reliable they are

## Goal

Pinch contact is calibrated from real data; the four poses are not. `POINT`,
`FIST`, `OPEN_PALM` and `TWO_FINGER` are decided by hand-tuned scores with
hard gates at fixed angles, and nobody knows their error rates. Two planned
features (scroll, engage) depend on those poses, so measure them before
building on them.

The deliverable is a per-user pose profile **and a confusion matrix**. The
matrix is the point: it tells the user which poses are trustworthy.

## Step 1 — Read what exists

Report:

- `src/holocontrol/gestures/detector.py` — how `compute_pose_scores` ranks
  and what `MIN_GESTURE_SCORE` and `POSE_MIN_MARGIN` do.
- `src/holocontrol/gestures/geometry.py` — the four `_score_*` functions and
  their early-exit gates.
- `src/holocontrol/gestures/calibration.py` — `StageCollector`, `calibrate`,
  and how the pinch profile is serialized.
- `src/holocontrol/app/calibration_cli.py` — the stage flow, the readiness
  gate and the sampling loop you will reuse.

## Step 2 — Extend the profile

`CalibrationProfile` gains optional pose fields. Optional matters: an existing
profile file must keep loading, falling back to the config defaults.

```python
    min_pose_score: float | None = None
    pose_min_margin: float | None = None
    pose_confusion: dict[str, dict[str, int]] | None = None
    """Rows are the pose the user was asked to hold, columns what was
    classified. Diagnostic only; the engine never reads it."""
```

Update `profile_to_json` / `profile_from_json` to round-trip them and to
tolerate their absence. Add a test that a profile written by the old code
still loads.

`GestureEngine` and `HandGestureTracker` must use
`profile.min_pose_score` when it is set and the config constant otherwise.
Do the same for the margin.

## Step 3 — Collect pose stages

Add a pose stage list to the calibration CLI, reusing the existing flow
(prompt, wait for SPACE, discard warm-up frames, collect validated samples):

```python
POSE_STAGES = [
    ("OPEN_PALM", "Open hand, fingers spread, facing the camera"),
    ("FIST", "Closed fist, thumb outside"),
    ("POINT", "Index finger extended, other fingers folded"),
    ("TWO_FINGER", "Index and middle extended, like a peace sign"),
]
```

For each frame collect **the whole score vector**, not just the winner:
the four scores from `compute_gesture_scores`, the classified pose after
smoothing, and the margin. Store them in a `PoseStageCollector` that mirrors
`StageCollector`.

Ask the user to move the hand around a little during each stage — rotate the
wrist, change the distance, drift across the frame. A pose that only works
dead-centre at one distance is not usable, and the collector must see that.
Put this in the on-screen instruction text.

## Step 4 — Derive the thresholds

Add a pure function to `gestures/calibration.py`:

```python
def calibrate_poses(stages: dict[str, PoseStageCollector]) -> PoseCalibrationResult:
    """Derive pose score thresholds and a confusion matrix from real samples.

    MIN_GESTURE_SCORE is set below the weakest true-pose score the user
    actually produces, so a genuine pose is not thrown away as UNKNOWN.
    POSE_MIN_MARGIN is set above the margin observed on misclassified frames,
    so an ambiguous frame becomes UNKNOWN instead of a wrong pose.  Producing
    UNKNOWN is cheap; producing the wrong pose triggers the wrong action.
    """
```

Rules:

- `min_pose_score` = the 10th percentile of the winning score across all four
  stages, minus a small margin, clamped to at least 0.15. Report the value
  and which stage was the weakest.
- `pose_min_margin` = the 90th percentile of the margin observed on frames
  that were classified **wrong**, plus a small margin. If there were no
  misclassified frames, keep the config default and say so.
- Confusion matrix: for each stage, count how each frame was classified,
  including `UNKNOWN`.
- A per-pose verdict: `RELIABLE` at or above 95% correct, `USABLE` at or
  above 85%, `UNRELIABLE` below that.

Reuse the existing percentile helper. Do not write another one.

## Step 5 — Report it

The calibration output must end with the matrix, printed plainly:

```
=== POSE CALIBRATION ===

  held \ classified   OPEN_PALM  FIST  POINT  TWO_FINGER  UNKNOWN   verdict
  OPEN_PALM                 112     0      1           2        5   RELIABLE
  FIST                        0   108      9           0        3   USABLE
  POINT                       1     4     98          12        5   USABLE
  TWO_FINGER                  3     0     21          88        8   UNRELIABLE

  min_pose_score   = 0.28   (weakest stage: TWO_FINGER)
  pose_min_margin  = 0.22   (from the p90 margin of 47 misclassified frames)

  TWO_FINGER is UNRELIABLE (73% correct, most often confused with POINT).
  Do not build a gesture on it until this improves.
```

That last line is the most useful thing this task produces. Generate it for
every pose below the `USABLE` threshold, naming the pose it is most confused
with.

## Step 6 — Wire it into the CLI

Add `--pose-calibrate`, and make `--pinch-calibrate --save-profile NAME` able
to run both sets of stages in one session with `--calibrate-all`, writing a
single profile. Do not change the existing pinch-only flow.

## Step 7 — Tests

Create `tests/test_pose_calibration.py`:

1. `test_profile_without_pose_fields_still_loads` — backward compatibility.
2. `test_profile_round_trips_pose_fields`
3. `test_min_pose_score_sits_below_the_weakest_true_score`
4. `test_min_pose_score_is_clamped_to_the_floor` — degenerate input must not
   produce a threshold near zero.
5. `test_margin_is_derived_from_misclassified_frames`
6. `test_margin_falls_back_to_the_default_when_nothing_was_misclassified`
7. `test_confusion_matrix_rows_sum_to_the_sample_count`
8. `test_verdict_thresholds` — 96% is RELIABLE, 90% is USABLE, 70% is
   UNRELIABLE.
9. `test_unreliable_pose_names_its_most_common_confusion`
10. `test_engine_uses_the_profile_thresholds_when_present` — build an engine
    with a profile whose `min_pose_score` is 0.9 and assert a normally
    accepted pose becomes `UNKNOWN`.

Build the synthetic stage data with `tests/hand_factory.py`.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
```

## DONE WHEN

- [ ] Pose stages collect the full score vector, not just the winner
- [ ] Thresholds are derived from data, with the derivation printed
- [ ] The confusion matrix and per-pose verdicts are printed
- [ ] Old profiles still load
- [ ] Ten tests pass, full suite passes

## FORBIDDEN

- Do not change the scoring functions in `geometry.py` in this task. Measure
  first; the numbers tell us whether they need changing.
- Do not hide a poor result. If a pose is unreliable the report must say so.

## Commit

```bash
git add -A
git commit -m "feat: calibrate pose thresholds and report a confusion matrix

The four poses were decided by hand-tuned scores with fixed gates and no
measured error rate, while two planned gestures depend on them. Calibration
now collects the full score vector for each held pose, derives the minimum
score and the ambiguity margin from the user's own data, and prints a
confusion matrix with a per-pose verdict. A pose below the usable threshold
is named along with what it is confused with, so no feature gets built on an
unreliable signal."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --pose-calibrate --save-profile pinch_profile_v3.json
```

1. Dört pozu sırayla tut. Her aşamada elini biraz döndür, uzaklaştır,
   kadrajda gezdir; sabit tek bir pozisyonda tutma.
2. Çıkan karışıklık matrisini bana gönder. Özellikle `TWO_FINGER` satırı
   önemli: scroll jestini onun üstüne kuracağız, güvenilir değilse planı
   değiştireceğiz.
3. `UNRELIABLE` çıkan poz varsa hangi pozla karıştığını not al.
