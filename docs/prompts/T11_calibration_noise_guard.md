# TASK T11 — Make the calibrated pinch thresholds noise-aware

## Goal

The saved profile has `contact_enter_2d = 0.1857` and
`contact_exit_2d = 0.2006`: a hysteresis gap of only 0.015. If the
frame-to-frame noise of the contact signal is that large, a held pinch
oscillates between HOLD and RELEASING, producing spurious releases and
re-clicks. Measure the noise during calibration and require the gap to clear
it.

## Step 1 — Read the existing calibrator first

Open `src/holocontrol/gestures/calibration.py` and report:

- the signature of `calibrate(...)` and what it returns
- how `StageCollector` stores samples (is the order preserved?)
- where the recommended `contact_exit_2d` is currently computed
- the names of the dataclasses that carry the per-stage statistics

Everything below has to fit that existing structure. If a name differs from
what this prompt assumes, use the real name and say so.

## Step 2 — Add a noise statistic

Add a pure helper to `calibration.py`:

```python
def frame_to_frame_noise(samples: list[float], percentile_p: float = 0.90) -> float:
    """Typical absolute change between consecutive samples.

    The contact signal jitters from landmark noise even when the fingers are
    perfectly still.  A hysteresis gap smaller than this jitter lets a held
    pinch oscillate between HOLD and RELEASING, which the user experiences as
    a click that releases by itself.  Samples must be in capture order.

    Returns 0.0 for fewer than two samples.
    """
```

Implement it with the absolute differences of consecutive samples and the
existing percentile helper. Do not write a second percentile function — reuse
whatever `calibration.py` already uses (check whether it imports
`holocontrol.cursor.types.percentile` or defines its own).

**Order matters.** Confirm that `StageCollector.samples` preserves capture
order and is not sorted anywhere before this is called. If the pipeline sorts
or filters outliers before you get the list, compute the noise on the raw,
ordered samples instead and say where you took them from.

## Step 3 — Enforce the minimum gap

Add to `src/holocontrol/config.py`:

```python
# Hysteresis safety: the EXIT threshold must sit at least this multiple of
# the measured frame-to-frame noise above ENTER.  With a smaller gap the
# contact signal's own jitter can carry a held pinch across EXIT, which the
# user sees as a click that lets go by itself.  1.5 leaves headroom above the
# p90 of the measured jitter.
PINCH_CALIB_MIN_HYSTERESIS_NOISE_FACTOR: float = 1.5
```

In `calibrate(...)`, after the candidate ENTER and EXIT are computed:

1. Compute `noise = frame_to_frame_noise(touch_samples_in_order)`.
2. Compute `required_gap = noise * PINCH_CALIB_MIN_HYSTERESIS_NOISE_FACTOR`.
3. If `exit - enter < required_gap`, raise EXIT to `enter + required_gap`.
4. Record on the result: the measured noise, the required gap, the original
   EXIT and whether it was widened, plus a sentence in the existing `reason`
   text explaining the adjustment.

Do **not** lower ENTER to make the gap — ENTER is what controls false
positives and was chosen with a 10:1 false-positive cost. Only EXIT moves.

Guard the edge cases: if the widened EXIT would exceed the NEAR
distribution's median, the two states are not separable with this camera and
posture. In that case keep the widened value but mark the calibration as
degraded in `reason`, so the user is told rather than silently given a
threshold that will misbehave.

## Step 4 — Show it in the calibration output

In `src/holocontrol/main.py`, in `run_pinch_calibrate`, extend the
`--- SUGGESTED THRESHOLDS (safe) ---` block:

```
  ENTER  = 0.1857
  EXIT   = 0.2310   (widened from 0.2006)
  LOCAL  = 1.0000
  TOUCH frame-to-frame noise (p90) = 0.0302
  required hysteresis gap          = 0.0453
```

Print the widening line only when it actually happened.

## Step 5 — Tests

Add to `tests/test_phase2_5.py` or a new `tests/test_calibration_noise.py`:

1. `test_frame_to_frame_noise_of_a_constant_signal_is_zero`
2. `test_frame_to_frame_noise_uses_consecutive_differences` — the sequence
   `[0.1, 0.2, 0.1, 0.2]` has differences of 0.1, so the p90 is 0.1. A
   function that sorted first would return something else; this test is what
   catches that mistake.
3. `test_noise_of_fewer_than_two_samples_is_zero`
4. `test_exit_is_widened_when_the_gap_is_below_the_noise` — feed synthetic
   FAR/NEAR/TOUCH distributions where TOUCH is noisy, assert the resulting
   `contact_exit_2d` is at least `enter + 1.5 * noise`.
5. `test_exit_is_untouched_when_the_gap_already_clears_the_noise` — a clean
   TOUCH stage must produce exactly the value the old code produced.
6. `test_enter_is_never_lowered_by_the_noise_guard`
7. `test_hysteresis_invariant_holds` — for every calibration result,
   `contact_enter_2d < contact_exit_2d`.
8. `test_degraded_calibration_is_reported` — when the widened EXIT crosses
   the NEAR median, the reason text says so.

## Step 6 — Re-derive the user's profile

The existing `pinch_profile_mp01021.json` was produced by the old code, so it
still has the narrow gap. Do **not** edit the JSON by hand. Instead add a note
to `CHANGELOG.md` under Unreleased:

```markdown
- Pinch calibration now measures the contact signal's frame-to-frame noise
  and widens EXIT so the hysteresis gap always clears it. Existing profiles
  should be recalibrated: `uv run holocontrol --pinch-calibrate --save-profile pinch_profile.json`
```

and tell the user to recalibrate in the checklist below.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
```

Then check the old profile against the new rule without changing it:

```bash
uv run python -c "
import json
p = json.load(open('pinch_profile_mp01021.json'))
gap = p['contact_exit_2d'] - p['contact_enter_2d']
print(f'existing profile gap: {gap:.4f}')
print('this profile is safe only if TOUCH noise p90 < ', gap / 1.5)
"
```

Paste the output.

## DONE WHEN

- [ ] `frame_to_frame_noise` exists, is pure, and uses capture order
- [ ] EXIT is widened when needed; ENTER is never moved
- [ ] The calibration printout shows the noise and any widening
- [ ] Eight tests pass, full suite passes
- [ ] `CHANGELOG.md` tells the user to recalibrate

## FORBIDDEN

- Do not edit `pinch_profile.json` or `pinch_profile_mp01021.json` by hand.
- Do not sort the sample list before computing the noise.
- Do not lower ENTER.

## Commit

```bash
git add -A
git commit -m "feat: hysteresis gap must clear the measured contact noise

The saved profile had ENTER 0.1857 and EXIT 0.2006, a gap of 0.015. If the
contact signal's own frame-to-frame jitter is that large, a held pinch
oscillates between HOLD and RELEASING and lets go by itself. Calibration now
measures the jitter during the TOUCH stage and raises EXIT until the gap
clears it by 1.5x. ENTER is never moved, because it is what governs false
positives."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --pinch-calibrate --save-profile pinch_profile_v2.json
```

1. Üç aşamayı (FAR / NEAR / TOUCH) tamamla. Çıktıda "widened from" satırı
   var mı? Ölçülen gürültü ne kadar?
2. Yeni profille dene:
   `uv run holocontrol --cursor-debug --real-cursor --real-left-button --pinch-profile pinch_profile_v2.json`
3. Bir dosyayı pinch ile 5 saniye basılı tut. Kendiliğinden bırakıyor mu?
   Panelde `DOWN/UP` sayısı 1/0 olarak kalmalı.
4. Çift tık başarı oranı yeni profille arttı mı?
