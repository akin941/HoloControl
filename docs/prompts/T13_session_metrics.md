# TASK T13 — Session metrics summary

## Goal

At the end of every run, print the numbers that say whether the system is
working: click counts, double-click success rate, latency percentiles, false
positives and frame rate. The user currently has to guess from feel.

Depends on T12.

## Step 1 — A pure metrics collector

Create `src/holocontrol/app/metrics.py`:

```python
"""Session metrics: what actually happened, in numbers.

Pure accumulator.  It is fed one SessionFrame per camera frame and produces
a summary at the end.  Keeping it separate from the loop means the same
numbers come out of a live session and out of a replay, so a fix can be
measured against the recording that showed the problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from holocontrol.cursor.types import percentile


@dataclass
class SessionMetrics:
    frames: int = 0
    hand_present_frames: int = 0

    clicks: int = 0
    double_clicks: int = 0
    double_click_attempts: int = 0
    """Downs that had a pending click to pair with, promoted or not."""
    rejection_reasons: dict[str, int] = field(default_factory=dict)

    drags: int = 0
    emergency_releases: int = 0
    snaps: int = 0

    outlier_rejections: int = 0
    hand_switches: int = 0

    fps_samples: list[float] = field(default_factory=list)
    pinch_cycle_ms: list[float] = field(default_factory=list)
    """LEFT_UP to the next LEFT_DOWN, in milliseconds."""
    click_travel_points: list[float] = field(default_factory=list)
    """Cursor travel while the button was held, per interaction."""

    def observe(self, frame) -> None:
        """Accumulate one SessionFrame."""

    def summary_lines(self) -> list[str]:
        """Human-readable summary, one line per metric."""

    @property
    def double_click_success_rate(self) -> float:
        """Promoted doubles divided by attempts; 0.0 when there were none."""
```

Implementation notes:

- `double_click_attempts` counts every `LEFT_DOWN` whose reason is not
  `FIRST_CLICK`, so a rejection counts as an attempt. That makes the success
  rate honest.
- Record `pinch_cycle_ms` by remembering the timestamp of the last `LEFT_UP`
  and measuring to the next `LEFT_DOWN`. Discard gaps longer than five
  seconds — those are separate interactions, not a failed double-click.
- Use the existing `percentile` helper. Do not write another one.

## Step 2 — Summary format

`summary_lines()` returns exactly this shape (values filled in):

```
=== SESSION SUMMARY ===
  duration            62.4 s over 1843 frames
  frame rate          p50 29.5   p10 24.1   min 18.0
  hand present        87% of frames

  clicks              24
  double-click        11 of 14 attempts (79%)
    rejected: time    2   (median gap 940 ms)
    rejected: dist    1   (median distance 74 pt)
  drags               3
  snaps applied       11

  pinch cycle         p50 410 ms   p90 620 ms   max 890 ms
  click travel        p50 4 pt     p90 11 pt    max 26 pt

  emergency releases  0
  outlier rejections  7
  hand switches       1
```

Rules for the output:

- If a section has no data, print the label and `no data`, never a fake zero
  that looks like a measurement.
- Percentages are rounded to whole numbers.
- If `emergency releases` is above zero, add a line explaining that the hand
  was lost during a gesture, since that is the one number that indicates a
  tracking problem rather than a tuning problem.

## Step 3 — Wire it in

In `app/loop.py`, create a `SessionMetrics`, call `metrics.observe(frame)`
once per frame, and print `metrics.summary_lines()` in the `finally:` block
after the trace is closed. Keep the existing `logger.info` session line.

In `replay.py`, do the same so `holocontrol-replay TRACE` ends with the same
summary. The two must be produced by the same code — do not write a second
formatter.

## Step 4 — Tests

Create `tests/test_metrics.py`:

1. `test_double_click_rate_counts_rejections_as_attempts` — two promoted and
   two rejected gives 50%, not 100%.
2. `test_rate_is_zero_when_there_were_no_attempts` — must not divide by zero.
3. `test_pinch_cycle_ignores_long_gaps` — an up-to-down gap of 30 seconds is
   excluded from the percentiles.
4. `test_summary_says_no_data_instead_of_zero` — a metrics object with no
   clicks prints `no data` for the double-click line.
5. `test_summary_flags_emergency_releases` — with one emergency release, the
   explanation line appears; with none, it does not.
6. `test_observe_is_pure_accumulation` — observing the same frame twice
   doubles the counters, proving there is no hidden clock or global.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol-replay ~/holo_after_T09.jsonl
```

Paste the summary the replay prints.

## DONE WHEN

- [ ] Live sessions and replays print the same summary from the same code
- [ ] The double-click rate counts rejections as attempts
- [ ] Missing data prints `no data`, never a misleading zero
- [ ] Six tests pass, full suite passes

## FORBIDDEN

- Do not write a second percentile implementation.
- Do not put a clock inside `SessionMetrics`; it takes timestamps from the
  frames it observes.

## Commit

```bash
git add -A
git commit -m "feat: session metrics summary for live runs and replays

Prints click counts, the double-click success rate with the reasons for
each rejection, pinch cycle timing, cursor travel during clicks, and the
tracking counters. The same accumulator runs in the live loop and in replay,
so a change can be measured against the recording that showed the problem
instead of judged by feel."
```
