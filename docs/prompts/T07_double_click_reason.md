# TASK T07 — Explain why a double-click was not recognised

## Goal

Today `ClickSequenceTracker.begin_down()` returns just `1` or `2`. Nobody can
tell whether a failed double-click was rejected because of timing, distance,
or because the first click was never recorded as clean. Make the tracker
return a reason, show it in the overlay and the trace, and add a replay
report that summarises reasons across a recorded session.

Depends on T05 and T06.

## Step 1 — Add the reason type

In `src/holocontrol/platform/button.py`, add near the top (after the existing
enums):

```python
class DoubleClickReason(str, Enum):
    """Why a DOWN was or was not promoted to the second click of a double."""

    PROMOTED = "PROMOTED"
    """Sent with clickState=2; macOS should see a double-click."""
    FIRST_CLICK = "FIRST_CLICK"
    """No previous click to pair with."""
    REJECTED_TIME = "REJECTED_TIME"
    """A clean first click existed but the gap exceeded the window."""
    REJECTED_DISTANCE = "REJECTED_DISTANCE"
    """Inside the window but too far from the first click."""
    REJECTED_NO_POSITION = "REJECTED_NO_POSITION"
    """Cursor position was unavailable, so distance could not be checked."""
    CLEARED_DRAG = "CLEARED_DRAG"
    """The previous interaction moved too far to count as a clean click."""
    CLEARED_ABORT = "CLEARED_ABORT"
    """The previous interaction ended in an emergency release or hand switch."""
    CLEARED_AFTER_DOUBLE = "CLEARED_AFTER_DOUBLE"
    """The previous pair was already a double-click; no triple-click."""


@dataclass(frozen=True)
class ClickDecision:
    """Result of asking the tracker what clickState the next DOWN should use."""

    click_state: int
    reason: DoubleClickReason
    age_ms: float = 0.0
    """Time since the previous clean click's release, in milliseconds."""
    distance_points: float = 0.0
    """Distance from the previous clean click, in logical points."""
    first_position: tuple[float, float] | None = None
    """Where the previous clean click happened (used by the snap in T09)."""
```

## Step 2 — Rework `ClickSequenceTracker`

Change these three methods. Keep everything else.

```python
    def __init__(
        self,
        window_seconds: float = 0.8,
        max_distance_points: float = 20.0,
    ) -> None:
        self._window = float(window_seconds)
        self._max_dist = float(max_distance_points)
        self._last_time = float("-inf")
        self._last_pos: tuple[float, float] | None = None
        self._valid = False
        self._cleared_reason = DoubleClickReason.FIRST_CLICK
```

```python
    def begin_down(
        self, now: float, position: tuple[float, float] | None
    ) -> ClickDecision:
        """Decide the clickState for the DOWN that is about to be posted.

        The pending first-click history is consumed on every DOWN, qualified
        or not, so one click can never seed two promotions.
        """
        if not self._valid:
            return ClickDecision(1, self._cleared_reason)

        age_ms = (now - self._last_time) * 1000.0
        first_pos = self._last_pos
        self._valid = False
        self._last_pos = None

        if now - self._last_time > self._window:
            self._cleared_reason = DoubleClickReason.FIRST_CLICK
            return ClickDecision(1, DoubleClickReason.REJECTED_TIME, age_ms=age_ms)
        if position is None or first_pos is None:
            self._cleared_reason = DoubleClickReason.FIRST_CLICK
            return ClickDecision(
                1, DoubleClickReason.REJECTED_NO_POSITION, age_ms=age_ms
            )

        dx = position[0] - first_pos[0]
        dy = position[1] - first_pos[1]
        distance = (dx * dx + dy * dy) ** 0.5
        if distance > self._max_dist:
            self._cleared_reason = DoubleClickReason.FIRST_CLICK
            return ClickDecision(
                1,
                DoubleClickReason.REJECTED_DISTANCE,
                age_ms=age_ms,
                distance_points=distance,
                first_position=first_pos,
            )

        self._cleared_reason = DoubleClickReason.CLEARED_AFTER_DOUBLE
        return ClickDecision(
            2,
            DoubleClickReason.PROMOTED,
            age_ms=age_ms,
            distance_points=distance,
            first_position=first_pos,
        )
```

```python
    def invalidate(
        self, reason: DoubleClickReason = DoubleClickReason.CLEARED_ABORT
    ) -> None:
        """Drop the pending first click and remember why."""
        self._valid = False
        self._last_pos = None
        self._cleared_reason = reason
```

In `complete_clean_click`, also reset the cleared reason:

```python
    def complete_clean_click(
        self, now: float, position: tuple[float, float] | None
    ) -> None:
        self._last_time = now
        self._last_pos = position
        self._valid = True
        self._cleared_reason = DoubleClickReason.FIRST_CLICK
```

Export the two new names from `src/holocontrol/platform/__init__.py`
(add them to the import list and to `__all__`).

## Step 3 — Update the call sites

In `src/holocontrol/main.py`, inside the button block:

- Where the code does `cs = click_seq.begin_down(...)`, it now receives a
  `ClickDecision`. Change to:

```python
                        decision = (
                            click_seq.begin_down(now_mono, button_pos)
                            if click_seq is not None
                            else ClickDecision(1, DoubleClickReason.FIRST_CLICK)
                        )
                        cs = decision.click_state
                        current_click_state = cs
                        dbl_reason = decision.reason.value
                        dbl_age_ms = decision.age_ms
                        dbl_distance = decision.distance_points
```

- Initialise `dbl_reason = "FIRST_CLICK"`, `dbl_age_ms = 0.0`,
  `dbl_distance = 0.0` next to the other button display variables at the top
  of `run_loop`.

- Where `LEFT_UP` decides cleanliness, pass a specific reason:

```python
                        if current_click_state == 2:
                            click_seq.invalidate(DoubleClickReason.CLEARED_AFTER_DOUBLE)
                        elif clean:
                            click_seq.complete_clean_click(now_mono, button_pos)
                        else:
                            click_seq.invalidate(DoubleClickReason.CLEARED_DRAG)
```

- In the emergency branch, use
  `click_seq.invalidate(DoubleClickReason.CLEARED_ABORT)`.

- Add the imports `ClickDecision`, `DoubleClickReason` to the existing
  `from holocontrol.platform import (...)` block.

## Step 4 — Show it in the overlay

In `src/holocontrol/vision/debug_view.py`, the button panel already has a
`CLICK SEQ` line. Add three parameters (`dbl_reason: str = "FIRST_CLICK"`,
`dbl_age_ms: float = 0.0`, `dbl_distance: float = 0.0`) through `draw` ->
`_draw_cursor` -> `_draw_cursor_metrics` **using keyword arguments only**
(a previous bug in this file was caused by positional argument drift), and
render:

```python
            lines.append(f"DBL REASON  {dbl_reason}")
            lines.append(f"DBL GAP     {dbl_age_ms:.0f} ms / {dbl_distance:.0f} pt")
```

Pass the values from `run_loop` in the `debug_view.draw(...)` call.

## Step 5 — Put it in the trace

In the `button` dict built for `build_frame_record` in `main.py`, add:

```python
                                "dbl_reason": dbl_reason,
                                "dbl_age_ms": dbl_age_ms,
                                "dbl_distance": dbl_distance,
```

## Step 6 — Replay report

In `src/holocontrol/replay.py`, use the decision in the `LEFT_DOWN` branch:

```python
        if decision.event is ButtonEvent.LEFT_DOWN:
            click_decision = clicks.begin_down(t, position)
            click_state = click_decision.click_state
            result.events.append(
                ReplayEvent(
                    seq,
                    t,
                    "LEFT_DOWN",
                    f"clickState={click_state} reason={click_decision.reason.value} "
                    f"gap={click_decision.age_ms:.0f}ms/"
                    f"{click_decision.distance_points:.0f}pt",
                )
            )
            result.count(f"reason_{click_decision.reason.value}")
```

Add a `--double-click-report` flag to `replay.main` that prints, instead of
the timeline:

```
DOUBLE-CLICK REPORT
  clicks               <total LEFT_DOWN>
  promoted to double   <count of PROMOTED>
  rejected: time       <count>   median gap <ms>
  rejected: distance   <count>   median distance <pt>
  cleared: drag        <count>
  cleared: abort       <count>
  first click          <count>

  pinch cycle timing (LEFT_UP -> next LEFT_DOWN), ms:
    p50 <n>   p90 <n>   max <n>
  cursor travel while button down, points:
    p50 <n>   p90 <n>   max <n>
```

Compute the timing from the event timestamps and the travel from
`decision.drag_dist_points` on each `LEFT_UP`. Use
`holocontrol.cursor.types.percentile` for the percentiles — it already exists,
do not write a new one.

This report is the answer to "why doesn't my double-click work". Make sure
every number it prints is real, not a placeholder.

## Step 7 — Update the existing tests

`tests/test_phase4_2_3.py` asserts `begin_down(...) == 1` or `== 2`. Those
now compare against a `ClickDecision`. Update every assertion to
`.click_state`, and add the reason to each one, for example:

```python
    decision = tracker.begin_down(now, pos)
    assert decision.click_state == 1
    assert decision.reason is DoubleClickReason.REJECTED_TIME
```

Do not delete any existing test. Every one of the eleven must survive.

## Step 8 — New tests

Add to `tests/test_phase4_2_3.py` (or a new `tests/test_double_click.py`):

1. `test_reason_first_click_when_no_history`
2. `test_reason_rejected_time_reports_the_gap` — assert `age_ms` is the real
   gap in milliseconds, not zero
3. `test_reason_rejected_distance_reports_the_distance`
4. `test_reason_cleared_drag_after_a_dragging_interaction`
5. `test_reason_cleared_abort_after_invalidate`
6. `test_promoted_decision_carries_first_position` — needed by T09
7. `test_reason_cleared_after_double_prevents_triple`

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol-replay ~/holo_dbl_before.jsonl --double-click-report
```

Paste the report. **Read it and tell the user which hypothesis it supports**:

- Mostly `REJECTED_DISTANCE` or `CLEARED_DRAG` → the cursor drifts during the
  pinch. T08 and T09 fix it.
- Mostly `REJECTED_TIME` → the pinch cycle is too slow. T10 fixes it.
- Mostly `CLEARED_ABORT` → the hand is being lost mid-gesture. Report this;
  it needs a separate investigation of tracking stability.
- Mostly `PROMOTED` but the file still does not open → macOS is ignoring
  `clickState=2`. Report this; it triggers the fallback in
  `docs/analysis/DOUBLE_CLICK.md` step 7.

## DONE WHEN

- [ ] `begin_down` returns a `ClickDecision` with a reason, age and distance
- [ ] The overlay shows `DBL REASON` and `DBL GAP`
- [ ] The trace carries the same three fields
- [ ] `holocontrol-replay --double-click-report` prints real numbers
- [ ] All previous tests updated and passing, seven new tests added
- [ ] You stated which hypothesis the user's recording supports

## FORBIDDEN

- Do not change any threshold value in this task. This task only measures.
- Do not delete or weaken an existing test to make the new return type fit.

## Commit

```bash
git add -A
git commit -m "feat: report why a double-click was not recognised

ClickSequenceTracker now returns a ClickDecision carrying the reason, the
gap in milliseconds and the distance in points, instead of a bare 1 or 2.
The overlay, the trace and a new replay report surface it, so a failed
double-click can be attributed to timing, distance, a drag or an aborted
interaction rather than guessed at."
```
