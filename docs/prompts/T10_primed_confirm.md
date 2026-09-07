# TASK T10 — Make the second pinch of a double-click faster to recognise

## Goal

A pinch costs six frames to reach `PINCH_START` and five to reach
`PINCH_RELEASE`: about 370 ms per cycle at 30 fps. Two cycles rarely fit
inside the double-click window. Shorten the confirmation only for the short
period right after a clean click, where a second pinch is expected and the
risk of a false positive is lowest.

Depends on T07. Only do this task if the T07/T08 report shows
`REJECTED_TIME` decisions. If timing was never the problem, skip it and say so.

## The safety argument

Fewer confirmation frames means a higher chance of a false click. That is
acceptable here and nowhere else, because:

- The window is short and only opens after the user deliberately clicked.
- The hand is already in a pinch-capable posture, so noise-driven contact is
  less likely than from an arbitrary pose.
- A missed double-click is a visible failure the user hits constantly; a
  false click in this window would be at the same spot they just clicked.

Everything outside the window keeps the current, conservative thresholds.

## Step 1 — Config

Add to `src/holocontrol/config.py`:

```python
# Confirmation frames used while "primed": the short period after a clean
# click during which a second pinch is expected.  A pinch normally needs
# PINCH_ACTION_CONFIRM_FRAMES in FAR_ARMED and again in CLOSING, which is six
# frames (~200 ms at 30 fps) before PINCH_START; two cycles of that rarely fit
# inside the double-click window.  Priming saves roughly 70 ms per edge.
# It applies ONLY inside CURSOR_DOUBLE_CLICK_WINDOW_SECONDS after a clean
# click; every other pinch keeps the conservative count.
PINCH_PRIMED_CONFIRM_FRAMES: int = 2

# Whether priming is enabled at all (a single switch to turn the behaviour
# off if it ever produces a false click).
PINCH_PRIMING_ENABLED: bool = True
```

## Step 2 — Let the tracker say whether the window is still open

`ClickSequenceTracker.has_pending` is `True` from the moment a clean click is
recorded until the next DOWN consumes it — it never expires on its own, so it
cannot be used directly for priming. Add a method that also checks the clock:

```python
    def pending_within_window(self, now: float) -> bool:
        """True while a clean click is pending AND still inside the window.

        ``has_pending`` stays true until the next DOWN consumes it, so it
        alone would keep the pipeline primed forever after one click.
        """
        if not self._valid:
            return False
        return (now - self._last_time) <= self._window
```

Add a test that `has_pending` stays `True` after the window while
`pending_within_window` becomes `False`.

## Step 3 — Plumb the primed flag into the gesture engine

The gesture layer must stay pure, so priming is an explicit setter, not a
clock lookup.

In `src/holocontrol/gestures/state_machine.py`:

**`_PinchStateMachine`** — add to `__init__`:

```python
        self._primed = False
```

add:

```python
    def set_primed(self, primed: bool) -> None:
        """Shorten the confirmation counts for an expected follow-up pinch."""
        self._primed = bool(primed)
```

and in `update()`, replace the line

```python
        confirm = config.PINCH_ACTION_CONFIRM_FRAMES
```

with

```python
        confirm = config.PINCH_ACTION_CONFIRM_FRAMES
        if self._primed and config.PINCH_PRIMING_ENABLED:
            confirm = min(confirm, config.PINCH_PRIMED_CONFIRM_FRAMES)
```

Leave `exit_confirm` alone: releasing faster would make a held pinch fragile,
and the release edge is not what costs the double-click.

Also reset `self._primed = False` in `reset()`.

**`HandGestureTracker`** — add:

```python
    def set_primed(self, primed: bool) -> None:
        self._pinch_sm.set_primed(primed)
```

**`GestureEngine`** — add:

```python
    def set_primed(self, primed: bool) -> None:
        """Prime every tracked hand for an expected follow-up pinch."""
        self._primed = bool(primed)
        for tracker in self._trackers.values():
            tracker.set_primed(self._primed)
```

Set `self._primed = False` in `GestureEngine.__init__`, and in `update()`
apply it to any tracker created this frame:

```python
            tracker = self._trackers.setdefault(
                hand.handedness, HandGestureTracker(profile=self._profile)
            )
            tracker.set_primed(self._primed)
```

## Step 4 — Drive it from the loop

In `src/holocontrol/main.py`, once per frame **before**
`gesture_engine.update(hands)`, set the flag from the click tracker:

```python
            if click_seq is not None:
                gesture_engine.set_primed(
                    click_seq.pending_within_window(time.monotonic())
                )
```

`main.py` is allowed to read the clock; the gesture modules are not.

Show it in the panel: add `PRIMED  YES|no` to the button lines, and
`"primed": bool` to the trace `gestures` section (or the `button` dict —
pick one and say which).

## Step 5 — Same behaviour in replay

In `replay.py`, before `engine.update(hands)`:

```python
        engine.set_primed(clicks.pending_within_window(t))
```

This uses the trace's own timestamps, so replay stays deterministic.

## Step 6 — Tests

Create `tests/test_priming.py`:

1. `test_primed_pinch_starts_in_fewer_frames` — drive `_PinchStateMachine`
   with contact frames and count how many are needed for `PINCH_START`,
   unprimed and primed. Assert the primed count is strictly smaller and that
   the unprimed count still equals the old behaviour
   (`2 * PINCH_ACTION_CONFIRM_FRAMES`).
2. `test_priming_does_not_change_the_release_edge` — count frames to
   `PINCH_RELEASE` primed and unprimed; assert they are equal.
3. `test_priming_can_be_disabled_by_config` — monkeypatch
   `config.PINCH_PRIMING_ENABLED = False`, assert the primed count matches
   the unprimed one.
4. `test_unarmed_safety_still_holds_when_primed` — a hand that appears
   already pinched must still produce no `PINCH_START` while primed. This is
   the important safety regression: priming must not defeat the
   ready-pinch guard.
5. `test_fist_still_blocks_arming_when_primed`.
6. `test_engine_primes_hands_added_after_the_flag_was_set` — call
   `set_primed(True)` on an engine with no hands, then feed a hand, and
   assert the new tracker is primed.
7. `test_pending_within_window_expires` (in the click tracker tests) — as
   described in step 2.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol-replay ~/holo_after_T09.jsonl --double-click-report
```

Compare the `pinch cycle timing` percentiles with the previous report and
state the improvement in milliseconds.

## DONE WHEN

- [ ] Priming shortens only the arming edge, only while the window is open
- [ ] The ready-pinch guard and the FIST block still hold while primed
- [ ] `gestures/` still contains no clock call — verify with
      `grep -n "time\." src/holocontrol/gestures/*.py`
- [ ] Seven tests pass, full suite passes

## FORBIDDEN

- Do not lower `PINCH_ACTION_CONFIRM_FRAMES` itself.
- Do not shorten the release confirmation.
- Do not read the clock inside `gestures/` or `cursor/`.

## Commit

```bash
git add -A
git commit -m "feat: prime the pinch detector briefly after a clean click

A pinch needs six frames to arm, so two cycles rarely fit inside the
double-click window. For the duration of that window after a clean click,
and only then, the arming confirmation drops to two frames. The release
edge, the ready-pinch guard and the FIST block are unchanged, so the
conservative behaviour still applies to every pinch that is not an expected
follow-up."
```

## User checklist (kamera testi — bu adımı sen yap)

1. 20 kez çift pinch: kaçı açıldı? Hedef en az 18/20.
2. **Yanlış tık testi:** 5 dakika boyunca elini kameranın önünde normal
   şekilde gezdir, hiç pinch yapma. Panelde `DOWN/UP` sayacı artıyor mu?
   Artıyorsa priming'i `PINCH_PRIMING_ENABLED = False` yapıp bildir.
3. Tek tık gecikmesi arttı mı azaldı mı, hissini not al.
