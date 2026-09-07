# TASK T02 — Fix the hidden NameError in the debug overlay

## Goal

The `PINCH ACT` line in the cursor debug panel always shows `-` because the
code raises `NameError` on every frame and a bare `except Exception` hides it.
Fix it properly and add a regression test.

## The bug

Open `src/holocontrol/vision/debug_view.py` and find the method
`_draw_cursor_metrics`. Near the end of it there is this block:

```python
            ncl = ""
            try:
                control = cursor.control_hand
                if control in readings:
                    ncl = readings[control].action.value or "NONE"
            except Exception:
                ncl = "-"
            lines.append(f"PINCH ACT   {ncl}   (NO CLICK)")
```

`readings` is **not a parameter of `_draw_cursor_metrics`**. Python raises
`NameError` at `if control in readings`, the bare `except Exception` swallows
it, and the panel permanently shows `-`. Quote the exact line numbers you find
before changing anything.

## The fix

`_draw_cursor_metrics` is called from `_draw_cursor`, which **does** have
`readings`. Pass the value down instead of catching the error.

### Step 1 — add the parameter

In `_draw_cursor_metrics`, add a keyword-only parameter after the existing
ones:

```python
        readings: dict[str, GestureReading] | None = None,
```

Keep the default `None` so existing tests that call the method directly keep
working.

### Step 2 — replace the broken block

Replace the whole `ncl = ""` / `try` / `except` block above with:

```python
            action_label = "-"
            control = cursor.control_hand
            if readings and control is not None:
                reading = readings.get(control)
                if reading is not None:
                    action_label = reading.action.value
            lines.append(f"PINCH ACT   {action_label}")
```

Note two deliberate changes: there is no `try`/`except` any more, and the
misleading `(NO CLICK)` suffix is removed because the app can now click.

### Step 3 — pass it from the caller

In `_draw_cursor`, find the call to `self._draw_cursor_metrics(...)`. It
already uses keyword arguments. Add one more:

```python
                readings=readings,
```

`_draw_cursor` already receives `readings` as a parameter — verify this by
quoting its signature before you edit.

### Step 4 — check for the same mistake elsewhere

Run:

```bash
grep -n "except Exception" src/holocontrol/vision/debug_view.py
```

For each hit, report the line and say in one sentence what error it is
hiding. Do not change them in this task; just report.

## Tests

Add to `tests/test_debug_view.py`:

```python
def test_pinch_act_line_shows_control_hand_action():
    """The PINCH ACT overlay line must show the real action, not '-'."""
```

The test must:

1. Build a frame with `numpy.zeros((480, 640, 3), dtype=numpy.uint8)`.
2. Build one right hand with `tests/hand_factory.py` (copy the pattern from
   an existing test in this file).
3. Build a `readings` dict `{"RIGHT": GestureReading(...)}` whose `action` is
   `Action.PINCH_HOLD`.
4. Build a `CursorSnapshot` with `active=True`, `control_hand="RIGHT"` and a
   `position`.
5. Call `DebugView().draw(...)` with `cursor_debug=True`.
6. Assert the call does not raise.

Then add a second, sharper test that proves the value reaches the panel
without rendering text:

```python
def test_draw_cursor_metrics_receives_readings():
    """_draw_cursor_metrics must be given readings, not rely on a global."""
```

Use `inspect.signature(DebugView._draw_cursor_metrics)` and assert
`"readings" in signature.parameters`.

## Verify

```bash
uv run pytest tests/test_debug_view.py -q
uv run pytest -q
```

Both must pass. Paste the last line of each.

## DONE WHEN

- [ ] `_draw_cursor_metrics` takes `readings` and no longer has that `try`/`except`
- [ ] `_draw_cursor` passes `readings=readings`
- [ ] Two new tests pass
- [ ] The full suite still passes
- [ ] You reported every other `except Exception` in the file

## Commit

```bash
git add -A
git commit -m "fix: PINCH ACT overlay line raised a hidden NameError

_draw_cursor_metrics read an undefined 'readings' name and a bare
except Exception swallowed the NameError, so the panel always showed '-'.
The value is now passed explicitly from _draw_cursor and the broad except
is gone, so a future mistake here fails loudly."
```
