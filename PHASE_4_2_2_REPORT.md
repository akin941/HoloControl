# PHASE 4.2.2 — Debug Metrics Type Contract Hotfix

Runtime crash on the first debug frame:
`ValueError: Unknown format code 'f' for object of type 'str'` at
`debug_view.py` `DRAG DIST` line.  Narrow debug/type-contract fix only; no
Phase 4.2.1 behavior changed.

## 1 — Exact root cause

`DebugView.draw()` forwarded the button debug fields to `_draw_cursor()`
**positionally in the wrong order**.  `draw` passed
`(…, button_down_age_ms, button_drag_dist, button_last_event, …)` but
`_draw_cursor` declared `(…, button_last_event, button_down_age_ms,
button_drag_dist, …)`.  The three swapped fields shifted a string
(`"NONE"` / `"UP"`) into the numeric `button_drag_dist` slot, so the renderer's
`f"{button_drag_dist:.1f}"` received a `str` and raised `ValueError`.

## 2 — Where the string came from

No core/controller layer produced a string.  `main.py` correctly assigned
`button_drag_dist = button_frame.drag_dist_points` (a `float` from
`ButtonController`).  The string was manufactured only by the **arg-order
mismatch inside `DebugView.draw`**, which mis-routed `button_last_event`
(`"NONE"`) into `button_drag_dist`.  This is why a blind `float(...)` cast
would have only hidden the symptom.

## 3 — Canonical type fix

Changed the single `draw → _draw_cursor` forward call from positional to
explicit keyword arguments, so each field is bound by name (order-independent)
and every numeric field keeps its canonical type:

* `button_drag_dist` → `float` (macOS logical points, formatted only at render
  time as `f"{...:.1f} pt"`),
* `button_down_age_ms` → `float`,
* `button_down_count` / `button_up_count` / `button_emergency_count` /
  `drag_event_count` → `int`,
* `button_state` / `button_last_event` → `str`.

## 4 — Other button debug fields check

Reviewed all Phase 4.2/4.2.1 button fields and their forward chain.  The
`_draw_cursor → _draw_cursor_metrics` call was already keyworded and carries no
other positional mismatch.  `button_down_age_ms`, counts, and `drag_event_count`
are already numeric at source; defaults are `0.0`/`0` (no string placeholders).
No other format regression found.

## 5 — New tests

`tests/test_phase4_2_2.py` (4 tests): `drag_dist_points` is a real `float`
(from the controller), first-frame render (UP / no drag / 0.0 / counts 0) does
not raise, a `12.345` float renders without error, and a canonical-type
assertion on `ButtonDecision` numerics (guards against a string ever reaching
the float formatter).

## 6 — Total tests

**536 passed** (532 + 4), `uv run pytest tests/`.  Import smoke test OK.

## 7 — Working tree

Uncommitted (as required) — Phase 4.2 / 4.2.1 / 4.2.2 changes are intentionally
left uncommitted and not pushed; no bare `float()` cast was introduced and no
Phase 4.2.1 OS-input behavior was modified.

---

**STOP.**  Phase 4.3 not started; nothing committed or pushed.