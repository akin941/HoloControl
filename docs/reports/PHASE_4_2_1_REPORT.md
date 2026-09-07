# PHASE 4.2.1 — True macOS DRAG Event Output + Double-Click Validation

API-semantics review found that Phase 4.0's movement primitive
(`CGWarpMouseCursorPosition`) "moves the mouse cursor **without generating
events**", so a LEFT_DOWN + warp-movement + LEFT_UP sequence would NOT reliably
deliver a native drag to target applications.  This phase routes button-down
movement through `kCGEventLeftMouseDragged`.

---

## 1 — Did Phase 4.2 previously use CGWarp during DOWN?

Yes.  `MacOSCursorOutput.move_by()` unconditionally called
`CGWarpMouseCursorPosition`, and `main.py` invoked it identically whether the
button was up or down.  No `kCGEventLeftMouseDragged` event was ever posted.

## 2 — Why CGWarp is insufficient for native drag

`CGWarpMouseCursorPosition` repositions the pointer **without generating an
event**, so applications that observe mouse events (Finder drag, window-title
drag, text selection) see LEFT_DOWN then LEFT_UP with no intervening
mouse-moved/dragged events — i.e. a click, not a drag.  Proper dragging
requires posting `kCGEventLeftMouseDragged` at each intermediate position.

## 3 — New LEFT_DRAGGED output architecture

`MacOSCursorOutput.move_by(dx, dy, *, dragged=False)` now branches:

* `dragged=False` (button UP) → `CGWarpMouseCursorPosition` (unchanged
  Phase 4.0 warp, no generated event — fine for plain motion).
* `dragged=True` (button DOWN) → `CGEventCreateMouseEvent(source,
  kCGEventLeftMouseDragged, target, kCGMouseButtonLeft)` + `CGEventPost`.

`main.py` passes `dragged=button_controller.is_down`, so the button state is the
single, explicit driver of the movement event type (no hidden global state).
The target is computed by the SAME current-position + delta clamp already used
for the warp path — no second coordinate mapping.

## 4 — Exact event sequence for a click

Button UP, cursor stationary → no movement events.  Short pinch:

```
PINCH_START   -> LEFT_DOWN   (at P0)
PINCH_RELEASE -> LEFT_UP     (at P0)
```

No `LEFT_DRAGGED` because there was no meaningful movement.

## 5 — Exact event sequence for a drag

```
PINCH_START          -> LEFT_DOWN            (at P0)
PINCH_HOLD + move    -> LEFT_DRAGGED at P1   (kCGEventLeftMouseDragged)
PINCH_HOLD + move    -> LEFT_DRAGGED at P2
...
PINCH_RELEASE        -> LEFT_UP              (at final position)
```

Recognizable by Finder / window controls / text selection as a native
left-button drag.

## 6 — Coordinate reuse

The drag events use the identical `delta_norm -> delta_points -> current real
position -> target_points` pipeline and the Phase 4.0.1 global logical-point
(top-left, y-down) space.  No independent mapping was introduced.

## 7 — Accessibility / TCC

`CGWarpMouseCursorPosition` needs no Accessibility; `CGEventPost` (LEFT_DOWN /
LEFT_DRAGGED / LEFT_UP) may require it.  The existing minimum-permission
handling applies: if drag/button posting fails, the backend disables and
movement-only (warp) can continue; there is no crash and no stuck DOWN.

## 8 — Emergency-UP safety

Unchanged and now drag-aware: hand loss, genuine ownership switch, mapping
error, output disable, backend error, and shutdown all force a single
best-effort `LEFT_UP` + `force_up()`.  A single movement outlier while DOWN
posts no drag event but keeps the button DOWN (a drag is not dropped by one
rejected frame).

## 9 — Double-click clickState findings

Verified at the API level: `kCGMouseEventClickState` exists (1 single /
2 double / 3 triple), and `CGEventCreateMouseEvent` defaults it to **1**.
Whether two synthetic `clickState=1` DOWN/UP cycles are promoted to a native
double-click by target applications is a real-UI behavior that cannot be
confirmed in this environment without moving/clicking the real cursor.

## 10 — Was explicit clickState tracking required?

**No — deferred.**  Per the "don't overengineer before test" rule, HoloControl
keeps the plain DOWN/UP sequences (no per-cycle clickState bookkeeping).  If
real-camera testing shows synthetic double-clicks are NOT registered natively,
the documented follow-up is a small click-sequence tracker that sets
`clickState=2` on the second DOWN/UP cycle (same button, within the system
double-click interval / distance) — no new gesture.  Drag is independent of
this and does not set clickState.

## 11 — Dry-run / debug changes

Dry-run still posts zero CGEvent.  Movement diagnostics now append
`DRAG=YES/no` per frame; the `BUTTON OUTPUT` panel adds a `DRAG EVENTS` count
(so `PINCH HOLD + movement` visibly increments it during real-camera testing).

## 12 — New/updated tests

`tests/test_phase4_2_1.py` (9 tests): movement-up vs movement-down routing
through the dry-run proxy (warp vs drag), drag target coordinate equality,
zero-delta no event, drag clamp to bounds, negative drag delta preserved,
button dry-run DOWN/UP, and source-level assertions that the backend uses
`kCGEventLeftMouseDragged` and never references right-mouse/scroll/keyboard
drag constants.  All OS surfaces are dry-run/source-checked; pytest never
moves/click/drag the real cursor.

## 13 — 536 → 523 test-count explanation

536 (Phase 4.1.1) → 523 (Phase 4.2) reflects the **intentional removal** of the
obsolete click-on-release candidate tests (`ClickCandidateController`,
`CANDIDATE`, `CANCELLED_MOVEMENT`, cooldown, stale-timeout, WOULD_CLICK
latch — 35 tests in `tests/test_phase4_1.py`) replaced by 22 button-semantics
tests in `tests/test_phase4_2.py`.  Phase 4.2.1 adds 9 more → **532**.  No
unrelated regression occurred (all prior suites remain green).

## 14 — Final total tests

**532 passed** (`uv run pytest tests/`).

## 15 — Performance

Button-state check is a single boolean; movement posting adds one
`CGEventCreateMouseEvent`+`CGEventPost` only on button-down frames.  Movement
core unchanged (~19.4 µs/frame); button controller ~0.33 µs/frame.

## 16 — Security audit

Allowed: cursor movement (`CGWarpMouseCursorPosition`),
`kCGEventLeftMouseDown`, `kCGEventLeftMouseUp`, `kCGEventLeftMouseDragged`.
Forbidden (verified absent from `platform/`): right-mouse, scroll, keyboard,
Spaces/Mission Control, global hooks, network, telemetry, frame recording,
persistence, credentials.  `mediapipe==0.10.21` unchanged; `pyautogui` unused.

## 17 — Exact real-camera test procedure

Run `--real-cursor --real-left-button`:

1. short pinch (no move) → single click, no drag events.
2. pinch + move a window title bar → window drags natively (LEFT_DRAGGED
   events increment in the panel).
3. pinch + move over text → native text selection drag.
4. release → drop; no stuck button.
5. long drag > 2 s continues to work.
6. two quick pinches → verify double-click (open in Finder); if NOT recognized
   natively, report back so the clickState=2 follow-up (§10) is warranted.
7. transient FIST during a drag does not drop; single outlier frame does not
   drop; hand loss releases immediately.

---

**STOP.**  Phase 4.3 (scroll) was NOT started.  Nothing committed, nothing
pushed.  Awaiting real-camera validation.