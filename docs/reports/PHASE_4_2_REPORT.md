# PHASE 4.2 — Real Mouse Button Semantics + Drag

Phase 4.2 replaces the click-on-release (atomic DOWN+UP on release) model with
**real mouse-button semantics**: PINCH_START = LEFT_DOWN, HOLD = held (cursor
keeps moving), PINCH_RELEASE = LEFT_UP.  The OS now interprets everything
natively — click, double-click, hold, and drag — with no special gestures.

---

## 1 — Why click-on-release was replaced

Real-camera feedback was decisive: waiting for `PINCH_RELEASE` before emitting
a click made every click feel late, and — more fundamentally — it does not
match real mouse behavior for fast clicks, double-clicks, holds, or drags.
Native semantics map pinches directly onto button state, so there is no
artificial delay and macOS decides click vs double-click vs drag on its own
timing/distance rules.

## 2 — New native mouse-button state model

`platform/button.py::ButtonController` (pure) tracks a single `ButtonState`
(`UP` / `DOWN` / `DISABLED`):

```
PINCH_START   -> LEFT_DOWN  (once)
PINCH_HOLD    -> nothing (button holds; cursor still moves)
PINCH_RELEASE -> LEFT_UP    (once)
```

Duplicates are impossible: repeated START while DOWN, repeated HOLD, and
repeated RELEASE all emit nothing.

## 3 — Quartz DOWN/UP implementation

`macos_cursor.py::MacOSLeftButtonOutput` exposes `left_down()` and `left_up()`,
each posting one `CGEventCreateMouseEvent` (`kCGEventLeftMouseDown`/`Up`,
`kCGMouseButtonLeft`) at the CURRENT cursor location (read at emission time).
No movement is injected by button events; movement continues via the existing
`CGWarpMouseCursorPosition` path in parallel.

## 4 — Double-click semantics and clickState findings

Two quick short pinches naturally emit `DOWN UP DOWN UP`.  Verified finding:
`CGEventCreateMouseEvent` defaults the `kCGMouseEventClickState` field to `1`.
HoloControl intentionally does **not** manage clickState — it posts plain
DOWN/UP sequences and lets macOS's own double-click detection (system
double-click interval) interpret two quick pinches.  No special gesture/action
is introduced.  (Documented follow-up if synthetic-event double-click ever
fails on the target machine: set clickState 1/2 per cycle — but that is not
done here.)

## 5 — Drag behavior

While the button is DOWN, the Phase 4.0 movement pipeline is unchanged, so a
pinch-and-move becomes a native drag and release drops.  The button controller
does not cancel or re-emit anything on movement; a drag may last arbitrarily
long (no 2 s timeout — see §6).

## 6 — Removal/simplification of Phase 4.1 candidate logic

`platform/click.py` was deleted.  `ClickCandidateController`, `CANDIDATE`,
`CANCELLED_MOVEMENT`, `CLICK_MAX_MOVEMENT_POINTS`, `CLICK_COOLDOWN`, and the
`WOULD_CLICK`-on-release behavior are gone.  Only the still-useful concepts
were preserved as `ButtonDebugLatch` (last-event display) and DOWN/UP/
emergency counters.  There is no click-vs-drag classification: npmovement
threshold, no duration gate, no cooldown.

## 7 — FIST arbitration

The Phase 3.2 `ACTIVE_PINCH > FIST_CLUTCH > NORMAL` arbitration is untouched.
A transient FIST during PINCH_HOLD still carries PINCH_HOLD, so the button
stays DOWN and the cursor is not FIST-frozen (tested).  Normal FIST clutch
resumes after PINCH_RELEASE.

## 8 — Outlier behavior during drag

A single rejected cursor-movement frame does not reach the button controller
(it keys only on the Action stream), so a drag is not dropped by one outlier
frame (tested).  Only real continuity/safety failures (below) force a release.

## 9 — Hand-loss / ownership-switch safety

If the hand is lost, or a **genuine** ownership switch occurs (the existing
continuity logic reports `OWNERSHIP_SWITCH`, not a transient label flip), or a
mapping error / output disable occurs while the button is DOWN, main.py emits
one best-effort `LEFT_UP` and forces the controller back to UP.  Transient
label flips (continuity matches) do NOT release.

## 10 — Emergency-release architecture

Every safety path that finds the button DOWN performs a single best-effort
`left_up()` then `force_up()`.  Conditions: hand loss, genuine ownership
switch, mapping guard, real-output disable, backend error, and shutdown.  No
retry storm; exactly one emergency UP.

## 11 — Shutdown cleanup

The vision loop's `finally` block releases the button if it is still DOWN
before tearing down the backend, covering `q`/`Esc`, Ctrl-C/KeyboardInterrupt,
and the fatal-exception path — no persistent OS button state after exit.

## 12 — CLI / dry-run

`--real-cursor` stays movement-only.  New `--real-left-button` enables the real
left button (requiring `--real-cursor` or its dry-run; rejected otherwise);
`--real-left-click` is kept as an alias.  Dry-run runs the button pipeline but
never posts CGEvent — recording `WOULD_DOWN` / `WOULD_UP` instead.

## 13 — Debug diagnostics

`--- BUTTON OUTPUT (LEFT) ---` panel shows: `STATE` (UP/DOWN), `LAST EVENT`
(LEFT_DOWN/LEFT_UP/WOULD_DOWN/WOULD_UP/EMERGENCY_UP), `DOWN AGE` (ms),
`DRAG DIST` (pt), `DOWN/UP` counts, `EMERG UP` count.

## 14 — New/updated tests

`tests/test_phase4_1.py` (35 click-candidate tests) was replaced by
`tests/test_phase4_2.py` (22 tests): button-state down/up and duplicate
prevention, short/0.8 s/3 s pinch-hold durability, drag (movement while down,
release after movement, no movement cancel), double-click sequence, no-cooldown
second cycle, transient-FIST-keeps-down, outlier-keeps-down, force_up/disable,
debug latch counts, and macOS backend surface (down/up only, no
right/scroll/keyboard constants).

## 15 — Total tests

**523 passed** (`uv run pytest tests/`).

## 16 — Performance

`ButtonController.on_action` ≈ **0.33 µs/frame** (300k frames).  Button events
post only on state edges (START/RELEASE), so steady-state cost is negligible.
Movement core unchanged (~19.4 µs/frame).

## 17 — Security audit

Allowed: cursor movement (`CGWarpMouseCursorPosition`), left mouse down/up
(`kCGEventLeftMouseDown/Up`).  Source scan of `platform/` confirms no
right-mouse, scroll, keyboard, global hotkey, network, telemetry, frame
recording, persistence, or credentials.  `pyautogui` unused;
`mediapipe==0.10.21` unchanged.  Real cursor is never moved/clicked during
tests.

## 18 — Real-camera test procedure

Run `--real-cursor --real-left-button` against low-risk targets, then a real
draggable surface:

1. short pinch → single click
2. two quick pinches → double-click (Finder opens item)
3. pinch and hold → button held (no accidental release)
4. pinch + move → drag
5. release → drop
6. long drag > 2 s still works (no auto-drop)
7. transient FIST during drag does not drop
8. hand loss during drag → immediate release (no stuck button)
9. exit (q/Esc/Ctrl-C) during an active pinch → button released
10. confirm no stuck mouse state afterwards

---

**STOP.**  Phase 4.3 (scroll) / 4.4 (right-click) / system gestures were NOT
started.  Nothing committed, nothing pushed.  Awaiting real-camera validation.