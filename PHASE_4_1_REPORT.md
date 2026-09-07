# PHASE 4.1 — Safe Real LEFT CLICK

Adds a real macOS **left click** driven by the already-calibrated
PINCH_START / PINCH_HOLD / PINCH_RELEASE action stream.  The Phase 4.0/4.0.1
real cursor movement path is unchanged.  No drag, scroll, right-click,
keyboard, Spaces, or Mission Control.

---

## 1 — Click architecture

A fourth platform component, `click.py`, is added alongside the existing
movement split:

```
GestureEngine (frozen)  ── Action (PINCH_START/HOLD/RELEASE)
        │
ClickCandidateController (platform/click.py, pure)
        │  ClickDecision(result=CLICK/WOULD_CLICK/CANCELLED/BLOCKED/...)
        ▼
LeftClickOutput (Protocol)  ── left_click()
        ▼
MacOSLeftClickOutput (macos_cursor.py)  ── CGEventCreateMouseEvent DOWN+UP
```

The click intent state machine is pure and unit-tested; the only OS-touching
code is `MacOSLeftClickOutput`.

## 2 — Why click-on-release

Click is NOT emitted on PINCH_START.  Instead a START begins a *candidate* that
resolves on RELEASE.  This is deliberate so Phase 4.2 drag can reuse the same
interaction: a short/stable/low-movement pinch → CLICK; a long hold or
meaningful movement → (currently) CANCELLED, and that same second path becomes
drag later.  Emitting DOWN+UP immediately on START would make a future drag
click before it begins.

## 3 — Click candidate state machine

States: `IDLE`, `CANDIDATE`, `COOLDOWN`.

- `NONE` → IDLE
- `PINCH_START` → CANDIDATE (record `start_time`, `start_pos`; no click)
- `PINCH_HOLD` → remain CANDIDATE, re-validate duration/movement/continuity
- `PINCH_RELEASE` → if still valid: emit exactly one click; else no click
- repeated HOLD never clicks; the candidate is consumed on the first RELEASE,
  so repeated RELEASE never double-clicks
- monotonic time only (never wall clock)

Safety cancel transitions set the candidate to IDLE (with a cancel reason) so
a subsequent RELEASE produces nothing.

## 4 — Exact max-duration threshold

`CURSOR_CLICK_MAX_HOLD_SECONDS = 0.4`.  Rationale: comfortably above a normal
deliberate tap (~0.1–0.2 s) and below a meaningful hold, so short taps click
and intentional holds do not.  Exceeding it sets `CANCELLED_LONG_HOLD`.

## 5 — Exact movement threshold

`CURSOR_CLICK_MAX_MOVEMENT_POINTS = 15.0` logical points.  Measured in the SAME
Quartz logical points the real-output layer already standardizes (never
normalized camera coordinates, never Retina physical pixels).  Real clicks
have only sub-point jitter; 15 pts rejects any meaningful movement while
allowing normal tap tremor.  Exceeding it sets `CANCELLED_MOVEMENT`.

## 6 — Exact cooldown

`CURSOR_CLICK_COOLDOWN_SECONDS = 0.2`.  Secondary safety guard against
duplicated action transitions / noisy re-entry; small enough not to frustrate
deliberate repeated clicking (pinch arming already requires a physical
release/FAR transition).

## 7 — Cancellation conditions

A pending candidate cancels on: hand loss, control-hand ownership switch,
outlier, rebaseline, mapping error, output disable, and (implicitly) shutdown
via `disable()`.  FIST clutch does not get special click cancellation — the
existing `ACTIVE_PINCH > FIST_CLUTCH > NORMAL` arbitration is untouched.

## 8 — Quartz APIs used

`CGEventCreateMouseEvent(source, kCGEventLeftMouseDown, point,
kCGMouseButtonLeft)` and the mirrored `kCGEventLeftMouseUp`, posted via
`CGEventPost(kCGHIDEventTap, event)`, both at the CURRENT cursor location
(read immediately before via `CGEventGetLocation(CGEventCreate(None))`).
No movement is injected as part of clicking.

## 9 — Accessibility / TCC findings

Movement (`CGWarpMouseCursorPosition`) works without Accessibility.  Click
posting via `CGEventPost` to the HID tap may require it.  The code does not
assume; if a click cannot be posted, the backend latches `disabled` and
movement continues unaffected.  README documents the grant path
(System Settings → Privacy & Security → Accessibility) for the terminal/IDE
app launching Python.

## 10 — DOWN/UP failure safety

`left_click()` creates both DOWN and UP events, posts DOWN then UP within the
same call, so the button is never held across frames.  If an exception occurs
after DOWN but before UP, a single best-effort emergency UP is attempted, then
the backend is disabled (`no retry storm`, never a stuck button).

## 11 — CLI opt-in design

- `--real-cursor` → movement only (unchanged).
- `--real-cursor --real-left-click` → movement + left click.
- default → zero OS input.
- `--real-left-click` without `--real-cursor`/`--real-cursor-dry-run` is
  rejected with a clear CLI error (exit code 2).

## 12 — Dry-run behavior

`--real-cursor-dry-run` produces zero OS events for both movement and click.
The click candidate logic still runs and surfaces `WOULD_CLICK`, but no
`CGEventPost` is ever called (a `_DryRunClickOutput` replaces the real backend).

## 13 — Debug diagnostics

Under `--cursor-debug`, a compact `--- CLICK OUTPUT ---` panel shows:
`STATE` (IDLE/CANDIDATE/COOLDOWN), `AGE` (ms), `MOVE` (pt), `RESULT`
(NONE/CLICKED/WOULD_CLICK/CANCELLED_*/BLOCKED/ERROR), `COUNT`.

## 14 — New tests

`tests/test_phase4_1.py` (25 tests) — all with a fake click backend; the real
macOS cursor is never moved and no OS click is ever posted during tests:

- state: START→CANDIDATE, HOLD stays, valid RELEASE→one click, repeated HOLD
  zero clicks, repeated RELEASE no duplicate, NONE no click
- duration: short→click, exact threshold deterministic, over→cancel, release
  after cancel→zero
- movement: below→click, above→cancel, boundary deterministic, return-near-
  start does not resurrect
- safety: hand loss / hand switch / outlier cancel, disabled→BLOCKED
- cooldown: immediate second blocked, allowed after cooldown, two separate
  pinches = two clicks
- platform surface: minimal interface, no right/scroll/keyboard/drag methods;
  `MacOSLeftClickOutput` source contains no right-mouse/scroll/keyboard consts

## 15 — Total tests

**526 passed** (501 + 25), `uv run pytest tests/`.

## 16 — Performance impact

`ClickCandidateController.update` ≈ **0.36 us/frame** (200k frames).  Click
posting is a single back-to-back DOWN+UP pair only on a valid release, so it
adds no per-frame cost.  Movement core remains ~19.4 us/frame.

## 17 — Security audit

Allowed: left mouse down + left mouse up (via `CGEventCreateMouseEvent` /
`CGEventPost` at the current position).  Source scan of `platform/` confirms
no `kCGEventRightMouse`, `kCGEventScrollWheel`, `kCGEventOtherMouse`,
keyboard events, global hotkeys, network, telemetry, subprocess, or
`pyautogui`.  `mediapipe==0.10.21` unchanged.  Real mouse is never moved nor
clicked during the test suite.

## 18 — Real-camera test procedure

1. run `--real-cursor --real-left-click`; confirm movement is unchanged.
2. pinch but do NOT release → no click (candidate pending).
3. short pinch + release → exactly one click.
4. hold pinch → release produces no click.
5. pinch then move significantly → release produces no click.
6. lose the hand mid-pinch → no click.
7. repeated normal pinches → one click each (no accidental double).
8. FIST behavior unchanged.
9. exit (`q`/`Esc`/Ctrl-C) leaves no pressed-button state; re-run virtual is
   fully inert.

## 19 — Preparation for Phase 4.2 (drag)

The click-on-release machine already distinguishes a "clean short pinch"
(→ CLICK in 4.1) from a "long/moving pinch" (→ CANCELLED today).  Phase 4.2
will route the latter path into a drag intent (`mouseDown` held across frames
only for that path), reusing the same START/HOLD/RELEASE candidate framework
and the same `start_pos`/movement thresholds — no retrofit of the gesture
layer.

---

**STOP.**  Phase 4.2 was NOT started.  Nothing committed, nothing pushed.
Awaiting explicit approval.