# Phase 4.0 — Real macOS Cursor MOVEMENT ONLY

Phase 3's verified virtual relative cursor pipeline is connected to the real
macOS cursor.  Movement only: **no click, right-click, mouse-down/up, drag,
scroll, or keyboard injection** of any kind.

---

## 1 — macOS output architecture

A new `src/holocontrol/platform/` layer sits between the Phase 3 cursor core
(unchanged, platform-independent) and the OS:

```
CursorController (Phase 3, unchanged)
        │  CursorSnapshot (movement_state, cursor_dx, cursor_dy)
        ▼
RealCursorDriver  (base.py)  ── arming / baseline / per-frame emission gate
        │  RealCursorFrame(emit, delta_points)
        ▼
ScreenMapper      (base.py)  ── normalized delta -> logical screen delta
        ▼
CursorOutput      (Protocol) ── move_by(dx, dy)  [movement only]
        ▼
MacOSCursorOutput (macos_cursor.py) ── Quartz CGWarpMouseCursorPosition
```

The cursor core (`cursor/`) is untouched; the platform layer only *decides and
scales*, and the sole OS-touching class is `MacOSCursorOutput`.

## 2 — Quartz / CoreGraphics API choice

`CGWarpMouseCursorPosition(CGPoint)` is used to apply each delta: it warps the
cursor to the clamped absolute position in a single call, with no button
state.  `CGEventGetLocation(None)` reads the current position.  Movement is
the actual mouse-motion path macOS clips to the display edges automatically.

Alternatives (mouse-button `CGEvent` move types, `CGEventPost` Moved events)
were deliberately avoided: they can carry click state and require an event
source; warping is the minimal movement-only primitive.

## 3 — Dependency changes

Added a single dependency: **`pyobjc-framework-quartz==11.1`** (transitively
`pyobjc-core==12.2.2`, `pyobjc-framework-cocoa==12.2.2`) — Apple's own
Python↔CoreFoundation/Quartz bridge.  This is the canonical, non-`pyautogui`
way to move the macOS cursor.

Why it is needed: macOS has no stdlib cursor API; System Python ships no
Quartz binding.  `pyautogui` is explicitly excluded (heavy, cross-platform
click automation surface).  `uv.lock` was regenerated; `mediapipe==0.10.21`
unchanged.  Quartz/AppKit are imported lazily inside `macos_cursor.py`, so a
normal (virtual) session never loads them.

## 4 — Accessibility / TCC handling

- Accessibility is only touched on `--real-cursor`.  Normal/debug/virtual
  sessions never import Quartz nor request the permission.
- `create_output()` probes permission before constructing the backend.  When
  permission is absent it raises `MacOSPermissionError`; `main.py` catches it,
  prints a clear explanation, and **continues the session virtual-only** (the
  app does not crash).
- README documents the exact grant: **System Settings → Privacy & Security →
  Accessibility**, granted to the terminal/IDE app that launches Python.

## 5 — Screen coordinate model

CGEvent uses **logical points in global desktop space, origin at the top-left
of the primary display, y increasing downward.**  `MacOSCursorOutput` talks
exclusively in these logical points.  HoloControl's normalized deltas are
already y-down (matching OpenCV image space), so a positive `dy` moves the
cursor down with no sign flip.  Geometry is read at runtime from `NSScreen`
(never hardcoded).

## 6 — Retina handling

`NSScreen.frame()` returns logical points; `backingScaleFactor()` (2.0 on the
1512×982 target) is read but not used by the code — CoreGraphics performs the
logical→physical mapping internally.  The mapper operates in logical points,
so Retina is handled correctly and deterministically.

## 7 — Multi-monitor behavior

The desktop is treated as a **unified global coordinate space**: bounds are
the union of all `NSScreen` frames converted into CG (top-left, y-down) space.
The cursor clamps to that union; a hand movement is a *delta* applied
wherever the pointer currently is, so Phase 4.0 moves the pointer on whichever
display it currently resides without needing per-display logic.  (Decision
recorded: unified global desktop space, because relative movement is
display-agnostic.)

## 8 — Startup baseline / no-jump design

`RealCursorDriver` starts **UNARMED**.  A control hand must produce
`ARM_STABLE_FRAMES` (2) consecutive valid MOVING frames before the driver
enters **ARMED**; the arming frame itself emits nothing.  The first
`MacOSCursorOutput` read is the current real cursor position, which is the
baseline — the cursor never snaps on launch.  Hand-loss/re-entry returns to
UNARMED and re-baselines (existing Phase 3 rebaseline behavior is preserved).

## 9 — FIST / rebaseline integration

The Phase 3.2 arbitration is unchanged.  `movement_state == "FIST_CLUTCH"`
yields `emit=False`, so FIST freezes the real cursor (arm 4 / release 2
debounce preserved).  The release frame is a **REBASELINE** and emits nothing;
movement resumes with no jump.  Dead-zone / outlier / hand-loss frames likewise
emit nothing.

## 10 — PINCH produces zero click events (confirmed)

The backend exposes only `move_by` / `current_position_points` — there is no
click / down / up / drag / scroll method to call.  `PINCH_OVERRIDE` frames are
never emitted (they are a non-MOVING state).  A test asserts the interface has
no click surface and that a PINCH frame routes zero output delta.

## 11 — CLI safety / default mode

Default stays SAFE/VIRTUAL: launching with no flag moves no real cursor.
Real control requires the explicit `--real-cursor` flag; `--real-cursor-dry-run`
runs the full mapping/arming path but posts no CGEvent.  See README §"Phase
4.0".

## 12 — Failure handling

A `move_by` exception disables the driver (`OutputFailure.POST_FAILED`) and
latches it off — no retry storm, no crash loop; vision/debug keep running.
Exit (`q` / `Esc` / Ctrl-C) closes the backend (no persistent state).  The
backend `close()` is idempotent.

## 13 — New tests

`tests/test_phase4_0.py` (18 tests), all with a fake in-memory backend — the
real macOS cursor is never moved during a test run:

- **Mapping**: positive/negative/zero/non-finite deltas, bounds clamp, logical
  points (non-Retina) determinism, invalid-scale rejection.
- **Baseline/arming**: starts UNARMED; first hand frame no emit; arming after
  stable frames with a no-jump baseline; post-arm single relative emit.
- **Suppression**: DEAD_ZONE/FIST/OUTLIER/HAND_LOST/REBASELINE/STATIC/PINCH
  never emit; zero-delta MOVING does not spam events.
- **Safety**: disable latches off until reset; failure recorded; no backend
  call on suppression; interface has no click methods; pinch → zero delta;
  macOS backend imports and moves only.

## 14 — Total test result

**491 passed** (473 Phase 3.x + 18 new), `uv run pytest tests/`.

## 15 — Core latency

Cursor core ~**19.4 us/frame** (100k mixed move/pinch/FIST relative updates),
unchanged from Phase 3.2.1 — the platform layer adds nothing to the core.

## 16 — macOS output latency

`CGEventGetLocation` (position read) ~**0.31 us/call**; `CGWarpMouseCursorPosition`
is a single CoreGraphics call of the same order.  Output overhead is negligible
and per-frame event posting is bounded to at most one warp per valid MOVING
frame (zero for suppressed frames).  No vision FPS regression.

## 17 — Security audit

Diff over Phase 4.0 introduces only:

- `platform/base.py` — pure Python (no I/O).
- `platform/macos_cursor.py` — calls `CGWarpMouseCursorPosition`,
  `CGEventGetLocation`, `NSScreen` geometry; **no** click/mouse-button,
  keyboard, scroll, drag, or `CGEventPost` of user events anywhere.
- `Config` + `main.py` + `debug_view.py` — opt-in flag wiring and metrics.

Verified absent from the new code: click APIs (`kCGEventLeftMouseDown`, `…
Up`, `CGEventCreateMouseEvent` with buttons), keyboard APIs, scroll wheel,
network (`urllib`/`requests`/`socket`), telemetry, subprocess, credential/key
access, persistence/login-item/daemon install.  `mediapipe` pin unchanged.
`pyautogui` not used.

## 18 — Real-camera test procedure (user)

1. **Startup no jump** — run `--real-cursor`; cursor stays put on launch and
   for the first hand frames.
2. **Slow precision** — small deliberate hand moves map to small cursor moves.
3. **Fast flick** — a quick flick traverses more distance (velocity gain).
4. **Screen edges** — the cursor clamps at desktop bounds on every edge.
5. **FIST clutch** — FIST freezes the cursor after the 4-frame arm.
6. **FIST release no jump** — release debounces then resumes without a jump.
7. **Hand lost / re-entry no jump** — move hand out/in; no cursor jump.
8. **PINCH no click** — pinch start/hold/release never clicks anything.
9. **Exit disables output** — `q`/`Esc`/Ctrl-C stops cursor movement
   immediately; re-running without `--real-cursor` is fully virtual.

---

**NOT COMMITTED.**  Awaiting explicit approval before committing or pushing.
No Phase 4.1 (click/drag/scroll) will be started.