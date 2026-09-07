# Phase 4.0.1 — Real Cursor Coordinate / Relative Output Fix

The Phase 4.0 real-camera test failed: the virtual cursor in the debug window
tracked correctly, but the real macOS cursor snapped to the top-left corner and
jittered there.  This phase traced the output bridge and fixed the defect.

Command that exposed the bug:

```
uv run holocontrol --cursor-debug --real-cursor --pinch-profile pinch_profile_mp01021.json
```

---

## 1 — Exact root cause

`MacOSCursorOutput.current_position_points()` called
`CGEventGetLocation(None)`, which **always returns `(0.0, 0.0)`**.  The
correct call is `CGEventGetLocation(CGEventCreate(None))`.

Because the read was `(0,0)`, every `move_by` computed
`target = (0,0) + mapped_delta_points` and warped to a tiny coordinate near
the top-left, producing the observed snap + jitter.  The cursor-core output
(normalized deltas) was correct the whole time — only the position read fed
`(0,0)` into the relative->absolute bridge.  Verified at runtime:

```
CGEventGetLocation(None)                     -> (0.0, 0.0)      # bug
CGEventGetLocation(CGEventCreate(None))      -> (1426.5, 145.3)  # fix
```

## 2 — `CGWarpMouseCursorPosition` expected semantics

It expects an **ABSOLUTE global screen position** in CGEvent coordinate space
(logical points, origin top-left of the primary display, y increasing
downward).  It is a warp-to-point primitive with no button state.

Additional finding: `CGWarpMouseCursorPosition` **does not require Accessibility
permission** (a self-warp succeeded on an unprivileged run), so movement-only
output needs no TCC grant.

## 3 — What coordinate/delta was being sent by the bug

Not a wrong value from the pipeline — the mapper produced correct logical-point
deltas; the bug was that the *position source* read `(0,0)`, so the final
absolute warp target resolved to approximately `(0+dx, 0+dy)` rather than
`(current.x+dx, current.y+dy)`.  Net effect: a valid relative delta was added
to a broken `(0,0)` base.

## 4 — New relative -> absolute pipeline

```
current_real_position = CGEventGetLocation(CGEventCreate(None))   # fixed read
cursor_delta_norm     = Phase 3 relative cursor (cursor_dx, cursor_dy)
delta_screen_points   = cursor_delta_norm * points_per_unit       # ScreenMapper
target_absolute       = current_real_position + delta_screen_points
CGWarpMouseCursorPosition(clamp(target_absolute, desktop_bounds))
```

The relative delta is **never** used as an absolute warp coordinate.

## 5 — ScreenMapper semantic changes

`ScreenMapper.delta_to_points` maps a sign-preserving normalized delta to a
logical-point delta (pure linear scale, no clamp).  Variable names now state
their semantics: `delta_norm_x/y` -> `delta_points_x/y` -> `target_global_x/y`
(`RealCursorFrame.delta_norm`, `.delta_points`, `.target_points`,
`.position_points`, `.bounds_points`).

## 6 — Delta clamp vs position clamp

Separated explicitly: the **relative delta is never clamped** (negative and
>1 magnitudes are preserved through the mapper).  Only the **final absolute
target** is clamped to the desktop bounds.  Regression-tested both ways.

## 7 — Y-axis behavior

Both the debug/OpenCV image space and the CG cursor space are already
**y-down**, so no inversion is applied anywhere — a positive `dy` moves the
cursor down in both.  The `position/delta` direction is verified: hand right →
cursor right, down → down, and negative deltas are preserved (never zeroed).

## 8 — Retina coordinate behavior

`NSScreen.frame()` returns logical points (target machine: 1512×982 at
backingScaleFactor 2.0).  The backend talks exclusively in logical points;
`CGWarpMouseCursorPosition` and `CGEventGetLocation` both use the same logical
space, so Retina never requires a pixel conversion.  `read_screen_geometry`
now read the real desktop as `0,0 → 1512×982` correctly.

## 9 — Screen / global desktop handling

`read_screen_geometry` converts each `NSScreen.frame()` (bottom-up NS space)
into CG (top-left, y-down) space via `cg_y_top = primary_height - (oy + h)`
and unions all screens into one global desktop space; the cursor clamps to that
union.  Multi-monitor behavior is deterministic (relative delta applied to the
display the pointer is on).

## 10 — Startup baseline

Unchanged and re-verified: `RealCursorDriver` starts UNARMED; the first few
valid MOVING frames establish a baseline (no warp, no jump); the current real
position is the source of truth.  No normalized absolute position is ever
snapped onto the real cursor.

## 11 — Actual-cursor-as-source-of-truth

Each emission reads `CGEventGetLocation(CGEventCreate(None))` immediately
before warping, so external trackpad/mouse movement is respected — the next
HoloControl delta applies on top of wherever the pointer actually is (no
drift, no snapping back).  Regression-tested with a simulated external nudge.

## 12 — Mapping safety guard

Added `CURSOR_REAL_MAX_DELTA_POINTS` (4000 logical points): if a single frame's
mapped delta magnitude exceeds it (a units/coordinate regression), the driver
enters `OutputFailure.MAPPING_ERROR` and disables real output instead of
warping wildly.  Normal flicks are far below this bound.

## 13 — Dry-run diagnostics

`--real-cursor-dry-run` now prints, per emitted movement frame, a compact line:

```
[dry-run] CURRENT=(756.0,491.0) NORM=(+0.0200,-0.0100) POINT=(+32.0,-16.0) \
          TARGET=(788.0,475.0) BOUNDS=(0.0, 0.0, 1512.0, 982.0)
```

No `CGWarpMouseCursorPosition` is ever called in dry-run (backend is an
in-memory recorder).

## 14 — New regression tests

10 new tests in `tests/test_phase4_0.py` (28 total):
positive delta moves right (never near-zero), negative delta not clamped to
zero, vertical y-down convention, zero-delta no event, first-hand-frame no
movement, successive deltas accumulate from actual current (external nudge),
final absolute target clamped to bounds, relative delta not clamped to [0,1],
mapping guard disables on implausible delta, output-state labels
(BASELINE/SUPPRESSED/MOVING/MAPPING_GUARD).

## 15 — Total test count

**501 passed** (`uv run pytest tests/`); 491 (Phase 4.0) + 10 new.

## 16 — Cursor / output latency

Nothing changed in the cursor core.  `CGEventGetLocation(CGEventCreate(None))`
≈ 0.31 us/call; warp is a single CoreGraphics call; at most one warp per valid
MOVING frame.  Core remains ~19.4 us/frame.

## 17 — Security verification

Movement-only surface unchanged: the backend exposes `move_by` /
`current_position_points` only.  Grep over `platform/` confirms no click,
right-click, mouse-down/up, scroll, drag, keyboard, network, telemetry,
subprocess, or `pyautogui` usage.  `mediapipe==0.10.21` unchanged.  The real
cursor is never moved during the test suite.

## 18 — Real-camera retest command / procedure

```
uv run holocontrol --cursor-debug --real-cursor \
  --pinch-profile pinch_profile_mp01021.json
```

(Optional: first validate the coordinate bridge without moving the cursor via
`--real-cursor-dry-run` and confirm target coordinates are relative offsets,
not near-zero.)

1. Cursor no longer jumps to top-left; it settles at its current position.
2. Slow precision movement tracks the hand direction 1:1 in direction.
3. Hand right → cursor right; left → left; down → down; up → up.
4. Fast flick traverses more distance (velocity gain), stays on-screen.
5. Cursor clamps at all four desktop edges.
6. FIST freezes the cursor (4-frame arm); release rebaselines with no jump.
7. Hand loss/re-entry: no jump.
8. PINCH produces zero clicks.
9. `q`/`Esc`/Ctrl-C stops movement immediately; re-running without
   `--real-cursor` is fully virtual.

---

**NOT COMMITTED.**  Awaiting explicit approval before committing or pushing.
No Phase 4.1 (click/drag/scroll) will be started.