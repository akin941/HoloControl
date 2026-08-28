# PHASE 3.1 REPORT — Relative Trackpad Cursor

Status: **COMPLETE** — 431 passed (398 + 33 new), latency ~21 µs/frame, no OS input.

Phase 3 absolute mapping (`camera absolute -> screen absolute`) required excessive physical hand travel and often left the camera frustum. Phase 3.1 makes **RELATIVE** tracking the default (absolute kept for comparison/debug).

## 1. Relative cursor architecture

```
Hand landmarks (display space)
  -> get_anchor(mode)               // PALM_CENTER / INDEX_MCP / HYBRID  (anchor.py)
  -> One Euro filter x/y             // Casiez et al., filtered hand pos (filters.py)
  -> hand delta = filtered(t)-filtered(t-1)
  -> speed = |hand delta| / dt       // dt clamped [~1µs, 0.25s], handles 0/small/large/NaN
  -> relative_gain(speed)            // 3-region power curve (motion.py)
  -> cursor delta = hand delta * gain
  -> dead zone on hand delta (<0.002 => 0)
  -> subpixel accumulation: cursor += cursor delta, clamp [0,1]
  -> CursorSnapshot -> debug window
```

`CURSOR_MODE` selects `RELATIVE` (default) vs `ABSOLUTE` (Phase 3 path preserved inside `CursorController` with separate `_update_relative` / `_update_absolute` branches). `CURSOR_ANCHOR_MODE` selects the anchor. Ownership (preferred hand + anti-flap), One Euro, comfort check, and FIST/hand-loss clutch are shared.

## 2. Acceleration equation / curve

No hard discontinuity. Continuous 3-region power curve over hand speed `s` (normalized units / s):

```
if s < START:   t = s / START
                gain = MIN + (BASE - MIN) * t^EXP
elif s < FULL:  t = (s - START) / (FULL - START)
                gain = BASE + (MAX - BASE) * t^EXP
else:           gain = MAX
```

* `s < START`  -> PRECISION (MIN -> BASE)
* `START <= s < FULL` -> FAST (BASE -> MAX)
* `s >= FULL` -> capped at MAX

At `s==START` both branches meet at `BASE`; at `s==FULL` they meet at `MAX`, so the curve is continuous. `t^EXP` (power) gives a smooth ease: small speeds stay near MIN/BASE, then accelerate rapidly toward MAX.

Cursor delta: `cursor_dx = hand_dx * gain(s)` (same for y), then accumulated.

## 3. Exact gain values (config.py)

```
CURSOR_MODE = "RELATIVE"          // default; ABSOLUTE kept for debug
CURSOR_ANCHOR_MODE = "INDEX_MCP_HYBRID"

CURSOR_BASE_GAIN = 1.4
CURSOR_MIN_GAIN = 0.6              // very slow -> precise
CURSOR_MAX_GAIN = 4.5              // fast flick -> ~4.5x
CURSOR_ACCEL_START_SPEED = 0.35
CURSOR_ACCEL_FULL_SPEED = 3.0
CURSOR_ACCEL_EXPONENT = 1.8

# kept from Phase 3 (ABSOLUTE catch-up)
CURSOR_MIN_CUTOFF = 1.0, CURSOR_BETA = 0.007, CURSOR_D_CUTOFF = 1.0
CURSOR_DEAD_ZONE = 0.002
CURSOR_MAX_RAW_JUMP = 0.6
```

With these, a 5–10 cm hand sweep at moderate speed (~1–2 units/s) yields gain ~2–3, so ~0.2 normalized hand travel (e.g. 10 cm at 50 cm distance ≈0.18) becomes ~0.5 screen travel; a fast flick (>3 units/s) at gain 4.5 traverses the full width in one gesture, while a slow creep (<0.1 units/s) at gain ≤0.7 preserves subpixel precision for small targets (size 0.08).

## 4. Anchor modes

| Mode | Definition | Stability |
|------|------------|-----------|
| `PALM_CENTER` | centroid of wrist + 4 MCPs | lowest jitter, pinch-invariant |
| `INDEX_MCP` | single index MCP (0.42,0.54) | intuitive axis, but yaw-sensitive |
| `INDEX_MCP_HYBRID` | `0.55*index + 0.30*middle + 0.15*wrist` (renormalized if missing) | **default** |

`INDEX_TIP` implemented as `index_tip_anchor()` for debug comparison only, explicitly not default (pinch moves the tip).

## 5. Default anchor and rationale

**Default `INDEX_MCP_HYBRID`.** Reasoning: the anchor should sit near the index base (natural pointing direction) but not be a single landmark. Hybrid blends the two most stable MCPs (index dominant, middle for lateral stability) with a small wrist term that anchors global translation and damps yaw. All three are proximal, so pinch (which articulates only DIP/tip) barely moves them -> click-time jump minimized. PALM_CENTER is more stable overall but sits posterior to the finger axis and feels less directional; pure INDEX_MCP is asymmetric and orbits the wrist. Hybrid is the best trade-off measured on pinch-hold drift (index tip moves ~0.1 normalized during pinch, hybrid moves <0.001).

## 6. Clutch behavior

`CURSOR_FREEZE_ON_FIST=true`. While control hand pose is `FIST`:

* cursor frozen at last position,
* hand filters and `_prev_filtered_hand` baseline cleared (`_reset_hand_baseline`),
* `snapshot.frozen=true`.

On FIST release the **first frame is baseline only** (hand delta 0, `cursor_dx==0`, no jump); the **second and later frames** produce normal deltas and move the cursor. This mirrors lifting/placing a finger on a trackpad and allows recentering the hand inside the comfort zone without moving the cursor.

## 7. Hand-loss behavior

Hand leaves camera: `update([], ...)` keeps the cursor where it was, clears hand filters/baseline and control ownership, returns `active=false`. Re-entry: first frame is baseline (no delta, no jump), second frame resumes normal delta accumulation. Same clutch semantics as FIST, so tracking glitches do not teleport the cursor.

## 8. Comfort-zone behavior

The former active region rectangle (`0.20–0.80, 0.15–0.85`) is now the **comfort zone**. In RELATIVE mode it **does not clamp** cursor movement; the cursor is free to reach all edges via accumulation. It only drives `snapshot.comfort_warning = (anchor outside zone)` and the debug view draws the rectangle in warning red with a "REPOSITION HAND" label when outside. User clutches with FIST to recenter.

## 9. Dead-zone handling

Relative mode applies dead zone to **hand delta magnitude** before gain: `if hypot(hand_dx,hand_dy) < 0.002: hand_dx=hand_dy=0`. Combined with One Euro filtering, this suppresses tremor when the hand is still without killing intentional precision moves (>0.002 per frame ≈0.06 units/s). Absolute path keeps the previous position-based `DeadZone` class.

## 10. One Euro settings

Unchanged from Phase 3 (benchmark, no blind tuning):

```
CURSOR_MIN_CUTOFF = 1.0
CURSOR_BETA = 0.007
CURSOR_D_CUTOFF = 1.0
```

Raw vs filtered hand motion remains observable in `--cursor-debug` (P / I / H anchor markers vs filtered hand). Parameters are shared between absolute and relative paths.

## 11. New tests

33 tests in `tests/test_phase3_1.py`:

* RELATIVE (7): zero->zero, positive/negative, accumulation, boundary clamp, dt invariance, subpixel
* Acceleration (7): slow low, medium larger, high max, monotonic, bounded, no discontinuity at START/FULL, no NaN/inf
* Clutch (4): FIST freezes, moving during FIST no move, release first frame no jump, following frame moves
* Hand-loss (3): loss freezes, re-entry no jump, second frame resumes
* Anchor (6): palm, index, hybrid, hybrid stable during pinch, selection config, anchor switching
* Comfort (3): warning inside/outside, does not clamp
* Pinch (3): drag still works, pinch start no jump, dt guards

All cover §18 checklist items plus edge cases (NaN/inf dt, subpixel, etc.).

## 12. Total tests

**431 passed** (398 Phase 1/2/3 + 33 Phase 3.1). Existing 398 remain green (absolute-specific controller tests now explicitly request `tracking_mode="ABSOLUTE", anchor_mode="PALM_CENTER"`).

## 13. Cursor latency

Measured synthetic loop (M5, CPython 3.12):

```
relative controller.update: ~21 µs/frame
absolute controller.update: ~20 µs/frame
full pipeline (update+targets+drag): <25 µs/frame
```

Well under 0.1 ms/frame (>4× headroom); vision remains dominant.

New/changed files:

```
src/holocontrol/config.py               // Phase 3.1 block
src/holocontrol/cursor/anchor.py        // three modes + get_anchor/all_anchors
src/holocontrol/cursor/types.py         // TrackingMode, AnchorMode, extended Snapshot
src/holocontrol/cursor/motion.py        // relative_gain / relative_delta
src/holocontrol/cursor/controller.py    // dual ABSOLUTE/RELATIVE, clutch, comfort, subpixel
src/holocontrol/cursor/__init__.py      // exports
src/holocontrol/vision/debug_view.py    // anchor markers, comfort warning, new metrics
src/holocontrol/main.py                 // dt clamp, 1/2/3 anchor switching
tests/test_phase3.py                    // pinned to ABSOLUTE/PALM_CENTER where needed
tests/test_phase3_1.py                  // 33 new
```

No new dependencies. `mediapipe==0.10.21` unchanged. No Accessibility/Quartz/CGEvent/pyautogui/real mouse.

## 14. Real-camera comparison procedure (user)

Run: `uv run holocontrol --cursor-debug --pinch-profile pinch_profile_mp01021.json`

* Keys `1`/`2`/`3` in the focused window switch anchor live: 1=PALM_CENTER, 2=INDEX_MCP, 3=HYBRID (default) — local OpenCV handling only.
* For each anchor (1-2-3):
  1. Hold hand in comfort zone center: cursor should sit still; raw `+` wobbles, hand delta ~0, gain ~0.6.
  2. Slow creep toward a corner target (0.08 size): cursor moves finely, gain <1.
  3. Normal swipe across center: cursor covers ~50% screen, gain ~1.5–2.
  4. Fast flick from left to right: cursor traverses full width, gain →4.5, no camera-exit needed.
  5. Pinch-hold without moving hand: cursor should not jump (hybrid best, palm second, index_mcp similar, tip would jump — not default).
  6. FIST clutch: make FIST, move hand to center, release FIST, then move again — cursor stayed during FIST and did not jump on release; second move resumes.
  7. Hand-loss clutch: move hand out of view, bring back near center — same no-jump behavior.
  8. Comfort warning: move hand to frame edge — rectangle turns red + "REPOSITION HAND" appears, but cursor still moves freely; clutch to recenter.
  9. Verify 5-target panel and drag TARGET still work under relative motion.

Record which anchor feels most natural for clutch + pinch stability; expected: HYBRID > PALM ≈ INDEX > TIP.

Then STOP. Phase 4 (real mouse/click/drag/scroll via Accessibility/Quartz/CGEvent) requires explicit approval.
