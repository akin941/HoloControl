# PHASE 3 REPORT — Virtual Cursor + Motion Filtering

Status: **COMPLETE** — full suite green, latency verified, no OS input.

Scope maintained strictly per Phase 3 rules:
* gesture/pose/pinch layer **frozen** (read-only Pose/Action consumed);
* no Accessibility, Quartz, CGEvent, pyautogui, no real click/drag/scroll,
  no keyboard injection;
* cursor exists **only inside the HoloControl debug window**.

## 1. Cursor architecture

```
Hand landmarks (display space)
  -> palm_center anchor            (cursor/anchor.py)
  -> active-camera-region mapping  (cursor/mapping.py)
  -> One Euro Filter x/y           (cursor/filters.py)
  -> motion shaping (gain/accel)   (cursor/motion.py)
  -> dead zone                     (cursor/filters.py)
  -> CursorController snapshot     (cursor/controller.py)
  -> debug window rendering        (vision/debug_view.py)
```

New package `src/holocontrol/cursor/` (anchor.py, mapping.py, filters.py,
motion.py, controller.py, types.py). It is MediaPipe-free, OpenCV-free,
platform-independent, pure math, and unit-testable. IPC/rendering bolted on
only at the edges (main.py wires it; debug_view.py draws it).

## 2. Anchor selection and rationale

**Chosen: palm center — unweighted centroid of `wrist`, `index MCP`,
`middle MCP`, `ring MCP`, `pinky MCP`** (5 most proximal, most robustly
tracked landmarks), normalized image space, clamped to [0,1]. Missing/non
-finite landmarks are skipped; fewer than 3 valid -> `None` (safe).

| Candidate | Verdict | Why |
|---|---|---|
| A) index fingertip | reject | kinematic-chain leverage amplifies landmark noise (highest jitter); moves substantiarly during pinch => click-time jump. |
| B) palm center | **chosen** | base of the hand barely changes during pinch (only DIP/TIP articulate) => no jump; exists in every hand pose (open/relaxed/POINT/two-finger) so cursor is not tied to POINT; low jitter. |
| C) index MCP | reject | asymmetric (off the palm centroid), orbits the wrist during yaw => handedness/orientation bias. |
| D) wrist+palm hybrid | reject | wrist is the single most jitter-prone proximal landmark; the centroid already includes it, with damping from the 4 MCPs. |

Consistency with existing selfie/mirroring: main.py mirrors the *points*
(not the frame) for the preview and feeds those same display hands to the
controller, so the anchor lives in exactly the space the user sees.

## 3. Active-region mapping

Default inner region (config, normalized camera coords):

```
CURSOR_ACTIVE_X_MIN=0.20  CURSOR_ACTIVE_X_MAX=0.80
CURSOR_ACTIVE_Y_MIN=0.15  CURSOR_ACTIVE_Y_MAX=0.85
```

The inner rectangle affinely maps onto the **entire** unit virtual screen;
values outside the region clamp to the edges. Small hand movements inside
the region therefore reach every corner, and clamping guarantees corners
are reachable without flailing. Optional `mirror_x` flag on the mapping
(gated; the preview path does mirroring upstream).

## 4. One Euro Filter implementation

Independent from-scratch implementation (Casiez et al., 2010) in
`cursor/filters.py`; not a copy of any reference/library code, including the
Tactyle reference. Mechanics: a fixed low-pass on the value plus a
low-passed derivative; the value cutoff widens with |derivative| so a still
hand is heavily smoothed while a fast hand stays responsive.

Safe edge cases handled: non-finite input returns the last filtered value;
`dt<=0` (stale/duplicate frame) holds state instead of dividing by zero;
very large `dt` remains finite.

## 5. Exact filter config values

```
CURSOR_MIN_CUTOFF = 1.0      # Hz, fixed value cutoff
CURSOR_BETA       = 0.007    # velocity-dependent cutoff widening
CURSOR_D_CUTOFF   = 1.0      # Hz, derivative cutoff
CURSOR_DEAD_ZONE  = 0.002    # normalized virtual-screen units
```

Reference-style starting values (literature/typical demo behavior). X and Y
keep separate filter instances.

## 6. Dead-zone method

Applied after shaping on the **emitted step** in normalized virtual-screen
units: if `|Δp| < CURSOR_DEAD_ZONE` the previous position is retained (step
ignored). First sample always passes (anchors the cursor). 0.002 = 0.2% of
a screen side = 3% of a 0.08-sized precision target — small enough to not
break small targets while killing micro tremor.

## 7. Acceleration/gain curve

`MotionShaper` (`cursor/motion.py`):
* LINEAR   — target followed 1:1 (gain 1).
* ACCELERATED (default) — smooth, clamped smoothstep gain between
  `CURSOR_MIN_GAIN=1.0` and `CURSOR_MAX_GAIN=1.6` over hand velocity
  `(CURSOR_VELOCITY_LO=0.3 .. CURSOR_VELOCITY_HI=2.5)` normalized units/s.

Gain multiplies the distance-to-target (catch-up model): when the hand holds
still target==cursor so gain has no effect — no rubber-banding, edges and
corners stay reachable, and no hard jumps (monotonic, bounded curve).

## 8. Hand selection

* `CURSOR_PREFERRED_HAND = "RIGHT"`; configurable.
* Preferred present -> drives. Preferred absent -> **falls back** to the
  other hand so the cursor never freezes mid-task.
* Anti-flap hysteresis: a reappearing preferred hand must be continuously
  present for `CURSOR_HAND_SWITCH_CONFIRM_FRAMES=5` before reclaiming
  ownership; the fallback hand keeps driving meanwhile.
* Any ownership change resets the signal filters; the cursor re-anchors to
  the new hand's mapped position immediately (no laggy drift/trail).

## 9. FIST freeze behavior

`CURSOR_FREEZE_ON_FIST=true`. While the control hand's pose is FIST the
cursor is **parked** at its last emitted position; filters are not fed and
are reset on resume, so unfreezing snaps to the hand's current position
instead of dragging through the freeze-time path. The gesture layer itself
is untouched (read-only Pose feed). Note: with all four fingers folded the
palm center still exists, so the freeze gate (rather than missing anchor)
is what holds the cursor.

## 10. Pinch visual state

Marker appearance driven by the control hand's Action (pure mapper
`pinch_marker_state` validated by tests):
* NONE / PINCH_RELEASE -> normal cyan dot;
* PINCH_START/HOLD -> larger orange pressed ball with ring.

No OS click is ever sent.

## 11. Virtual drag demo

Green TARGET rectangle in the window:
* PINCH_START over it -> grabbed (offset preserved, no snap);
* PINCH_HOLD + move -> rectangle follows the virtual cursor (clamped to the
  surface);
* PINCH_RELEASE -> dropped; further holds do nothing.
Also a click-precision panel: five hit-targets (CENTER + four corners) that
highlight on PINCH_START and clear on PINCH_RELEASE — visual only.
Fully local; macOS and other apps are never affected.

## 12. New/changed files

New:
```
src/holocontrol/cursor/__init__.py
src/holocontrol/cursor/anchor.py
src/holocontrol/cursor/mapping.py
src/holocontrol/cursor/filters.py
src/holocontrol/cursor/motion.py
src/holocontrol/cursor/controller.py
src/holocontrol/cursor/types.py
tests/test_phase3.py
PHASE_3_REPORT.md
```
Changed:
```
src/holocontrol/config.py                (Phase 3 cursor tuning block)
src/holocontrol/main.py                  (cursor pipeline wiring + --cursor-debug)
src/holocontrol/vision/debug_view.py     (active region, markers, targets, drag, trail, metrics)
README.md                                (Phase 3 usage + layout + security note)
```

## 13. New test count

40 new tests in `tests/test_phase3.py` (anchor 4, mapping 6, One Euro 5,
dead zone 2, motion 5, hand selection 4, activation/freeze 6, pinch marker 1,
targets 3, drag 5). Every §21 item covered incl. "invalid config rejected",
"zero/large dt safe", "hand switch resets", "acceleration monotonic",
"pinch outside target no drag".

## 14. Total test result

**398 passed** (358 existing Phase 1/2 + 40 new). Zero gesture regression.

## 15. Cursor pipeline latency

Measured on synthetic hands (M5 / CPython 3.12, 2000-frame loop):
```
controller.update only            ~3.9 us/frame
full pipeline (+targets+drag)    ~11.5 us/frame
```
Far under the 0.1 ms/frame target (≈8.7x headroom). Vision latency remains
the dominant cost.

## 16. Dependencies

**None added.** mediapipe==0.10.21, opencv-contrib-python==4.10.0.84,
numpy==1.26.4 unchanged. One Euro/dead-zone/shaping are pure Python.

## 17. Real-camera cursor test plan (user)

Run (TCC-granted shell/app session):
`uv run holocontrol --cursor-debug --pinch-profile pinch_profile_mp01021.json`

1. **Anchor stability** — hold hand still in region center: dot should be
   steady; `+` (raw) shows minor wobble, dot nearly none.
2. **Active region / corners** — move palm to region edges; confirm cursor
   reaches TOP-LEFT / TOP-RIGHT / BOTTOM-LEFT / BOTTOM-RIGHT / CENTER
   targets (each highlights on pinch) without excessive arm travel.
3. **Jitter vs responsiveness** — slow small motions: precise, small steps;
   flick across the region: cursor crosses screen quickly with no visible
   lag (one-euro widening).
4. **Dead zone** — micro trembling (hold relaxed): cursor should not
   shuffle near targets.
5. **Hand switch** — bring LEFT hand in while RIGHT is driving: cursor stays
   on RIGHT; hide RIGHT: LEFT takes over immediately with no drifting arc;
   bring RIGHT back: LEFT keeps control ~5 frames then RIGHT reclaims.
6. **FIST freeze** — make a FIST: cursor parks; move hand; open palm: cursor
   resumes at the hand's new location (one jump, no sweep).
7. **Pinch visual + drag** — pinch over TARGET: marker turns orange & rect
   grabs; hold & move: rect follows; release: drop. Pinch on empty space:
   no grab.
8. **Metrics panel** — `--cursor-debug`: RAW/FILTERED x/y, VELOCITY, DELTA,
   ACTIVE REG, CONTROL HAND, FROZEN, C.LATENCY shown; trail shows the last
   20 positions.
9. **No OS effect** — move the real macOS pointer somewhere visible;
   confirm it is never moved while the virtual cursor moves.

Then STOP. Phase 4 (Accessibility/Quartz/CGEvent real cursor, click, drag,
scroll) requires explicit approval.