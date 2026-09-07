# HoloControl Architecture

## 1. Current pipeline (per camera frame)

```
Camera (AVFoundation, 640x480, latest-frame-only thread)
  │  frame, t, sequence
  ▼
HandTracker (MediaPipe Hand Landmarker 0.10.21, VIDEO mode, <=2 hands)
  │  list[Hand]: 21 normalized image points + 21 world points, handedness, score
  ▼
GestureEngine  (one HandGestureTracker per handedness label)
  │   compute_features()  -> HandFeatures (curls, extension flags, pinch ratios,
  │                          2D/3D evidence, contact_2d, local tip gap, ...)
  │   pose  = EMA-smoothed scores + margin check  -> Pose
  │   action = _PinchStateMachine(contact_2d, support_3d, pose, local_gap) -> Action
  │  dict[label, GestureReading]
  ▼
CursorController (RELATIVE mode by default)
  │   select control hand (preferred RIGHT, switch hysteresis, label-flip continuity)
  │   anchor = INDEX_MCP_HYBRID (0.55 index MCP + 0.30 middle MCP + 0.15 wrist)
  │   One Euro filter -> hand delta -> outlier / zigzag guards -> dead zone
  │   -> velocity gain (accelerated) -> accumulate virtual cursor in [0,1]^2
  │   FIST clutch (debounced) freezes; active pinch overrides clutch
  │  CursorSnapshot (position, cursor_dx/dy, movement_state, suppress_reason, counters)
  ▼
RealCursorDriver (pure)            ButtonController (pure)      ClickSequenceTracker (pure)
  │ UNARMED -> BASELINING -> ARMED    PINCH_START -> LEFT_DOWN       clickState 1 or 2 for the
  │ emits only MOVING frames          PINCH_RELEASE -> LEFT_UP       next DOWN/UP pair
  │ mapping guard, disable latch      duplicate-proof, force_up()
  ▼                                  ▼
MacOSCursorOutput                  MacOSLeftButtonOutput          (platform/macos_cursor.py,
  warp (button up) /                 CGEventCreateMouseEvent        the only Quartz importer)
  LeftMouseDragged (button down)     Down/Up + kCGMouseEventClickState
```

`main.run_loop` currently owns the wiring, the emergency-release policy
(hand loss / ownership switch / mapping guard / driver disabled -> one
best-effort `left_up`, `force_up`, invalidate double-click history), the
dry-run fakes, and the overlay data plumbing. `DebugView` renders landmarks,
skeleton, virtual cursor, target panel, drag demo and the metrics panel with
OpenCV.

## 2. Core types

| Type | Module | Role |
|------|--------|------|
| `Hand`, `Point3D` | `vision/landmarks.py` | Input landmarks; `mirror_x` for selfie view |
| `HandFeatures` | `gestures/types.py` | Frozen per-frame geometry |
| `Pose`, `Action`, `GestureReading` | `gestures/types.py` | Static shape, temporal pinch event, per-hand output |
| `CalibrationProfile` | `gestures/types.py` | ENTER / EXIT / local gap thresholds |
| `CursorSnapshot` | `cursor/types.py` | Everything the overlay and outputs need per frame |
| `ScreenGeometry`, `RealCursorFrame` | `platform/base.py` | Logical-point space (top-left origin, y down) |
| `ButtonDecision`, `ButtonEvent` | `platform/button.py` | Per-frame button decision (uncommitted Phase 4.2) |

## 3. State machines

**Pinch action** (`gestures/state_machine._PinchStateMachine`):
`UNARMED -> FAR_ARMED -> CLOSING -> PINCHED -> HOLD -> RELEASING -> FAR_ARMED`.
A frame counts as contact only when `contact_2d < ENTER` **and**
`local_gap < LOCAL_ENTER`. FAR_ARMED needs `PINCH_ACTION_CONFIRM_FRAMES` (3)
contact frames plus a decreasing trajectory to enter CLOSING; CLOSING needs
3 more to emit `PINCH_START`. HOLD needs `PINCH_HOLD_EXIT_CONFIRM_FRAMES` (2)
frames above EXIT to enter RELEASING, which needs 3 non-contact frames to
emit `PINCH_RELEASE`. FIST and TWO_FINGER poses block arming.

**Cursor arbitration**: active pinch > FIST clutch > normal tracking.
Clutch arms after 4 FIST frames, releases after 2 non-FIST frames, and the
first frame after any rebaseline is a zero-delta frame (no jump).

**Real output arming**: UNARMED until 2 consecutive MOVING frames with a
non-zero delta; the real cursor's current position is the baseline.

**Button**: UP / DOWN / DISABLED; every failure path ends in a single
emergency UP.

## 4. Latency budget (30 fps camera, ~33 ms/frame)

| Stage | Frames | Time |
|-------|--------|------|
| Camera + MediaPipe detect | ~1 | 20–40 ms |
| Contact -> `PINCH_START` | 6 | ~200 ms |
| Release -> `PINCH_RELEASE` | 5 | ~170 ms |
| Real-output arming after hand appears | 2 | ~70 ms |

Any interaction that needs two pinches pays the pinch cycle twice. See
`docs/analysis/DOUBLE_CLICK.md`.

## 5. Target architecture (after M1/M4/M6)

```
                 ┌────────────────────────────────────────────┐
 Camera(s) ───▶  │ Perception: hands (+ face later)            │  numbers only
                 └───────────────┬────────────────────────────┘
                                 ▼
                 ┌────────────────────────────────────────────┐
                 │ Session (pure, replayable)                  │
                 │  gestures -> cursor -> intents               │   Trace recorder / replay
                 │  emits Intent events: Move, Down, Up, Drag,  │◀──▶ (JSONL, numbers only)
                 │  Scroll, Gesture(name), Engage/Disengage     │
                 └───────────────┬────────────────────────────┘
                                 ▼
                 ┌────────────────────────────────────────────┐
                 │ Action protocol (serializable intents)      │
                 └──┬──────────────┬──────────────┬───────────┘
                    ▼              ▼              ▼
             macOS adapter   HUD / app shell   remote adapters (ROS2, devices)
             (Quartz only)   (menu bar, settings, wizard)
```

Design rules for the target:

- `Session.step(frame_inputs, t) -> list[Intent]` is the single testable
  unit; the live loop, the replay tool and the app shell are three callers.
- Adapters are the only place with OS or network side effects; each has a
  fake used in tests and in dry-run.
- Perception outputs are numbers; a trace of them is enough to reproduce any
  bug offline.
- Configuration is a typed `Settings` object; `config.py` holds defaults and
  their derivations.

## 6. Extension points

- **New gesture**: add features in `geometry.py`, a scored pose or a new
  action FSM in `gestures/`, a calibration stage, an `Intent`, and an
  adapter mapping. Each step has its own tests.
- **Face / expression**: a second perception module producing numbers into
  the same trace; a context model consuming `Session` events; never on the
  input-critical path.
- **New output target**: implement the adapter protocol; no changes above the
  protocol layer.
