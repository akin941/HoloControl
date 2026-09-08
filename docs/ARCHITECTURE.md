# HoloControl Architecture

## 1. Current pipeline (per camera frame)

```
Camera (AVFoundation, 640x480, latest-frame-only thread)
  │  frame, t, sequence
  ▼
HandTracker (MediaPipe Hand Landmarker 0.10.21, VIDEO mode, <=2 hands)
  │  list[Hand]: 21 normalized image points + 21 world points, handedness, score
  ▼
GestureEngine (one HandGestureTracker per handedness label)
  │   compute_features()  -> HandFeatures (curls, extension flags, pinch ratios,
  │                          2D/3D evidence, contact_2d, local tip gap, ...)
  │   pose  = EMA-smoothed scores + margin check  -> Pose
  │   action = _PinchStateMachine(contact_2d, support_3d, pose, local_gap) -> Action
  │  dict[label, GestureReading]
  ▼
Session.step(hands, t, dt, seq)
  │   owns:
  │     - GestureEngine
  │     - CursorController
  │     - ButtonController
  │     - ClickSequenceTracker
  │   returns SessionFrame:
  │     readings, cursor_snapshot, button_decision, click_decision, click_state,
  │     emergency_up, snap_applied, counters
  ▼
RealOutput.apply(session_frame, real_cursor, real_button)
  │   dry-run / real cursor / real left button
  │   emergency-up guard: hand loss / ownership switch / mapping failure
  │     -> single best-effort LEFT_UP, force_up, invalidate double-click
  ▼
macOS backend (platform/macos_cursor.py only Quartz importer)
```

`app/loop.py` runs the I/O loop: camera -> hand tracker ->
`Session.step` -> `RealOutput.apply` -> overlay. `DebugView` renders landmarks,
skeleton, virtual cursor, target panel, drag demo and the metrics panel with
OpenCV.

## 2. Core types

| Type | Module | Role |
|------|--------|------|
| `Hand`, `Point3D` | `vision/landmarks.py` | Input landmarks; `mirror_x` for selfie view |
| `HandFeatures` | `gestures/types.py` | Frozen per-frame geometry |
| `Pose`, `Action`, `GestureReading` | `gestures/types.py` | Static shape, temporal pinch event, per-hand output |
| `CalibrationProfile` | `gestures/types.py` | ENTER / EXIT / local gap thresholds |
| `SessionFrame` | `app/session.py` | Aggregated per-frame output for overlay and real output |
| `CursorSnapshot` | `cursor/types.py` | Everything the overlay and outputs need per frame |
| `ScreenGeometry`, `RealCursorFrame` | `platform/base.py` | Logical-point space (top-left origin, y down) |
| `ButtonDecision`, `ButtonEvent` | `platform/button.py` | Per-frame button decision |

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

**Pinch lock** (`MovementState.PINCH_LOCK`): while the pinch state machine is
`CLOSING` or `RELEASING`, and for `CURSOR_PINCH_LOCK_MS` (150 ms) after
`PINCH_START`, the cursor delta is forced to zero.  The hand filters keep
running during the lock, so nothing jumps when it lifts.

**Drag gate**: `DragGate` in `platform/button.py` withholds movement from the
OS while the button is held until the accumulated travel passes
`CURSOR_DRAG_SLOP_POINTS` (8 logical points); after that every frame passes
until the button is released.

**Double-click snap**: within `CURSOR_DOUBLE_CLICK_WINDOW_SECONDS` (0.8 s)
and `CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS` (60 pt) of a clean first click
(clean meaning the cursor travelled at most
`CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS`, 25 pt, while the button was down),
the cursor is warped to the first click position before posting DOWN(2).

**Priming**: after a clean click, `PINCH_ACTION_CONFIRM_FRAMES` (3) drops to
`PINCH_PRIMED_CONFIRM_FRAMES` (2) while a second click is pending inside the
double-click window. The release edge is unchanged.

## 4. Latency budget (30 fps camera, ~33 ms/frame)

| Stage | Frames | Time |
|-------|--------|------|
| Camera + MediaPipe detect | ~1 | 20–40 ms |
| Contact -> `PINCH_START` (standard) | 6 | ~200 ms |
| Contact -> `PINCH_START` (primed) | 4 | ~130 ms |
| Release -> `PINCH_RELEASE` | 5 | ~170 ms |
| Real-output arming after hand appears | 2 | ~70 ms |

Any interaction that needs two pinches pays the pinch cycle twice. See
`docs/analysis/DOUBLE_CLICK.md`.

## 5. Trace and replay path

Both the live loop (`app/loop.py`) and `holocontrol-replay` drive the same
`Session` object:
- `Session(profile=..., mirror=..., button_enabled=True)` is constructed once.
- Per frame: `frame = session.step(hands, t, dt, seq)`.
- The trace recorder (`trace.py`) writes one JSONL line per frame with all
  numeric pipeline decisions (landmarks, features, pose, action, pinch FSM,
  cursor snapshot, button event, click decision, counters).
- `holocontrol-replay` loads the trace, reconstructs hands, calls the same
  `Session.step`, and compares results with `--verify` or prints a
  `--double-click-report` summarizing why DOWN events were or were not
  promoted.

## 6. Known structural debt

T16 moved the button, click, emergency and snap decisions into `Session.step`,
so the live loop and replay no longer duplicate them.  What remains:

- `app/loop.py` is still one long function (~480 lines), mostly overlay
  argument plumbing and trace assembly.
- No capability can be turned on or off at runtime; everything is a startup
  flag.  The control plane (T26-T28) changes that.
- Perception is hard-wired to hands.  A second modality (face) needs the
  plugin seam described in T29.

## 7. Target architecture (after M1/M4/M6)

```
                  ┌────────────────────────────────────────────┐
Camera(s) ───▶    │ Perception: hands (+ face later)            │  numbers only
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

## 8. Extension points

- **New gesture**: add features in `geometry.py`, a scored pose or a new
  action FSM in `gestures/`, a calibration stage, an `Intent`, and an
  adapter mapping. Each step has its own tests.
- **Face / expression**: a second perception module producing numbers into
  the same trace; a context model consuming `Session` events; never on the
  input-critical path.
- **New output target**: implement the adapter protocol; no changes above the
  protocol layer.