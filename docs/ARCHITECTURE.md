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
`local_gap < LOCAL_ENTER`. Frame counts are per channel
(`docs/analysis/INTERACTION_MODEL.md`). The index channel (left button):
CLOSING on the first contact frame (with a decreasing trajectory),
`PINCH_START` on the second CONSECUTIVE one (any other frame drops back to
FAR_ARMED); RELEASING on the first not-held frame and `PINCH_RELEASE` on the
second, unless the pinch has become a drag (cursor moved > 25 pt), which
keeps the drag-grade 2 + 3 frames. The middle and ring channels keep
`PINCH_ACTION_CONFIRM_FRAMES` (3) + 3 to start and
`PINCH_HOLD_EXIT_CONFIRM_FRAMES` (2) + 3 to release. A fist (smoothed or
unsmoothed) and TWO_FINGER block arming; the index START waits while a
sibling channel reads a closer contact.

**Cursor arbitration**: active pinch > FIST clutch > normal tracking.
The clutch engages after 4 smoothed-FIST frames, or after 2 frames of a hand
seen closing into a fist on the unsmoothed pose (`fist_closing`); it releases
after 2 frames with neither, and the first frame after any rebaseline is a
zero-delta frame (no jump). A fist is only a clutch.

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


## 4. Latency budget (30 fps camera, ~33 ms/frame)

| Stage | Frames | Time |
|-------|--------|------|
| Camera + MediaPipe detect | ~1 | 20–40 ms |
| Contact -> `PINCH_START` (index) | 2 | ~33 ms after the first contact frame |
| Release -> `PINCH_RELEASE` (index click) | 2 | ~33 ms after the first open frame |
| Release -> `PINCH_RELEASE` (index drag; middle, ring) | 5 | ~133 ms after the first open frame |
| Fist seen closed -> clutch (fast path) | 2 | ~33 ms |
| Real-output arming after hand appears | 2 | ~70 ms |

Any interaction that needs two pinches pays the pinch cycle twice; the
shortest DOWN -> DOWN is now 4 frames (133 ms at 30 fps). See
`docs/analysis/INTERACTION_MODEL.md`.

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

## 6. Environment perception

```
frame ──▶ EnvironmentRuntime.submit   (returns at once; skipped while busy)
             └─ worker thread: ObjectDetector ──▶ EnvironmentTracker
loop  ◀── EnvironmentRuntime.poll     (snapshot + new events)
             └─▶ overlay, HUD, status line, control page, log
```

`environment.py` is pure (no clock, no OS) and is the part meant to be reused
on robots and vehicles. `vision/object_detector.py` produces its detections and
sits behind the `Detector` protocol, so another model can replace it.
`app/environment_runtime.py` keeps both off the frame loop's thread, because
one detection outlasts a camera frame and the frame loop is what releases a
held button. File sources detect inline, so a clip always gives the same
result, unless real mouse output is on. Nothing flows into `Session` or `RealOutput`. Design:
`docs/superpowers/specs/2026-12-22-environment-perception-design.md`.

## 7. Spatial perception (distance and obstacles)

```
main camera frame ──▶ worker thread ⇄ depth process ─ x calibration ─┐
extra cameras ───────▶ (one per run, in turn)                         ├▶ RangeReading ─▶ ObstacleMap ─▶ 8 sectors, events
lidar, distance sensors ──▶ one thread each ──────────────────────────┘
```

- `spatial/` is pure and never asks what a reading came from. `frames.py`: the
  vehicle frame (x forward, y left, z up) and mounts. `readings.py`: the one
  format, `RangeReading`, and the conversions. `obstacles.py`: the fusion rules.
  `rig.py`: the sensor list. `sensors.py`: the adapter interface and registry.
- **To add a sensor:** a class with `poll(t)` and `close()`, one
  `register_sensor_type` call, one block in the rig file.
- `vision/depth_process.py` runs the depth model in a child process, because
  building it would freeze every thread of this one for about 0.28 s.
- `app/background.py` is the worker shared with environment perception: the
  frame loop never waits for a model, a download or a device.
- Later consumers (the vehicle layer, an occupancy grid) read `RangeReading` or
  `ObstacleSnapshot`; neither needs to know the sensors.

Design and measurements:
`docs/superpowers/specs/2026-12-22-spatial-perception-design.md`.

## 8. Vehicle layer (simulator only)

```
RangeReading ─▶ LocalGrid ─┐
goal ─▶ Planner ─▶ command ─▶ Governor ─▶ allowed command ─▶ VehicleAdapter
```

- `vehicle/` is pure. `grid.py` remembers what was seen free or occupied while
  the vehicle moves. `governor.py` is the only way to the vehicle and can only
  slow or stop. `movers.py` follows what moves and predicts it. `planner.py`
  finds a way and is not trusted with safety. `controller.py` runs one step and places late readings where they were made.
- `beings.py` remembers where a camera recognized people and animals; the governor
  slows by their distance and the planner goes round them. `sightings_from_picture`
  is the seam to `environment.py` and `spatial/`. It may only add caution. Design:
  `docs/superpowers/specs/2026-12-22-mindful-driving-design.md`. `search.py` narrows down
  where they can be by now with scans at the height of legs. Design:
  `docs/superpowers/specs/2026-12-23-search-design.md`.
- `localizer.py` corrects the position by matching lidar scans, `anchor.py` ties
  the result to satellite positions; `navigator.py` applies both to the goal only. Governor and grid stay on the vehicle's own count,
  so a wrong match can miss the goal but not cause a collision. Design:
  `docs/superpowers/specs/2026-12-22-localization-design.md`.
- `sim/` stands in for sensors and vehicle; everything between is the real code.
- **A real vehicle** needs a `VehicleAdapter` (position in, command out, stops by
  itself when commands cease) and a measured `VehicleProfile`.
- Nothing in the desktop app imports either package, and neither imports it.

Design: `docs/superpowers/specs/2026-12-22-vehicle-layer-design.md`.

## 9. Fire watch

`vision/fire_classifier.py` looks at ten parts of a frame once per second: the
pinned MediaPipe describes each in numbers, `fire_head.npz` judges them. `fire.py`
(pure) turns agreeing looks into a warning. `app/fire_runtime.py` runs both beside
the frame loop, like the other perception.

Design and measurements: `docs/superpowers/specs/2026-12-22-fire-watch-design.md`.

## 10. Two hands

`gestures/two_hands.py` (pure) runs in `Session.step` after the cursor: it keeps the
names of the two hands apart, holds the lead's pinch back while it may become a grip, and
reports the motion of the grip as `SessionFrame.grip`. `app/virtual_windows.py` shows it in
the preview; `platform/window_mover.py` adds it up and applies it on its own thread through
`platform/macos_windows.py`. Design:
`docs/superpowers/specs/2026-12-23-two-hands-design.md`.

The holographic desktop (`--holo`) is a `VirtualDesk` with a shelf, a solid and a stopwatch
(`app/holo_desk.py`, pure), drawn by `vision/holo_view.py` behind the same renderer seam as
the debug view. Design: `docs/superpowers/specs/2026-12-23-holo-desk-design.md`.

## 11. Known structural debt

T16 moved the button, click, emergency and snap decisions into `Session.step`,
so the live loop and replay no longer duplicate them.  What remains:

- `app/loop.py` is still one long function, but mostly a list of steps: open the source,
  build the parts, then for every picture look, decide, act and show. The parts are
  `app/output_setup.py` (what may really be driven), `app/surroundings.py` (environment,
  distance and fire, with everything they show), `app/control_link.py` (the control page),
  `app/face_switch.py` and `app/button_panel.py` (what is said about the buttons).
- No capability can be turned on or off at runtime; everything is a startup
  flag.  The control plane (T26-T28) changes that.
- Perception is hard-wired to hands.  A second modality (face) needs the
  plugin seam described in T29.

## 10. Target architecture (after M1/M4/M6)

```
                  ┌────────────────────────────────────────────┐
Camera(s) ───▶    │ Perception: hands (+ face later)            │  numbers only
                  └───────────────┬────────────────────────────┘
                                  ▼
                  ┌────────────────────────────────────────────┐
                  │ Session (pure, replayable)                  │
                  │  gestures -> cursor -> intents               │   Trace recorder / replay
                  │  emits Intent events: Move, Down, Up, Drag,  │◀──▶ (JSONL, numbers only)
                  │  Scroll, Gesture(name)                       │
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

## 11. Extension points

- **New gesture**: add features in `geometry.py`, a scored pose or a new
  action FSM in `gestures/`, a calibration stage, an `Intent`, and an
  adapter mapping. Each step has its own tests.
- **Face / expression**: a second perception module producing numbers into
  the same trace; a context model consuming `Session` events; never on the
  input-critical path.
- **New output target**: implement the adapter protocol; no changes above the
  protocol layer.