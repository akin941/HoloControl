# Changelog

All notable changes to HoloControl. Format based on Keep a Changelog;
this project uses semantic versioning from 0.2.0 onward.

## [Unreleased]

### Added
- Pillow 13.0.0, which closes several dozen security flaws. After pulling, run
  `uv sync --extra dev --extra spatial`.
- The control page opens at once on a Mac: its server asked the network for the computer's
  name first, which could take half a minute.
- Tested on macOS with every push, on GitHub's machines. No camera there, and no mouse is moved.
- The simulator's longest control steps are shorter: thinking that can wait is spread out.
- **The guided trial speaks Turkish** where the computer does, or with `--language tr`.
- Vehicles line up before a narrow door when they are stuck at it, make room before they
  turn, take another way after three failures, and decide in half the time. Simulator only.
- **Vehicles remember the house** to choose their way, and **follow somebody** (never which
  person) at a distance: `examples/sim/follow.toml`. Simulator only.
- **`--holo` remembers** where you left things; `--tidy-desk` puts them back. Only places,
  sizes and page numbers are kept, no names of files.
- Stopping dead and letting go in the same moment no longer throws a window. Names of
  zones and sensors are text on the control page, whatever is in them.
- **`--gesture-bench --two-hands`** guides through taking, carrying, throwing and stretching
  windows; `holocontrol-hands-eval` scores it task by task.
- **`--zones FILE`** watches places in the picture and says who (a person, an animal, a
  vehicle; never which person) comes in, goes out or stays long.
- **Vehicles find a way out** of dead ends: back, turn, forth, in the simulator and always
  under the governor.
- **Throwing and stretching** no longer start over when the camera misses a hand for a
  moment. `holocontrol-virtual-owner` performs every gesture hundreds of times in front of a
  made-up camera that errs, which is how this was found.
- **`--check`** sees whether everything is there before you begin: permissions, models,
  camera, light, displays, folders, and says what helps. `--check fetch` also downloads the
  models.
- **Steer the simulated vehicle with your hand** (`holocontrol-sim FILE.toml --hand`, with
  `holocontrol --cursor-debug --intents` running): pinch and hold, up is forwards. Open the
  hand and it stops; the safety code still decides.
- **`--intents`**: other programs on your computer can listen to what your hands do
  (pointer, press, grip, throw) through a private local socket. They can listen, not steer.
  See `docs/PROTOCOL.md` and `examples/intents_client.py`.
- **`holocontrol-hands-eval FILE --carries N`** lists the grips and throws in a two-handed
  recording and says which throwing speed fits you. The preview shows the speed of every
  release.
- **Holographic desktop** (`--holo`): panels of light in a dark room (clock with
  stopwatch, your notes and pictures from one folder, a turning model, a radar of what the camera recognizes, the state of your
  hands), taken, carried, stretched, turned and thrown with two hands. With
  `--face-tracking` it has depth: the scene moves with your head. Drawn by this
  program; your mouse, your windows and the camera's picture stay out of it.
- **Throwing windows** (part of `--two-hands`): let go of a window while the other hand
  swings. Left or right: it fills that half of the display. Up: all of it. Down: back to
  where it was.
- **Two hands** (`--two-hands`): pinch the hand that does not move the cursor to take
  the window under it, carry it with the other one, pinch both and pull apart to enlarge
  it. By default on virtual windows in the preview; `--real-windows` (with
  `--real-cursor`) moves real ones through the Accessibility interface, of which it reads
  only place and size. Off by default; with one hand everything is as before.
- **Fire watch** (`--fire-watch`, or the `fire_watch` switch on the control
  page): says "possible fire" or "possible smoke" when the camera has seen it for
  a few seconds, and marks where. **A hint, never a replacement for a smoke
  detector**: it misses fires and has false alarms. Off by default, needs
  confirmation, stores no image, cannot affect the mouse. Downloads one more
  hash-pinned model (11 MB) on first use. `scripts/train_fire_head.py` retrains it.
- **Vehicle layer and simulator** (`holocontrol-sim FILE.toml`): drive a
  simulated rover, car, boat or drone to a goal or by plain commands. A governor
  only lets it move where it can still stop within space seen to be free, and
  slows down for where moving things will be. Its count of its own motion may
  drift (`--drift`); it then finds its position by recognizing what the lidar has
  seen before, or from satellite positions (`[gps]`). Thin dark posts no longer
  keep it from setting off, and it no longer creeps into them. Near people and
  animals that a camera recognizes it goes only as fast as it could stop if they
  walked at it, and keeps half a metre. A lidar at the height of legs narrows down
  where people seen upright can be, so that someone who walks away holds it up a
  little less. No real vehicle is connected.
- **Distance and obstacles from any mix of sensors** (`--spatial`): eight
  directions around the vehicle, each near / obstacle / clear / unknown, plus
  metres on detected people, animals and vehicles. Sensors are listed in a rig
  file (`--rig`): several cameras, and lidar or distance sensors through a small
  adapter; a recording can stand in for one. `--distance-calibrate` gives a
  camera real metres in about a minute. Approximate; indoor only for now. Needs
  the optional extra `spatial` (macOS 14).
- **Environment perception** (`--environment`, or the `environment` switch on
  the control page): boxes, names and track numbers for people, animals and
  vehicles, and "entered" / "left" events. Works on the live camera and on
  `--source video|frames`. Off by default, needs confirmation, never says who
  a person is, stores no image and cannot affect the mouse. Uses the detector
  already in the pinned mediapipe; downloads one more hash-pinned model (7 MB)
  on first use. Thresholds are provisional.
- The project installs and passes its full suite on Linux: pyobjc is now a
  macOS-only dependency, `scripts/cloud_setup.sh` prepares a cloud session,
  and CI runs on both systems.
- **Gesture bench** (`--gesture-bench --trace FILE`): a guided, labelled
  ~4.5 minute recording (rest, move, clicks, double clicks, drags,
  clutches, holds, fist drops) and `holocontrol-bench-eval FILE`, which scores it against the
  current code per stage, and can rescore with `--set NAME=VALUE` or
  `--sweep NAME=V1,V2,...`. See `docs/analysis/REAL_SESSION_2026_10.md`.
- `CURSOR_PRESS_LOCK_SLOP` (off by default): keep the cursor still during a
  press until the hand clearly moves. To be set from bench data.

### Fixed
- With several displays the limits of the real cursor were worked out from the display
  with the keyboard focus instead of the first one.
- **A held mouse button is released when the camera stops** delivering pictures for
  0.3 seconds. It stayed down until pictures came again.
  Afterwards nothing is pressed before your hand was seen open once.
- HoloControl releases only a button it has pressed itself. It used to send a release to be
  on the safe side, which could have ended something you were dragging by trackpad.
- **The mouse button could stay down** when the pinching hand vanished beside another
  open one, or opened, leapt and changed its name in the same frame. It is now released
  whenever no pinch belongs to it.
- Model downloads: switching a feature off and on during its download no longer
  breaks the download, and a corrupt cached model is deleted so that the next
  start recovers.
- A pinch made with the other fingers curled no longer counts as a fist:
  with the thumb tip on the index tip and the index reaching out, the
  pinch is not released, does not clutch, and can start. In the owner's
  first real-mouse session that pinch was cut short six times (once into
  an unwanted double-click) and read as 1-4 s clutches.

### Changed
- **No activation step any more** (owner decision after a real dry run).
  A visible non-fist hand moves the cursor; a pinch is the left button
  (contact = mouseDown, release = mouseUp); a fist is only a clutch -- it
  freezes the cursor for as long as it is held and never disarms anything.
  The open-palm arm / confirming-pinch / fist-disarm gate, its states, the
  SPACE toggle and the `--engage-on-start` / `--no-control-gate` flags are
  removed. Stop output while running with the `cursor_move` /
  `mouse_buttons` capabilities or by quitting. See
  `docs/analysis/INTERACTION_MODEL.md`.
- **Fast double-click.** A pinch clicks on its second contact frame (was the
  sixth) and a click releases on its second open frame (was the fifth), so
  two quick pinches become two click cycles and macOS sees a double-click.
  Measured on the owner's real landmarks at 30 fps: a pinch under 200 ms used
  to produce no click at all; now every pinch and gap from 67 ms up does.
  A drag keeps its old, stickier release. Right click and scroll keep their
  old timing. T10's click priming is removed (every pinch is now faster than
  a primed one was).
- **The fist clutch stops the cursor one frame after the hand is seen
  closed** (was six), while the hand is still moving: a closing fist is
  recognised on the unsmoothed pose. Poses that merely look like a fist do
  not clutch any more often than before.

### Fixed
- A pinch that started on the same frame as an emergency release (the new
  control hand pinching as the old one left, or any pinch while the real
  driver was disabled) was posted as UP then DOWN, leaving the OS button
  held while HoloControl thought it was up. A frame that releases can no
  longer press, in Session and again in RealOutput; replay flags it.
- In virtual mode the cursor jumped to the screen centre when a hand came
  back after being lost for more than one frame (a full reset ran on the
  second hand-lost frame). The real cursor was never affected.
- The frame on which a button was emergency-released reported it still DOWN.
- Replay classified poses with the default thresholds instead of the
  profile's calibrated ones; traces now record them in the header.
- Any emergency button release (hand lost, `mouse_buttons` revoked)
  also disabled the real button backend until restart, so clicks silently
  stopped working. Only a backend whose release actually fails is disabled
  now.
- Pose classifier: an ordinary relaxed open hand read as POINT (or
  TWO_FINGER), and a slightly bent pointing index read as FIST -- long
  enough, under landmark noise, to trigger the (since removed) fist
  disengage hold. Root causes:
  a binary extended/not-extended finger test with no "relaxed" state, and a
  single-joint PIP angle that a few millimetres of landmark noise swings by
  8-14 degrees. Fingers are now measured over the whole finger, the pose
  classifier sees temporally smoothed landmarks (pinch timing unchanged),
  POINT requires the other three fingers genuinely folded, and a half-bent
  index over three folded fingers is no longer a FIST. OPEN_PALM deliberately
  keeps its strict all-fingers-extended definition, and FIST and TWO_FINGER
  behave as before; both are covered by
  non-regression tests. See `docs/analysis/POSE_CLASSIFIER.md`.
- Pose calibration now measures the same smoothed scores the runtime
  compares against its thresholds (it used single-frame raw scores).
- Pose calibration could save an impossible `pose_min_margin` (>= 1.0) when
  some frames were confidently misclassified, which made every pose --
  including open palm and fist -- read as
  UNKNOWN. The calibrated margin is now capped so that at least 90% of
  correctly classified frames pass (and never above 0.5), the report explains
  confidently wrong frames, and profiles already saved with such a value are
  clamped at load with a warning.
- A held pinch (drag) no longer drops mid-drag when the hand tilts, when
  MediaPipe loses the hand for a frame or two, when the hand's LEFT/RIGHT
  label flips, or when a second hand comes into view. The RELEASING state
  now honours the ENTER..EXIT hysteresis band, and closing the hand into a
  fist always ends a drag. See `docs/analysis/DRAG_RELIABILITY.md`.
- The camera error on macOS now explains that camera access is granted to
  the launching terminal app, and where to enable it.

### Added
- Interaction diagnostics: the overlay banner (real or dry-run mode), HUD,
  status line and web page show TRACKING / CLUTCH / PRESSED / NO_HAND; the
  overlay and session summary report clutch freeze latency and pinch
  contact->DOWN / open->UP times; the trace records the interaction state and
  each hand's unsmoothed pose. Scenarios can record the clutch
  (`"clutch": true`).
- `--trace FILE` with `--pose-calibrate` (or `--calibrate-all`) records the
  pose stages' numeric landmarks; `holocontrol-pose-eval FILE` replays them
  through the pose classifier and prints the confusion matrix.
- Pinch reliability diagnostics: the overlay, session summary, trace and web
  panel report how each pinch ended (opened / fist / interrupted), dropouts
  bridged, label flips kept, and frames kept by the tilt-invariant 3D check.
  These work in virtual mode as well.
- Scenario steps can drop the hand mid-hold (`dropout_at`/`dropout_frames`).

- Numeric session tracing (`--trace`) writes one JSON line per frame with
  timestamp, dt, per-hand landmarks (normalized + world), `HandFeatures`
  numbers, pose, action, pinch FSM state, `CursorSnapshot` fields, button
  event, click-state decision and reason. Numbers only, never images.
  Privacy guard rejects binary and array-like data.
- Offline replay (`holocontrol-replay`) runs the exact same gesture/cursor/button
  pipeline offline and prints an event timeline. `--verify` compares recomputed
  pose/action against what was recorded live; `--double-click-report` prints a
  summary of why DOWN events were or were not promoted to double-click.
- Double-click rejection reasons surfaced in the debug overlay, the trace, and
  the replay report (time gap, distance, drag, aborted).
- Pinch lock (`MovementState.PINCH_LOCK`) freezes the cursor delta from
  `CLOSING` through the first frames after `PINCH_START`; drag slop radius
  (`DRAG_SLOP_POINTS`) must be cleared before movement is emitted while the
  button is down.
- Second-click snap: within the double-click window and a generous radius
  (16 pt), the cursor is warped to the first click position before posting
  the DOWN(2)/UP(2) pair.
- Priming after a clean click: `PINCH_ACTION_CONFIRM_FRAMES` drops to
  `PINCH_PRIMED_CONFIRM_FRAMES` while a second click is pending inside the
  double-click window; release edge unchanged.
- `Session` extraction and the `app/` package (`session.py`, `loop.py`,
  `outputs.py`, `cli.py`, `calibration_cli.py`). The live loop and replay
  now share the same per-frame pipeline.
- ruff (lint + format), mypy (type check), and macOS CI (GitHub Actions
  running `uv run pytest` on `macos-latest`).

### Changed
- `main.py` is now a 10-line shim importing `main` from `holocontrol.app.cli`.
- Phase reports moved to `docs/reports/`.
- Documentation (`CLAUDE.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`,
  `CHANGELOG.md`) updated to reflect the current codebase.
- The double-click fixes from T07–T11 are in the code but **have never been
  validated against a real camera**; thresholds are reasoned defaults rather
  than measured values.

### Fixed
- The `PINCH ACT` overlay line raised a hidden `NameError` and always
  displayed `-`.

## [0.2.0] — 2026-09-07

### Added
- Real macOS left mouse button driven by pinch: native click, hold and drag
  (`--real-left-button`, opt-in, requires `--real-cursor`).
- Native drag via `kCGEventLeftMouseDragged` while the button is held.
- Gesture-aware double-click compensation using `kCGMouseEventClickState`.
- Button output panel in the debug overlay.
- Project documentation: `CLAUDE.md`, `docs/ARCHITECTURE.md`,
  `docs/ROADMAP.md`, `docs/analysis/DOUBLE_CLICK.md`.

### Fixed
- The `PINCH ACT` overlay line raised a hidden `NameError` and always
  displayed `-`.

### Changed
- Phase reports moved to `docs/reports/`.

## [0.1.0] — 2026-08

Initial prototype: camera capture, MediaPipe hand tracking, pose and pinch
recognition with calibration, virtual cursor, and opt-in real cursor
movement.