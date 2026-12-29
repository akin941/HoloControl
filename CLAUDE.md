# HoloControl — Claude Code project guide

Camera-based hand-gesture control for macOS (Apple Silicon). Goal: control a
computer with bare hands, no mouse/trackpad ("Tony Stark" interaction), with
privacy and OS-input safety as hard constraints. Later: face/expression
analysis ("Jarvis" layer), other devices, 3D interfaces.

Read `docs/ROADMAP.md` for the product plan and `docs/ARCHITECTURE.md` for the
pipeline. Phase reports (`docs/reports/PHASE_*.md`) are historical engineering
logs.

`docs/prompts/` holds the implementation pack: twenty-two ordered task prompts
(T01–T14, T15–T22) that carry M0–M3 to completion, each with exact code, tests
and a camera retest checklist. They are written to be executed by a smaller model
in a separate tool, so they are deliberately explicit. If you are asked to do one
of those tasks, follow its file rather than improvising.

## Commands

```bash
uv sync --extra dev                 # install exact locked versions (Python 3.12 pinned)
uv run pytest -q                    # pure-logic unit tests, no camera (~15 s)
uv run pytest tests/test_state_machine.py -q   # single file
uv run holocontrol --cursor-debug --pinch-profile pinch_profile_mp01021.json   # virtual only
uv run holocontrol --cursor-debug --real-cursor --real-left-button --pinch-profile pinch_profile_mp01021.json
uv run holocontrol --real-cursor-dry-run --real-left-button ...   # full pipeline, no CGEvent
uv run holocontrol --pinch-calibrate --save-profile pinch_profile.json
uv run holocontrol --cursor-calibrate
uv run holocontrol --trace ~/session.jsonl ...    # record a numeric trace
uv run holocontrol-replay ~/session.jsonl --verify
uv run holocontrol-replay ~/session.jsonl --double-click-report
uv run holocontrol --pose-calibrate --trace ~/pose.jsonl ...   # record pose-stage landmarks
uv run holocontrol-pose-eval ~/pose.jsonl     # pose confusion matrix on recorded landmarks
uv run holocontrol --gesture-bench --cursor-debug --real-cursor-dry-run --real-left-button --pinch-profile pinch_profile_v3.json --trace ~/holo_bench.jsonl
uv run holocontrol-bench-eval ~/holo_bench.jsonl [--sweep NAME=V1,V2]   # labelled scorecard
uv run holocontrol --cursor-debug --two-hands   # camera; virtual windows only
uv run holocontrol --holo   # camera; holographic desktop, touches nothing
uv run holocontrol --check   # opens the camera for two seconds; what is missing for a session
uv run holocontrol-virtual-owner --times 60 --hard 1   # every gesture by a made-up owner; compare versions with it
uv run holocontrol-hands-eval ~/holo_two_bench.jsonl   # scores --gesture-bench --two-hands; lists grips in any other recording
uv run holocontrol --environment --headless --source video --source-path clip.mp4   # environment perception, no camera
uv run holocontrol --environment --zones examples/zones.toml   # camera; who comes in, goes out, stays
uv run holocontrol --distance-calibrate [CAMERA] [--rig FILE]   # camera; owner only
uv run holocontrol --spatial [--rig examples/rig_camera_and_lidar.toml] ...   # distance and obstacles
uv run holocontrol --fire-watch --headless --source video --source-path clip.mp4   # possible fire or smoke
uv run holocontrol-sim examples/sim/room.toml --headless   # vehicle layer in the simulator
uv run holocontrol-sim examples/sim/room.toml --hand   # steer it by hand; needs holocontrol --cursor-debug --intents
uv run ruff check src tests     # lint
uv run mypy                     # type check
```

Never run the camera modes from an autonomous session unless the user asked;
`--real-cursor` moves the user's actual mouse. Prefer `--real-cursor-dry-run`
and unit tests.

### Cloud sessions (Linux)

Run `scripts/cloud_setup.sh` once; the whole suite, ruff, mypy, the scenarios,
replay and `holocontrol-bench-eval` then work (pyobjc is a macOS-only
dependency and is imported lazily). What a cloud session cannot do: open a
camera, post real mouse events, or see the owner's traces. Traces
(`~/holo_*.jsonl`) stay on the owner's Mac and are gitignored; anything that
needs one (gesture-bench scoring, sweeps, re-measuring a threshold) needs the
owner to provide the file, so never report such a measurement without it.

## Repository map

```
src/holocontrol/
  main.py            thin CLI shim (imports app.cli.main)
  config.py          all tunables as constants; every threshold has a comment with its rationale
  context.py         T30: advisory attention/fatigue/expression from face blendshapes; no clock, no OS
  environment.py     pure tracker: people/animals/vehicles -> objects, entered/left events; no clock, no OS
  zones.py           pure: places in the picture that are watched (--zones); in, out, still there
  fire.py            pure: when signs of fire or smoke, look after look, deserve a warning
  spatial/           pure, sensor-neutral distance and obstacles: frames, readings, obstacle map, rig file,
                     sensor adapters, camera calibration
  vehicle/           pure: commands, remembered grid, governor (may only slow or stop), planner,
                     controller, movers, beings (people and animals: may only add caution), search (where a scan leaves room for them), maneuver (back, turn, forth), doorway (lines up before a narrow one), failures (where it was refused again and again), memory (walls beyond the grid) and follower (goes after somebody, never who): these only ask, like the planner, hand_steering (a stick that exists while one pinches), localizer + anchor (GPS) + navigator (goal only: the governor must never import them)
  sim/               top-down world, sensors and vehicles for the vehicle layer; holocontrol-sim
  toml_checks.py     shared checks for rig, scenario and zone files
  trace.py           numeric session trace recorder (JSONL, numbers only)
  protocol/          pure: what the hands do, as messages for other programs (docs/PROTOCOL.md);
                     app/intent_socket.py hands them out: local, private, nothing is ever read
  replay.py          offline trace replay driving the same Session as the live loop
  pose_eval.py       replay a recorded pose calibration through the pose classifier (holocontrol-pose-eval)
  two_hands_eval.py  what a two-handed recording says about grips and throws (holocontrol-hands-eval)
  virtual_owner.py   a made-up owner and a camera that errs (holocontrol-virtual-owner)
  stage_collector.py shared warm-up/counting base for the pinch, pose and cursor-motion
                     calibration collectors (the only thing they had in common)
  app/               the per-frame pipeline and OS wiring
    __init__.py
    cli.py           argparse + mode flags (virtual / real-cursor / real-left-button / --headless / ...)
    session.py       Session: holds engine, cursor, button(s), scroll, clicks; step(hands, t, dt, seq)
    loop.py          live loop: camera -> hand (+ optional face) tracker -> Session.step -> RealOutput.apply
    background.py    worker thread shared by the three runtimes below; the loop never waits for it
    environment_runtime.py, spatial_runtime.py, fire_runtime.py  object detection; depth + every rig sensor;
                     fire watch
    output_setup.py  builds what the loop may drive, each a separate opt-in
    surroundings.py  environment, distance and fire for the loop: switches, telemetry, overlay
    control_link.py, face_switch.py, button_panel.py  the loop's other parts: control page, face model, what is said about the buttons
    outputs.py       RealOutput: dry-run / real cursor / left+right button / scroll; emergency-up guards
    virtual_windows.py, holo_desk.py  pure: windows and the holographic desktop that exist only in the preview
    check.py         --check: permissions, models, camera, light, folders
    desk_files.py    the owner's notes and pictures for it: one folder, only read
    desk_layout.py   where things were on it, from one time to the next: numbers only
    headless.py      T21: pure status-line formatting + the stop-signal handler
    calibration_cli.py  pinch, pose & cursor calibration CLIs
  vision/            camera (latest-frame thread), hand/face MediaPipe wrappers, landmarks, model_store
                     (table of pinned models), object_detector.py, fire_classifier.py (+ fire_head.npz, trained by scripts/train_fire_head.py), depth_estimator.py, depth_process.py, perception.py (Protocol), renderer.py (headless seam),
                     debug_view (OpenCV overlay), holo_view (draws the holographic desktop),
                     letters (text in any language)
  gestures/          geometry (features), detector (pose scores), state_machine (pinch FSMs + per-hand
                     tracker, N-channel mutual exclusion for index/middle/ring), two_hands (pure: helper takes a
                     window, lead carries it, both stretch it), calibration
  cursor/            anchor -> One Euro filter -> relative delta -> gain -> virtual cursor; robustness guards; motion calibration
  platform/          base (pure arming/mapping), button (pure button FSM + double-click tracker, reused
                     for left and right), scroll (pure notch banking), macos_cursor (Quartz: cursor,
                     left+right button, scroll wheel), macos_hud (AppKit status panel, windowing only),
                     window_mover (pure placing + its thread), macos_windows (Accessibility: other apps' windows)
tests/               synthetic-hand unit tests (tests/hand_factory.py builds landmark sets); no camera needed
pinch_profile*.json  calibrated pinch/pose/middle/ring thresholds for this user's camera
```

Pipeline per frame: `Camera -> HandTracker -> Session.step (Pose + Action)
-> CursorController -> ButtonController -> ClickSequenceTracker
-> RealOutput.apply -> macOS backend`. Pose = static shape (OPEN_PALM / FIST / POINT / TWO_FINGER).
Action = temporal pinch event (PINCH_START / PINCH_HOLD / PINCH_RELEASE).

**Diagnosing a gesture problem:** record a trace with `--trace ~/session.jsonl`,
replay it with `holocontrol-replay ~/session.jsonl --double-click-report`,
and only then change a threshold. That workflow — built by T05–T07 — is the
first thing to learn when something feels wrong.

## Invariants (do not break)

1. **Privacy**: frames stay in memory; never write images to disk or logs;
   no network in first-party code (`--intents` is a private Unix socket, not a network) except the hash-pinned model download in
   `vision/model_store.py` (now a table of models -- hand_landmarker,
   face_landmarker (T29), object_detector and depth_indoor, each independently pinned). `mediapipe` stays
   pinned at `0.10.21` (later wheels embed Clearcut telemetry, see
   `docs/reports/PHASE_2_6_REPORT.md`). Re-verify before any bump.
   Face data (T29) gets stricter rules than hands, enforced in code: off by
   default and needs confirmation to enable (`Capability.FACE_TRACKING`),
   numbers only (no landmarks stored, ever), not persisted unless
   `--trace-face` is given on top of `--trace`, visible on every surface
   (overlay/HUD/status line/web page) whenever the model is running, and
   never read by `Session` for anything but display (`SessionFrame.face`,
   proven by a test that decisions are byte-identical with or without it). Where the
   head is (`FaceReading.head_at`) moves the holographic desktop's scene and is in no trace.
   `context.py` (T30, attention/fatigue/expression) is advisory only and
   structurally unimportable by `gestures/`, `cursor/` or `platform/`.
   Environment perception (`environment.py`, `Capability.ENVIRONMENT`) follows
   the same rules: off by default, confirmed, visible on every surface,
   advisory only, not in the trace, unimportable by `Session` and the input
   packages. It reports that there is a person, never who; identifying people
   needs a separate decision by the owner.
   Spatial perception (`spatial/`, `Capability.SPATIAL`) follows them too. Two
   more: `onnxruntime` stays at the audited 1.27.0 (1.32.0 has Microsoft
   telemetry on by default), and `clear` must be earned: anything not fully
   seen is `unknown`.
   The fire watch (`fire.py`, `Capability.FIRE_WATCH`) follows them too. It is a
   hint: never call it an alarm or a detector to rely on, and never let it call
   for help or drive anything without the owner's decision.
   The vehicle layer (`vehicle/`, `sim/`) is simulator only. Every command goes
   through `Governor`. Connecting a real vehicle needs the owner's decision, a
   measured profile and a safety review.
2. **OS input is opt-in and minimal**: only `platform/macos_cursor.py` may
   import Quartz; it is lazily imported and used only behind `--real-cursor` /
   `--real-left-button` / `--real-right-button` (T19) / `--real-scroll`
   (T20). Allowed calls today: cursor warp, left down/up/dragged, right
   down/up (no right-drag), click-state field, and a scroll-wheel post via
   `CGEventCreateScrollWheelEvent` (line units, capped per frame in both the
   pure controller and the backend). Since 2026-12-23, asked for by the owner,
   `platform/macos_windows.py` alone may use the Accessibility interface, only
   behind `--real-windows` (`Capability.WINDOW_CONTROL`; `--check` asks only whether the
   permission is there), and only to find a
   window at a point and read and set its place and size: never titles, content
   or other elements. (It asks AppKit how large the
   displays are, when a window is thrown.) No keyboard, global event taps or `pyautogui` without an explicit roadmap step and a safety review.
3. **Never a stuck button / never a jump**: every hand-loss, ownership switch,
   mapping guard, backend failure and shutdown path must release the button and
   must not warp the cursor. A button that is down without a pinch of the control
   hand is released ("pinch lost", `Session`): the cursor may follow a renamed hand
   whose pinch the gesture engine did not. No picture for `config.CAMERA_SILENT_SECONDS`
   releases it too (`Session.camera_silent`), and after such a gap no pinch presses before
   the hand was seen open once. `RealOutput` posts an UP only for a DOWN it posted itself:
   one too many could end what the owner is dragging with the trackpad. Real output starts UNARMED and baselines first.
   "Hand loss" means absent for longer than `config.HAND_DROPOUT_GRACE_SECONDS`
   (0.15 s): a pinch-holding hand that MediaPipe drops for a frame or two is
   bridged with its last landmarks by `Session._bridge_dropouts` (the cursor is
   held exactly still, `DROPOUT_HOLD`, and re-baselines when the hand returns),
   so the bound on how long a button can outlive its hand is that grace period.
   See `docs/analysis/DRAG_RELIABILITY.md`.
6. **The interaction model is the owner's decision**
   (`docs/analysis/INTERACTION_MODEL.md`): a visible non-fist hand moves the
   cursor, the index pinch IS the left button (contact = DOWN, release =
   UP), and a fist is only a clutch (freeze, reposition, open = fresh
   anchor, zero delta) that never disarms anything. There is no activation
   gate; do not reintroduce one, or give the fist or the open palm another
   meaning, without the owner. A fist during a drag releases the button
   before the clutch takes over. The other hand has a meaning only with
   `--two-hands` (`docs/superpowers/specs/2026-12-23-two-hands-design.md`); with
   one hand in view that mode must stay identical frame for frame. The index pinch's frame counts and the
   clutch's fast path are measured on the owner's landmarks; the middle and
   ring channels deliberately keep the slower counts.
4. **Pure core, thin OS shell**: gesture, cursor and button logic must be pure
   Python (monotonic time passed in, no globals), unit-testable with fakes.
   Only the backend touches the OS.
5. **Calibrated thresholds beat magic numbers**: new thresholds go in
   `config.py` with a comment on how the value was derived (measured data
   preferred). Keep hysteresis (ENTER < EXIT) and debounce semantics.

## Conventions

- Python 3.12, type hints everywhere, dataclasses for value types,
  `str` enums for states. Frozen dataclasses for per-frame readings.
- Tests: pytest, synthetic hands via `tests/hand_factory.py`; every behavior
  change adds a regression test. Name new test files by feature
  (`test_button_double_click.py`), not by phase number.
- Commits: conventional prefixes (`feat:`, `fix:`, `docs:`, `chore:`, `test:`,
  `refactor:`). One logical change per commit.
- Do not add new phase-report files in the repo root; new design notes
  go under `docs/`. Existing phase reports live in `docs/reports/`
  (e.g. `docs/reports/PHASE_2_6_REPORT.md`). User-facing changes go in
  `CHANGELOG.md`.
- New per-frame logic goes in `app/session.py`, new OS wiring in
  `app/output_setup.py` (building) and `app/outputs.py` (posting), and `app/loop.py` stays I/O only.
- Debug overlay strings are the user's main diagnostic tool; when adding a
  state machine, expose its state and last transition reason in the panel.

## Working with the user

- The user is the sole developer and tester; real-camera validation is done by
  them on a MacBook (Apple M5, macOS 26). Give them a precise retest checklist
  when a change affects gesture feel.
- They communicate in Turkish; code, comments and docs stay in English.
- When a gesture "does not work", first ask for / add observability (state,
  timings, counters in the overlay or a local JSONL trace) before tuning
  thresholds blind.

## Known state (September 2026)

- All thirty prompts (T01–T30) are implemented and committed; the suite, ruff
  and mypy are clean. The prompt pack's status table is `docs/prompts/README.md`.
- The first real-use report (late September 2026: a pinch-drag dropping
  mid-drag in virtual mode) led to `docs/analysis/DRAG_RELIABILITY.md`. It
  found five causes (tilt, RELEASING hysteresis, dropouts, label flips,
  control-hand switch), fixed each with a regression test, and added
  pinch-end diagnostics. Its 3D thresholds come from synthetic geometry, so the
  next real trace of a drag is the first real check of them.
- The first real pose calibration showed OPEN_PALM 57% (read as POINT) and
  POINT 76% (read as FIST). `docs/analysis/POSE_CLASSIFIER.md` traced this to
  definition cliffs and single-joint angle noise and fixed both (whole-finger
  angle, pose-only landmark EMA, stricter POINT and bent-point-not-FIST gates;
  OPEN_PALM kept strict); measured on a kinematic
  hand model only, since no raw landmarks had been recorded. The next pose
  calibration should use `--trace` so `holocontrol-pose-eval` can measure
  the real before/after. The owner then validated it on the real camera
  (all four poses 90/90).
- A two-step activation gate (open-palm arm + confirming pinch, fist
  disarm) was built and then rejected by the owner after one real dry run;
  it is gone. `docs/analysis/INTERACTION_MODEL.md` replaced it: no
  activation, pinch = button (DOWN on the 2nd contact frame, a click's UP on
  the 2nd open frame, a drag's UP unchanged), fist = clutch with a fast path
  that stops the cursor one frame after the hand is seen closed. Measured by
  replaying the owner's real landmarks; not yet exercised on the camera.
- The first real-mouse session (2026-10-25, `docs/analysis/REAL_SESSION_2026_10.md`)
  gave 3 of 22 double-clicks. Causes: the owner's curled-finger pinch read as
  FIST (fixed with a measured tip-contact override), cursor drift during a
  press (press lock built, OFF pending data), contact readings near the
  thresholds. Next tuning MUST come from a labelled `--gesture-bench`
  trace, never from unlabelled sessions.
- The double-click path (T07–T09, T11, and the faster pinch above) is
  measured on replayed real landmarks, but a real double-click in Finder
  **has never been performed with it**. That matters more than anything else
  in this file — say it plainly.
- T20's scroll gesture (thumb-to-ring pinch) was chosen without a real T18
  pose confusion matrix: the spec's preferred option (a `TWO_FINGER` pose
  hold) needs the user's own physical calibration session to know whether
  that pose is reliable enough to build a feature on, and that session has
  not happened yet. The pinch fallback was chosen because it reuses already-
  hardened, calibrated machinery rather than an unmeasured pose, but if a
  future `--pose-calibrate` run shows `TWO_FINGER` is RELIABLE, switching the
  trigger is a self-contained change (`HandGestureTracker`/`Session`), not a
  `ScrollController` rewrite. See `config.py`'s T20 section for the same note.