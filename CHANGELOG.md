# Changelog

All notable changes to HoloControl. Format based on Keep a Changelog;
this project uses semantic versioning from 0.2.0 onward.

## [Unreleased]

### Changed
- **Activation is now two-step.** An open palm held still only ARMS real
  output; a new thumb-index pinch within 2.5 s ACTIVATES it. That confirming
  pinch is consumed and never clicks. Holding a fist for 1.5 s disarms, and
  so does having no hand in view for 3 s. Previously an open palm alone
  engaged, the next pinch clicked, and control stayed on indefinitely with no
  hand in view. States are now DISARMED / ARMING / ARMED / ACTIVE. See
  `docs/analysis/ACTIVATION.md`.

### Fixed
- Any emergency button release (hand lost, disarm, `mouse_buttons` revoked)
  also disabled the real button backend until restart, so clicks silently
  stopped working. Only a backend whose release actually fails is disabled
  now.
- Pose classifier: an ordinary relaxed open hand read as POINT (or
  TWO_FINGER), and a slightly bent pointing index read as FIST -- long
  enough, under landmark noise, to trigger the disengage hold. Root causes:
  a binary extended/not-extended finger test with no "relaxed" state, and a
  single-joint PIP angle that a few millimetres of landmark noise swings by
  8-14 degrees. Fingers are now measured over the whole finger, the pose
  classifier sees temporally smoothed landmarks (pinch timing unchanged),
  POINT requires the other three fingers genuinely folded, and a half-bent
  index over three folded fingers is no longer a FIST. OPEN_PALM (the engage
  gesture) deliberately keeps its strict all-fingers-extended definition, and
  the fist escape and TWO_FINGER behave as before; both are covered by
  non-regression tests. See `docs/analysis/POSE_CLASSIFIER.md`.
- Pose calibration now measures the same smoothed scores the runtime
  compares against its thresholds (it used single-frame raw scores).
- Pose calibration could save an impossible `pose_min_margin` (>= 1.0) when
  some frames were confidently misclassified, which made every pose --
  including the engage (open palm) and disengage (fist) gestures -- read as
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
- Activation diagnostics on the overlay (`GATE` lines), in the trace (`gate`
  record and header), the structured log and the session summary; replay
  rebuilds the gate. Scenarios can opt into the gate (`"gate": true`).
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