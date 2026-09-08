# Changelog

All notable changes to HoloControl. Format based on Keep a Changelog;
this project uses semantic versioning from 0.2.0 onward.

## [Unreleased]

### Added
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