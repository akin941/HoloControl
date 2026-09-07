# Changelog

All notable changes to HoloControl. Format based on Keep a Changelog;
this project uses semantic versioning from 0.2.0 onward.

## [Unreleased]

### Added
- Pinch calibration now measures the contact signal's frame-to-frame noise
  and widens EXIT so the hysteresis gap always clears it. Existing profiles
  should be recalibrated:
  `uv run holocontrol --pinch-calibrate --save-profile pinch_profile.json`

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
