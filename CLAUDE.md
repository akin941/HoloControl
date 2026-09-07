# HoloControl — Claude Code project guide

Camera-based hand-gesture control for macOS (Apple Silicon). Goal: control a
computer with bare hands, no mouse/trackpad ("Tony Stark" interaction), with
privacy and OS-input safety as hard constraints. Later: face/expression
analysis ("Jarvis" layer), other devices, 3D interfaces.

Read `docs/ROADMAP.md` for the product plan and `docs/ARCHITECTURE.md` for the
pipeline. Phase reports (`docs/reports/PHASE_*.md`) are historical engineering
logs.

`docs/prompts/` holds the implementation pack: fourteen ordered task prompts
(T01–T14) that carry M0–M2 to completion, each with exact code, tests and a
camera retest checklist. They are written to be executed by a smaller model in
a separate tool, so they are deliberately explicit. If you are asked to do one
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
uv run ruff check src tests     # lint
uv run mypy                     # type check
```

Never run the camera modes from an autonomous session unless the user asked;
`--real-cursor` moves the user's actual mouse. Prefer `--real-cursor-dry-run`
and unit tests.

## Repository map

```
src/holocontrol/
  main.py            CLI + run_loop (frame loop, wiring, real-output glue) — too big, being split
  config.py          all tunables as constants; every threshold has a comment with its rationale
  vision/            camera (latest-frame thread), MediaPipe wrapper, landmarks, model_store, debug_view (OpenCV overlay)
  gestures/          geometry (features), detector (pose scores), state_machine (pinch FSM + per-hand tracker), calibration
  cursor/            anchor -> One Euro filter -> relative delta -> gain -> virtual cursor; robustness guards; motion calibration
  platform/          base (pure arming/mapping), button (pure L-button FSM + double-click tracker), macos_cursor (ONLY Quartz code)
tests/               synthetic-hand unit tests (tests/hand_factory.py builds landmark sets); no camera needed
pinch_profile*.json  calibrated pinch thresholds (ENTER/EXIT/LOCAL gap) for this user's camera
```

Pipeline per frame: `Camera -> HandTracker -> GestureEngine (Pose + Action)
-> CursorController (CursorSnapshot) -> RealCursorDriver / ButtonController
-> macOS backend`. Pose = static shape (OPEN_PALM / FIST / POINT / TWO_FINGER).
Action = temporal pinch event (PINCH_START / PINCH_HOLD / PINCH_RELEASE).

## Invariants (do not break)

1. **Privacy**: frames stay in memory; never write images to disk or logs;
   no network in first-party code except the hash-pinned model download in
   `vision/model_store.py`. `mediapipe` stays pinned at `0.10.21` (later wheels
   embed Clearcut telemetry, see `docs/reports/PHASE_2_6_REPORT.md`).
   Re-verify before any bump.
2. **OS input is opt-in and minimal**: only `platform/macos_cursor.py` may
   import Quartz; it is lazily imported and used only behind `--real-cursor` /
   `--real-left-button`. Allowed calls today: cursor warp, left down/up/dragged,
   click-state field. No keyboard, scroll, right button, global event taps or
   `pyautogui` without an explicit roadmap step and a safety review.
3. **Never a stuck button / never a jump**: every hand-loss, ownership switch,
   mapping guard, backend failure and shutdown path must release the button and
   must not warp the cursor. Real output starts UNARMED and baselines first.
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
- Keep `main.py` from growing; new wiring belongs in a session/pipeline
  module (see roadmap M1).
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

- Phases 4.1–4.2.3 (left button, drag, double-click compensation, ~48 tests)
  exist as **uncommitted changes in the main checkout**; commit them before
  new feature work (roadmap M0).
- Open problem: double-click via two pinches is unreliable. Analysis and
  fix plan: `docs/analysis/DOUBLE_CLICK.md`.
