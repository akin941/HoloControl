# TASK T12 — Extract a testable `Session` from `main.py`

## Goal

`run_loop` is about 400 lines and holds roughly thirty local variables. It
wires the camera, the gesture engine, the cursor, the real output, the button,
the double-click tracker, the trace and the overlay in one function, so none
of that logic can be tested or reused. Extract the per-frame pipeline into a
`Session` class that takes hands and returns decisions, with no camera, no
window and no OS.

**This is a pure refactor. Behaviour must not change at all.**

Depends on T06 (the replay harness is what proves nothing changed).

## Work in six commits

Do the sub-steps in order. Run the full suite after each one and commit
before starting the next. If a sub-step fails, fix it before continuing —
do not carry a broken state forward.

## Step 0 — Record the golden output first

Before touching anything:

```bash
uv run holocontrol-replay ~/holo_after_T09.jsonl > /tmp/golden_before.txt
uv run holocontrol-replay ~/holo_after_T09.jsonl --double-click-report >> /tmp/golden_before.txt
uv run pytest -q | tail -1
```

Keep `/tmp/golden_before.txt`. After every sub-step, regenerate it and
`diff` against the original. **The diff must be empty.** If it is not, you
changed behaviour — revert that sub-step and report.

If the user has no trace, generate one from the synthetic sequence in
`tests/test_replay.py` and use that as the golden input instead.

## Step 1 — Create the package skeleton

Create `src/holocontrol/app/__init__.py`:

```python
"""Application layer: session pipeline, OS output wiring and the CLI.

The layers below (vision, gestures, cursor, platform) stay independent and
pure.  This package is where they are composed:

* ``session.py`` -- the per-frame pipeline as a class, driven by hands and
  timestamps.  No camera, no window, no OS input: it is what the live loop,
  the replay tool and the tests all call.
* ``outputs.py`` -- real cursor and button wiring, including the emergency
  release policy and the dry-run fakes.
* ``loop.py``    -- the live loop: camera, window, keyboard, trace.
* ``cli.py``     -- argument parsing and mode dispatch.
"""

from __future__ import annotations
```

Commit: `refactor: add app package skeleton`.

## Step 2 — Move the dry-run fakes and the real-output wiring

Create `src/holocontrol/app/outputs.py` and move into it, unchanged:

- `_DryRunOutput` (rename to `DryRunCursorOutput`)
- `_DryRunButtonOutput` (rename to `DryRunButtonOutput`)

Then add a class that owns the real-output objects and the emergency policy
that currently lives inline in the loop:

```python
@dataclass
class ButtonEmergency:
    """Why the button had to be released outside a normal PINCH_RELEASE."""

    triggered: bool = False
    reason: str = ""


class RealOutput:
    """Owns the real cursor and button backends and the safety policy.

    Construction is the only place that may fail; every per-frame method is
    safe to call whether or not the backends exist.  The emergency policy
    lives here rather than in the loop so it is unit-testable: hand loss, a
    genuine ownership switch, a mapping guard or a disabled driver must each
    release the button exactly once.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        dry_run: bool,
        button_enabled: bool,
    ) -> None: ...

    def emergency_reason(self, snapshot, driver_disabled: bool) -> ButtonEmergency:
        """Pure decision: should the button be force-released this frame?"""

    def move(self, delta_points, *, dragged: bool) -> bool: ...
    def press(self, click_state: int) -> None: ...
    def release(self, click_state: int) -> None: ...
    def warp_to(self, position) -> None: ...
    def close(self) -> None:
        """Release a held button, then close both backends.  Never raises."""
```

Copy the existing behaviour exactly, including which exceptions are caught
and which counters are incremented. `emergency_reason` must be pure so it can
be tested without any backend.

Update `main.py` to import from the new module. Verify the golden diff is
empty. Commit: `refactor: move real output wiring into app.outputs`.

## Step 3 — Create `Session`

Create `src/holocontrol/app/session.py`:

```python
@dataclass(frozen=True)
class SessionFrame:
    """Everything one processed frame produced."""

    seq: int
    t: float
    dt: float
    readings: dict[str, GestureReading]
    cursor: CursorSnapshot
    action: Action
    """The control hand's action this frame."""
    real_frame: RealCursorFrame | None = None
    button_event: str = "NONE"
    button_state: str = "UP"
    click_state: int = 1
    double_click_reason: str = "FIRST_CLICK"
    double_click_age_ms: float = 0.0
    double_click_distance: float = 0.0
    snapped: bool = False
    emergency: str = ""
    drag_suppressed: bool = False


class Session:
    """The per-frame pipeline: hands in, decisions out.

    Holds the gesture engine, the cursor controller, the button state
    machine, the double-click tracker and the drag gate.  It performs no I/O:
    the caller supplies hands and timestamps and applies the returned
    decisions to whatever output it has (the real OS, a fake, or nothing).
    That is what makes the same code path testable, replayable and live.
    """

    def __init__(
        self,
        *,
        profile: CalibrationProfile | None = None,
        mirror: bool = True,
        button_enabled: bool = False,
    ) -> None: ...

    def step(self, hands: list[Hand], t: float, dt: float, seq: int = 0) -> SessionFrame:
        ...
```

Move into `step()`, in the same order they run today:

1. `gesture_engine.set_primed(...)` — but take the primed decision from the
   click tracker using the passed-in `t`, not `time.monotonic()`. This is the
   one place where the refactor removes a clock call, and it is what lets
   replay share the code. Note it in your report.
2. `readings = self._engine.update(hands)`
3. mirroring into `display_hands`
4. `cursor = self._controller.update(display_hands, readings, dt)`
5. control-hand selection and `action`
6. the target panel and drag demo updates
7. the button decision, the emergency check, the click decision
8. build and return `SessionFrame`

`Session` must not import `cv2`, `numpy` for frames, `mediapipe` or `Quartz`.
It returns decisions; the caller performs them.

The caller applies the output. Keep that ordering identical to today:
movement first (with the drag gate), then the button, then the snap before
the press.

Verify the golden diff. Commit: `refactor: extract Session from run_loop`.

## Step 4 — Rewrite the loop on top of `Session`

Create `src/holocontrol/app/loop.py` holding `run_loop`, now roughly:

```
open camera and tracker
build Session, RealOutput, DebugView, TraceWriter
loop:
    wait for a new frame
    hands = tracker.detect(...)
    frame = session.step(hands, t, dt, seq)
    apply frame to RealOutput
    write the trace record
    draw the overlay
    handle keys
finally:
    close everything (RealOutput.close first)
```

Target: under 150 lines. The measurement meters, the key handling and the
mirroring of the preview image stay here — they are I/O concerns.

Verify the golden diff. Commit: `refactor: rebuild the live loop on Session`.

## Step 5 — Move the CLI

Create `src/holocontrol/app/cli.py` with `main()` (the argparse block and the
mode dispatch) and move `run_pinch_calibrate` / `run_cursor_calibrate` into
`src/holocontrol/app/calibration_cli.py` unchanged.

`src/holocontrol/main.py` becomes a thin shim so the console script and any
existing import keep working:

```python
"""Entry point shim.  The implementation lives in holocontrol.app."""

from __future__ import annotations

from holocontrol.app.cli import main

__all__ = ["main"]

if __name__ == "__main__":
    main()
```

Check `pyproject.toml` still points `holocontrol = "holocontrol.main:main"`
and that `uv run holocontrol --help` works.

Verify the golden diff. Commit: `refactor: move the CLI into app.cli`.

## Step 6 — Make replay use `Session`

`replay.py` currently duplicates the pipeline. Replace its inner loop with:

```python
    session = Session(profile=profile, mirror=mirror, button_enabled=True)
    for record in frames:
        hands = hands_from_record(record)
        frame = session.step(hands, t=record["t"], dt=record["dt"], seq=record["seq"])
        ...
```

This is the payoff: replay and the live application now run identical code,
so a replay test genuinely protects the live path.

Verify the golden diff one final time. It must still be empty — that is the
proof that the whole refactor changed nothing.

Commit: `refactor: replay now drives the same Session as the live loop`.

## Step 7 — Tests for the new seam

Create `tests/test_session.py`:

1. `test_step_returns_a_frame_for_an_empty_hand_list` — no hands must not
   raise and must report an inactive cursor.
2. `test_step_emits_pinch_start_then_left_down` — feed the synthetic pinch
   sequence from `tests/test_replay.py`, assert the `SessionFrame` sequence
   contains `LEFT_DOWN` then `LEFT_UP`.
3. `test_session_never_reads_the_clock` — assert with `grep`-style source
   inspection, or by monkeypatching `time.monotonic` to raise, that a
   `Session.step` call does not call it.
4. `test_session_imports_no_os_modules` — read
   `src/holocontrol/app/session.py` and assert `"Quartz"`, `"cv2"` and
   `"mediapipe"` do not appear.
5. `test_emergency_reason_on_hand_loss` — `RealOutput.emergency_reason` with
   an inactive snapshot returns triggered with a hand-loss reason.
6. `test_emergency_reason_on_ownership_switch` — a `HAND_SWITCH` state with
   `OWNERSHIP_SWITCH` triggers; a `LABEL_FLIP_CONTINUITY` one does not.
   This distinction is a real safety behaviour; make sure it survived.
7. `test_close_releases_a_held_button` — a `RealOutput` with a held button
   releases exactly once on `close()`, even if the backend raises.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol --help
uv run holocontrol-replay ~/holo_after_T09.jsonl > /tmp/golden_after.txt
diff /tmp/golden_before.txt /tmp/golden_after.txt && echo "IDENTICAL"
wc -l src/holocontrol/app/*.py src/holocontrol/main.py
```

## DONE WHEN

- [ ] `main.py` is under 20 lines
- [ ] `app/loop.py` is under 150 lines
- [ ] `Session.step` is the only place the per-frame pipeline exists
- [ ] Replay and the live loop share it
- [ ] The golden replay output is byte-identical before and after
- [ ] Seven new tests pass, full suite passes

## FORBIDDEN

- Do not change any threshold, any state machine or any decision order.
- Do not "improve" anything while moving it. Copy first; if you spot a bug,
  write it in your report and leave it.
- Do not delete `main.py`; the console script and existing docs reference it.
- Do not do all six sub-steps in one commit.

## User checklist (kamera testi — bu adımı sen yap)

Refactor sonrası davranış birebir aynı olmalı. Doğrula:

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_v2.json
```

1. İmleç hareketi, tek tık, çift tık, sürükleme: hepsi eskisi gibi mi?
2. `q` ile çıkışta buton basılı kalmıyor mu?
3. Bir fark hissedersen söyle — refactor'ın hiçbir şeyi değiştirmemesi
   gerekiyordu, fark varsa bir hata var.
