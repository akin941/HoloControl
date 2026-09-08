# TASK T17 — Engage / disengage: an explicit on-off switch

## Goal

Right now, launching with `--real-cursor` means the hand controls the mouse
from the moment tracking arms, and there is no way to stop except quitting.
Worse, once the user clicks into another application the HoloControl window
loses focus, so the `q` key stops working and only Ctrl-C in the terminal
remains. Add a deliberate engage/disengage gesture and start disengaged.

This is a safety feature. Treat it as one.

## Design

Two distinct held gestures, so neither can happen by accident:

- **Engage**: an open palm, held nearly still, for
  `CONTROL_ENGAGE_HOLD_SECONDS`. Stillness is required because normal cursor
  control moves an open hand constantly.
- **Disengage**: a fist, held for `CONTROL_DISENGAGE_HOLD_SECONDS`. This is a
  natural escalation of the existing clutch: a brief fist already freezes the
  cursor, a long one turns control off.

While disengaged, everything still runs: the camera, the gesture engine, the
virtual cursor and the overlay. Only the real OS output is withheld, so the
user can see that tracking works before handing over the mouse.

## Step 1 — Config

Add to `src/holocontrol/config.py`:

```python
# ------------------------------------------------------------------ #
# Control gate: explicit engage / disengage
# ------------------------------------------------------------------ #

# When real output is enabled the session starts DISENGAGED and the user must
# engage deliberately.  Without this the mouse is taken over the moment
# tracking arms, and once the user clicks into another application the
# HoloControl window loses focus, so the quit key no longer works.
CONTROL_GATE_ENABLED: bool = True

# Engage: an open palm held nearly still.  Stillness is required because
# normal cursor control moves an open hand constantly, so a moving open palm
# must never engage.
CONTROL_ENGAGE_HOLD_SECONDS: float = 1.5
CONTROL_ENGAGE_MAX_SPEED: float = 0.15  # normalized units/sec

# Disengage: a fist held for this long.  A brief fist is already the cursor
# clutch, so this is an escalation of a gesture the user knows, and holding a
# fist this long during ordinary work does not happen.
CONTROL_DISENGAGE_HOLD_SECONDS: float = 1.5
```

## Step 2 — The pure state machine

Create `src/holocontrol/control_gate.py`:

```python
"""Explicit engage / disengage gate for real OS output.

Pure: it is fed the pose, the hand speed and an elapsed time each frame and
reports whether real output is currently allowed.  It performs no I/O and
reads no clock, so the live loop, replay and tests all drive it identically.

The gate exists because handing the mouse to a camera should be a deliberate
act.  A session starts DISENGAGED, the user engages by holding an open palm
still, and disengages by holding a fist.  Any hand loss cancels an in-progress
hold but never changes the engaged state on its own -- losing tracking for a
moment must not silently turn control off, and must not turn it on.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from holocontrol import config
from holocontrol.gestures.types import Pose


class ControlState(str, Enum):
    DISENGAGED = "DISENGAGED"
    ENGAGING = "ENGAGING"
    ENGAGED = "ENGAGED"
    DISENGAGING = "DISENGAGING"


@dataclass(frozen=True)
class GateStatus:
    state: ControlState
    output_allowed: bool
    progress: float
    """0.0 to 1.0 while a hold is in progress, else 0.0."""
    hint: str
    """Short text for the overlay, e.g. 'hold open palm to engage'."""
    just_changed: bool = False
    """True on the single frame the engaged state flipped."""


class ControlGate:
    def __init__(
        self,
        *,
        enabled: bool = config.CONTROL_GATE_ENABLED,
        engaged: bool = False,
        engage_seconds: float = config.CONTROL_ENGAGE_HOLD_SECONDS,
        disengage_seconds: float = config.CONTROL_DISENGAGE_HOLD_SECONDS,
        max_speed: float = config.CONTROL_ENGAGE_MAX_SPEED,
    ) -> None: ...

    @property
    def output_allowed(self) -> bool: ...

    def toggle(self) -> None:
        """Flip the engaged state immediately (keyboard shortcut)."""

    def disengage(self) -> None:
        """Force disengaged (used on shutdown and on an output failure)."""

    def update(self, pose: Pose, speed: float, dt: float, hand_present: bool) -> GateStatus:
        """Advance the gate by one frame."""
```

Rules for `update`, implement exactly:

- When `enabled` is false, always return `ENGAGED` with `output_allowed` true.
- No hand present: cancel any in-progress hold, keep the engaged state, hint
  `"no hand"`.
- Disengaged and pose is `OPEN_PALM` and `speed <= max_speed`: accumulate
  `dt`; state `ENGAGING`; progress is the fraction of `engage_seconds`
  accumulated. At or past the threshold, become `ENGAGED` with
  `just_changed` true and reset the accumulator.
- Disengaged and anything else (including a moving open palm): reset the
  accumulator to zero, state `DISENGAGED`.
- Engaged and pose is `FIST`: accumulate `dt`; state `DISENGAGING`. At the
  threshold, become `DISENGAGED` with `just_changed` true.
- Engaged and anything else: reset the accumulator, state `ENGAGED`.
- `progress` must be clamped to `[0, 1]` and must be `0.0` in the settled
  states.

Note the deliberate asymmetry: engaging requires stillness, disengaging does
not. Turning control **off** must be easy even if the hand is moving.

## Step 3 — Wire it into `Session`

`Session.__init__` gains `gate: ControlGate | None = None`; construct a
default one when real output is enabled. `SessionFrame` gains:

```python
    control_state: str = "ENGAGED"
    output_allowed: bool = True
    gate_progress: float = 0.0
    gate_hint: str = ""
```

In `step()`, after the cursor snapshot exists (so the hand speed is
available as `cursor.velocity`), call the gate and populate those fields.

Then apply the consequence, and this is the part that must be exactly right:

- When `output_allowed` is false, the frame must carry no movement and no
  button press. Suppress at the decision level, not at the output level, so
  replay shows the same thing.
- On the frame where the gate **just disengaged**, if the button was down,
  emit the emergency release. Handing control back must never leave a button
  held. Reuse the existing emergency path with the reason `"DISENGAGED"`.
- The virtual cursor keeps updating in all states; only OS output is gated.

## Step 4 — CLI and keyboard

Add to `app/cli.py`:

```
--engage-on-start     start ENGAGED instead of waiting for the engage gesture
--no-control-gate     disable the gate entirely (old behaviour, discouraged)
```

In `app/loop.py`, make the space bar call `gate.toggle()`. Keep `q` and
`Esc`. In the teardown, call `gate.disengage()` before closing the outputs.

## Step 5 — Make the state obvious in the overlay

This is the part the user actually relies on, so make it large and
unmissable, not another line in the metrics panel:

- A banner across the top of the window: `ENGAGED` on green, `DISENGAGED` on
  grey, `ENGAGING 62%` / `DISENGAGING 40%` with a progress bar while holding.
- Under it, the hint text from the gate.
- When disengaged, also draw the hint `hold an open palm still to engage`.

Add `control_state`, `output_allowed` and `gate_progress` to the trace's
frame record too.

## Step 6 — Tests

Create `tests/test_control_gate.py`:

1. `test_starts_disengaged_and_blocks_output`
2. `test_open_palm_held_still_engages_after_the_hold` — feed frames with
   `dt=0.1`; assert engagement happens at the configured threshold, not before.
3. `test_moving_open_palm_never_engages` — speed above the limit for many
   seconds leaves it disengaged. This is the false-positive guard.
4. `test_progress_reports_the_fraction_of_the_hold`
5. `test_interrupting_the_hold_resets_progress` — palm, palm, fist, palm:
   the accumulator restarts.
6. `test_fist_held_disengages`
7. `test_fist_disengages_even_while_moving` — the asymmetry is deliberate.
8. `test_hand_loss_cancels_a_hold_but_keeps_the_state` — in both directions.
9. `test_toggle_flips_immediately`
10. `test_disabled_gate_always_allows_output`
11. `test_just_changed_is_true_for_exactly_one_frame`

Add to `tests/test_session.py`:

12. `test_disengaged_session_emits_no_movement_or_button`
13. `test_disengaging_while_the_button_is_down_releases_it` — the safety case.
14. `test_virtual_cursor_still_updates_while_disengaged`

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol-replay <trace> --verify
```

The replay of an old trace will now show a disengaged session producing no
button events. That is expected: say so in your report rather than treating
it as a regression.

## DONE WHEN

- [ ] A real-output session starts disengaged unless `--engage-on-start`
- [ ] Engaging needs a still open palm; a moving one never engages
- [ ] Disengaging works even while moving, and releases a held button
- [ ] The banner makes the state unmissable
- [ ] Fourteen tests pass, full suite passes
- [ ] `control_gate.py` reads no clock and touches no OS

## FORBIDDEN

- Do not make engaging easier than the spec. A gate that engages by accident
  is worse than no gate.
- Do not let a hand loss change the engaged state.
- Do not gate the virtual cursor; the user needs to see tracking work while
  disengaged.

## Commit

```bash
git add -A
git commit -m "feat: explicit engage and disengage gate for real output

A real-output session now starts disengaged. Holding an open palm still for
1.5 s engages; holding a fist for 1.5 s disengages, and does so even while
the hand is moving, because turning control off must never be the harder
gesture. Disengaging releases a held button. The virtual cursor keeps
running in both states so the user can confirm tracking before handing over
the mouse, and a banner makes the current state unmissable."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_v2.json
```

1. Başlangıçta gerçek fare hareket etmiyor, banner `DISENGAGED` diyor mu?
2. Avucunu açıp sabit tut: ilerleme çubuğu doluyor ve `ENGAGED` oluyor mu?
3. Elini gezdirirken avucunu açık tut: yanlışlıkla devreye giriyor mu?
   Girmemeli.
4. Yumruğu 1.5 saniye tut: kontrol kapanıyor mu?
5. Bir dosyayı pinch ile tutarken yumruk yap ve bekle: buton bırakılıyor mu,
   dosya düşüyor mu? Basılı kalmamalı.
6. Normal kullanımda 5 dakika: hiç istemeden devre dışı kaldı mı?
