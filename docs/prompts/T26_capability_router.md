# TASK T26 — Runtime capabilities instead of startup flags

## Goal

Every capability is decided once at launch by an argparse flag. Make them
runtime state that can be turned on and off while the program runs, with a
safety policy that stops the set from ever reaching an unsafe combination.

Depends on T17 (the engage gate) and T25 (logging).

## Design

Five capabilities, one object, one place that enforces the rules.

| Capability | Effect when on | Default |
|---|---|---|
| `hand_tracking` | run the hand landmarker | on |
| `face_tracking` | run the face landmarker (T29) | off |
| `cursor_move` | post real cursor movement | off |
| `mouse_buttons` | post real left and right button events | off |
| `scroll` | post real scroll events | off |

## Step 1 — The pure module

Create `src/holocontrol/capabilities.py`:

```python
"""Runtime capability set with a safety policy.

Capabilities used to be argparse flags, fixed for the life of the process.
They are now state, so the control UI can grant and revoke them while the
program runs.  Every rule that keeps the set safe lives here rather than in
the callers, because a caller that forgets one produces a mouse the user
cannot stop.

Pure: no OS calls, no clock, no I/O.  Changing the set returns a report of
what actually changed, and the caller performs the consequences.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Capability(str, Enum):
    HAND_TRACKING = "hand_tracking"
    FACE_TRACKING = "face_tracking"
    CURSOR_MOVE = "cursor_move"
    MOUSE_BUTTONS = "mouse_buttons"
    SCROLL = "scroll"


#: Capabilities that cannot be on unless the key is also on.
REQUIRES: dict[Capability, Capability] = {
    Capability.CURSOR_MOVE: Capability.HAND_TRACKING,
    Capability.MOUSE_BUTTONS: Capability.HAND_TRACKING,
    Capability.SCROLL: Capability.HAND_TRACKING,
}

#: Turning these on is a privilege increase and needs explicit confirmation.
NEEDS_CONFIRMATION: frozenset[Capability] = frozenset(
    {Capability.MOUSE_BUTTONS, Capability.FACE_TRACKING}
)


@dataclass(frozen=True)
class CapabilityChange:
    capability: Capability
    enabled: bool
    reason: str
    """Why: 'requested', 'dependency', 'unavailable', 'safety'."""


@dataclass
class ChangeReport:
    applied: list[CapabilityChange] = field(default_factory=list)
    rejected: list[tuple[Capability, str]] = field(default_factory=list)
    """(capability, human-readable reason it was refused)"""

    @property
    def changed(self) -> bool: ...


class CapabilitySet:
    def __init__(self, **initial: bool) -> None: ...

    def is_enabled(self, capability: Capability) -> bool: ...

    def as_dict(self) -> dict[str, bool]: ...

    def set_available(self, capability: Capability, available: bool, why: str = "") -> None:
        """Mark a capability as unavailable, e.g. no Accessibility permission.

        An unavailable capability can never be enabled, and the reason is
        reported to the UI so the user learns what to fix instead of clicking
        a switch that silently does nothing.
        """

    def request(
        self,
        changes: dict[Capability, bool],
        *,
        by: str = "ui",
        confirmed: bool = False,
    ) -> ChangeReport:
        """Apply a set of changes under the policy.  Returns what happened."""
```

### The policy, implement exactly

1. **Dependencies.** Enabling a capability whose requirement is off is
   rejected with a message naming the requirement. Disabling a requirement
   cascades: everything that depends on it is turned off in the same report,
   each with reason `dependency`.
2. **Confirmation.** Turning a `NEEDS_CONFIRMATION` capability **on** without
   `confirmed=True` is rejected. Turning anything **off** never needs
   confirmation. Reducing capability must always be the easy direction.
3. **Availability.** A capability marked unavailable is rejected with the
   stored reason.
4. **Idempotence.** Requesting the state a capability already has produces no
   entry in `applied`.
5. **Atomicity of the report, not the state.** Apply what is legal and report
   what was refused; do not throw away legal changes because one was illegal.
   The UI shows both.

Every applied change is logged through T25's `log_event` with source
`capability`, including the `by` tag. Do the logging in the caller, not in
this module, so it stays pure — the caller has the report.

## Step 2 — Consume it

**`RealOutput`**: before movement, check `cursor_move`; before a button event,
check `mouse_buttons`; before scroll, check `scroll`. When `mouse_buttons` is
revoked while a button is down, release it first — add a method
`on_capability_revoked(capability)` that performs exactly that, and call it
from the loop when the report says the button capability went off.

**`Session`**: skip the gesture pipeline entirely when `hand_tracking` is off,
returning a frame that says so, so the UI can show "tracking off" rather than
a frozen cursor.

**Precedence, and state it in a comment where the check happens**: the engage
gate (T17) sits above the capability set. Disengaged means no OS output no
matter what is enabled. A capability toggle must never imply engagement.

## Step 3 — CLI becomes initial state

The existing flags now seed the set instead of gating the code:

- `--real-cursor` -> `cursor_move` on
- `--real-left-button` -> `mouse_buttons` on
- `--real-scroll` -> `scroll` on (once T20 lands)

Add `--capabilities` printing the effective set and exiting. Keep the
existing flag validation (`--real-left-button` still requires
`--real-cursor`), implemented now as the dependency rule rather than a
special case in `cli.py`.

## Step 4 — Availability probing at startup

At startup, if real output is requested but the platform reports it cannot
post events, call `set_available(..., False, "Accessibility permission not granted")`.
The user then sees a disabled switch with the reason instead of a switch that
does nothing.

## Step 5 — Show it

Add a `CAPABILITIES` block to the debug overlay listing each capability and
its state, with unavailable ones marked. Add the set to the trace header and
to every frame record (a compact integer bitmask is fine; document the bits).

## Step 6 — Tests

Create `tests/test_capabilities.py`:

1. `test_defaults_are_hand_tracking_only`
2. `test_enabling_cursor_move_without_hand_tracking_is_rejected`
3. `test_disabling_hand_tracking_cascades_to_dependents`
4. `test_cascade_reports_dependency_as_the_reason`
5. `test_mouse_buttons_requires_confirmation_to_enable`
6. `test_mouse_buttons_needs_no_confirmation_to_disable`
7. `test_face_tracking_requires_confirmation_to_enable`
8. `test_unavailable_capability_cannot_be_enabled_and_reports_why`
9. `test_idempotent_request_produces_no_change`
10. `test_partial_request_applies_the_legal_half`
11. `test_as_dict_round_trips`
12. `test_revoking_buttons_while_down_releases_first` — against a fake
    `RealOutput`, assert exactly one release.
13. `test_disengaged_blocks_output_even_when_all_capabilities_are_on` — the
    precedence rule.
14. `test_session_skips_the_pipeline_when_hand_tracking_is_off`

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol --capabilities
uv run holocontrol --real-left-button   # must still be rejected without --real-cursor
```

## DONE WHEN

- [ ] Capabilities are runtime state with dependency, confirmation and
      availability rules in one place
- [ ] Revoking the button capability releases a held button
- [ ] The engage gate still overrides everything
- [ ] Old flags still work, now as initial state
- [ ] Fourteen tests pass, full suite passes

## FORBIDDEN

- Do not make turning a capability off require confirmation.
- Do not let `capabilities.py` import anything from `platform/` or call the OS.
- Do not remove the engage gate's precedence.

## Commit

```bash
git add -A
git commit -m "feat: runtime capability set replaces startup-only flags

Hand tracking, face tracking, cursor movement, mouse buttons and scroll are
now state that can be granted and revoked while the program runs, with the
dependency, confirmation and availability rules in one pure module rather
than scattered through the callers. Revoking the button capability releases
a held button, an unavailable capability reports why instead of silently
doing nothing, and the engage gate still overrides the whole set. The
existing flags seed the initial state."
```
