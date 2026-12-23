"""Runtime capability set with a safety policy (T26).

Capabilities used to be argparse flags, fixed for the life of the process.
They are now state, so a future control UI (T27/T28) can grant and revoke
them while the program runs. Every rule that keeps the set safe lives here
rather than in the callers, because a caller that forgets one produces a
mouse the user cannot stop.

Pure: no OS calls, no clock, no I/O.  Changing the set returns a report of
what actually changed and why; the caller (Session, RealOutput, the loop)
performs the consequences -- releasing a held button when mouse_buttons is
revoked, skipping the pipeline when hand_tracking is off.

There is no activation gate above this set any more
(docs/analysis/INTERACTION_MODEL.md): with real output on, a visible hand
controls the pointer. With --control-server these capabilities are the
switches that turn that output off (cursor_move, mouse_buttons, scroll)
while it runs; without it, taking the hand out of view or quitting does.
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
    ENVIRONMENT = "environment"
    SPATIAL = "spatial"
    FIRE_WATCH = "fire_watch"
    WINDOW_CONTROL = "window_control"


#: A capability on the left cannot be enabled unless the one on the right is
#: also enabled.  Disabling a requirement cascades to everything that
#: depends on it.
REQUIRES: dict[Capability, Capability] = {
    Capability.CURSOR_MOVE: Capability.HAND_TRACKING,
    Capability.MOUSE_BUTTONS: Capability.HAND_TRACKING,
    Capability.SCROLL: Capability.HAND_TRACKING,
    Capability.WINDOW_CONTROL: Capability.HAND_TRACKING,
}

#: Turning one of these ON is a privilege increase and needs explicit
#: confirmation.  Turning any capability OFF never needs confirmation:
#: reducing capability must always be the easy direction.
#:
#: SCROLL joined this set in T20: it posts real OS scroll-wheel events same
#: as MOUSE_BUTTONS posts real clicks, so the control-server API (a valid
#: token being the only other gate) must not be able to turn it on silently.
#:
#: ENVIRONMENT drives nothing, but it reports on other people in view, so it
#: is as deliberate a choice as face tracking. SPATIAL may open more cameras.
#: FIRE_WATCH only needs it to be a deliberate choice, like every other look at
#: the camera beyond the hands. WINDOW_CONTROL moves other programs' windows.
NEEDS_CONFIRMATION: frozenset[Capability] = frozenset(
    {
        Capability.MOUSE_BUTTONS,
        Capability.FACE_TRACKING,
        Capability.SCROLL,
        Capability.ENVIRONMENT,
        Capability.SPATIAL,
        Capability.FIRE_WATCH,
        Capability.WINDOW_CONTROL,
    }
)

_DEFAULTS: dict[Capability, bool] = {
    Capability.HAND_TRACKING: True,
    Capability.FACE_TRACKING: False,
    Capability.CURSOR_MOVE: False,
    Capability.MOUSE_BUTTONS: False,
    Capability.SCROLL: False,
    Capability.ENVIRONMENT: False,
    Capability.SPATIAL: False,
    Capability.FIRE_WATCH: False,
    Capability.WINDOW_CONTROL: False,
}


@dataclass(frozen=True)
class CapabilityChange:
    capability: Capability
    enabled: bool
    reason: str
    """Why this change happened: 'requested', 'dependency', or 'safety'."""


@dataclass
class ChangeReport:
    applied: list[CapabilityChange] = field(default_factory=list)
    rejected: list[tuple[Capability, str]] = field(default_factory=list)
    """(capability, human-readable reason it was refused)."""

    @property
    def changed(self) -> bool:
        return bool(self.applied)


class CapabilitySet:
    """Holds the current on/off state of every capability plus a policy."""

    def __init__(self, **initial: bool) -> None:
        self._state: dict[Capability, bool] = dict(_DEFAULTS)
        self._available: dict[Capability, bool] = dict.fromkeys(Capability, True)
        self._unavailable_reason: dict[Capability, str] = {}
        for key, value in initial.items():
            cap = Capability(key)
            self._state[cap] = bool(value)

    # -- queries ----------------------------------------------------------

    def is_enabled(self, capability: Capability) -> bool:
        return self._state[capability]

    def is_available(self, capability: Capability) -> bool:
        return self._available[capability]

    def unavailable_reason(self, capability: Capability) -> str:
        return self._unavailable_reason.get(capability, "")

    def as_dict(self) -> dict[str, bool]:
        return {cap.value: enabled for cap, enabled in self._state.items()}

    # -- availability -------------------------------------------------------

    def set_available(self, capability: Capability, available: bool, why: str = "") -> None:
        """Mark a capability as unavailable (e.g. no Accessibility permission).

        An unavailable capability can never be enabled via ``request``, and
        the reason is stored so a UI can show it instead of a switch that
        silently does nothing.  Marking something unavailable while it is
        currently enabled does not turn it off by itself; call ``request``
        to revoke it if that is also wanted.
        """
        self._available[capability] = bool(available)
        self._unavailable_reason[capability] = "" if available else why

    # -- the policy ---------------------------------------------------------

    def request(
        self,
        changes: dict[Capability, bool],
        *,
        by: str = "ui",
        confirmed: bool = False,
    ) -> ChangeReport:
        """Apply a batch of requested changes under the policy.

        Applies whatever is legal and reports what was refused and why,
        rather than discarding the whole batch because one entry was
        illegal.  Idempotent: requesting a capability's current state
        produces no entry in ``applied``.
        """
        report = ChangeReport()
        for capability, enabled in changes.items():
            if enabled == self._state[capability]:
                continue  # idempotent: already in the requested state

            if enabled:
                if not self._available[capability]:
                    reason = self._unavailable_reason.get(
                        capability, "unavailable"
                    )
                    report.rejected.append((capability, f"unavailable: {reason}"))
                    continue
                requirement = REQUIRES.get(capability)
                if requirement is not None and not self._state[requirement]:
                    report.rejected.append(
                        (capability, f"requires {requirement.value} to be enabled first")
                    )
                    continue
                if capability in NEEDS_CONFIRMATION and not confirmed:
                    report.rejected.append(
                        (capability, "needs confirmation to enable")
                    )
                    continue
                self._state[capability] = True
                report.applied.append(CapabilityChange(capability, True, "requested"))
            else:
                self._state[capability] = False
                report.applied.append(CapabilityChange(capability, False, "requested"))
                # Cascade: turning off a requirement turns off everything
                # that depends on it, so the set can never end up with
                # cursor_move enabled while hand_tracking is disabled.
                for dependent, requirement in REQUIRES.items():
                    if requirement is capability and self._state[dependent]:
                        self._state[dependent] = False
                        report.applied.append(
                            CapabilityChange(dependent, False, "dependency")
                        )
        return report
