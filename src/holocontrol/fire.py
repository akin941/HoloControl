"""Decides when signs of fire or smoke, look after look, deserve a warning.

A single picture proves little: a sunset or a lamp can look like a flame. This
module asks for the same sign in most looks over several seconds.

Advisory only. It is a hint and never a replacement for a smoke detector, and
like all perception it must not influence the mouse (tests/test_fire.py).

Pure: time is passed in, no picture reaches it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from holocontrol import config
from holocontrol.environment import Box

FIRE = "fire"
SMOKE = "smoke"
KINDS = (FIRE, SMOKE)

CLEAR = "clear"
SUSPECTED = "suspected"
WARNING = "warning"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class FireLook:
    """What one look at the picture showed."""

    scores: dict[str, float]
    """Per kind, 0 to 1: how much the most suspicious part looked like it."""
    signs: frozenset[str] = frozenset()
    """The kinds whose score passed the classifier's own threshold."""
    where: dict[str, Box] = field(default_factory=dict)
    """Per sign, the most suspicious part of the picture."""


@dataclass(frozen=True)
class FireState:
    kind: str
    state: str = UNKNOWN
    """``unknown`` (not looked recently), ``clear``, ``suspected``, ``warning``."""
    score: float = 0.0
    where: Box | None = None
    seconds: float = 0.0
    """How long the sign has been there."""


@dataclass(frozen=True)
class FireEvent:
    kind: str
    warning: bool
    """True when a warning starts, False when it ends."""
    t: float


@dataclass
class _Trace:
    looks: deque[tuple[float, bool]] = field(
        default_factory=lambda: deque(maxlen=config.FIRE_LOOKS)
    )
    score: float = 0.0
    where: Box | None = None
    since: float | None = None
    """When the present run of signs began; None without any."""
    quiet_since: float | None = None
    """First of the unbroken row of looks without a sign."""
    warning: bool = False


class FireWatch:
    def __init__(self) -> None:
        self._traces = {kind: _Trace() for kind in KINDS}

    def update(self, look: FireLook, t: float) -> list[FireEvent]:
        """Take one look. Looks must come in order; a clock set back starts over."""
        events = []
        for kind, trace in self._traces.items():
            if trace.looks and t < trace.looks[-1][0]:
                trace = self._traces[kind] = _Trace()
            paused = not trace.looks or t - trace.looks[-1][0] > config.FIRE_STALE_SECONDS
            sign = kind in look.signs
            trace.score = look.scores.get(kind, 0.0)
            trace.looks.append((t, sign))
            if sign:
                trace.where = look.where.get(kind)
                trace.since = t if trace.since is None else trace.since
                trace.quiet_since = None
            elif trace.quiet_since is None or paused:
                trace.quiet_since = t
            elif trace.since is not None and t - trace.quiet_since >= config.FIRE_CLEAR_SECONDS:
                if trace.warning:
                    events.append(FireEvent(kind, False, t))
                trace.warning, trace.since, trace.where = False, None, None
            signs = sum(s for at, s in trace.looks if t - at <= config.FIRE_SPAN_SECONDS)
            if not trace.warning and signs >= config.FIRE_CONFIRM_LOOKS:
                trace.warning = True
                events.append(FireEvent(kind, True, t))
        return events

    def states(self, t: float) -> tuple[FireState, ...]:
        """The picture now. Without a recent look nothing is known, but a warning
        is not dropped just because the camera stopped."""
        states = []
        for kind, trace in self._traces.items():
            looked = bool(trace.looks) and 0.0 <= t - trace.looks[-1][0] <= config.FIRE_STALE_SECONDS
            if trace.warning:
                state = WARNING
            elif not looked:
                state = UNKNOWN
            else:
                state = CLEAR if trace.since is None else SUSPECTED
            seconds = 0.0 if trace.since is None else max(0.0, t - trace.since)
            states.append(FireState(kind, state, trace.score, trace.where, seconds))
        return tuple(states)
