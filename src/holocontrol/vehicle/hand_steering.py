"""Steers a vehicle with one hand. Pure: messages (docs/PROTOCOL.md) in, commands out.

Close thumb and index finger and the place where they met is the middle of a stick: up is
forwards, down backwards, left and right turn. **Only while they are closed anything
moves.** Open them, lose the hand, or hear nothing for a moment, and it stops, and does
not go on before a new pinch. The commands are wishes: the governor decides.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from holocontrol import config
from holocontrol.vehicle.commands import STOP, DriveCommand, VehicleProfile


class HandSteering:
    def __init__(self, profile: VehicleProfile) -> None:
        self._profile = profile
        self._middle: tuple[float, float] | None = None
        """Where the stick was taken; ``None``: nobody holds it."""
        self._at = (0.0, 0.0)
        self._heard_at = -math.inf
        self._open_seen = False
        """The hand has been seen open: a pinch from before does not count."""

    @property
    def held(self) -> bool:
        return self._middle is not None

    def hear(self, message: Mapping[str, Any], now: float) -> None:
        """``now``: the clock of the one who steers, not that of the message."""
        self._lapse(now)
        kind = message.get("type")
        if kind == "release" or (kind == "hand" and message.get("seen") is not True):
            self._middle = None
        if kind != "state":
            return
        self._heard_at = now
        if message.get("pressed") is not True:
            self._middle, self._open_seen = None, True
            return
        try:
            x, y = float(message["x"]), float(message["y"])
        except (KeyError, TypeError, ValueError, OverflowError):
            x = y = math.nan
        if not (math.isfinite(x) and math.isfinite(y)):
            self._drop()
            return
        self._at = (x, y)
        if self._middle is None and self._open_seen:
            self._middle = (x, y)

    def lost(self) -> None:
        """The connection has ended."""
        self._drop()

    def command(self, now: float) -> DriveCommand:
        self._lapse(now)
        if self._middle is None:
            return STOP
        up = self._stick(self._middle[1] - self._at[1])
        left = self._stick(self._middle[0] - self._at[0])
        p = self._profile
        return DriveCommand(up * p.max_speed, left * p.max_turn * config.STEERING_TURN_SHARE)

    def _lapse(self, now: float) -> None:
        if not 0.0 <= now - self._heard_at <= config.STEERING_SILENT_SECONDS:
            self._drop()

    def _drop(self) -> None:
        """Whoever still pinches has to open the hand first."""
        self._middle, self._open_seen = None, False

    @staticmethod
    def _stick(offset: float) -> float:
        """-1 to 1. Nothing happens near the middle: a hand is never quite still."""
        size = (abs(offset) - config.STEERING_DEAD) / (config.STEERING_FULL - config.STEERING_DEAD)
        return math.copysign(min(1.0, max(0.0, size)), offset)
