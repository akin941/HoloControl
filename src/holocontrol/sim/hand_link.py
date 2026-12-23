"""Connects the simulator to ``holocontrol --intents`` (docs/PROTOCOL.md)."""

from __future__ import annotations

import json
import socket
import time
from collections.abc import Callable
from pathlib import Path

from holocontrol.vehicle.commands import DriveCommand, VehicleProfile
from holocontrol.vehicle.hand_steering import HandSteering

_LONGEST_LINE = 65536


class HandLink:
    """``wish`` never waits. Without a connection it is the command to stand still."""

    def __init__(
        self, path: Path, profile: VehicleProfile, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.steering = HandSteering(profile)
        self._clock, self._rest = clock, b""
        self._connection: socket.socket | None = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._connection.connect(str(path))
        except OSError:
            self._connection.close()
            raise
        self._connection.setblocking(False)

    @property
    def connected(self) -> bool:
        return self._connection is not None

    def wish(self, _t: float) -> DriveCommand:
        self._listen()
        return self.steering.command(self._clock())

    def _listen(self) -> None:
        while self._connection is not None:
            try:
                data = self._connection.recv(_LONGEST_LINE)
            except BlockingIOError:
                return
            except OSError:
                data = b""
            if not data:
                self.close()
                return
            *lines, self._rest = (self._rest + data).split(b"\n")
            if len(self._rest) > _LONGEST_LINE:
                self.close()  # that is no HoloControl
                return
            for line in lines:
                try:
                    message = json.loads(line)
                except (ValueError, RecursionError):
                    message = None
                if isinstance(message, dict):
                    self.steering.hear(message, self._clock())
                else:
                    self.steering.lost()

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        self.steering.lost()
