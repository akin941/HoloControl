"""Sensors other than cameras: the adapter interface and a recording player.

To support a real lidar or distance sensor, write a class with this shape and
register it; nothing else changes:

    class MyLidar:
        def __init__(self, config: SensorConfig, rig: Rig) -> None: ...
        def poll(self, t: float) -> list[RangeReading]: ...
        def close(self) -> None: ...

    register_sensor_type("my_lidar", MyLidar)

Each sensor is opened, polled and closed on threads of its own, away from the
frame loop. A ``poll`` that waits for its device only makes that one sensor go
stale. It stamps readings with the caller's ``t`` or earlier.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from holocontrol.spatial.readings import (
    RangeReading,
    from_distance,
    from_lidar_scan,
    from_point_cloud,
)
from holocontrol.spatial.rig import Rig, RigError, SensorConfig
from holocontrol.toml_checks import number


class RangeSensor(Protocol):
    def poll(self, t: float) -> list[RangeReading]:
        """Readings that arrived since the last call."""
        ...

    def close(self) -> None: ...


SENSOR_TYPES: dict[str, Callable[[SensorConfig, Rig], RangeSensor]] = {}


def register_sensor_type(name: str, factory: Callable[[SensorConfig, Rig], RangeSensor]) -> None:
    if name in SENSOR_TYPES:
        raise ValueError(f"sensor type {name!r} is already registered")
    SENSOR_TYPES[name] = factory


def open_sensor(sensor: SensorConfig, rig: Rig) -> RangeSensor:
    return SENSOR_TYPES[sensor.type](sensor, rig)


class ReplaySensor:
    """Plays a JSON Lines recording as if the sensor were attached.

    One object per line, ``t`` in seconds, in the sensor's own frame:

    - ``{"t": 0, "kind": "scan", "start_deg": 0, "step_deg": 1, "ranges": [2.1, null]}``
    - ``{"t": 0, "kind": "points", "points": [[x, y, z], ...]}``
    - ``{"t": 0, "kind": "distance", "distance": 1.2, "beam_deg": 20}``

    ``null`` means nothing in range. Settings: ``path``, ``range`` (how many
    metres that sensor sees) and ``loop = true``. A recorded point cloud finds
    obstacles but does not vouch for free space.
    """

    def __init__(self, sensor: SensorConfig, rig: Rig) -> None:
        path, loop = sensor.options.get("path"), sensor.options.get("loop", False)
        unknown = set(sensor.options) - {"path", "loop", "range"}
        if unknown or not isinstance(path, str) or not isinstance(loop, bool):
            raise RigError(
                f"sensor {sensor.name!r}: a replay takes path = \"file.jsonl\", range = metres "
                "and loop = true/false"
            )
        self._range = number(sensor.options, "range", 0.0, f"sensor {sensor.name!r}")
        if self._range <= 0:
            raise RigError(f"sensor {sensor.name!r} needs range, how many metres it can see")
        self._sensor, self._rig, self._loop = sensor, rig, loop
        self._rows = self._load(rig.folder / path)
        self._times = [float(row["t"]) - float(self._rows[0]["t"]) for row in self._rows]
        # Between the last row and the first one again: one typical gap.
        self._period = self._times[-1] + (
            self._times[-1] / (len(self._times) - 1) if len(self._times) > 1 else 0.1
        ) or 0.1
        self._start: float | None = None
        self._next = 0

    def _load(self, path: Path) -> list[dict[str, Any]]:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise RigError(f"cannot read recording {path}: {exc.strerror}") from exc
        rows: list[dict[str, Any]] = []
        for position, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                self._reading(row, 0.0)
                if rows and float(row["t"]) < float(rows[-1]["t"]):
                    raise ValueError("time goes backwards")
            except (ValueError, KeyError, TypeError) as exc:
                raise RigError(f"{path}:{position}: not a usable reading: {exc}") from exc
            rows.append(row)
        if not rows:
            raise RigError(f"recording {path} is empty")
        return rows

    def _reading(self, row: dict[str, Any], t: float) -> RangeReading:
        name, mount, kind = self._sensor.name, self._sensor.mount, row["kind"]
        float(row["t"])
        if kind == "scan":
            ranges = np.array([math.inf if r is None else float(r) for r in row["ranges"]])
            degrees = float(row["start_deg"]) + float(row["step_deg"]) * np.arange(len(ranges))
            return from_lidar_scan(name, t, np.radians(degrees), ranges, mount, max_range=self._range)
        if kind == "points":
            return from_point_cloud(
                name, t, np.array(row["points"], dtype=float), mount, self._rig.band
            )
        if kind == "distance":
            value = row["distance"]
            return from_distance(
                name, t, None if value is None else float(value), mount,
                beam_deg=float(row.get("beam_deg", 20.0)), max_range=self._range,
            )
        raise ValueError(f"unknown kind {kind!r}")

    def poll(self, t: float) -> list[RangeReading]:
        if self._start is None or t < self._start:
            self._start, self._next = t, 0
        if self._loop and t - self._start >= self._period:
            # Join the current round instead of replaying every one missed.
            self._start += self._period * math.floor((t - self._start) / self._period)
            self._next = 0
        due = []
        while self._next < len(self._rows) and self._times[self._next] <= t - self._start + 1e-9:
            due.append(
                self._reading(self._rows[self._next], self._start + self._times[self._next])
            )
            self._next += 1
        return due

    def close(self) -> None:
        pass


register_sensor_type("replay", ReplaySensor)
