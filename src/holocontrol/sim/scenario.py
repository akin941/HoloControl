"""A simulator run described in a TOML file. See ``examples/sim/``."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from holocontrol import config
from holocontrol.sim.world import Drift, Obstacle, SimDetector, SimGps, SimSensor
from holocontrol.spatial.frames import Mount
from holocontrol.toml_checks import TomlError, number, reject_unknown, table
from holocontrol.vehicle.commands import PROFILES, DriveCommand, VehicleProfile

#: kind -> field of view in degrees, range in metres, readings per second, delay.
_SENSOR_DEFAULTS = {
    "lidar": (360.0, 10.0, 10.0, 0.05),
    "camera": (65.0, 8.0, 2.0, 0.3),
    "distance": (20.0, 3.0, 10.0, 0.02),
}
_MOUNT = tuple(f.name for f in fields(Mount))


@dataclass(frozen=True)
class TimedCommand:
    t: float
    command: DriveCommand


@dataclass(frozen=True)
class Scenario:
    profile: VehicleProfile
    start: tuple[float, float, float]
    """x, y in metres and yaw in radians."""
    sensors: tuple[SimSensor, ...]
    obstacles: tuple[Obstacle, ...] = ()
    goal: tuple[float, float] | None = None
    commands: tuple[TimedCommand, ...] = field(default=())
    """Used when there is no goal: each one holds until the next."""
    seconds: float = 60.0
    drift: Drift = field(default_factory=Drift)
    gps: SimGps | None = None
    detectors: tuple[SimDetector, ...] = ()
    follow: float | None = None
    """Instead of a goal: go after whoever is in front, and keep this distance."""
    localize: bool = True
    """Correct the position by what the lidar recognizes."""


def load_scenario(path: Path, *, vehicle: str | None = None, seed: int = 0) -> Scenario:
    """``vehicle`` replaces the one the file names."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TomlError(f"cannot read scenario {path}: {exc.strerror}") from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise TomlError(f"{path} is not valid TOML: {exc}") from exc
    reject_unknown(data, ("vehicle", "goal", "run", "gps", "sensor", "detector", "obstacle", "command", "follow"), str(path))

    where = f"{path}: [vehicle]"
    about = table(data.get("vehicle", {}), where)
    reject_unknown(about, ("type", "x", "y", "yaw_deg", "drift"), where)
    name = vehicle or about.get("type")
    if name not in PROFILES:
        raise TomlError(f"{where}: type must be one of {', '.join(PROFILES)}, not {name!r}")
    start = (
        number(about, "x", 0.0, where), number(about, "y", 0.0, where),
        math.radians(number(about, "yaw_deg", 0.0, where)),
    )
    drift = _drift(table(about.get("drift", {}), f"{where} drift"), f"{where} drift")
    run = table(data.get("run", {}), f"{path}: [run]")
    reject_unknown(run, ("seconds",), f"{path}: [run]")
    seconds = number(run, "seconds", 60.0, f"{path}: [run]")
    if not 0 < seconds <= 3600:
        raise TomlError(f"{path}: [run]: seconds must be between 0 and 3600")

    goal = None
    if "goal" in data:
        spot = table(data["goal"], f"{path}: [goal]")
        reject_unknown(spot, ("x", "y"), f"{path}: [goal]")
        goal = (number(spot, "x", 0.0, f"{path}: [goal]"), number(spot, "y", 0.0, f"{path}: [goal]"))
    commands = [_command(raw, w) for raw, w in _blocks(data, "command", path)]
    follow = None
    if "follow" in data:
        how = table(data["follow"], f"{path}: [follow]")
        reject_unknown(how, ("distance",), f"{path}: [follow]")
        follow = number(how, "distance", 2.5, f"{path}: [follow]")
        if not config.BEING_KEEP_METRES <= follow <= 10.0:
            raise TomlError(f"{path}: [follow]: distance must be within {config.BEING_KEEP_METRES:g} to 10")
    if (goal is not None) + bool(commands) + (follow is not None) != 1:
        raise TomlError(f"{path} needs either a [goal] or [[command]] blocks or [follow]")
    sensors = [
        _sensor(raw, w, seed * 100 + i) for i, (raw, w) in enumerate(_blocks(data, "sensor", path))
    ]
    names = [s.name for s in sensors]
    if len(set(names)) != len(names):
        raise TomlError(f"{path}: two sensors have the same name")
    return Scenario(
        PROFILES[name], start, tuple(sensors),
        tuple(_obstacle(raw, w) for raw, w in _blocks(data, "obstacle", path)),
        goal, tuple(sorted(commands, key=lambda c: c.t)), seconds, drift,
        _gps(table(data["gps"], f"{path}: [gps]"), f"{path}: [gps]", seed) if "gps" in data else None,
        tuple(
            _detector(raw, w, seed * 100 + 50 + i)
            for i, (raw, w) in enumerate(_blocks(data, "detector", path))
        ),
        follow,
    )


def _blocks(data: dict[str, Any], key: str, path: Path) -> list[tuple[dict[str, Any], str]]:
    raw = data.get(key, [])
    if not isinstance(raw, list):
        raise TomlError(f"{path}: write [[{key}]], with two brackets")
    return [(table(b, f"{path}: {key} {i}"), f"{path}: {key} {i}") for i, b in enumerate(raw, 1)]


def _gps(raw: dict[str, Any], where: str, seed: int) -> SimGps:
    reject_unknown(raw, ("noise", "wander", "hz", "gaps"), where)
    noise, wander = number(raw, "noise", 0.5, where), number(raw, "wander", 1.0, where)
    hz = number(raw, "hz", 5.0, where)
    if noise <= 0 or wander < 0 or not 0.1 <= hz <= 50:
        raise TomlError(f"{where}: noise must be above 0, wander not below, hz within 0.1 to 50")
    try:
        gaps = tuple((float(start), float(end)) for start, end in raw.get("gaps", []))
    except (TypeError, ValueError):
        raise TomlError(f"{where}: gaps must be a list of [from, to] seconds") from None
    return SimGps(noise, wander, hz, gaps, seed)


def _detector(raw: dict[str, Any], where: str, seed: int) -> SimDetector:
    plain = {"fov_deg": 90.0, "max_range": 8.0, "hz": 5.0, "delay": 0.25, "miss": 0.3,
             "invent": 0.01, "silent_from": 1e9}
    reject_unknown(raw, ("name", *plain, *_MOUNT), where)
    values = {key: number(raw, key, usual, where) for key, usual in plain.items()}
    if not (0 < values["fov_deg"] < 180 and values["max_range"] > 0 and values["hz"] > 0):
        raise TomlError(f"{where}: fov_deg must be within 0 to 180, max_range and hz above 0")
    if not (0 <= values["miss"] <= 1 and 0 <= values["invent"] <= 1 and 0 <= values["delay"] <= 2):
        raise TomlError(f"{where}: miss and invent are shares from 0 to 1, delay is 0 to 2 s")
    return SimDetector(
        str(raw.get("name", f"detector-{seed % 50 + 1}")),
        Mount(**{key: number(raw, key, 0.0, where) for key in _MOUNT}), **values, seed=seed,
    )


def _drift(raw: dict[str, Any], where: str) -> Drift:
    reject_unknown(raw, ("distance", "turn", "pull_deg"), where)
    drift = Drift(
        number(raw, "distance", 0.0, where), number(raw, "turn", 0.0, where),
        math.radians(number(raw, "pull_deg", 0.0, where)),
    )
    if max(abs(drift.distance), abs(drift.turn)) > 0.5 or abs(drift.pull) > 0.5:
        raise TomlError(f"{where}: distance and turn must be within 0.5, pull_deg within 28")
    return drift


def _command(raw: dict[str, Any], where: str) -> TimedCommand:
    reject_unknown(raw, ("t", "forward", "turn", "left"), where)
    values = {key: number(raw, key, 0.0, where) for key in ("t", "forward", "turn", "left")}
    return TimedCommand(
        values["t"], DriveCommand(values["forward"], values["turn"], values["left"])
    )


def _sensor(raw: dict[str, Any], where: str, seed: int) -> SimSensor:
    reject_unknown(
        raw, ("name", "type", "fov_deg", "range", "hz", "delay", "silent_from", "step_deg", "low", "high", *_MOUNT),
        where
    )
    kind = raw.get("type")
    if not isinstance(kind, str) or kind not in _SENSOR_DEFAULTS:
        raise TomlError(f"{where}: type must be one of {', '.join(_SENSOR_DEFAULTS)}")
    fov, far, hz, delay = _SENSOR_DEFAULTS[kind]
    sensor = SimSensor(
        str(raw.get("name", f"{kind}-{seed % 100 + 1}")), kind,
        Mount(**{key: number(raw, key, 0.0, where) for key in _MOUNT}),
        number(raw, "fov_deg", fov, where), number(raw, "range", far, where),
        number(raw, "hz", hz, where), number(raw, "delay", delay, where),
        number(raw, "silent_from", 1e9, where), seed,
        number(raw, "step_deg", 1.0, where),
        number(raw, "low", 0.0, where) if "low" in raw else None,
        number(raw, "high", 0.0, where) if "high" in raw else None,
    )
    if not 0.1 <= sensor.step_deg <= 10:
        raise TomlError(f"{where}: step_deg must be between 0.1 and 10")
    if kind == "camera" and not 10 <= sensor.fov_deg <= 150:
        raise TomlError(f"{where}: a camera's fov_deg must be between 10 and 150")
    if kind == "camera" and (sensor.mount.pitch_deg or sensor.mount.roll_deg):
        raise TomlError(f"{where}: a simulated camera looks level; leave out pitch and roll")
    if not (0 < sensor.fov_deg <= 360 and sensor.max_range > 0 and sensor.hz > 0):
        raise TomlError(f"{where}: fov_deg, range and hz must be above 0, and fov_deg at most 360")
    if not 0 <= sensor.delay <= 2:
        raise TomlError(f"{where}: delay must be between 0 and 2 seconds")
    return sensor


def _obstacle(raw: dict[str, Any], where: str) -> Obstacle:
    reject_unknown(
        raw, ("x", "y", "radius", "length", "width", "yaw_deg", "path", "speed", "height",
              "surface", "being", "attentive"), where
    )
    n = {k: number(raw, k, 0.0, where) for k in ("x", "y", "radius", "length", "width", "yaw_deg", "speed")}
    if not (n["radius"] > 0) != (n["length"] > 0 and n["width"] > 0):
        raise TomlError(f"{where} needs either a radius, or a length and a width")
    surface = raw.get("surface", "plain")
    if surface not in ("plain", "dark", "glass"):
        raise TomlError(f"{where}: surface must be plain, dark or glass")
    being = raw.get("being", "")
    if being not in ("", "person", "animal"):
        raise TomlError(f"{where}: being must be person or animal, or left out")
    attentive = raw.get("attentive", False)
    if not isinstance(attentive, bool):
        raise TomlError(f"{where}: attentive must be true or false")
    try:
        path = tuple((float(x), float(y)) for x, y in raw.get("path", []))
    except (TypeError, ValueError):
        raise TomlError(f"{where}: path must be a list of [x, y] points") from None
    return Obstacle(
        n["x"], n["y"], n["radius"], n["length"], n["width"], math.radians(n["yaw_deg"]),
        path, n["speed"], number(raw, "height", 2.0, where), surface, being, attentive,
    )
