"""The rig file: which sensors the vehicle carries and where they are.

TOML, one ``[[sensor]]`` block each. ``examples/rig_camera_and_lidar.toml``
shows every setting. Mistakes are refused by name, because a mistyped mount
would otherwise put obstacles in the wrong direction without a word.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from holocontrol import config
from holocontrol.spatial.frames import CameraView, HeightBand, Mount
from holocontrol.spatial.obstacles import Footprint

CAMERA = "camera"

_MOUNT_KEYS = tuple(f.name for f in fields(Mount))
_VEHICLE_KEYS = ("near_metres", "min_height", "max_height", "length", "width")


_POINT = Footprint()
_DEFAULT_BAND = HeightBand(config.SPATIAL_MIN_HEIGHT_METRES, config.SPATIAL_MAX_HEIGHT_METRES)


class RigError(ValueError):
    """A rig file, or a recording it names, cannot be used. The message says why."""


@dataclass(frozen=True)
class CameraConfig:
    name: str
    device: int | None
    """Camera index; ``None`` on the first camera means the ``--device`` one."""
    view: CameraView
    mount: Mount


@dataclass(frozen=True)
class SensorConfig:
    """Any sensor other than a camera."""

    name: str
    type: str
    mount: Mount
    options: dict[str, Any] = field(default_factory=dict)
    """The block's remaining settings, for the sensor's own adapter."""


@dataclass(frozen=True)
class Rig:
    cameras: tuple[CameraConfig, ...] = ()
    """The first is the main one: hands, objects and the preview use it."""
    sensors: tuple[SensorConfig, ...] = ()
    band: HeightBand = _DEFAULT_BAND
    near_metres: float = config.SPATIAL_NEAR_METRES
    footprint: Footprint = _POINT
    folder: Path = Path()
    """Relative paths in the file start here."""

    def with_main_device(self, device: int) -> Rig:
        """Fill in the first camera's device; refuses one camera used twice."""
        cameras = tuple(
            replace(c, device=device) if c.device is None else c for c in self.cameras
        )
        _reject_shared_devices(cameras, "the rig")
        return replace(self, cameras=cameras)


def _reject_shared_devices(cameras: tuple[CameraConfig, ...], where: str) -> None:
    seen: dict[int, str] = {}
    for camera in cameras:
        if camera.device is None:
            continue
        if camera.device in seen:
            raise RigError(
                f"{where}: cameras {seen[camera.device]!r} and {camera.name!r} "
                f"use the same device ({camera.device})"
            )
        seen[camera.device] = camera.name


def default_rig() -> Rig:
    """The main camera alone, at desk height."""
    return Rig(
        cameras=(
            CameraConfig(
                "main", None, CameraView(config.SPATIAL_DEFAULT_HFOV_DEG),
                Mount(z=config.SPATIAL_DEFAULT_CAMERA_HEIGHT),
            ),
        )
    )


def load_rig(path: Path) -> Rig:
    from holocontrol.spatial.sensors import SENSOR_TYPES

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RigError(f"cannot read rig file {path}: {exc.strerror}") from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise RigError(f"{path} is not valid TOML: {exc}") from exc

    _reject_unknown(data, ("vehicle", "sensor"), str(path))
    vehicle = _table(data.get("vehicle", {}), f"{path}: [vehicle]")
    _reject_unknown(vehicle, _VEHICLE_KEYS, f"{path}: [vehicle]")
    low = _number(vehicle, "min_height", config.SPATIAL_MIN_HEIGHT_METRES, f"{path}: [vehicle]")
    high = _number(vehicle, "max_height", config.SPATIAL_MAX_HEIGHT_METRES, f"{path}: [vehicle]")
    near = _number(vehicle, "near_metres", config.SPATIAL_NEAR_METRES, f"{path}: [vehicle]")
    if low >= high:
        raise RigError(f"{path}: [vehicle]: min_height must be below max_height")
    length = _number(vehicle, "length", 0.0, f"{path}: [vehicle]")
    width = _number(vehicle, "width", 0.0, f"{path}: [vehicle]")
    if length < 0 or width < 0 or (length == 0) != (width == 0):
        raise RigError(f"{path}: [vehicle]: length and width are both needed, and above 0")
    footprint = Footprint(length, width)
    if near <= 0:
        raise RigError(f"{path}: [vehicle]: near_metres must be above 0")

    blocks = data.get("sensor", [])
    if not isinstance(blocks, list) or not blocks:
        raise RigError(f"{path} lists no sensors: add a [[sensor]] block")

    cameras: list[CameraConfig] = []
    sensors: list[SensorConfig] = []
    names: set[str] = set()
    for number, raw in enumerate(blocks, start=1):
        block = _table(raw, f"{path}: sensor {number}")
        name, kind = block.pop("name", None), block.pop("type", None)
        if not isinstance(name, str) or not name:
            raise RigError(f"{path}: sensor {number} needs a name")
        where = f"{path}: sensor {name!r}"
        if not isinstance(kind, str) or not kind:
            raise RigError(f"{where} needs a type")
        if name in names:
            raise RigError(f"{path}: the name {name!r} is used twice")
        names.add(name)
        mount = Mount(**{key: _number(block, key, 0.0, where) for key in _MOUNT_KEYS})
        rest = {k: v for k, v in block.items() if k not in _MOUNT_KEYS}
        if kind == CAMERA:
            _reject_unknown(rest, ("device", "hfov_deg"), where)
            hfov = _number(rest, "hfov_deg", config.SPATIAL_DEFAULT_HFOV_DEG, where)
            if not 10 <= hfov <= 150:
                raise RigError(f"{where}: hfov_deg must be between 10 and 150")
            device = rest.get("device")
            if device is not None and (not isinstance(device, int) or isinstance(device, bool)):
                raise RigError(f"{where}: device must be a whole number")
            if device is None and cameras:
                raise RigError(f"{where} needs a device: only the first camera may leave it out")
            cameras.append(CameraConfig(name, device, CameraView(hfov), mount))
        elif kind in SENSOR_TYPES:
            sensors.append(SensorConfig(name, kind, mount, rest))
        else:
            known = ", ".join(sorted([CAMERA, *SENSOR_TYPES]))
            raise RigError(f"{where}: unknown type {kind!r} (known: {known})")
        if "z" not in block:
            # Left at zero, a camera would take what it sees nearby for floor.
            raise RigError(f"{where} needs z, its height above the ground in metres")
        outside = float(footprint.distance(np.array([mount.x]), np.array([mount.y]))[0])
        if outside > 0.5:
            raise RigError(
                f"{where} is {outside:.1f} m outside the vehicle: set its length and width "
                "under [vehicle], or correct x and y"
            )
    _reject_shared_devices(tuple(cameras), str(path))
    return Rig(
        tuple(cameras), tuple(sensors), HeightBand(low, high), near,
        footprint, path.parent,
    )


def _table(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RigError(f"{where} must be a table")
    return dict(value)


def _number(table: dict[str, Any], key: str, default: float, where: str) -> float:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RigError(f"{where}: {key} must be a number")
    return float(value)


def _reject_unknown(table: dict[str, Any], known: tuple[str, ...], where: str) -> None:
    for key in table:
        if key not in known:
            raise RigError(f"{where}: unknown setting {key!r} (known: {', '.join(known)})")
