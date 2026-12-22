"""Distance and obstacles for the frame loop, from every sensor in the rig.

Two speeds meet here:

- **Cameras** need the depth model, which outlasts a camera frame. They are
  opened, read and turned into readings on the worker thread (``background``),
  one camera per run, in turn.
- **Other sensors** already deliver distances. The worker opens them, because
  connecting can be slow, and hands them over; the loop then reads them on
  every frame, so a lidar never waits for the depth model.

One sensor failing is reported and leaves the others running.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from holocontrol import config
from holocontrol.app.background import FAILED, LOADING, OFF, RUNNING, BackgroundRuntime
from holocontrol.environment import Box
from holocontrol.spatial.obstacles import (
    NEAR,
    ObstacleEvent,
    ObstacleMap,
    ObstacleSnapshot,
    SectorState,
)
from holocontrol.spatial.readings import RangeReading, from_depth_map
from holocontrol.spatial.rig import CAMERA, CameraConfig, Rig
from holocontrol.spatial.sensors import RangeSensor, open_sensor

logger = logging.getLogger(__name__)

WAITING = "waiting"
OK = "ok"
STALE = "stale"
UNCALIBRATED = "uncalibrated"

# Depth is thinned to every 4th pixel each way before it becomes points; the
# map needs thousands of points, not tens of thousands.
_STRIDE = 4


class Estimator(Protocol):
    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray: ...
    def close(self) -> None: ...


class ExtraCamera(Protocol):
    def latest(self) -> tuple[np.ndarray | None, float, int]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class SensorHealth:
    name: str
    type: str
    status: str
    """``waiting``, ``ok``, ``stale``, ``uncalibrated`` or ``failed``."""
    detail: str = ""


@dataclass(frozen=True)
class SpatialView:
    """What the loop sees on one frame."""

    status: str = OFF
    snapshot: ObstacleSnapshot = field(default_factory=ObstacleSnapshot)
    sensors: tuple[SensorHealth, ...] = ()
    error: str = ""
    depth_ms: float = 0.0

    @property
    def active(self) -> bool:
        return self.status in (LOADING, RUNNING)


# -- wording and the page's data ------------------------------------------


def describe_sector(sector: SectorState) -> str:
    if sector.distance is None:
        return f"{sector.name} {sector.state}"
    near = "  NEAR" if sector.state == NEAR else ""
    return f"{sector.name} ~{sector.distance:.1f} m{near}"


def describe_obstacle_event(event: ObstacleEvent) -> str:
    if event.kind == "near":
        return f"obstacle {event.sector} ~{event.distance:.1f} m ({event.sensor})"
    if event.kind == "cleared":
        return f"{event.sector} no longer near"
    return f"{event.sector} lost: was near, no sensor sees it now"


def spatial_telemetry(
    view: SpatialView, recent: Iterable[ObstacleEvent], t: float, *, error: str = ""
) -> dict[str, Any]:
    return {
        "status": view.status,
        "error": view.error or error,
        "depth_ms": round(view.depth_ms, 1),
        "sectors": [
            {
                "name": s.name,
                "state": s.state,
                "distance": None if s.distance is None else round(s.distance, 1),
                "sensor": s.sensor,
            }
            for s in view.snapshot.sectors
        ],
        "sensors": [
            {"name": s.name, "type": s.type, "status": s.status, "detail": s.detail}
            for s in view.sensors
        ],
        "events": [
            {"text": describe_obstacle_event(e), "seconds_ago": round(max(0.0, t - e.t), 1)}
            for e in recent
        ],
    }


# -- the worker's side -------------------------------------------------------


@dataclass(frozen=True)
class _Round:
    """What one worker run hands to the loop."""

    failures: dict[str, str]
    range_sensors: dict[str, RangeSensor]
    reading: RangeReading | None = None
    main_depth: np.ndarray | None = None
    """Calibrated depth of the main camera, when this run was its turn."""


def _fetch_default_model() -> None:
    from holocontrol.vision import depth_estimator, model_store

    depth_estimator.check_runtime()  # before a 99 MB download that needs it
    model_store.ensure_model(model_store.DEPTH_INDOOR)


def _load_default_estimator() -> Estimator:
    from holocontrol.vision.depth_estimator import DepthEstimator

    return DepthEstimator()


def _open_camera(device: int) -> ExtraCamera:
    from holocontrol.vision.camera import Camera

    return Camera(device=device)


class _RigProcessor:
    """Owns the devices and the model for one on-period; lives on the worker."""

    def __init__(
        self,
        rig: Rig,
        scales: dict[str, float],
        estimator_factory: Callable[[], Estimator],
        open_camera: Callable[[int], ExtraCamera],
        model_error: Exception | None,
    ) -> None:
        self._scales = scales
        self._band = rig.band
        self._estimator: Estimator | None = None
        self._failures: dict[str, str] = {}
        self._extra: dict[str, ExtraCamera] = {}
        self._seen: dict[str, int] = {}
        self._range_sensors: dict[str, RangeSensor] = {}
        self._main = rig.cameras[0].name if rig.cameras else None
        self._cameras = [c for c in rig.cameras if c.name in scales]
        self._turn = 0
        try:
            self._open(rig, estimator_factory, open_camera, model_error)
        except BaseException:
            self.close()
            raise

    def _open(
        self,
        rig: Rig,
        estimator_factory: Callable[[], Estimator],
        open_camera: Callable[[int], ExtraCamera],
        model_error: Exception | None,
    ) -> None:
        for sensor in rig.sensors:
            try:
                self._range_sensors[sensor.name] = open_sensor(sensor, rig)
            except Exception as exc:
                self._fail(sensor.name, exc)
        if self._cameras:
            try:
                if model_error is not None:
                    raise model_error
                self._estimator = estimator_factory()
            except Exception as exc:
                if not self._range_sensors:
                    raise  # nothing at all would work
                self._fail_all_cameras(exc)
        for camera in list(self._cameras):
            if camera.name == self._main or camera.device is None:
                continue
            try:
                self._extra[camera.name] = open_camera(camera.device)
            except Exception as exc:
                self._fail(camera.name, exc)
                self._cameras.remove(camera)

    def process(self, frame_bgr: np.ndarray, t: float) -> _Round:
        reading = main_depth = None
        picked = self._next_camera(frame_bgr, t)
        if picked is not None and self._estimator is not None:
            camera, frame, frame_t = picked
            try:
                depth = self._estimator.estimate(frame) * self._scales[camera.name]
            except Exception as exc:
                if not self._range_sensors:
                    raise
                self._fail_all_cameras(exc)
            else:
                reading = from_depth_map(
                    camera.name, frame_t,
                    depth[_STRIDE // 2 :: _STRIDE, _STRIDE // 2 :: _STRIDE],
                    camera.view, camera.mount, self._band,
                    valid_for=max(
                        config.SPATIAL_CAMERA_VALID_SECONDS,
                        2.0 * config.SPATIAL_DEPTH_INTERVAL_SECONDS * len(self._cameras),
                    ),
                )
                if camera.name == self._main:
                    main_depth = depth
        return _Round(dict(self._failures), dict(self._range_sensors), reading, main_depth)

    def _next_camera(
        self, main_frame: np.ndarray, t: float
    ) -> tuple[CameraConfig, np.ndarray, float] | None:
        """The next camera in turn that has a frame not used before."""
        for _ in range(len(self._cameras)):
            camera = self._cameras[self._turn % len(self._cameras)]
            self._turn += 1
            if camera.name == self._main:
                return camera, main_frame, t
            frame, frame_t, sequence = self._extra[camera.name].latest()
            if frame is not None and sequence != self._seen.get(camera.name):
                self._seen[camera.name] = sequence
                return camera, frame, frame_t
        return None

    def _fail(self, name: str, exc: Exception) -> None:
        logger.error("sensor %s failed", name, exc_info=exc)
        self._failures[name] = str(exc)

    def _fail_all_cameras(self, exc: Exception) -> None:
        for camera in self._cameras:
            self._fail(camera.name, exc)
        self._cameras = []

    def close(self) -> None:
        for device in (self._estimator, *self._extra.values(), *self._range_sensors.values()):
            if device is not None:
                with contextlib.suppress(Exception):
                    device.close()


# -- the loop's side ---------------------------------------------------------


class SpatialRuntime:
    """The frame loop's only contact with spatial perception."""

    def __init__(
        self,
        rig: Rig,
        scales: dict[str, float],
        *,
        estimator_factory: Callable[[], Estimator] | None = None,
        open_camera: Callable[[int], ExtraCamera] | None = None,
        synchronous: bool = False,
    ) -> None:
        """``scales``: camera name to calibration. ``open_camera`` opens the
        cameras after the first; the first one's frames come from ``submit``."""
        self._rig = rig
        self._scales = scales
        calibrated = any(c.name in scales for c in rig.cameras)
        fetch = _fetch_default_model if estimator_factory is None and calibrated else None
        factory = estimator_factory or _load_default_estimator
        model_error: list[Exception] = []

        def prepare() -> None:
            model_error.clear()
            if fetch is not None:
                try:
                    fetch()
                except Exception as exc:  # the other sensors may still work
                    model_error.append(exc)

        def build() -> _RigProcessor:
            return _RigProcessor(
                rig, scales, factory, open_camera or _open_camera,
                model_error[0] if model_error else None,
            )

        self._background: BackgroundRuntime[_Round] = BackgroundRuntime(
            "spatial perception",
            build,
            interval=config.SPATIAL_DEPTH_INTERVAL_SECONDS,
            prepare=prepare,
            synchronous=synchronous,
        )
        self._reset()

    def _reset(self) -> None:
        self._map = ObstacleMap(self._rig.near_metres)
        self._failures: dict[str, str] = {}
        self._range_sensors: dict[str, RangeSensor] = {}
        self._valid_until: dict[str, float] = {}
        self._main_depth: tuple[np.ndarray, float] | None = None

    def set_enabled(self, enabled: bool) -> None:
        """Start or stop. Safe to call on every frame with the wanted state."""
        if not enabled:
            self._reset()  # before the worker closes the sensors it lent us
        self._background.set_enabled(enabled)

    def submit(self, frame_bgr: np.ndarray, t: float) -> None:
        self._background.submit(frame_bgr, t)

    def poll(self, t: float) -> SpatialView:
        view = self._background.poll()
        if view.status in (OFF, FAILED):
            self._reset()
            return SpatialView(view.status, error=view.error)
        for result in view.results:
            for name, sensor in result.range_sensors.items():
                if name not in self._failures:
                    self._range_sensors[name] = sensor
            self._failures.update(result.failures)
            if result.reading is not None:
                self._take(result.reading)
                if result.main_depth is not None:
                    self._main_depth = (result.main_depth, result.reading.t)
        for name, sensor in list(self._range_sensors.items()):
            try:
                for reading in sensor.poll(t):
                    self._take(reading)
            except Exception as exc:
                logger.error("sensor %s failed", name, exc_info=exc)
                self._failures[name] = str(exc)
                del self._range_sensors[name]
        for name in self._failures:
            self._map.remove(name)
        return SpatialView(
            view.status, self._map.evaluate(t), self._health(t), "", view.process_ms
        )

    def _take(self, reading: RangeReading) -> None:
        self._map.add(reading)
        self._valid_until[reading.sensor] = reading.t + reading.valid_for

    def _health(self, t: float) -> tuple[SensorHealth, ...]:
        entries = [(c.name, CAMERA) for c in self._rig.cameras]
        entries += [(s.name, s.type) for s in self._rig.sensors]
        return tuple(self._sensor_health(name, kind, t) for name, kind in entries)

    def _sensor_health(self, name: str, kind: str, t: float) -> SensorHealth:
        if name in self._failures:
            return SensorHealth(name, kind, FAILED, self._failures[name])
        if kind == CAMERA and name not in self._scales:
            return SensorHealth(
                name, kind, UNCALIBRATED, f"run holocontrol --distance-calibrate {name}"
            )
        until = self._valid_until.get(name)
        if until is None:
            return SensorHealth(name, kind, WAITING)
        return SensorHealth(name, kind, OK if t <= until else STALE)

    def distance_of(self, box: Box, t: float) -> float | None:
        """Metres from the main camera to what fills ``box`` (unmirrored)."""
        if self._main_depth is None:
            return None
        depth, depth_t = self._main_depth
        if not 0.0 <= t - depth_t <= config.SPATIAL_CAMERA_VALID_SECONDS:
            return None
        ahead = depth_in_box(depth, box)
        if ahead is None:
            return None
        across = self._rig.cameras[0].view.across((box.x0 + box.x1) / 2.0)
        return float(ahead * np.hypot(1.0, across))

    def close(self) -> None:
        self._background.close()


def depth_in_box(depth: np.ndarray, box: Box) -> float | None:
    """Median depth of the middle of a box, where background shows least."""
    h, w = depth.shape
    x0, x1 = box.x0 + (box.x1 - box.x0) * 0.25, box.x1 - (box.x1 - box.x0) * 0.25
    y0, y1 = box.y0 + (box.y1 - box.y0) * 0.25, box.y1 - (box.y1 - box.y0) * 0.25
    middle = depth[int(y0 * h) : int(y1 * h) + 1, int(x0 * w) : int(x1 * w) + 1]
    values = middle[np.isfinite(middle) & (middle > 0)]
    return float(np.median(values)) if values.size and box.area > 0 else None
