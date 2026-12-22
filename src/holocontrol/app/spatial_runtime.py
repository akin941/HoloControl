"""Distance and obstacles for the frame loop, from every sensor in the rig.

Two speeds meet here:

- **Cameras** need the depth model, which outlasts a camera frame. They are
  opened, read and turned into readings on the worker thread (``background``),
  one camera per run, in turn.
- **Other sensors** already deliver distances. Each gets a thread of its own
  (``_Feed``), so a lidar never waits for the depth model, and a driver that
  hangs never holds up the frame loop.

One sensor failing is reported and leaves the others running.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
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
    Scan,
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

# How often each sensor thread asks its driver for news.
_SENSOR_POLL_SECONDS = 0.02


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
    feeds: dict[str, _Feed]
    scan: Scan | None = None
    main_depth: np.ndarray | None = None
    """Calibrated depth of the main camera, when this run was its turn."""


class _Feed:
    """One lidar or distance sensor, read on its own thread.

    ``threaded=False`` reads it inside ``take`` instead, for recorded sources:
    the recording's clock is not the wall clock, and results must repeat.
    """

    def __init__(
        self, sensor: RangeSensor, reduce: Callable[[RangeReading], Scan], *, threaded: bool
    ) -> None:
        self._sensor = sensor
        self._reduce = reduce
        self._lock = threading.Lock()
        self._scans: deque[Scan] = deque(maxlen=16)
        self._error: Exception | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if threaded:
            self._thread = threading.Thread(
                target=self._run, name="holocontrol-sensor", daemon=True
            )
            self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.wait(_SENSOR_POLL_SECONDS):
                self._read(time.monotonic())
        except Exception as exc:
            with self._lock:
                self._error = exc
        finally:
            with contextlib.suppress(Exception):
                self._sensor.close()

    def _read(self, t: float) -> None:
        for reading in self._sensor.poll(t):
            scan = self._reduce(reading)
            with self._lock:
                self._scans.append(scan)

    def take(self, t: float) -> list[Scan]:
        """New scans; raises what the sensor raised. Never waits for a device."""
        if self._thread is None:
            self._read(t)
        with self._lock:
            scans = list(self._scans)
            self._scans.clear()
            if self._error is not None:
                raise self._error
        return scans

    def close(self) -> None:
        """Called on the worker, which may wait for a slow driver."""
        self._stop.set()
        if self._thread is None:
            self._sensor.close()
        else:
            self._thread.join(timeout=5.0)


def _fetch_default_model() -> None:
    from holocontrol.vision import depth_estimator, model_store

    depth_estimator.check_runtime()  # before a 99 MB download that needs it
    model_store.ensure_model(model_store.DEPTH_INDOOR)


def _load_default_estimator() -> Estimator:
    from holocontrol.vision.depth_process import DepthProcess

    return DepthProcess()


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
        cancelled: Callable[[], bool],
        *,
        threaded: bool,
    ) -> None:
        self._cancelled = cancelled
        self._threaded = threaded
        self._reduce = ObstacleMap(rig.near_metres, rig.footprint).reduce
        self._scales = scales
        self._band = rig.band
        self._estimator: Estimator | None = None
        self._failures: dict[str, str] = {}
        self._extra: dict[str, ExtraCamera] = {}
        self._seen: dict[str, int] = {}
        self._feeds: dict[str, _Feed] = {}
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
            self._stop_if_cancelled()
            try:
                self._feeds[sensor.name] = _Feed(
                    open_sensor(sensor, rig), self._reduce, threaded=self._threaded
                )
            except Exception as exc:
                self._fail(sensor.name, exc)
        if self._cameras:
            self._stop_if_cancelled()
            try:
                if model_error is not None:
                    raise model_error
                self._estimator = estimator_factory()
            except Exception as exc:
                if not self._feeds:
                    raise  # nothing at all would work
                self._fail_all_cameras(exc)
        for camera in list(self._cameras):
            if camera.name == self._main or camera.device is None:
                continue
            self._stop_if_cancelled()  # never open a camera after "off"
            try:
                self._extra[camera.name] = open_camera(camera.device)
            except Exception as exc:
                self._drop_camera(camera, exc)

    def _stop_if_cancelled(self) -> None:
        if self._cancelled():
            raise RuntimeError("switched off while starting")

    def process(self, frame_bgr: np.ndarray | None, t: float) -> _Round:
        scan = main_depth = None
        picked = self._next_camera(frame_bgr, t)
        if picked is not None and self._estimator is not None:
            camera, frame, frame_t = picked
            try:
                raw = self._estimator.estimate(frame)
            except Exception as exc:
                if not self._feeds:
                    raise  # nothing else is running: report it as a whole
                self._fail_all_cameras(exc)
            else:
                try:
                    depth = raw * self._scales[camera.name]
                    scan = self._to_scan(camera, depth, frame_t)
                    main_depth = depth if camera.name == self._main else None
                except Exception as exc:
                    self._drop_camera(camera, exc)
        return _Round(dict(self._failures), dict(self._feeds), scan, main_depth)

    def _to_scan(self, camera: CameraConfig, depth: np.ndarray, t: float) -> Scan:
        thinned = depth[_STRIDE // 2 :: _STRIDE, _STRIDE // 2 :: _STRIDE]
        valid_for = max(
            config.SPATIAL_CAMERA_VALID_SECONDS,
            2.0 * config.SPATIAL_DEPTH_INTERVAL_SECONDS * len(self._cameras),
        )
        return self._reduce(
            from_depth_map(
                camera.name, t, thinned, camera.view, camera.mount, self._band,
                valid_for=valid_for,
            )
        )

    def _next_camera(
        self, main_frame: np.ndarray | None, t: float
    ) -> tuple[CameraConfig, np.ndarray, float] | None:
        """The next camera in turn that has a frame not used before."""
        for _ in range(len(self._cameras)):
            camera = self._cameras[self._turn % len(self._cameras)]
            self._turn += 1
            if camera.name == self._main:
                if main_frame is None:
                    continue
                return camera, main_frame, t
            try:
                frame, frame_t, sequence = self._extra[camera.name].latest()
            except Exception as exc:
                self._drop_camera(camera, exc)
                return None  # the others get their turn on the next run
            if frame is not None and sequence != self._seen.get(camera.name):
                self._seen[camera.name] = sequence
                return camera, frame, frame_t
        return None

    def _drop_camera(self, camera: CameraConfig, exc: Exception) -> None:
        self._fail(camera.name, exc)
        self._cameras = [c for c in self._cameras if c.name != camera.name]

    def _fail(self, name: str, exc: Exception) -> None:
        logger.error("sensor %s failed", name, exc_info=exc)
        self._failures[name] = str(exc)

    def _fail_all_cameras(self, exc: Exception) -> None:
        for camera in self._cameras:
            self._fail(camera.name, exc)
        self._cameras = []

    def close(self) -> None:
        for device in (self._estimator, *self._extra.values(), *self._feeds.values()):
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
        uncalibrated: dict[str, str] | None = None,
        synchronous: bool = False,
    ) -> None:
        """``scales``: camera name to calibration; ``uncalibrated``: why each
        other camera has none. ``open_camera`` opens the cameras after the
        first; the first one's frames come from ``submit``."""
        self._uncalibrated = uncalibrated or {}
        self._blind_note = {
            c.name: f"cannot see {rig.band.low:.1f} m tall things nearer than {blind:.1f} m"
            for c in rig.cameras
            if (blind := c.view.low_blind_metres(c.mount, rig.band.low)) > 0.1
        }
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

        def build(cancelled: Callable[[], bool]) -> _RigProcessor:
            return _RigProcessor(
                rig, scales, factory, open_camera or _open_camera,
                model_error[0] if model_error else None,
                cancelled,
                threaded=not synchronous,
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
        self._map = ObstacleMap(self._rig.near_metres, self._rig.footprint)
        self._failures: dict[str, str] = {}
        self._feeds: dict[str, _Feed] = {}
        self._valid_until: dict[str, float] = {}
        self._main_depth: tuple[np.ndarray, float] | None = None
        self._last_poll: float | None = None

    def set_enabled(self, enabled: bool) -> None:
        """Start or stop. Safe to call on every frame with the wanted state."""
        if not enabled:
            self._reset()
        self._background.set_enabled(enabled)

    def submit(self, frame_bgr: np.ndarray | None, t: float) -> None:
        """Offer the main camera's frame, or ``None`` while it is silent so that
        the other cameras still get their turn."""
        self._background.submit(frame_bgr, t)

    def poll(self, t: float) -> SpatialView:
        if self._last_poll is not None and 0.0 < self._last_poll - t < 1.0:
            # Frames carry their capture time, so one can be a moment older
            # than the last poll. Only a larger step back is a restart.
            t = self._last_poll
        self._last_poll = t
        view = self._background.poll()
        if view.status in (OFF, FAILED):
            self._reset()
            return SpatialView(view.status, error=view.error)
        for result in view.results:
            for name, feed in result.feeds.items():
                if name not in self._failures:
                    self._feeds[name] = feed
            self._failures.update(result.failures)
            if result.scan is not None:
                self._take(result.scan, t)
                if result.main_depth is not None:
                    self._main_depth = (result.main_depth, result.scan.t)
        for name, feed in list(self._feeds.items()):
            try:
                for scan in feed.take(t):
                    self._take(scan, t)
            except Exception as exc:
                logger.error("sensor %s failed", name, exc_info=exc)
                self._failures[name] = str(exc)
                del self._feeds[name]
        for name in self._failures:
            self._map.remove(name)
        return SpatialView(
            view.status, self._map.evaluate(t), self._health(t), "", view.process_ms
        )

    def _take(self, scan: Scan, t: float) -> None:
        if scan.t > t:
            # Read just after this camera frame was taken: as new as it gets.
            scan = replace(scan, t=t)
        self._map.add(scan)
        self._valid_until[scan.sensor] = scan.t + scan.valid_for

    def _health(self, t: float) -> tuple[SensorHealth, ...]:
        entries = [(c.name, CAMERA) for c in self._rig.cameras]
        entries += [(s.name, s.type) for s in self._rig.sensors]
        return tuple(self._sensor_health(name, kind, t) for name, kind in entries)

    def _sensor_health(self, name: str, kind: str, t: float) -> SensorHealth:
        if name in self._failures:
            return SensorHealth(name, kind, FAILED, self._failures[name])
        if kind == CAMERA and name not in self._scales:
            return SensorHealth(
                name, kind, UNCALIBRATED,
                self._uncalibrated.get(name, f"run holocontrol --distance-calibrate {name}"),
            )
        until = self._valid_until.get(name)
        if until is None:
            return SensorHealth(name, kind, WAITING)
        if t > until:
            return SensorHealth(name, kind, STALE)
        return SensorHealth(name, kind, OK, self._blind_note.get(name, ""))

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
