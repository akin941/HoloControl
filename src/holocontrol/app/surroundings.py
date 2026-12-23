"""What the camera and the other sensors see around the owner, for the live loop.

People, animals and vehicles, distances and obstacles, and signs of fire: three workers
beside the loop, each behind its own switch. The loop hands every picture over and shows
what came of it. Nothing here ever reaches ``Session`` or ``RealOutput``.
"""

from __future__ import annotations

import logging
import sys
from collections import deque
from typing import Any, NoReturn

import numpy as np

from holocontrol import config
from holocontrol.app.background import FAILED, OFF, RUNNING, run_inline
from holocontrol.app.environment_runtime import (
    EnvironmentRuntime,
    EnvironmentView,
    describe_event,
    environment_telemetry,
)
from holocontrol.app.fire_runtime import (
    FireRuntime,
    FireView,
    describe_fire_event,
    describe_fire_state,
    fire_telemetry,
)
from holocontrol.app.paths import distance_calibration_path
from holocontrol.app.spatial_runtime import (
    SpatialRuntime,
    SpatialView,
    describe_obstacle_event,
    describe_sector,
    spatial_telemetry,
)
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.environment import EnvironmentEvent
from holocontrol.fire import FireEvent
from holocontrol.logging_setup import log_event
from holocontrol.spatial.calibration import (
    CalibrationError,
    CameraCalibration,
    load_calibrations,
    usable_scales,
)
from holocontrol.spatial.obstacles import ObstacleEvent
from holocontrol.spatial.rig import Rig, default_rig
from holocontrol.zones import Zone, ZoneEvent


def _no_live_camera(device: int) -> NoReturn:
    raise RuntimeError("a live camera cannot join a recorded --source")


class Surroundings:
    """Their switches, their last views, and why one last switched itself off."""

    def __init__(
        self,
        capabilities: CapabilitySet,
        *,
        rig: Rig | None,
        zones: tuple[Zone, ...],
        mirror: bool,
        source_kind: str,
        real_output: bool,
    ) -> None:
        """``zones`` as the owner drew them, on the preview. ``mirror``: the preview is.
        ``real_output``: a real button could be held, so nothing may block the loop."""
        self._capabilities = capabilities
        self._mirror, self._zones = mirror, zones
        inline = run_inline(source_kind, real_output=real_output)
        self._env = EnvironmentRuntime(
            synchronous=inline, zones=tuple(z.mirrored() for z in zones) if mirror else zones
        )
        self._fire = FireRuntime(synchronous=inline)
        active_rig = rig or default_rig()
        saved: dict[str, CameraCalibration] = {}
        try:
            saved = load_calibrations(distance_calibration_path())
        except CalibrationError as exc:
            print(f"warning: {exc}", file=sys.stderr)
        scales, uncalibrated = usable_scales(active_rig.cameras, saved)
        self._spatial = SpatialRuntime(
            active_rig,
            scales,
            uncalibrated=uncalibrated,
            open_camera=None if source_kind == "camera" else _no_live_camera,
            synchronous=inline,
        )
        most = config.ENVIRONMENT_RECENT_EVENTS
        self._env_recent: deque[EnvironmentEvent | ZoneEvent] = deque(maxlen=most)
        self._fire_recent: deque[FireEvent] = deque(maxlen=most)
        self._spatial_recent: deque[ObstacleEvent] = deque(maxlen=most)
        self._health: dict[str, str] = {}
        # Why each last switched itself off; shown until it is switched on again.
        self._env_error = self._fire_error = self._spatial_error = ""
        self.env, self.fire, self.spatial = EnvironmentView(), FireView(), SpatialView()
        self._distances: dict[int, float] = {}

    # -- looking ---------------------------------------------------------------

    def look(self, frame: np.ndarray, t: float) -> None:
        """Hand a picture over and take whatever is ready."""
        self._switch(self._env, Capability.ENVIRONMENT)
        self._env.submit(frame, t)
        self._take_env()
        self._switch(self._fire, Capability.FIRE_WATCH)
        self._fire.submit(frame, t)
        self._take_fire(t)
        self._switch(self._spatial, Capability.SPATIAL)
        self._spatial.submit(frame, t)
        self._take_spatial(t)
        self._distances = {
            obj.id: metres
            for obj in self.env.snapshot.objects
            if (metres := self._spatial.distance_of(obj.box, t)) is not None
        }

    def look_without_camera(self, now: float) -> dict[str, Any]:
        """The main camera stopped delivering: the switches must work, old distances and
        an old "clear" must expire, and lidar is still read. Returns the page's data."""
        self._switch(self._env, Capability.ENVIRONMENT)
        self._switch(self._fire, Capability.FIRE_WATCH)
        self._switch(self._spatial, Capability.SPATIAL)
        self._spatial.submit(None, now)
        self._take_spatial(now)
        self._take_fire(now)
        # Nobody was seen leaving; nobody is seen at all.
        on = self._capabilities.is_enabled(Capability.ENVIRONMENT)
        blind = EnvironmentView(RUNNING if on else OFF, error="main camera silent")
        return {
            **self.telemetry(now),
            "environment": environment_telemetry(blind, self._env_recent, now),
        }

    def _switch(
        self, runtime: EnvironmentRuntime | FireRuntime | SpatialRuntime, capability: Capability
    ) -> None:
        runtime.set_enabled(self._capabilities.is_enabled(capability))

    def _failed(self, name: str, error: str, capability: Capability) -> str:
        """Show the switch as it really is; the next frame then stops the runtime, so a
        failure is not retried on every frame."""
        print(error, file=sys.stderr)
        log_event(name, error, level=logging.ERROR)
        self._capabilities.request({capability: False})
        return error

    def _take_env(self) -> None:
        self.env = view = self._env.poll()
        if view.status == FAILED:
            self._env_error = self._failed("environment", view.error, Capability.ENVIRONMENT)
        if view.active:
            self._env_error = ""
        else:
            self._env_recent.clear()
        for event in view.events:
            self._env_recent.append(event)
            log_event("environment", describe_event(event))

    def _take_fire(self, now: float) -> None:
        self.fire = view = self._fire.poll(now)
        if view.status == FAILED:
            self._fire_error = self._failed("fire", view.error, Capability.FIRE_WATCH)
        if view.active:
            self._fire_error = ""
        else:
            self._fire_recent.clear()
        for event in view.events:
            self._fire_recent.append(event)
            log_event(
                "fire", describe_fire_event(event),
                level=logging.WARNING if event.warning else logging.INFO,
            )

    def _take_spatial(self, now: float) -> None:
        self.spatial = view = self._spatial.poll(now)
        if view.status == FAILED:
            self._spatial_error = self._failed("spatial", view.error, Capability.SPATIAL)
        if view.active:
            self._spatial_error = ""
        else:
            self._spatial_recent.clear()
            self._health.clear()
        for health in view.sensors:
            # Once per change, so a dead sensor does not fill the log.
            if self._health.get(health.name) != health.status:
                self._health[health.name] = health.status
                if health.status != "waiting":
                    log_event(
                        "spatial",
                        f"sensor {health.name}: {health.status}"
                        + (f" ({health.detail})" if health.detail else ""),
                        level=logging.INFO if health.status == "ok" else logging.WARNING,
                    )
        for event in view.snapshot.events:
            self._spatial_recent.append(event)
            log_event("spatial", describe_obstacle_event(event))

    # -- showing ---------------------------------------------------------------

    def telemetry(self, t: float) -> dict[str, Any]:
        """For the control page."""
        return {
            "environment": environment_telemetry(
                self.env, self._env_recent, t, error=self._env_error, distances=self._distances
            ),
            "spatial": spatial_telemetry(
                self.spatial, self._spatial_recent, t, error=self._spatial_error
            ),
            "fire": fire_telemetry(self.fire, self._fire_recent, t, error=self._fire_error),
        }

    def overlay(self) -> dict[str, Any]:
        """For the preview, in its own coordinates."""
        env, fire, spatial, mirror = self.env, self.fire, self.spatial, self._mirror
        return {
            "environment_active": env.active,
            "environment_error": self._env_error,
            "environment_objects": (env.snapshot.mirrored() if mirror else env.snapshot).objects,
            "environment_events": tuple(describe_event(e) for e in self._env_recent),
            "environment_distances": self._distances,
            "environment_zones": tuple((z, env.zones.get(z.name, 0)) for z in self._zones),
            "fire_active": fire.active,
            "fire_error": self._fire_error,
            "fire_lines": tuple((describe_fire_state(s), s.state == "warning") for s in fire.states),
            "fire_boxes": tuple(
                (s.kind, s.where.mirrored() if mirror else s.where)
                for s in fire.states
                if s.where is not None and s.state in ("suspected", "warning")
            ),
            "spatial_active": spatial.active,
            "spatial_error": self._spatial_error,
            "spatial_lines": tuple(
                (describe_sector(s), s.state == "near")
                for s in spatial.snapshot.sectors
                if s.state != "unknown"
            ),
            "spatial_problems": tuple(
                f"{h.name}: {h.status}"
                for h in spatial.sensors
                if h.status not in ("ok", "waiting")
            ),
        }

    def for_hud(self) -> dict[str, Any]:
        """For the small panel that is always on top."""
        fire = self.fire
        note = ""
        if fire.active:
            note = " ".join(f"POSSIBLE {k.upper()}" for k in fire.warnings) or (
                "FIRE WATCH: ON" if fire.looking else "FIRE WATCH: WAITING"
            )
        return {
            "environment_active": self.env.active,
            "spatial_active": self.spatial.active,
            "fire_note": note,
        }

    def for_status_line(self) -> dict[str, Any]:
        """For the terminal."""
        fire = self.fire
        label = "off"
        if fire.active:
            label = "WARNING" if fire.warnings else "on" if fire.looking else "waiting"
        return {
            "environment_active": self.env.active,
            "environment_count": len(self.env.snapshot.objects),
            "spatial_active": self.spatial.active,
            "spatial_near": sum(s.state == "near" for s in self.spatial.snapshot.sectors),
            "fire_label": label,
        }

    def close(self) -> None:
        self._env.close()
        self._spatial.close()
        self._fire.close()
