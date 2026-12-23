"""Top-down picture of a simulation: the world, and what the vehicle believes."""

from __future__ import annotations

import math

import numpy as np

from holocontrol import config
from holocontrol.sim.run import Simulation
from holocontrol.vehicle.commands import DriveCommand
from holocontrol.vehicle.governor import CAREFUL, CREEPING, GO, OBSTACLE, STOPPED, UNSEEN, Decision
from holocontrol.vehicle.grid import CELL

SIZE = 900
_PANEL = 124

# BGR.
_UNSEEN_SPACE = (45, 45, 45)
_SEEN_FREE = (70, 95, 70)
_REMEMBERED = (60, 60, 230)
_REAL = (200, 200, 200)
_WAY = (230, 180, 60)
_GOAL = (80, 220, 255)
_BEING = (230, 120, 220)
_LIMIT_COLORS = {
    GO: (90, 200, 90),
    OBSTACLE: (60, 60, 230),
    UNSEEN: (40, 160, 240),
    CREEPING: (40, 160, 240),
    STOPPED: (60, 60, 230),
    CAREFUL: (230, 120, 220),
}


def draw(sim: Simulation, decision: Decision) -> np.ndarray:
    import cv2

    grid, t = sim.controller.governor.grid, sim.vehicle.t
    here = sim.vehicle.odometry()
    # Cells as an image: x to the right, y up.
    cells = np.full((grid.cells, grid.cells, 3), _UNSEEN_SPACE, dtype=np.uint8)
    cells[t - grid.free_at <= config.VEHICLE_FREE_VALID_SECONDS] = _SEEN_FREE
    cells[grid.occupied] = _REMEMBERED
    picture = cv2.resize(
        cells.transpose(1, 0, 2)[::-1], (SIZE, SIZE), interpolation=cv2.INTER_NEAREST
    )
    scale = SIZE / (grid.cells * CELL)

    def pixels(points: np.ndarray) -> np.ndarray:
        corner = grid.corner * CELL
        flat = np.stack([points[:, 0] - corner[0], points[:, 1] - corner[1]], axis=1) * scale
        flat[:, 1] = SIZE - flat[:, 1]
        return np.round(flat).astype(np.int32)

    # The picture is what the vehicle believes; the world is laid over it so that
    # both agree at the vehicle.
    true = sim.vehicle.truth()
    swing = here.yaw - true.yaw
    turned = np.array([[math.cos(swing), math.sin(swing)], [-math.sin(swing), math.cos(swing)]])

    def seen_from_here(points: np.ndarray) -> np.ndarray:
        return np.asarray((points - [true.x, true.y]) @ turned + [here.x, here.y])

    for obstacle in sim.world.obstacles:
        cv2.polylines(picture, [pixels(seen_from_here(sim.world.outline(obstacle, t)))], True, _REAL, 2, cv2.LINE_AA)
    if sim.planner is not None:
        if len(sim.planner.path) > 1:
            cv2.polylines(
                picture, [pixels(np.array(sim.planner.path))], False, _WAY, 1, cv2.LINE_AA
            )
        spot = pixels(np.array([sim.planner.goal]))[0]
        cv2.drawMarker(picture, tuple(int(v) for v in spot), _GOAL, cv2.MARKER_STAR, 18, 2)

    for one in sim.controller.governor.located(t, here.x, here.y):
        middle = tuple(int(v) for v in pixels(np.array([[one.x, one.y]]))[0])
        for reach in (one.reach, one.reach + config.BEING_KEEP_METRES):
            cv2.circle(picture, middle, max(1, round(reach * scale)), _BEING, 1, cv2.LINE_AA)

    foot = sim.scenario.profile.footprint
    c, s = math.cos(here.yaw), math.sin(here.yaw)
    nose, side = foot.length / 2.0, foot.width / 2.0
    body = np.array([[nose, 0], [nose * 0.5, side], [-nose, side], [-nose, -side], [nose * 0.5, -side]])
    placed = body @ np.array([[c, s], [-s, c]]) + [here.x, here.y]
    cv2.fillPoly(picture, [pixels(placed)], _LIMIT_COLORS[decision.limit], cv2.LINE_AA)

    canvas = np.vstack([picture, np.full((_PANEL, SIZE, 3), 25, dtype=np.uint8)])
    lines = (
        f"{sim.scenario.profile.name}   t {t:5.1f} s   {decision.limit.upper()}"
        + (f": {decision.reason}" if decision.reason else "")
        + ("   (finding a way out)" if sim.planner is not None and sim.planner.maneuvering else "")
        + (f"   {sim.follower.state}" if sim.follower is not None else ""),
        f"asked    {_speeds(decision.wanted)}",
        f"allowed  {_speeds(decision.command)}",
        _position(sim),
    )
    for i, line in enumerate(lines):
        color = _LIMIT_COLORS[decision.limit] if i == 0 else (220, 220, 220)
        cv2.putText(canvas, line, (14, SIZE + 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 1, cv2.LINE_AA)
    return canvas


def _position(sim: Simulation) -> str:
    here, true = sim.vehicle.odometry(), sim.vehicle.truth()
    navigator = sim.navigator
    localizer = navigator.localizer if navigator else None
    text = f"position by its own count off by {math.dist((here.x, here.y), (true.x, true.y)):.2f} m"
    if navigator is not None and navigator.anchor is not None:
        anchor = navigator.anchor
        found_at = anchor.to_earth(navigator.on_map(here))
        gone = sim.vehicle.t - anchor.fixed_at
        text += f"   with satellites {math.dist(found_at, (true.x, true.y)):.2f} m"
        return text if gone < 2.0 else f"{text}   (none for {gone:.0f} s)"
    if localizer is None:
        return text
    found = localizer.to_map(here)
    text += f"   corrected {math.dist((found.x, found.y), (true.x, true.y)):.2f} m"
    return text if localizer.last.believed else f"{text}   ({localizer.last.reason})"


def _speeds(command: DriveCommand) -> str:
    text = f"forward {command.forward:+.2f} m/s   turn {math.degrees(command.turn):+4.0f} deg/s"
    return text + (f"   left {command.left:+.2f} m/s" if command.left else "")
