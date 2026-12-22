"""The vehicle layer: what the governor allows, remembers and refuses."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import re

import numpy as np
import pytest

from holocontrol import config
from holocontrol.spatial.frames import Mount
from holocontrol.spatial.readings import from_distance, from_lidar_scan
from holocontrol.vehicle.commands import PROFILES, STOP, DriveCommand, Odometry
from holocontrol.vehicle.controller import VehicleController
from holocontrol.vehicle.governor import CREEPING, GO, STOPPED, UNSEEN, Governor
from holocontrol.vehicle.grid import LocalGrid
from holocontrol.vehicle.planner import Planner

ROVER = PROFILES["rover"]
HERE = Odometry(0.0, 0.0, 0.0, 0.0)
AHEAD = DriveCommand(0.8)


def _scan(ranges=math.inf, t=0.0, fov=360, mount=Mount(z=0.4), max_range=10.0):
    angles = np.radians(np.arange(-fov // 2, fov // 2))
    values = np.full(len(angles), math.inf)
    if callable(ranges):
        values = np.array([ranges(a) for a in angles])
    elif not math.isinf(ranges):
        values[:] = ranges
    return from_lidar_scan("lidar", t, angles, values, mount, max_range=max_range)


def _wall(distance):
    """Ranges to a wide wall square to the vehicle, ``distance`` ahead of its centre."""
    return lambda a: distance / math.cos(a) if math.cos(a) > 0.05 else math.inf


def _governor(*readings, at=HERE, profile=ROVER):
    governor = Governor(profile)
    for reading in readings:
        governor.see(reading, at)
    return governor


def _decide(governor, wanted=AHEAD, now=HERE, t=0.0):
    return governor.decide(wanted, t, dataclasses.replace(now, t=t), t)


# -- the way ahead ------------------------------------------------------------


def test_a_seen_free_way_is_allowed_unchanged():
    decision = _decide(_governor(_scan()))
    assert (decision.command, decision.limit) == (AHEAD, GO)


def test_nothing_seen_means_no_motion():
    assert _decide(_governor()).command == STOP
    behind_only = _governor(_scan(fov=90, mount=Mount(z=0.4, yaw_deg=180)))
    decision = _decide(behind_only)
    assert decision.command == STOP and decision.limit == UNSEEN


def test_closer_walls_mean_slower_and_then_stop():
    def allowed(distance, speed):
        now = dataclasses.replace(HERE, velocity=DriveCommand(speed))
        return _decide(_governor(_scan(_wall(distance))), now=now).command.forward

    # At full speed it needs 0.56 m to stop, plus its nose and its margin.
    assert allowed(3.0, 0.8) == 0.8
    assert 0.0 < allowed(0.92, 0.8) < 0.8
    assert allowed(0.7, 0.8) == 0.0
    assert 0.0 < allowed(0.68, 0.45) < 0.8
    assert allowed(0.40, 0.0) == 0.0


def test_older_data_means_slower():
    now = dataclasses.replace(HERE, velocity=DriveCommand(0.6))
    fresh, old = (
        _decide(_governor(_scan(_wall(1.0), t=-age)), now=now).command.forward
        for age in (0.0, 0.4)
    )
    assert 0.0 <= old < fresh


def test_a_slowed_command_keeps_its_curve():
    wanted = DriveCommand(0.8, 0.5)
    now = dataclasses.replace(HERE, velocity=DriveCommand(0.45, 0.28))
    slowed = _decide(_governor(_scan(_wall(0.72))), wanted, now).command
    assert 0.0 < slowed.forward < 0.8
    assert slowed.turn / slowed.forward == pytest.approx(wanted.turn / wanted.forward)


def test_the_path_counts_not_the_direction():
    # A post beside the way: driving past is fine, turning into it is not.
    def post(a):
        return 1.0 if abs(a - math.radians(45)) < math.radians(6) else math.inf

    governor = _governor(_scan(post))
    straight, turning = DriveCommand(0.8), DriveCommand(0.8, 1.5)
    assert _decide(governor, straight, dataclasses.replace(HERE, velocity=straight)).limit == GO
    now = dataclasses.replace(HERE, velocity=turning)
    assert _decide(governor, turning, now).limit != GO


def test_turning_on_the_spot_sweeps_the_corners():
    long_rover = dataclasses.replace(ROVER, footprint=type(ROVER.footprint)(2.0, 0.4))

    def beside(a):
        return 0.45 / abs(math.sin(a)) if abs(math.sin(a)) > 0.1 else math.inf

    governor = _governor(_scan(beside), profile=long_rover)
    assert _decide(governor).limit == GO
    turning = DriveCommand(turn=0.8)
    now = dataclasses.replace(HERE, velocity=turning)
    assert _decide(governor, turning, now).command.turn < 0.2


def test_what_it_already_does_counts_too():
    # Told to go slowly, but still moving fast towards a wall.
    fast = dataclasses.replace(HERE, velocity=DriveCommand(0.8))
    governor = _governor(_scan(_wall(0.65)))
    assert _decide(governor, DriveCommand(0.1)).command.forward > 0.0
    assert _decide(governor, DriveCommand(0.1), fast).command == STOP


def test_beside_a_wall_it_may_leave_but_not_touch():
    # 5 cm from its side: inside the margin already.
    def wall(a):
        return 0.25 / math.sin(a) if math.sin(a) > 0.03 else math.inf

    governor = _governor(_scan(wall))
    assert _decide(governor, DriveCommand(0.3, 0.6)).command.forward < 0.02
    drone = _governor(_scan(lambda a: 0.3 / math.sin(a) if math.sin(a) > 0.03 else math.inf), profile=PROFILES["drone"])
    assert _decide(drone, DriveCommand(left=0.5)).command == STOP
    assert _decide(drone, DriveCommand(turn=1.0)).command == STOP
    assert _decide(drone, DriveCommand(left=-0.5)).command.left < 0.0


def test_a_slow_crawl_cannot_slip_into_the_unseen():
    # Each step is shorter than a cell; none of them may be waved through.
    governor = _governor(_scan(fov=60, mount=Mount(x=2.2, z=0.4)), profile=PROFILES["car"])
    assert _decide(governor, DriveCommand(0.03)).command == STOP


def test_open_space_ends_where_the_sensor_does():
    sonar = from_distance("sonar", 0.0, None, Mount(z=0.2), max_range=0.7, beam_deg=120)
    now = dataclasses.replace(HERE, velocity=AHEAD)
    assert _decide(_governor(sonar), now=now).command == STOP


# -- memory ----------------------------------------------------------------------


def test_an_obstacle_that_leaves_the_view_is_remembered():
    governor = _governor(_scan(_wall(0.40)))
    # Later nothing is measured ahead: too close for the sensor.
    for i in range(1, 60):
        t = i * 0.1
        governor.see(_scan(lambda a: math.nan if abs(a) < 1.0 else math.inf, t), HERE)
    assert _decide(governor, t=5.9).command == STOP
    # Seen to be gone, it is forgotten.
    governor.see(_scan(t=6.0), HERE)
    assert _decide(governor, t=6.0).limit == GO


def test_free_space_expires():
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    grid.add(_scan(), HERE)
    x, y = np.array([2.0]), np.array([0.0])
    assert not grid.look(x, y, 1.0)[1][0]
    assert grid.look(x, y, config.VEHICLE_FREE_VALID_SECONDS + 0.1)[1][0]
    assert grid.look(x, y, -5.0)[1][0]  # its clock restarted


def test_the_memory_stays_put_while_the_vehicle_moves():
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    grid.add(_scan(_wall(3.0)), HERE)
    for x in np.arange(0.0, 9.0, 0.7):
        grid.follow(x, -x / 2.0)
    assert grid.look(np.array([3.02]), np.array([0.0]), 0.5)[0].any() or grid.look(
        np.array([2.98]), np.array([0.0]), 0.5
    )[0].any()
    grid.follow(500.0, 0.0)
    assert not grid.occupied.any()


def test_a_reading_is_placed_where_the_vehicle_was():
    grid = LocalGrid()
    at = Odometry(0.0, 2.0, 1.0, math.pi / 2.0)  # facing +y
    grid.follow(at.x, at.y)
    grid.add(from_distance("s", 0.0, 1.5, Mount(z=0.2), max_range=3.0, beam_deg=4), at)
    ix, iy = np.nonzero(grid.occupied)
    assert (ix + grid.corner[0]) * 0.1 == pytest.approx(2.0, abs=0.15)
    assert (iy + grid.corner[1]) * 0.1 == pytest.approx(2.5, abs=0.15)


# -- creeping -----------------------------------------------------------------------


def _nose_camera(t=0.0, far=math.inf):
    return _scan(far, t, fov=80, mount=Mount(x=0.3, z=0.4))


def test_only_beside_the_body_may_it_creep_unseen():
    decision = _decide(_governor(_nose_camera()))
    assert decision.limit == CREEPING
    assert 0.0 < decision.command.forward <= ROVER.creep_speed


def test_creeping_can_be_forbidden_and_needs_a_seen_way_beyond():
    careful = dataclasses.replace(ROVER, creep_speed=0.0)
    assert _decide(_governor(_nose_camera(), profile=careful)).command == STOP
    assert _decide(_governor(_nose_camera(far=0.9))).command == STOP


# -- silence and stops ----------------------------------------------------------------


def test_silence_stops_it():
    governor = _governor(_scan())
    late = config.VEHICLE_COMMAND_VALID_SECONDS + 0.1
    assert governor.decide(AHEAD, 0.0, HERE, 0.0).limit == GO
    assert governor.decide(AHEAD, -late, HERE, 0.0).reason == "no recent command"
    assert governor.decide(AHEAD, 1.0, HERE, 0.0).reason == "no recent command"
    assert governor.decide(AHEAD, 0.0, None, 0.0).reason == "no recent position"
    old = dataclasses.replace(HERE, t=-1.0)
    assert governor.decide(AHEAD, 0.0, old, 0.0).reason == "no recent position"
    decision = governor.decide(AHEAD, 1.0, dataclasses.replace(HERE, t=1.0), 1.0)
    assert decision.reason == "no recent sensor data" and decision.command == STOP


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_numbers_that_are_not_numbers_stop_it(bad):
    governor = _governor(_scan())
    assert _decide(governor, DriveCommand(bad)).command == STOP
    assert _decide(governor, DriveCommand(0.5, bad)).command == STOP
    assert _decide(governor, now=dataclasses.replace(HERE, x=bad)).command == STOP


def test_an_emergency_stop_stays_until_released():
    governor = _governor(_scan())
    governor.emergency_stop("button")
    for _ in range(3):
        decision = _decide(governor)
        assert (decision.command, decision.limit, decision.reason) == (STOP, STOPPED, "button")
    governor.release()
    assert _decide(governor).limit == GO


# -- vehicles --------------------------------------------------------------------------


def test_commands_are_fitted_to_the_vehicle():
    assert ROVER.limited(DriveCommand(5.0, -9.0, 1.0)) == DriveCommand(0.8, -1.5, 0.0)
    car = PROFILES["car"]
    assert car.limited(DriveCommand(0.0, 0.5)).turn == 0.0  # cannot turn on the spot
    assert car.limited(DriveCommand(2.0, 1.0)).turn == pytest.approx(0.4)
    drone = PROFILES["drone"].limited(DriveCommand(3.0, 0.0, 4.0))
    assert math.hypot(drone.forward, drone.left) == pytest.approx(2.0)
    assert drone.left / drone.forward == pytest.approx(4.0 / 3.0)


def test_an_impossible_profile_is_refused():
    with pytest.raises(ValueError, match="above 0"):
        dataclasses.replace(ROVER, brake=0.0)
    with pytest.raises(ValueError, match="negative"):
        dataclasses.replace(ROVER, margin=-0.1)


# -- the controller ----------------------------------------------------------------------


class _Vehicle:
    def __init__(self):
        self.at, self.sent, self.error = HERE, [], None

    def odometry(self):
        if self.error:
            raise self.error
        return self.at

    def send(self, command):
        self.sent.append(command)


def test_every_step_sends_what_the_governor_allows():
    vehicle = _Vehicle()
    controller = VehicleController(vehicle, ROVER)
    controller.want(AHEAD, 0.0)
    assert controller.step([], 0.0).command == STOP
    controller.step([_scan()], 0.0)
    assert vehicle.sent == [STOP, AHEAD]


def test_an_error_stops_the_vehicle_and_is_not_hidden():
    vehicle = _Vehicle()
    controller = VehicleController(vehicle, ROVER)
    vehicle.error = OSError("link lost")
    with pytest.raises(OSError, match="link lost"):
        controller.step([], 0.0)
    assert vehicle.sent == [STOP]


def test_a_late_reading_is_placed_at_the_position_of_its_time():
    vehicle = _Vehicle()
    controller = VehicleController(vehicle, ROVER)
    for i in range(11):
        vehicle.at = Odometry(i * 0.1, i * 0.1, 0.0, 0.0)
        controller.step([], i * 0.1)
    # Made at 0.55 s, delivered at 1.0 s: a wall 2 m ahead of x = 0.55.
    controller.step([from_distance("s", 0.55, 2.0, Mount(z=0.2), max_range=3, beam_deg=4)], 1.0)
    grid = controller.governor.grid
    ix, _ = np.nonzero(grid.occupied)
    assert (ix + grid.corner[0]).mean() * 0.1 == pytest.approx(2.5, abs=0.1)
    # From before anything is known: it cannot be placed, so it is not used.
    before = grid.occupied.sum()
    controller.step([from_distance("s", -9.0, 1.0, Mount(z=0.2), max_range=3)], 1.0)
    assert grid.occupied.sum() == before


# -- the planner -------------------------------------------------------------------------


def test_the_planner_goes_round_a_wall_and_gives_up_when_shut_in():
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    grid.free_at[:] = 0.0
    ix, iy, _ = grid.index(np.full(41, 2.0), np.linspace(-2, 2, 41))
    grid.occupied[ix, iy] = True
    planner = Planner(ROVER, (4.0, 0.0))
    planner.command(grid, HERE, 0.0)
    assert max(abs(y) for _, y in planner.path) > 2.2
    assert math.dist(planner.path[-1], (4.0, 0.0)) < 0.3
    grid.occupied[:] = False
    for x, y in ((1.5, None), (-1.5, None), (None, 1.5), (None, -1.5)):
        line = np.linspace(-1.5, 1.5, 61)
        ix, iy, _ = grid.index(np.full(61, x) if x else line, np.full(61, y) if y else line)
        grid.occupied[ix, iy] = True
    assert planner.command(grid, HERE, 1.0) == STOP and planner.path == []


def test_the_planner_stops_at_the_goal():
    planner = Planner(ROVER, (0.1, 0.0))
    assert planner.arrived(HERE) and planner.command(LocalGrid(), HERE, 0.0) == STOP


# -- structure ---------------------------------------------------------------------------


def test_the_layer_is_pure_and_apart_from_the_mouse():
    root = pathlib.Path("src/holocontrol")
    for path in (root / "vehicle").glob("*.py"):
        text = path.read_text()
        assert not re.search(r"^\s*(import time|from time)", text, re.M), path
        assert not re.search(r"^\s*(from|import) holocontrol\.(app|vision|platform|gestures|cursor|sim)", text, re.M), path
    for package in ("gestures", "cursor", "platform", "app"):
        for path in (root / package).rglob("*.py"):
            assert not re.search(r"^\s*(from|import) holocontrol\.(vehicle|sim)", path.read_text(), re.M), path
