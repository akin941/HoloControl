"""Following things that move, and slowing down for where they will be."""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
import pytest

from holocontrol.sim.run import Simulation
from holocontrol.sim.scenario import Scenario, TimedCommand
from holocontrol.sim.world import Obstacle, SimSensor, World
from holocontrol.spatial.frames import Mount
from holocontrol.vehicle.commands import PROFILES, DriveCommand, Odometry
from holocontrol.vehicle.governor import GO, Governor
from holocontrol.vehicle.movers import Mover, MoverTracker, nearest_approach
from holocontrol.vehicle.planner import Planner

ROVER = PROFILES["rover"]


def _lidar(seed=0):
    return SimSensor("roof", "lidar", Mount(z=0.4), 360.0, 10.0, 10.0, 0.0, seed=seed)


def _watch(obstacles, seconds, drive=None, start=0.0):
    """A governor that has looked at a world for a while, driving or not."""
    world, sensor, governor = World(obstacles), _lidar(), Governor(ROVER)
    drive = drive or (lambda t: Odometry(t, 0.0, 0.0, 0.0))
    for i in range(int(seconds * 10) + 1):
        t = start + i * 0.1
        for reading in sensor.poll(world, drive(t), t):
            governor.see(reading, drive(t))
    governor.grid.refresh(t)
    return governor, t


def _walker(x, y, vx, vy, radius=0.25):
    return Obstacle(
        x, y, radius=radius, path=((x + vx * 30, y + vy * 30),), speed=math.hypot(vx, vy)
    )


@pytest.mark.parametrize("velocity", [(0.0, 0.6), (-0.5, 0.3), (-1.0, 0.0), (0.0, -0.25)])
def test_a_walker_is_found_with_its_speed(velocity):
    governor, t = _watch([_walker(3.0, 0.5, *velocity)], 2.0)
    (mover,) = governor.grid.movers(t)
    assert mover.velocity == pytest.approx(velocity, abs=0.15)


def test_furniture_does_not_move_however_the_vehicle_does():
    things = [
        Obstacle(4.0, 2.0, length=8.0, width=0.2), Obstacle(3.0, -1.5, length=1.2, width=0.6, yaw=0.4),
        Obstacle(5.0, 0.5, radius=0.2), Obstacle(1.5, 1.2, radius=0.1),
    ]
    for drive in (
        lambda t: Odometry(t, 0.6 * t, 0.0, 0.0),
        lambda t: Odometry(t, 0.0, 0.0, 0.8 * t),
        lambda t: Odometry(t, 0.5 * t, 0.1 * t, 0.3 * t),
    ):
        world, sensor, governor = World(things), _lidar(), Governor(ROVER)
        for i in range(50):
            t = i * 0.1
            for reading in sensor.poll(world, drive(t), t):
                governor.see(reading, drive(t))
            assert governor.grid.movers(t) == []


def test_something_that_stops_is_no_longer_moving():
    # It turns round at the end of its path; stand it still there instead.
    walker = _walker(3.0, 0.0, 0.0, 0.6)
    world, sensor, governor = World([walker]), _lidar(), Governor(ROVER)
    here = Odometry(0.0, 0.0, 0.0, 0.0)
    for i in range(50):
        t = i * 0.1
        if t >= 2.0:
            x, y = walker.centre(2.0)
            world = World([Obstacle(x, y, radius=0.25)])
        for reading in sensor.poll(world, here, t):
            governor.see(reading, dataclasses.replace(here, t=t))
        moving = bool(governor.grid.movers(t))
        if i == 19:
            assert moving
    assert not moving


def test_it_slows_for_someone_about_to_cross_but_not_for_one_who_leaves():
    fast = DriveCommand(0.8)

    def decide(obstacle):
        governor, t = _watch([obstacle], 1.5)
        now = Odometry(t, 0.0, 0.0, 0.0, fast)
        return governor.decide(fast, t, now, t)

    # After 1.5 s both stand at the same place beside the way, 0.75 m off it.
    coming = decide(_walker(0.95, 2.25, 0.0, -1.0))
    leaving = decide(_walker(0.95, -0.75, 0.0, 1.0))
    assert coming.command.forward < 0.8
    assert leaving.limit == GO and leaving.command == fast


def test_prediction_never_frees_a_place():
    # It walks away along the way; where it stands now is still occupied.
    governor, t = _watch([_walker(-0.75, 0.0, 1.0, 0.0)], 1.5)
    fast = DriveCommand(0.8)
    decision = governor.decide(fast, t, Odometry(t, 0.0, 0.0, 0.0, fast), t)
    assert decision.command.forward < 0.8


def test_a_group_never_seen_in_free_space_is_not_followed():
    tracker = MoverTracker()
    for i in range(20):
        cells = np.array([[30 + i, 0], [30 + i, 1]])
        tracker.update(cells, np.full(2, math.inf), i * 0.1)
        assert tracker.moving(i * 0.1) == []


def test_readings_that_cannot_be_ordered_do_no_harm():
    tracker = MoverTracker()
    cells = np.array([[10, 0]])
    for t in (0.0, 0.0, 0.1, -5.0, 0.2):
        tracker.update(cells, np.zeros(1), t)
    tracker.update(np.empty((0, 2), dtype=int), np.empty(0), 0.3)
    assert all(np.isfinite(m.velocity).all() for m in tracker._groups)


@pytest.mark.parametrize(("cells", "apart"), [(90, 5), (400, 5), (20000, 1)])
def test_a_storm_of_points_does_not_hold_up_the_stop(cells, apart):
    random, tracker, slowest = np.random.default_rng(0), MoverTracker(), 0.0
    for i in range(12):
        side = int(math.sqrt(cells)) + 1
        places = np.stack(np.divmod(np.arange(cells), side), axis=1) * apart
        places += random.integers(0, 40, 2)
        began = time.perf_counter()
        tracker.update(places, np.zeros(cells), i * 0.1)
        slowest = max(slowest, time.perf_counter() - began)
    assert slowest < 0.15  # a tenth of this when nothing else is running


def test_a_mover_without_a_valid_place_counts_as_met():
    lost = Mover(np.array([[math.nan, 0.0]]), np.zeros(2), 0.0)
    one = np.zeros(1)
    assert nearest_approach([lost], ROVER.footprint.distance, one, one, one, one, 0.0) == -math.inf


def test_someone_crossing_is_let_pass():
    """Whole runs: people cross the vehicle's way from both sides."""
    for seed, (x, side) in enumerate([(2.5, 1), (3.0, -1), (4.0, 1)]):
        speed = 0.7
        # Timed to be in the way when the vehicle gets there.
        walker = _walker(x, side * speed * (x + 0.3) / 0.75, 0.0, -side * speed)
        scenario = Scenario(
            ROVER, (0.0, 0.0, 0.0), (_lidar(seed),), (walker,), None,
            (TimedCommand(0.0, DriveCommand(0.8)),), 12.0,
        )
        report = Simulation(scenario).run()
        assert report.contact_speed == 0.0, report.outcome
        assert report.metres > 4.0


def test_a_long_boat_that_comes_into_view_bit_by_bit_keeps_its_speed():
    """Its visible part grows; that must not count as motion."""
    tracker = MoverTracker()
    for i in range(25):
        stern = 0.04 * i  # 0.4 m/s
        seen = np.arange(stern, stern + 3.0, 0.1)
        seen = seen[seen >= 2.0 - 0.1 * i]  # a wall beside it hides less and less
        if len(seen):
            cells = np.unique(np.stack([np.floor(seen / 0.1), np.zeros(len(seen))], 1), axis=0)
            free = np.where(cells[:, 0] * 0.1 > stern + 2.8, 0.1, math.inf)
            tracker.update(cells.astype(int), free, i * 0.1)
        for group in tracker._groups:
            assert group.speed < 0.6, (i, group.velocity)
    (group,) = tracker._groups
    assert group.velocity == pytest.approx((0.4, 0.0), abs=0.1)


def test_the_planner_goes_round_where_someone_will_be():
    """Someone walks up towards the straight way and would be on it in time."""
    paths = []
    for velocity in (0.4, 0.0):
        # After 1.5 s both stand at the same place, 2 m beside the way.
        governor, t = _watch([_walker(3.0, -2.0 - 1.5 * velocity, 0.0, velocity)], 1.5)
        planner = Planner(ROVER, (6.0, 0.0))
        planner.command(governor.grid, Odometry(t, 0.0, 0.0, 0.0), t)
        paths.append(max(abs(y) for _, y in planner.path))
    assert paths[0] > paths[1] + 0.3
