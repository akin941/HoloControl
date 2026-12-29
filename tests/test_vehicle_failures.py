"""A place where a vehicle was refused again and again is dear for a while."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from holocontrol.vehicle.commands import PROFILES, DriveCommand, Odometry
from holocontrol.vehicle.failures import Failures
from holocontrol.vehicle.grid import LocalGrid
from holocontrol.vehicle.maneuver import BACK, FORWARD, Search
from holocontrol.vehicle.memory import Memory
from holocontrol.vehicle.planner import Planner

ROVER = PROFILES["rover"]


def _at(x=0.0, y=0.0, yaw=0.0, t=0.0):
    return Odometry(t, x, y, yaw)


def test_three_times_at_one_place_within_a_while():
    failures = Failures(ROVER)
    for i in range(2):
        failures.add(_at(1.0), FORWARD, float(i))
    failures.add(_at(5.0), FORWARD, 2.0)  # somewhere else
    assert failures.places(3.0) == []
    failures.add(_at(1.05, 0.1), FORWARD, 10.0)
    places = failures.places(11.0)
    assert len(places) == 3 and all(1.2 < x < 1.8 and abs(y) < 0.3 for x, y in places)
    assert failures.places(95.0) == []  # the first two are too long ago


def test_the_place_is_where_it_was_going():
    failures = Failures(ROVER)
    for i in range(3):
        failures.add(_at(1.0, yaw=np.pi / 2), BACK, float(i))
    assert all(y < -0.3 and x == pytest.approx(1.0) for x, y in failures.places(3.0))


def test_it_holds_no_more_than_it_needs():
    failures = Failures(ROVER)
    for i in range(1000):
        failures.add(_at(float(i)), FORWARD, i * 0.01)
    assert len(failures._seen) <= 50


def _wall_with_two_gaps(narrow=0.0, wide=3.0):
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    grid.free_at[:] = 0.0
    for y in np.arange(-12.0, 11.95, 0.05):
        if min(abs(y - narrow), abs(y - wide)) > 0.55:
            ix, iy, _ = grid.index(np.array([2.0]), np.array([y]))
            grid.occupied[ix, iy] = True
    return grid


def test_the_planner_takes_the_other_gap_after_that_and_comes_back_to_it_later():
    grid, planner = _wall_with_two_gaps(), Planner(ROVER, (5.0, 0.0))

    def crosses(t):
        planner._planned_at = -np.inf
        # Turning a little: standing still altogether it would look for a way out.
        planner.command(grid, dataclasses.replace(_at(t=t), velocity=DriveCommand(turn=0.2)), t)
        return np.mean([y for x, y in planner.path if abs(x - 2.0) < 0.3])

    assert abs(crosses(0.0)) < 0.7
    for t in (1.0, 2.0, 3.0):
        planner.failures.add(_at(1.5), FORWARD, t)
    grid.free_at[:] = 4.0
    assert crosses(4.0) > 2.3
    grid.free_at[:] = 100.0
    assert abs(crosses(100.0)) < 0.7


def test_the_search_goes_round_it_but_through_it_if_there_is_nothing_else():
    here, goal, avoid = _at(1.0), (5.0, 0.0), [(2.0, 0.0, 0.9)]

    def crosses(grid):
        search = Search(ROVER, grid, here, 0.0, goal, avoid=avoid)
        while not search.done:
            search.work(200)
        return search.legs[-1].poses[-1][1]  # on the way there, or through it already

    assert crosses(_wall_with_two_gaps()) > 1.0
    assert abs(crosses(_wall_with_two_gaps(wide=0.0))) < 0.5


def test_the_memory_does_too():
    memory, here = Memory(ROVER), _at()
    for _ in range(4):
        memory.learn(_wall_with_two_gaps(), here, here, 0.0)

    def crosses():
        memory._to_go = memory._work = None
        for _ in range(60):
            memory.think(0.0, 0.0, (9.0, 0.0))
        return [j * 0.2 for i, j in memory._walk(0.0, 0.0, 500) if i == 10]

    assert max(map(abs, crosses())) < 0.8
    memory.avoid, memory._chosen = [(2.0, 0.0, 0.9)], []
    assert min(crosses()) > 2.0
