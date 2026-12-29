"""What a vehicle remembers beyond the governor's grid, to choose its way."""

from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path

import numpy as np
import pytest

from holocontrol.vehicle.commands import PROFILES, Odometry
from holocontrol.vehicle.grid import LocalGrid
from holocontrol.vehicle.memory import Memory
from holocontrol.vehicle.movers import Mover
from holocontrol.vehicle.planner import Planner

ROVER = PROFILES["rover"]


def _grid(x, y, walls, t=0.0):
    """A grid around ``x, y`` that has just seen everything but ``walls`` to be free."""
    grid = LocalGrid()
    grid.follow(x, y)
    grid.free_at[:] = t
    for x0, y0, x1, y1 in walls:
        n = max(2, round(max(x1 - x0, y1 - y0) / 0.05))
        ix, iy, inside = grid.index(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        grid.occupied[ix[inside], iy[inside]] = True
    return grid


def _at(x, y, yaw=0.0):
    return Odometry(0.0, x, y, yaw)


def _think(memory, x, y, goal):
    for _ in range(60):
        memory.think(x, y, goal)


# A dead end 20 m long, open to the left, and the goal behind its end.
DEAD_END = [(0.0, 1.0, 20.0, 1.0), (0.0, -1.0, 20.0, -1.0), (20.0, -1.0, 20.0, 1.0)]


def _been_in(looks=4):
    memory = Memory(ROVER)
    for x in np.arange(-2.0, 18.0, 2.0):
        for _ in range(looks):
            memory.learn(_grid(x, 0.0, DEAD_END), _at(x, 0.0), _at(x, 0.0), 0.0)
    return memory


def test_the_end_of_a_dead_end_is_remembered_out_of_sight():
    memory = _been_in()
    _think(memory, 4.0, 0.0, (24.0, 0.0))
    way = memory.towards(4.0, 0.0, 7.0)
    assert min(x for x, _ in way) < 0.0  # out again, though the goal is ahead
    fresh = Memory(ROVER)
    fresh.learn(_grid(4.0, 0.0, DEAD_END), _at(4.0, 0.0), _at(4.0, 0.0), 0.0)
    _think(fresh, 4.0, 0.0, (24.0, 0.0))
    assert fresh.towards(4.0, 0.0, 7.0) == []  # as far as it knows it can go straight on


def test_a_goal_near_by_needs_no_way_there():
    memory = _been_in()
    _think(memory, 4.0, 0.0, (8.0, 0.0))
    assert memory.towards(4.0, 0.0, 7.0) == []
    assert Memory(ROVER).towards(0.0, 0.0, 7.0) == []


def test_somebody_who_walked_by_does_not_close_the_way():
    memory = Memory(ROVER)
    here = _at(0.0, 0.0)
    for i in range(6):  # across the way at half a metre a second, one look every half
        y = -0.75 + 0.25 * i
        memory.learn(_grid(0.0, 0.0, [(6.0, y, 6.0, y + 0.4)]), here, here, 0.0)
    for _ in range(4):
        memory.learn(_grid(0.0, 0.0, []), here, here, 0.0)
    assert not memory.walls.any()


def test_what_moves_is_no_wall_however_long_it_takes_to_pass(monkeypatch):
    """A ship is long and slow: its trail once looked like a pier, and the boat went round
    in front of it."""
    memory, here = Memory(ROVER), _at(0.0, 0.0)
    for i in range(16):
        y = -3.0 + 0.2 * i
        grid = _grid(0.0, 0.0, [(6.0, y, 6.0, y + 3.0)])
        ship = np.stack([np.full(31, 6.0), np.linspace(y, y + 3.0, 31)], axis=1)
        monkeypatch.setattr(grid, "movers", lambda t, s=ship: [Mover(s, s.mean(axis=0), t)])
        memory.learn(grid, here, here, 0.0)
    assert not memory.walls.any()


def test_a_door_that_was_opened_is_open_once_seen_from_near():
    memory = Memory(ROVER)
    shut, opened = [(3.0, -4.0, 3.0, 4.0)], [(3.0, -4.0, 3.0, -0.8), (3.0, 0.8, 3.0, 4.0)]
    for _ in range(20):
        memory.learn(_grid(0.0, 0.0, shut), _at(0.0, 0.0), _at(0.0, 0.0), 0.0)
    assert memory.wall_at(np.array([3.0]), np.array([0.0])).all()
    for _ in range(4):
        memory.learn(_grid(0.0, 0.0, opened), _at(0.0, 0.0), _at(0.0, 0.0), 0.0)
    assert not memory.wall_at(np.array([3.0]), np.array([0.0])).any()
    assert memory.wall_at(np.array([3.0]), np.array([2.0])).all()


def test_a_place_seen_free_long_ago_takes_no_wall_away():
    memory, wall = Memory(ROVER), [(3.0, -4.0, 3.0, 4.0)]
    for _ in range(20):
        memory.learn(_grid(0.0, 0.0, wall), _at(0.0, 0.0), _at(0.0, 0.0), 0.0)
    for _ in range(20):
        memory.learn(_grid(0.0, 0.0, [], t=-5.0), _at(0.0, 0.0), _at(0.0, 0.0), 0.0)
    assert memory.wall_at(np.array([3.0]), np.array([0.0])).all()


@pytest.mark.parametrize("off", [0.0, 0.7])
def test_it_is_kept_on_the_map_not_where_the_vehicle_thinks_it_is(off):
    """The vehicle has come to count itself 3 m too far and turned by ``off``."""
    memory = Memory(ROVER)
    for _ in range(4):
        memory.learn(_grid(3.0, 0.0, [(6.0, -1.0, 6.0, 1.0)]), _at(3.0, 0.0), _at(0.0, 0.0, off), 0.0)
    x, y = 3.0 * math.cos(off), 3.0 * math.sin(off)
    around = np.arange(-0.2, 0.21, 0.1)
    assert memory.wall_at(x + around, np.full(5, y)).any()
    assert not memory.wall_at(np.array([x + 1.0]), np.array([y])).any()


def test_without_another_way_a_remembered_wall_is_no_reason_to_give_up():
    memory, box = Memory(ROVER), [
        (-3.0, -3.0, 3.0, -3.0), (-3.0, 3.0, 3.0, 3.0), (-3.0, -3.0, -3.0, 3.0), (3.0, -3.0, 3.0, 3.0),
    ]
    for _ in range(5):
        memory.learn(_grid(0.0, 0.0, box), _at(0.0, 0.0), _at(0.0, 0.0), 0.0)
    _think(memory, 0.0, 0.0, (12.0, 0.0))
    assert memory._walk(0.0, 0.0, 500)[-1] == (60, 0)  # through it, as nothing else is left


def test_the_planner_goes_round_a_wall_only_the_memory_knows():
    grid, now = _grid(0.0, 0.0, []), _at(0.0, 0.0)
    planner = Planner(ROVER, (6.0, 0.0))
    planner.command(grid, now, 0.0)
    assert max(abs(y) for _, y in planner.path) < 0.5
    planner.remembered = lambda x, y: (np.abs(x - 3.0) < 0.15) & (np.abs(y) < 2.0)
    planner.command(grid, dataclasses.replace(now, t=1.0), 1.0)
    assert max(abs(y) for _, y in planner.path) > 2.0


def test_the_planner_heads_for_the_last_reachable_place_of_the_way():
    grid = _grid(0.0, 0.0, [(5.0, -8.0, 5.0, 8.0)])
    planner = Planner(ROVER, (30.0, 0.0))
    planner.by_way_of = [(1.0, 0.0), (2.0, 1.0), (3.0, 2.0), (5.0, 2.0)]
    planner.command(grid, _at(0.0, 0.0), 0.0)
    assert math.dist(planner.path[-1], (3.0, 2.0)) < 0.4


def test_the_governor_does_not_know_it():
    for name in ("governor", "grid", "controller", "search", "beings"):
        text = Path(f"src/holocontrol/vehicle/{name}.py").read_text()
        assert not re.search(r"^\s*(from|import)\s.*memory", text, re.M), name


def test_a_detour_once_begun_is_gone_to_its_end():
    """Half way, what is left of it is hardly longer than the straight way back in."""
    memory = _been_in()
    _think(memory, 4.0, 0.0, (24.0, 0.0))
    for x in (0.0, 6.0, 12.0):
        _think(memory, x, -1.8, (24.0, 0.0))
        assert memory.towards(x, -1.8, 7.0), x
    _think(memory, 22.0, -1.8, (24.0, 0.0))
    assert memory.towards(22.0, -1.8, 7.0) == []


@pytest.mark.parametrize("off", [0.0, 0.05, 0.1, 0.15])
def test_a_door_only_just_wide_enough_is_a_way_through(off):
    memory, here = Memory(ROVER), _at(0.0, 0.0)
    wall = [(4.0, -11.0, 4.0, off - 0.33), (4.0, off + 0.33, 4.0, 11.0)]
    for _ in range(5):
        memory.learn(_grid(0.0, 0.0, wall), here, here, 0.0)
    _think(memory, 0.0, 3.0, (9.0, 3.0))
    crossing = [j for i, j in memory._walk(0.0, 3.0, 500) if i == 20]
    assert all(-3 <= j <= 3 for j in crossing)


def test_a_hole_in_what_was_seen_of_a_wall_is_no_door():
    """From afar only bits of a wall are seen."""
    memory, here = Memory(ROVER), _at(0.0, 0.0)
    grid = _grid(0.0, 0.0, [(4.0, -11.0, 4.0, 0.2), (4.0, 0.7, 4.0, 11.0)])
    ix, iy, _ = grid.index(np.full(9, 4.0), np.linspace(0.2, 0.7, 9))
    grid.free_at[ix[0] - 3 : ix[0] + 4, iy.min() - 1 : iy.max() + 2] = -np.inf
    for _ in range(5):
        memory.learn(grid, here, here, 0.0)
    _think(memory, 0.0, 0.0, (9.0, 0.0))
    assert max(abs(j) for _, j in memory._walk(0.0, 0.0, 500)) > 50  # round it
