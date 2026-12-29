"""The quick ways of working things out give what the plain ones would."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from holocontrol.sim.run import Simulation
from holocontrol.sim.scenario import Scenario
from holocontrol.sim.world import Obstacle, SimSensor, World
from holocontrol.spatial.frames import Mount
from holocontrol.vehicle.commands import PROFILES, DriveCommand, Odometry
from holocontrol.vehicle.grid import _BINS, LocalGrid, _Within
from holocontrol.vehicle.localizer import _Nearest
from holocontrol.vehicle.planner import Planner, _cheapest


@pytest.mark.parametrize("seed", range(4))
def test_the_nearest_point_is_the_nearest(seed):
    pick = np.random.default_rng(seed)
    known, points = pick.uniform(-4, 4, (300, 2)), pick.uniform(-6, 6, (120, 2))
    partner, distance = _Nearest(known, 0.5).find(points)
    apart = np.hypot(*(points[:, None] - known[None]).transpose(2, 0, 1))
    near = apart.min(axis=1) <= 0.5  # further away it does not have to find any
    assert near.sum() > 20
    assert distance[near] == pytest.approx(apart.min(axis=1)[near])
    assert (partner[near] == apart.argmin(axis=1)[near]).all()
    assert (distance[~near] >= 0.5).all()


def test_with_nothing_known_nearby_nothing_is_near():
    partner, distance = _Nearest(np.array([[50.0, 50.0]]), 0.5).find(np.zeros((3, 2)))
    assert np.isinf(distance).all() and (partner == 0).all()


def test_the_smallest_within_a_few_directions():
    pick = np.random.default_rng(1)
    values, towards = pick.uniform(0, 9, _BINS), pick.integers(0, _BINS, 200)
    covers = pick.choice([0, 1, 2, 7, 100, 719, 5000], 200)
    plain = [values[np.arange(a - min(c, _BINS), a + min(c, _BINS) + 1) % _BINS].min() for a, c in zip(towards, covers, strict=True)]
    assert _Within(towards, covers).shortest(values) == pytest.approx(plain)


def _plain_cost(walls, cost, start, goal):
    """Over and over, until nothing gets any cheaper."""
    n = len(walls)
    best = np.full((n + 2, n + 2), np.inf)
    best[start[0] + 1, start[1] + 1] = 0.0
    shut, price = np.pad(walls, 1, constant_values=True), np.pad(cost, 1)
    for _ in range(n * n):
        before = best.copy()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    from_ = np.roll(best, (di, dj), (0, 1))
                    may = ~shut | np.roll(shut, (di, dj), (0, 1))
                    step = (1.414 if di and dj else 1.0) * price * np.where(shut, 5.0, 1.0)
                    new = np.where(may, from_ + step, np.inf)
                    best[1:-1, 1:-1] = np.minimum(best, new)[1:-1, 1:-1]
        if (best == before).all():
            break
    return best[goal[0] + 1, goal[1] + 1]


@pytest.mark.parametrize("seed", range(6))
def test_the_way_found_is_the_cheapest(seed):
    pick = np.random.default_rng(seed)
    walls, cost = pick.random((18, 18)) < 0.25, pick.uniform(1.0, 4.0, (18, 18))
    walls[17, 17] = False
    start, goal = (1, 1), (17, 17)
    path = _cheapest(walls, cost, start, goal)
    least = _plain_cost(walls, cost, start, goal)
    if not path:
        assert math.isinf(least)
        return
    assert path[0] == start and path[-1] == goal
    paid = 0.0
    for a, b in pairwise(path):
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 and (not walls[b] or walls[a])
        paid += (1.414 if a[0] != b[0] and a[1] != b[1] else 1.0) * cost[b] * (5.0 if walls[b] else 1.0)
    assert paid == pytest.approx(least)


def test_what_stands_is_drawn_once_and_what_walks_every_time():
    still = Obstacle(1.0, 0.0, radius=0.3)
    walker = Obstacle(1.0, 0.0, radius=0.3, path=((5.0, 0.0),), speed=1.0)
    world = World([still, walker])
    assert world.outline(still, 0.0) is world.outline(still, 7.0)
    assert world.outline(walker, 2.0)[:, 0].mean() == pytest.approx(3.0)


# -- what can wait is done when there is little else to do -----------------------------------


def _counted(monkeypatch, planner):
    planned = []
    plan = planner._plan
    monkeypatch.setattr(planner, "_plan", lambda grid, now, t, beings: (planned.append(t), plan(grid, now, t, beings))[1])
    return planned


def _free_grid():
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    grid.free_at[:] = 0.0
    return grid


def _moving(t):
    return Odometry(t, 0.0, 0.0, 0.0, DriveCommand(0.5))


def test_a_plan_made_ahead_is_not_made_again(monkeypatch):
    planner, grid = Planner(PROFILES["rover"], (6.0, 0.0)), _free_grid()
    planned = _counted(monkeypatch, planner)
    for i in range(40):
        t = i * 0.05
        planner.command(grid, _moving(t), t)
        if i % 2:  # no scan in this step
            planner.think_ahead(grid, _moving(t), t)
    assert len(planned) <= 6 and all(round(t / 0.05) % 2 for t in planned[1:])
    assert max(np.diff(planned)) <= 0.5


def test_nobody_has_to_think_ahead(monkeypatch):
    planner, grid = Planner(PROFILES["rover"], (6.0, 0.0)), _free_grid()
    planned = _counted(monkeypatch, planner)
    for i in range(40):
        planner.command(grid, _moving(i * 0.05), i * 0.05)
    assert len(planned) == 4 and planner.path


def test_the_way_is_worked_out_even_if_every_step_has_a_scan():
    lidar = SimSensor("roof", "lidar", Mount(z=1.0), 360.0, 10.0, 20.0, 0.05)
    walls = (Obstacle(4.0, 0.0, length=0.2, width=6.0),)
    run = Simulation(Scenario(PROFILES["rover"], (0, 0, 0), (lidar,), walls, (8.0, 0.0), (), 2.0))
    for _ in run:
        pass
    assert run.navigator.memory._to_go is not None and run.planner.path
