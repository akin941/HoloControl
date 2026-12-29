"""Lining up before a narrow passage and going through it straight."""

from __future__ import annotations

import math

import numpy as np
import pytest

from holocontrol.vehicle.commands import PROFILES, Odometry
from holocontrol.vehicle.doorway import (
    Doorway,
    find,
    line_up,
    look_again,
    near,
    straight_through,
)
from holocontrol.vehicle.grid import LocalGrid
from holocontrol.vehicle.maneuver import BACK, FORWARD, TURN
from holocontrol.vehicle.planner import Planner

ROVER = PROFILES["rover"]


def _wall_with_a_door(width=0.9, middle=0.0, turned=0.0, x=2.0, thick=0.15, long=2.5):
    """A wall across the way at ``x``, turned about the middle of its door."""
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    c, s = math.cos(turned), math.sin(turned)
    for side in (-1, 1):
        for along in np.arange(width / 2.0, width / 2.0 + long, 0.03):
            for deep in np.arange(-thick / 2.0, thick / 2.0 + 0.01, 0.03):
                ix, iy, _ = grid.index(
                    np.array([x + c * deep - s * side * along]), np.array([middle + s * deep + c * side * along])
                )
                grid.occupied[ix, iy] = True
    return grid


def _way(y=0.0, bend=0.0):
    return [(0.2 * i, y + bend * (0.2 * i - 2.0)) for i in range(20)]


def _at(x=0.0, y=0.0, yaw=0.0):
    return Odometry(0.0, x, y, yaw)


@pytest.mark.parametrize("turned", [-0.5, 0.0, 0.3])
@pytest.mark.parametrize("bend", [-0.4, 0.0, 0.4])
def test_its_middle_and_direction_come_from_the_wall_not_from_the_way(turned, bend):
    door = find(_way(bend=bend), _wall_with_a_door(turned=turned), ROVER, _at())
    assert door is not None
    assert math.dist((door.x, door.y), (2.0, 0.0)) < 0.12
    assert abs(math.remainder(door.yaw - turned, 2 * math.pi)) < 0.15
    assert door.width == pytest.approx(0.9, abs=0.15)


def test_a_wide_one_a_far_one_and_one_gone_through_are_none():
    assert find(_way(), _wall_with_a_door(width=1.6), ROVER, _at()) is None
    assert find(_way(), _wall_with_a_door(x=9.0), ROVER, _at()) is None
    assert find(_way(), _wall_with_a_door(), ROVER, _at(2.3)) is None
    assert find(_way(), LocalGrid(), ROVER, _at()) is None


def test_a_wall_on_one_side_only_is_no_passage():
    grid = _wall_with_a_door()
    grid.occupied[:, : int(-grid.corner[1])] = False
    assert find(_way(), grid, ROVER, _at()) is None


DOOR = Doorway(2.0, 0.0, 0.0, 0.9)


def _end(legs):
    return legs[-1].poses[-1]


@pytest.mark.parametrize("now", [_at(0.3, 0.9, -0.6), _at(1.3, 0.5, 0.0), _at(1.5, -0.3, 1.2)])
def test_it_ends_up_right_before_it_and_turned_towards_it(now):
    legs = line_up(DOOR, ROVER, now)
    x, y, yaw = _end(legs)
    assert y == pytest.approx(0.0, abs=1e-6) and math.remainder(yaw, 2 * math.pi) == pytest.approx(0.0, abs=0.09)
    assert 2.0 - x > ROVER.radius + ROVER.margin  # there it can turn without touching the wall
    assert legs[0].poses[0][:2] == (now.x, now.y)
    assert all(leg.gear in (FORWARD, BACK, TURN) for leg in legs)


def test_too_near_it_goes_back_rather_than_turning_round():
    legs = line_up(DOOR, ROVER, _at(1.55, 0.0, 0.3))
    assert BACK in [leg.gear for leg in legs] and FORWARD not in [leg.gear for leg in legs]


def test_standing_well_it_just_goes():
    now = _at(1.1, 0.05, 0.05)
    assert line_up(DOOR, ROVER, now) == []
    (leg,) = straight_through(DOOR, ROVER, now)
    assert leg.gear == FORWARD and {p[1] for p in leg.poses} == {0.0}
    assert _end([leg])[0] > 2.0 + ROVER.footprint.length / 2.0
    assert -DOOR.beyond(1.1, 0.05) < near(ROVER)


def test_from_near_it_looks_again():
    grid = _wall_with_a_door(middle=0.1)
    door = look_again(DOOR, grid, ROVER)
    assert door.y == pytest.approx(0.1, abs=0.06)
    assert look_again(DOOR, LocalGrid(), ROVER) == DOOR


def test_the_planner_lines_up_only_when_it_is_stuck():
    grid, planner = _wall_with_a_door(x=1.4, long=11.0), Planner(ROVER, (5.0, 0.0))
    stood = []
    for i in range(80):
        t = i * 0.05
        grid.free_at[:] = t
        planner.command(grid, Odometry(t, 0.6, 0.25, -0.5), t)
        stood.append(planner.maneuvering)
    assert not any(stood[:25]) and any(stood)
    first = stood.index(True) * 0.05
    assert 1.4 < first < 2.6  # before the search for any other way out begins
