"""Back, turn, forth again: getting out of where there is no way ahead."""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest

from holocontrol import config
from holocontrol.sim.run import ARRIVED, BLOCKED, Simulation
from holocontrol.sim.scenario import Scenario
from holocontrol.sim.world import Obstacle, SimDetector, SimSensor
from holocontrol.spatial.frames import Mount
from holocontrol.vehicle.beings import Being
from holocontrol.vehicle.commands import PROFILES, STOP, DriveCommand, Odometry, body_outline
from holocontrol.vehicle.grid import LocalGrid
from holocontrol.vehicle.maneuver import BACK, FORWARD, TURN, Leg, Maneuver, Search, make_room
from holocontrol.vehicle.planner import Planner

CAR, ROVER = PROFILES["car"], PROFILES["rover"]
HERE = Odometry(0.0, 0.0, 0.0, 0.0)


def _wall(x, y, length, width):
    return Obstacle(x, y, length=length, width=width)


GARAGE = (_wall(3.2, 0, 0.2, 4.4), _wall(0, 2.1, 6.4, 0.2), _wall(0, -2.1, 6.4, 0.2))


def _grid(*walls):
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    grid.free_at[:] = 0.0
    for w in walls:
        along = np.arange(-w.length / 2, w.length / 2 + 0.01, 0.05)
        across = np.arange(-w.width / 2, w.width / 2 + 0.01, 0.05)
        x, y = (a.ravel() for a in np.meshgrid(w.x + along, w.y + across))
        ix, iy, _ = grid.index(x, y)
        grid.occupied[ix, iy] = True
    return grid


def _find(profile, grid, goal, beings=(), now=HERE):
    search = Search(profile, grid, now, 0.0, goal, beings)
    rounds = 0
    while not search.done:
        search.work(100)
        rounds += 1
        assert rounds < 200
    return search.legs


def test_out_of_a_garage_backwards_and_then_on():
    grid = _grid(*GARAGE)
    legs = _find(CAR, grid, (-9.0, 6.0))
    assert legs[0].gear == BACK and legs[-1].gear == FORWARD
    outline = np.array(body_outline(CAR.footprint, 0.0, 0.09))
    before = None
    for leg in legs:
        for x, y, yaw in leg.poses:
            c, s = math.cos(yaw), math.sin(yaw)
            ix, iy, _ = grid.index(x + c * outline[:, 0] - s * outline[:, 1], y + s * outline[:, 0] + c * outline[:, 1])
            assert not grid.occupied[ix, iy].any()
            if before is not None:
                gone, swung = math.dist(before[:2], (x, y)), abs(math.remainder(yaw - before[2], 2 * math.pi))
                assert gone < 0.2 and swung <= gone / CAR.min_turn_radius + 1e-6
            before = (x, y, yaw)


def test_where_there_is_no_way_out_it_finds_none_and_comes_to_an_end():
    assert _find(CAR, _grid(*GARAGE, _wall(-3.2, 0, 0.2, 4.4)), (-9.0, 6.0)) == []


def test_headings_do_not_jump_along_a_turn():
    slot = (_wall(0.7, 0, 0.1, 1.0), _wall(-0.2, 0.5, 1.8, 0.1), _wall(-0.2, -0.5, 1.8, 0.1))
    legs = _find(ROVER, _grid(*slot), (3.0, -1.0))
    assert [leg.gear for leg in legs][:3] == [BACK, TURN, FORWARD]
    for leg in legs:
        assert np.abs(np.diff([p[2] for p in leg.poses])).max() < 0.2


def test_it_does_not_plan_to_come_nearer_to_someone():
    someone = Being("person", 0.95, 0.0, 0.3, 0.0)
    legs = _find(ROVER, _grid(), (4.0, 0.0), [someone])
    gaps = []
    for x, y, yaw in (p for leg in legs for p in leg.poses):
        dx, dy = someone.x - x, someone.y - y
        c, s = math.cos(yaw), math.sin(yaw)
        gaps.append(float(ROVER.footprint.distance(np.array(c * dx + s * dy), np.array(c * dy - s * dx))) - someone.reach)
    assert legs[0].gear == BACK and gaps[0] < config.BEING_KEEP_METRES
    assert all(b >= config.BEING_KEEP_METRES or b >= a - 1e-6 for a, b in itertools.pairwise(gaps))


def test_it_thinks_in_portions():
    grid = _grid(*GARAGE)
    search = Search(CAR, grid, HERE, 0.0, (-9.0, 6.0))
    search.work(5)
    assert not search.done and search.legs == []
    grid.occupied[:] = True  # it took a picture; what comes later is the governor's business
    while not search.done:
        search.work(100)
    assert search.legs


@pytest.mark.parametrize("gear", [FORWARD, BACK, TURN])
def test_a_leg_ends_where_it_should_and_without_swinging(gear):
    poses = (
        tuple((0.0, 0.0, 0.05 * i) for i in range(30)) if gear == TURN
        else tuple((gear * 0.1 * i, 0.0, 0.0) for i in range(20))
    )
    drive, now, v, sent = Maneuver(ROVER, [Leg(gear, poses)]), HERE, STOP, [STOP] * 5
    reversals, last = 0, 0.0
    x = yaw = 0.0
    for i in range(400):
        wish = drive.command(now)
        if drive.over:
            break
        sent.append(wish)  # it obeys a quarter of a second late
        v = ROVER.next_velocity(v, sent[-6], 0.05)
        x, yaw = x + v.forward * math.cos(yaw) * 0.05, yaw + v.turn * 0.05
        speed = v.turn if gear == TURN else v.forward
        reversals += last * speed < 0
        last = speed or last
        now = Odometry(i * 0.05, x, 0.0, yaw, v)
    assert drive.over and reversals <= 1
    assert (x, yaw) == pytest.approx(
        (poses[-1][0], poses[-1][2]) if gear == TURN else (poses[-1][0], 0.0), abs=0.13
    )


def test_a_goal_inside_the_turning_circle_is_not_circled():
    planner, grid = Planner(CAR, (1.0, 4.0)), _grid()
    driving = dataclasses.replace(HERE, velocity=DriveCommand(1.0))
    assert planner.command(grid, driving, 0.0) == STOP  # first it stands
    for i in range(1, 200):
        planner.command(grid, dataclasses.replace(HERE, t=i * 0.05), i * 0.05)
        if planner.maneuvering:
            break
    assert planner.maneuvering
    ahead = Planner(CAR, (8.0, 1.0))
    assert ahead.command(grid, driving, 0.0).forward > 0.0


def _lidar(**kwargs):
    return SimSensor("roof", "lidar", Mount(z=1.0), **{"fov_deg": 360.0, "max_range": 12.0, "hz": 10.0, "delay": 0.05, **kwargs})


def test_a_car_gets_out_of_the_garage():
    run = Simulation(Scenario(CAR, (0, 0, 0), (_lidar(),), GARAGE, (-9.0, 6.0), (), 60.0))
    assert run.run().outcome == ARRIVED and run.report.nearest > CAR.margin


def test_blind_behind_it_stays_where_it_is():
    """The governor has not changed: backwards too, only where it was seen free."""
    nose = SimSensor("nose", "lidar", Mount(x=2.3, z=1.0), 180.0, 12.0, 10.0, 0.05)
    run = Simulation(Scenario(CAR, (0, 0, 0), (nose,), GARAGE, (-9.0, 6.0), (), 40.0))
    assert run.run().outcome == BLOCKED and run.report.metres < 1.0


def test_with_someone_close_in_front_it_backs_away():
    person = Obstacle(0.95, 0, radius=0.25, being="person")
    walls = (_wall(-0.5, 0.62, 4, 0.1), _wall(-0.5, -0.62, 4, 0.1))
    eyes = tuple(SimDetector(f"d{a}", Mount(z=1.0, yaw_deg=a), 95.0, seed=a) for a in (0, 90, 180, 270))
    run = Simulation(Scenario(ROVER, (0, 0, 0), (_lidar(),), (person, *walls), (-4.0, 0.0), (), 40.0, detectors=eyes))
    assert run.run().outcome == ARRIVED


def test_what_was_refused_is_not_tried_again_at_once():
    grid, goal = _grid(), (-6.0, 0.3)
    first = Maneuver(ROVER, _find(ROVER, grid, goal)).first
    search = Search(ROVER, grid, HERE, 0.0, goal, refused=[first])
    while not search.done:
        search.work(100)
    assert search.legs and Maneuver(ROVER, search.legs).first != first


def test_a_planner_whose_turn_is_refused_does_something_else():
    """The governor lets it do nothing: the vehicle never moves."""
    planner, grid, seen = Planner(ROVER, (-6.0, 0.3)), _grid(), set()
    for i in range(400):
        t = i * 0.05
        grid.free_at[:] = t
        planner.command(grid, dataclasses.replace(HERE, t=t), t)
        if planner._maneuver is not None:
            seen.add(planner._maneuver.first)
    assert len(seen) >= 3


def test_a_door_of_the_usual_width_is_no_wall():
    for y in (0.0, 0.05, 0.1, 0.15):
        door = (_wall(3.0, y + 2.45, 0.1, 4.0), _wall(3.0, y - 2.45, 0.1, 4.0))  # 0.9 m wide
        planner = Planner(ROVER, (6.0, 0.0))
        planner.command(_grid(*door), HERE, 0.0)
        assert max(abs(py) for _, py in planner.path) < 1.5, y


# -- making room to turn ------------------------------------------------------------------


def _posts():
    """A door 0.9 m wide, 0.4 m behind the middle of the vehicle."""
    return _grid(_wall(-0.4, 2.45, 0.15, 4.0), _wall(-0.4, -2.45, 0.15, 4.0))


def test_half_out_of_a_door_it_goes_on_a_little_before_it_turns():
    (leg,) = make_room(ROVER, _posts(), HERE)
    assert leg.gear == FORWARD and 0.1 <= leg.poses[-1][0] <= 0.6
    assert {p[2] for p in leg.poses} == {0.0}


def test_if_something_stands_ahead_it_goes_back_through():
    grid = _posts()
    ix, iy, _ = grid.index(np.full(21, 0.55), np.linspace(-1.0, 1.0, 21))
    grid.occupied[ix, iy] = True
    legs = make_room(ROVER, grid, HERE)
    assert all(leg.gear == BACK for leg in legs)


def test_where_there_is_room_already_it_stays():
    assert make_room(ROVER, _grid(), HERE) == []
    assert make_room(ROVER, _grid(_wall(3.0, 0.0, 0.2, 4.0)), HERE) == []


def test_a_refused_turn_makes_room_first():
    """As the governor would: no turning, straight on is allowed."""
    planner, grid, x, seen = Planner(ROVER, (0.4, 3.0)), _posts(), 0.0, []
    for i in range(300):
        t = i * 0.05
        grid.free_at[:] = t
        wish = planner.command(grid, Odometry(t, x, 0.0, 0.0), t)
        if wish.turn == 0.0:
            x += wish.forward * 0.05
        if planner._maneuver is not None:
            seen.append(planner._maneuver.first[0])
    assert x > 0.1 and TURN in seen and FORWARD in seen


def test_out_of_time_it_goes_as_far_as_it_got(monkeypatch):
    grid, goal = _grid(*GARAGE), (-9.0, 6.0)
    monkeypatch.setattr(config, "VEHICLE_MANEUVER_PLACES", 400)
    legs = _find(CAR, grid, goal)
    assert legs and legs[-1].gear != BACK
    x, y, _ = legs[-1].poses[-1]
    assert math.dist((x, y), goal) < math.dist((0.0, 0.0), goal)
    assert _find(CAR, _grid(*GARAGE, _wall(-3.2, 0, 0.2, 4.4)), goal) == []  # there is no way at all
