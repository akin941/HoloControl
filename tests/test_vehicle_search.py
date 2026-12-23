"""Where a recognized person is and goes: the camera says who, a low scan says where not."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from holocontrol import config
from holocontrol.environment import EnvironmentObject
from holocontrol.sim.world import Obstacle, SimSensor, SimVehicle, World
from holocontrol.spatial.frames import CameraView, Mount
from holocontrol.spatial.readings import from_lidar_scan
from holocontrol.vehicle.beings import Sighting, sightings_from_picture, usable_sighting
from holocontrol.vehicle.commands import PROFILES, DriveCommand, Odometry
from holocontrol.vehicle.controller import VehicleController
from holocontrol.vehicle.governor import Governor
from holocontrol.vision.object_detector import Box

ROVER = PROFILES["rover"]
WALKING = config.BEING_WALKING_SPEED


def _person(x, y, vx=0.0, vy=0.0, height=1.7):
    speed = math.hypot(vx, vy)
    path = ((x + vx * 60, y + vy * 60),) if speed else ()
    return Obstacle(x, y, radius=0.25, being="person", speed=speed, path=path, height=height)


def _notice(governor, things, seen_at, told, at=(0.0, 0.0)):
    here = Odometry(seen_at, *at, 0.0)
    governor.notice([
        Sighting(
            seen_at, one.being, (one.centre(seen_at)[0] - at[0]) * told,
            (one.centre(seen_at)[1] - at[1]) * told, 0.8, eye=(0.0, 0.0), upright=one.height >= 1.2,
        ) for one in things if one.being
    ], here)


def _watch(things, *, seconds=1.5, heights=(0.3,), told=1.0, profile=ROVER, blind_from=9.0):
    """A governor that has looked for a while. ``told``: factor on the camera's distance;
    ``blind_from``: the camera sees nobody any more."""
    world, governor = World(list(things)), Governor(profile)
    scans = [
        SimSensor(f"l{h}", "lidar", Mount(z=h), 360.0, 10.0, 10.0, 0.0, seed=2) for h in heights
    ]
    for i in range(round(seconds / 0.05) + 1):
        t = i * 0.05
        now = Odometry(t, 0.0, 0.0, 0.0)
        for scan in scans:
            for reading in scan.poll(world, now, t):
                governor.see(reading, now)
        if t >= 0.25 and i % 4 == 0 and t - 0.25 < blind_from:
            _notice(governor, things, t - 0.25, told)
    return governor, t


def _steady(governor, t):
    """The fastest speed it may go on with."""
    for speed in np.linspace(governor.profile.max_speed, 0.0, 41):
        going = DriveCommand(float(speed))
        now = Odometry(t, 0.0, 0.0, 0.0, going)
        if speed == 0.0 or governor.decide(going, t, now, t).command == going:
            return float(speed)
    raise AssertionError


def _nearest(governor, t):
    """How near to the vehicle's middle anyone minded can be by now."""
    return min(
        math.hypot(b.x, b.y) - b.reach - WALKING * (t - b.seen_at)
        for places in governor.search.everywhere(governor.beings.around(t), governor.grid, t)
        for b in places
    )


# -- where ------------------------------------------------------------------------


@pytest.mark.parametrize("told", [0.8, 1.0, 1.25])
def test_the_scan_corrects_the_cameras_distance(told):
    governor, t = _watch([_person(3.0, 0.5)], told=told)
    for one in governor.located(t):
        assert math.hypot(one.x - 3.0, one.y - 0.5) < 0.7 and one.reach < 0.9


def test_knowing_where_lets_it_go_faster():
    low, high = _watch([_person(4.0, 0.0)]), _watch([_person(4.0, 0.0)], heights=(1.0,))
    assert _steady(*low) > _steady(*high) + 0.2


def test_who_walks_away_soon_no_longer_holds_it_up_and_who_comes_does():
    """All are 3 m away when the camera sees them for the last time."""
    speeds = {}
    for vx in (-0.8, 0.0, 1.2):
        speeds[vx] = _steady(*_watch(
            [_person(3.0 - vx * 0.9, 0.0, vx)], seconds=1.8, blind_from=0.9
        ))
    assert speeds[1.2] > speeds[0.0] + 0.1 and speeds[0.0] > speeds[-0.8]


@pytest.mark.parametrize("seed", range(12))
def test_they_are_never_nearer_than_what_is_minded(seed):
    """Furniture, wrong distances, people walking anywhere, a camera that then sees
    nobody any more."""
    pick = np.random.default_rng(seed)
    a, d = pick.uniform(-math.pi, math.pi), pick.uniform(1.8, 5.0)
    walk, way = pick.uniform(0.0, 1.5), pick.uniform(-math.pi, math.pi)
    person = _person(d * math.cos(a), d * math.sin(a), walk * math.cos(way), walk * math.sin(way))
    things = [person]
    for _ in range(6):
        b, e = pick.uniform(-math.pi, math.pi), pick.uniform(1.0, 6.0)
        things.append(Obstacle(
            e * math.cos(b), e * math.sin(b), length=pick.uniform(0.2, 1.2), width=0.4, yaw=b
        ))
    told = float(np.clip(1.0 + pick.normal(0.0, 0.14), 0.7, 1.3))
    for seconds in (1.0, 1.9, 2.6):
        governor, t = _watch(things, told=told, seconds=seconds, blind_from=0.8)
        assert _nearest(governor, t) <= math.hypot(*person.centre(t)) - 0.25 + 1e-6


def test_who_is_nowhere_to_be_found_is_soon_forgotten():
    """The detector invented somebody where the scans see that nobody is."""
    governor, t = _watch([])
    _notice(governor, [_person(3.0, 0.0)], t, 1.0)
    assert len(governor.located(t)) == 1
    for i in range(1, 25):
        now = Odometry(t + 0.05 * i, 0.0, 0.0, 0.0)
        for reading in SimSensor("l0.3", "lidar", Mount(z=0.3), 360.0, 10.0, 10.0, 0.0).poll(
            World([]), now, now.t
        ):
            governor.see(reading, now)
        if now.t - t < config.BEING_UNCONFIRMED_SECONDS:
            assert governor.located(now.t)
    assert governor.located(now.t) == []


@pytest.mark.parametrize("ghost", [(2.0, -0.3), (2.4, 0.0), (0.4, 2.0)])
@pytest.mark.parametrize("chair", [False, True])
def test_somebody_invented_does_not_take_a_real_persons_place(ghost, chair):
    """Seen once; then the detector makes somebody up nearby and overlooks them."""
    person, governor = _person(1.3, 1.3), Governor(ROVER)
    things = [person, Obstacle(*ghost, radius=0.2)] if chair else [person]
    scan = SimSensor("l", "lidar", Mount(z=0.3), 360.0, 10.0, 10.0, 0.0, seed=2)
    for i in range(66):
        t = 0.05 * i
        now = Odometry(t, 0.0, 0.0, 0.0)
        for reading in scan.poll(World(things), now, t):
            governor.see(reading, now)
        if i == 15:
            _notice(governor, [person], 0.5, 1.0)
        if i == 31:
            _notice(governor, [_person(*ghost)], 1.3, 1.0)
        if i >= 15:
            assert _nearest(governor, t) <= math.hypot(1.3, 1.3) - 0.25


def test_one_person_does_not_take_the_place_of_another():
    """P is seen once by one camera, Q twice by another. A cupboard lets the places of
    both meet, so they could be the same person as far as the scans can tell."""
    p, q = _person(1.57, 1.03), _person(4.43, -0.58)
    world = World([p, q, Obstacle(3.7, 1.57, length=1.77, width=0.3)])
    scan, governor = SimSensor("l", "lidar", Mount(z=0.3), 360.0, 10.0, 10.0, 0.0, seed=2), Governor(ROVER)
    pictures = {15: (p, 0.5, "left"), 29: (q, 1.2, "front"), 43: (q, 1.9, "front")}
    for i in range(54):
        t = 0.05 * i
        now = Odometry(t, 0.0, 0.0, 0.0)
        for reading in scan.poll(world, now, t):
            governor.see(reading, now)
        if i in pictures:
            who, seen_at, camera = pictures[i]
            governor.notice([Sighting(
                seen_at, "person", who.x, who.y, 0.2 * math.hypot(who.x, who.y),
                detector=camera, eye=(0.0, 0.0), upright=True,
            )], Odometry(seen_at, 0.0, 0.0, 0.0))
        if i >= 15:
            assert _nearest(governor, t) <= math.hypot(1.57, 1.03) - 0.25
    assert _steady(governor, t) < 0.5


def test_a_clock_set_back_starts_the_search_again():
    governor, t = _watch([_person(3.0, 0.0)])
    assert governor.search._scans
    now = Odometry(t - 0.5, 0.0, 0.0, 0.0)
    scan = SimSensor("l0.3", "lidar", Mount(z=0.3), 360.0, 10.0, 10.0, 0.0)
    for reading in scan.poll(World([]), now, now.t):
        governor.see(reading, now)
    assert not governor.search._scans and not governor.search._places


# -- when a scan is no help: as if there were none ------------------------------------


def _same_as_without_scan(governor, t):
    around = governor.beings.around(t)
    assert around and governor.search.everywhere(around, governor.grid, t) == [[b] for b in around]


def test_a_scan_over_the_legs_an_animal_or_someone_not_upright():
    _same_as_without_scan(*_watch([_person(3.0, 0.0)], heights=(0.6,)))
    _same_as_without_scan(*_watch([dataclasses.replace(_person(3.0, 0.0), being="animal")]))
    _same_as_without_scan(*_watch([_person(3.0, 0.0, height=0.25)]))


def test_a_flying_vehicle_does_not_know_how_high_its_scan_is():
    _same_as_without_scan(*_watch([_person(3.0, 0.0)], profile=PROFILES["drone"]))


def test_only_a_level_scan_of_known_height_counts():
    angles, ranges = np.linspace(-1.0, 1.0, 50), np.full(50, 4.0)
    for mount, height in (
        (Mount(z=0.3), 0.3), (Mount(), None), (Mount(z=0.3, pitch_deg=5.0), None),
        (Mount(z=0.3, roll_deg=-5.0), None),
    ):
        assert from_lidar_scan("l", 0.0, angles, ranges, mount, max_range=8.0, open_is_sure=True).height == height
    # It may take something dark for nothing at all.
    assert from_lidar_scan("l", 0.0, angles, ranges, Mount(z=0.3), max_range=8.0).height is None


@pytest.mark.parametrize("behind", [Obstacle(4.4, 0.0, length=0.2, width=4.0), Obstacle(4.3, 0.0, radius=0.3)])
@pytest.mark.parametrize("distance", [3.0, 4.0])
def test_it_stops_before_someone_lying_there(behind, distance):
    """The scan passes over them and meets the wall or chair behind them."""
    lying = _person(distance, 0.0, height=0.25)
    behind = dataclasses.replace(behind, x=behind.x + distance - 3.0)
    assert _drive([lying, behind]) >= config.BEING_KEEP_METRES


def test_a_scan_does_not_take_back_what_another_one_sees():
    """The upper one passes over a child, the lower one meets it."""
    child, wall = _person(1.8, 0.0, height=1.3), Obstacle(3.2, 0.0, length=0.2, width=4.0)
    child = dataclasses.replace(child, height=1.3)
    both = _steady(*_watch([child, wall], heights=(0.15, 0.4)))
    assert both <= _steady(*_watch([child, wall], heights=(0.15,))) + 1e-9


@pytest.mark.parametrize("aside", [0.35, 0.4, 0.6])
def test_beside_a_wall_it_keeps_its_distance_too(aside):
    """The wall is one of the places the camera can have meant, and is nearer."""
    wall = Obstacle(1.0, 0.2 + aside, length=5.0, width=0.1)
    assert _drive([_person(3.0, 0.0), wall], speed=0.25) >= config.BEING_KEEP_METRES


def _drive(things, speed=None):
    """Straight at them. Metres left to the nearest person at a stand."""
    vehicle, world = SimVehicle(ROVER, 0.0, 0.0, 0.0), World(things)
    controller, late = VehicleController(vehicle, ROVER), []
    scan = SimSensor("l", "lidar", Mount(z=0.3), 360.0, 10.0, 10.0, 0.05, seed=4)
    people = World([o for o in things if o.being])
    for step in range(260):
        at, t = vehicle.truth(), vehicle.t
        if step % 4 == 0:
            late += [
                (t + 0.25, Sighting(
                    t, "person", (o.x - at.x) * 1.1, (o.y - at.y) * 1.1, 0.8, eye=(0.0, 0.0),
                    upright=o.height >= 1.2,
                )) for o in people.obstacles
            ]
        controller.want(DriveCommand(speed or ROVER.max_speed), t)
        controller.step(scan.poll(world, at, t), t, [s for due, s in late if due <= t + 1e-9])
        late = [(due, s) for due, s in late if due > t + 1e-9]
        for _ in range(5):
            vehicle.advance(0.01)
    assert vehicle.truth().x > 0.3
    return people.clearance(ROVER, vehicle.truth(), vehicle.t)


# -- the promise ----------------------------------------------------------------------


@pytest.mark.parametrize("turns_at", [2.0, 2.6, 3.2])
def test_who_walks_away_and_turns_round_still_finds_it_standing(turns_at):
    """They walk off in front of it and suddenly come back at full walking speed. At
    every moment braking has to leave room."""
    vehicle, dt = SimVehicle(ROVER, 0.0, 0.0, 0.0), 0.05
    controller = VehicleController(vehicle, ROVER)
    scan = SimSensor("l", "lidar", Mount(z=0.3), 360.0, 10.0, 10.0, 0.05, seed=4)
    x, v, late, fastest, turn = 2.6, 1.3, [], 0.0, 3.0
    for step in range(160):
        t, at = vehicle.t, vehicle.truth()
        if t >= turns_at:
            v = max(-WALKING, v - turn * dt)
        x += v * dt
        if step % 4 == 0:
            late.append((t + 0.25, Sighting(
                t, "person", (x - at.x) * 1.15, 0.0, 0.2 * (x - at.x), eye=(0.0, 0.0), upright=True
            )))
        controller.want(DriveCommand(ROVER.max_speed), t)
        controller.step(
            scan.poll(World([_person(x, 0.0)]), at, t), t, [s for due, s in late if due <= t + 1e-9]
        )
        late = [(due, s) for due, s in late if due > t + 1e-9]
        if x - at.x < 0.9:
            break
        speed = at.velocity.forward
        if speed > config.BEING_REDUCED_SPEED + 0.02:
            fastest = max(fastest, speed)
            braking = SimVehicle(ROVER, at.x, at.y, at.yaw)
            braking._velocity, braking._command, braking._command_at = at.velocity, at.velocity, 0.0
            braking.send(DriveCommand())
            place, pace = x, v  # the worst: from now on they come as fast as they can
            while braking.truth().velocity.forward > 0.0:
                braking.advance(0.01)
                pace = max(-WALKING, pace - turn * 0.01)
                place += pace * 0.01
            left = place - 0.25 - braking.truth().x - ROVER.footprint.length / 2.0
            assert left >= config.BEING_KEEP_METRES, (t, speed)
        for _ in range(5):
            vehicle.advance(0.01)
    assert fastest > 0.5


# -- from the picture ------------------------------------------------------------------


def _picture(x0, y0, x1, y1, metres, mount=Mount(x=0.2, z=1.0)):
    person = EnvironmentObject(
        1, "person", "person", 0.9, Box(x0, y0, x1, y1), 1.0
    )
    (one,) = sightings_from_picture(
        [person], {} if metres is None else {1: metres}, 0.0, CameraView(70.0), mount
    )
    return one


def test_upright_is_only_who_is_seen_whole_and_tall():
    standing = _picture(0.45, 0.3, 0.55, 0.9, 3.0)
    assert standing.upright and standing.eye == (0.2, 0.0)
    assert not _picture(0.45, 0.3, 0.55, 0.9, None).upright  # how tall is not known
    assert not _picture(0.45, 0.3, 0.55, 1.0, 3.0).upright  # feet out of view: a table?
    assert not _picture(0.3, 0.7, 0.7, 0.9, 3.0).upright  # lying across
    assert not _picture(0.45, 0.6, 0.55, 0.9, 3.0).upright  # small
    low, askew = Mount(z=0.3), Mount(z=1.0, roll_deg=10.0)
    assert not _picture(0.45, 0.3, 0.55, 0.9, 3.0, low).upright
    assert not _picture(0.45, 0.3, 0.55, 0.9, 3.0, askew).upright


@pytest.mark.parametrize("height", [0.8, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("down", [0.0, 20.0])
def test_nobody_who_lies_lengthwise_passes_for_upright(height, down):
    """From above they look tall and narrow."""
    pick = np.random.default_rng(1)
    slope, standing = 2.0 * math.tan(math.radians(35.0)), 0
    for near in np.arange(0.8, 5.0, 0.1):
        for far, tall, wide in ((near + 1.7, 0.3, 0.35), (near + 0.3, max(1.9, height + 0.2), 0.45)):
            ends = [
                0.5 - math.tan(math.atan2(z - height, x) + math.radians(down)) / slope / 0.75
                for x, z in ((near, 0.0), (near, tall), (far, 0.0), (far, tall))
            ]
            half = wide / 2.0 / near / slope
            one = _picture(
                0.5 - half, max(0.0, min(ends)), 0.5 + half, min(1.0, max(ends)),
                near * pick.uniform(0.75, 1.3), Mount(z=height, pitch_deg=-down),
            )
            if tall < 0.5:
                assert not one.upright, near
            standing += one.upright and tall > 0.5
    if down == 0.0:  # else the head is out of the picture, which proves nothing
        assert standing > 0


@pytest.mark.parametrize("eye", [(), (0.0,), (0.0, 0.0, 0.0), 3.0, (0.0, math.nan), ("a", "b")])
def test_a_malformed_camera_place_does_not_stop_the_vehicle(eye):
    one = Sighting(0.0, "person", 1.0, 0.0, 0.2, eye=eye, upright=True)
    assert not usable_sighting(one)
    Governor(ROVER).notice([one], Odometry(0.0, 0.0, 0.0, 0.0))
