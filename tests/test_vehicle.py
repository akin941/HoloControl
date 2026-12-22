"""The vehicle layer: what the governor allows, remembers and refuses."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import re

import numpy as np
import pytest

from holocontrol import config
from holocontrol.spatial.frames import CameraView, HeightBand, Mount
from holocontrol.spatial.readings import (
    from_depth_map,
    from_distance,
    from_lidar_scan,
    from_point_cloud,
)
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

    # At full speed it needs 0.56 m to stop, plus its nose, its margin and up to
    # two cells of rounding.
    assert allowed(3.0, 0.8) == 0.8
    assert allowed(0.9, 0.8) == 0.0
    assert 0.0 < allowed(0.72, 0.3) < 0.8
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
    now = dataclasses.replace(HERE, velocity=DriveCommand(0.3, 0.19))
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
        return 0.55 / abs(math.sin(a)) if abs(math.sin(a)) > 0.1 else math.inf

    governor = _governor(_scan(beside), profile=long_rover)
    assert _decide(governor).limit == GO
    turning = DriveCommand(turn=0.8)
    now = dataclasses.replace(HERE, velocity=turning)
    assert _decide(governor, turning, now).command.turn < 0.2


def test_what_it_already_does_counts_too():
    # Told to go slowly, but still moving fast towards a wall.
    fast = dataclasses.replace(HERE, velocity=DriveCommand(0.8))
    governor = _governor(_scan(_wall(0.75)))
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

    def age(t):
        grid.refresh(t)
        return grid.look(x, y, t)[1][0]

    assert age(0.4) == pytest.approx(0.4)
    assert math.isinf(age(0.6))  # the scanner fell silent
    assert math.isinf(age(-5.0))  # its clock restarted


def test_the_memory_stays_put_while_the_vehicle_moves():
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    grid.add(_scan(_wall(3.0)), HERE)
    for x in np.arange(0.0, 9.0, 0.7):
        grid.follow(x, -x / 2.0)
    grid.refresh(0.0)
    assert grid.look(np.array([3.02]), np.array([0.0]), 0.5)[0].any() or grid.look(
        np.array([2.98]), np.array([0.0]), 0.5
    )[0].any()
    grid.follow(500.0, 0.0)
    grid.refresh(0.0)
    assert not grid.occupied.any()


def test_a_reading_is_placed_where_the_vehicle_was():
    grid = LocalGrid()
    at = Odometry(0.0, 2.0, 1.0, math.pi / 2.0)  # facing +y
    grid.follow(at.x, at.y)
    grid.add(from_distance("s", 0.0, 1.5, Mount(z=0.2), max_range=3.0, beam_deg=4), at)
    grid.refresh(0.0)
    ix, iy = np.nonzero(grid.occupied)
    assert (ix + grid.corner[0]) * 0.1 == pytest.approx(2.0, abs=0.15)
    assert (iy + grid.corner[1]) * 0.1 == pytest.approx(2.5, abs=0.15)


# -- several sensors, and what each cannot see -----------------------------------


def _bumper(distance, t=0.0):
    return from_distance("bumper", t, distance, Mount(x=0.3, z=0.1), max_range=3.0, beam_deg=40)


def test_one_sensor_cannot_erase_what_another_saw():
    # A low box or a pane of glass: the bumper hears it, the lidar looks past.
    for order in ((_bumper(0.2), _scan()), (_scan(), _bumper(0.2))):
        governor = _governor(*order)
        assert _decide(governor).command == STOP
        for i in range(1, 30):
            governor.see(_scan(t=i * 0.1), HERE)
        assert _decide(governor, t=2.9).command == STOP
    governor.see(_bumper(None, t=3.0), HERE)
    assert _decide(governor, t=3.0).limit == GO


def test_a_late_reading_cannot_erase_a_newer_one():
    governor = _governor(_scan(_wall(0.45), t=0.3))
    governor.see(_scan(t=0.0), HERE)
    assert _decide(governor, t=0.3).command == STOP


def test_a_living_sensor_does_not_cover_for_a_dead_one():
    rear = Mount(x=-0.3, z=0.2, yaw_deg=180)
    governor = _governor(_scan())
    for i in range(1, 20):
        t = i * 0.1
        governor.see(from_distance("rear", t, None, rear, max_range=3.0), HERE)
        if t > 0.6:
            assert _decide(governor, t=t).command == STOP


def test_a_covered_scanner_vouches_for_nothing():
    governor = _governor(_scan())
    assert _decide(governor).limit == GO
    governor.see(_scan(lambda a: math.nan, t=0.1), HERE)
    assert _decide(governor, t=0.1).command == STOP


def test_places_seen_longer_ago_make_it_slower():
    now = dataclasses.replace(HERE, velocity=DriveCommand(0.6))
    speeds = []
    for age in (0.0, 1.5):
        # The scanner still turns, but no longer looks ahead.
        governor = _governor(_scan(_wall(1.6), t=-age))
        governor.see(_scan(lambda a: math.nan if abs(a) < 0.03 else math.inf, t=0.0), HERE)
        speeds.append(_decide(governor, now=now).command.forward)
    assert speeds[1] < speeds[0]


def _depth(box_at=None, box_height=0.45):
    """What a level camera 1 m up sees of a floor and a low box."""
    view, rows, columns = CameraView(65.0), 63, 84
    down = np.asarray(view.across((np.arange(rows) + 0.5) / rows)) * rows / columns
    depth = np.where(down > 0, 1.0 / np.maximum(down, 1e-9), 50.0).clip(max=50.0)
    if box_at is not None:
        meets = 1.0 - down * box_at
        depth = np.where((meets <= box_height) & (meets >= 0), np.minimum(depth, box_at), depth)
    return np.repeat(depth[:, None], columns, axis=1)


def test_a_low_box_is_not_forgotten_as_it_slips_under_the_picture():
    mount, band = Mount(x=0.3, z=1.0), HeightBand(0.3, 1.8)
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    remembered = []
    for i, gap in enumerate(np.arange(1.6, 0.1, -0.1)):  # the box stands at x = 1.9
        at = Odometry(float(i), 1.6 - gap, 0.0, 0.0)
        reading = from_depth_map("cam", float(i), _depth(gap), CameraView(65.0), mount, band)
        grid.add(reading, at)
        grid.refresh(float(i))
        ix, iy, _ = grid.index(np.array([1.95, 1.85]), np.array([0.02, 0.02]))
        remembered.append(bool(grid.occupied[ix, iy].any()))
    assert all(remembered)


@pytest.mark.parametrize(
    ("profile", "radius", "aside"),
    [("rover", 0.02, 0.0), ("rover", 0.02, 0.18), ("rover", 0.02, -0.07), ("rover", 0.1, 0.11),
     ("car", 0.05, 0.4), ("car", 0.1, 0.0), ("drone", 0.03, 0.18), ("drone", 0.1, 0.05)],
)
def test_a_post_that_gives_no_echo_is_not_driven_into(profile, radius, aside):
    vehicle = PROFILES[profile]
    x, t = 0.0, 0.0
    post = 8.0 + vehicle.footprint.length / 2.0
    governor = Governor(vehicle)
    velocity = STOP
    for _ in range(250):
        gap = post - x
        angles = np.radians(np.arange(-180, 180))
        ranges = np.full(360, math.inf)
        # Every ray that passes through the post fails, near or far.
        across = np.sin(angles) * gap - np.cos(angles) * aside
        ranges[(np.abs(across) < radius) & (np.abs(angles) < 1.5)] = math.nan
        here = Odometry(t, x, 0.0, 0.0, velocity)
        governor.see(from_lidar_scan("l", t, angles, ranges, Mount(z=0.3), max_range=10.0), here)
        command = governor.decide(DriveCommand(vehicle.max_speed), t, here, t).command
        for _ in range(10):
            velocity = vehicle.next_velocity(velocity, command, 0.01)
            x += velocity.forward * 0.01
        t += 0.1
    # It may not even set off: a scanner that stands still cannot tell a thin dark
    # post nearby from a thick one far away.
    assert post - radius - x - vehicle.footprint.length / 2.0 > 0.0


def _forgets(mount, view, band, bottom, top, half_width=5.0, aside=0.0, until=0.45):
    """Drive a camera towards a thing; how near it was when it was forgotten."""
    rows, columns = 63, 84
    right = np.asarray(view.across((np.arange(columns) + 0.5) / columns))
    down = np.asarray(view.across((np.arange(rows) + 0.5) / rows)) * rows / columns
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    for i, gap in enumerate(np.arange(2.5, until, -0.08)):
        floor = np.where(down > 0, mount.z / np.maximum(down, 1e-9), 50.0).clip(max=50.0)
        depth = np.repeat(floor[:, None], columns, axis=1)
        meets = mount.z - down * gap
        beside = np.abs(-right * gap - aside) <= half_width
        hit = ((meets >= bottom) & (meets <= top))[:, None] & beside[None, :]
        depth = np.where(hit, np.minimum(depth, gap), depth)
        t = i * 0.1
        grid.add(from_depth_map("cam", t, depth, view, mount, band), Odometry(t, 3.0 - gap, 0.0, 0.0))
        grid.refresh(t)
        x = 3.0 + mount.x
        ix, iy, _ = grid.index(np.array([x - 0.05, x + 0.05]), np.array([aside, aside]))
        if i > 3 and not grid.occupied[ix, iy].any():
            return round(gap, 2)
    return None


def test_a_camera_remembers_what_leaves_its_picture_at_any_edge():
    band = HeightBand(0.3, 1.8)
    narrow, wide = CameraView(65.0), CameraView(90.0)
    low_camera, high_camera = Mount(x=0.3, z=0.4), Mount(x=0.3, z=1.0)
    assert _forgets(high_camera, narrow, band, 0.0, 0.45) is None  # a box, below
    assert _forgets(low_camera, narrow, band, 1.0, 1.1) is None  # a table top, above
    assert _forgets(low_camera, narrow, band, 0.8, 1.8) is None  # a cupboard
    assert _forgets(high_camera, wide, band, 0.0, 0.40, 0.15, aside=0.7) is None  # beside
    assert _forgets(high_camera, narrow, band, 0.0, 0.33) is None  # just tall enough


def test_a_point_cloud_vouches_only_with_a_stated_view():
    points = np.array([[r, 0.0, -0.9] for r in np.linspace(0.15, 9, 200)])
    band = HeightBand(0.3, 1.8)
    for view, seen in (({}, False), ({"down_deg": 45.0, "up_deg": 60.0}, True)):
        grid = LocalGrid()
        grid.follow(0.0, 0.0)
        fan = np.concatenate([
            points @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
            for a in np.radians(np.arange(-20, 21))
        ])
        grid.add(from_point_cloud("c", 0.0, fan, Mount(z=0.9), band, **view), HERE)
        grid.refresh(0.0)
        _, age = grid.look(np.array([2.0, 0.4]), np.array([0.0, 0.0]), 0.0)
        assert bool(age[0] == 0.0) is seen
        assert math.isinf(age[1])  # too near to see all heights, stray points or not


def test_two_parts_of_one_scan_both_count():
    governor = _governor(_scan())
    governor.see(_scan(lambda a: 0.4 if abs(a) < 0.3 else math.nan), HERE)
    assert _decide(governor).command == STOP
    governor = _governor(_scan(lambda a: 0.4 if abs(a) < 0.3 else math.nan))
    governor.see(_scan(), HERE)
    assert _decide(governor).command == STOP


def test_a_scan_sent_in_halves_still_counts_failing_rays():
    governor = _governor(_scan())
    for i in range(1, 6):
        t = i * 0.1
        full = lambda a: math.nan if abs(a) < 0.02 else math.inf  # noqa: E731
        for start in (-90, 90):
            angles = np.radians(np.arange(start, start + 180))
            ranges = np.array([full(math.remainder(a, 2 * math.pi)) for a in angles])
            governor.see(
                from_lidar_scan("lidar", t, angles, ranges, Mount(z=0.4), max_range=10.0), HERE
            )
        limit = _decide(governor, t=t).limit
    assert limit == UNSEEN


def test_an_all_round_cloud_vouches_all_round():
    turns = np.radians(np.arange(360))
    rings = np.array([[r * math.cos(a), r * math.sin(a), -0.9] for a in turns for r in (0.7, 3.0, 9.0)])
    cloud = from_point_cloud(
        "c", 0.0, rings, Mount(z=0.9), HeightBand(0.3, 1.8), down_deg=45.0, up_deg=60.0
    )
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    grid.add(cloud, HERE)
    grid.refresh(0.0)
    _, age = grid.look(np.array([2.0, 0.0, -2.0]), np.array([0.0, 2.0, 0.0]), 0.0)
    assert (age == 0.0).all()


def test_single_failed_rays_do_not_stop_it():
    pick = np.random.default_rng(0)
    governor = Governor(ROVER)
    free = 0
    for i in range(100):
        t = i * 0.1
        governor.see(_scan(lambda a: math.nan if pick.random() < 0.01 else math.inf, t), HERE)
        free += _decide(governor, t=t).limit == GO
    assert free > 85


def test_a_coarse_scanner_sees_free_only_as_far_as_its_rays_are_close():
    angles = np.radians(np.arange(0, 360, 3))
    coarse = from_lidar_scan("c", 0.0, angles, np.full(120, math.inf), Mount(z=0.3), max_range=10.0)
    grid = LocalGrid()
    grid.follow(0.0, 0.0)
    grid.add(coarse, HERE)
    grid.refresh(0.0)
    _, age = grid.look(np.array([1.5, 3.0]), np.array([0.0, 0.0]), 0.0)
    assert age[0] == 0.0 and math.isinf(age[1])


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


def test_turning_needs_the_sides_to_have_been_seen():
    turn = DriveCommand(turn=1.0)
    rear_only = from_distance(
        "rear", 0.0, None, Mount(x=-0.3, z=0.2, yaw_deg=180), max_range=3.0
    )
    assert _decide(_governor(rear_only), turn).command == STOP
    assert _decide(_governor(_nose_camera()), turn).command == STOP
    # A circle too tight to leave the unseen cells is no way forward either.
    assert _decide(_governor(rear_only), DriveCommand(0.4, 1.05)).command == STOP
    assert _decide(_governor(rear_only), DriveCommand(-0.4, 1.05)).command == STOP
    # Seen all round a while ago, and since then only ahead: it may creep.
    governor = _governor(_scan())
    for i in range(1, 70):
        governor.see(_nose_camera(i * 0.1), HERE)
    assert _decide(governor, turn, t=6.9).limit == CREEPING


def test_the_slowest_crawl_is_checked_like_any_other():
    behind_only = _governor(_scan(fov=90, mount=Mount(z=0.4, yaw_deg=180)))
    for speed in (0.001, 0.01, 0.03):
        assert _decide(behind_only, DriveCommand(speed)).command == STOP
    quick = dataclasses.replace(ROVER, reaction=0.1)
    for speed in (0.01, 0.03):
        assert _decide(_governor(_scan(_wall(0.41)), profile=quick), DriveCommand(speed)).command == STOP


def test_what_cannot_stop_in_time_may_not_start():
    barge = dataclasses.replace(PROFILES["boat"], brake=0.01, max_speed=0.5)
    now = dataclasses.replace(HERE, velocity=DriveCommand(0.5))
    assert _decide(_governor(_scan(), profile=barge), DriveCommand(0.5), now).command == STOP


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
    grid.refresh(1.0)
    ix, _ = np.nonzero(grid.occupied)
    assert (ix + grid.corner[0]).mean() * 0.1 == pytest.approx(2.5, abs=0.1)
    # From before anything is known: it cannot be placed, so it is not used.
    before = grid.occupied.sum()
    controller.step([from_distance("s", -9.0, 1.0, Mount(z=0.2), max_range=3)], 1.0)
    grid.refresh(1.0)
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
    for package in ("gestures", "cursor", "platform", "app", "server", "vision", "spatial"):
        for path in (root / package).rglob("*.py"):
            assert not re.search(r"^\s*(from|import) holocontrol\.(vehicle|sim)", path.read_text(), re.M), path


# -- failed rays: how near could the thing be? ---------------------------------


def _with_failed(degrees, others=math.inf, times=3):
    """A governor after several scans in which the rays at these bearings failed."""
    failed = {round(d) for d in degrees}
    scans = [
        _scan(lambda a: math.nan if round(math.degrees(a)) in failed else others, t=i * 0.1)
        for i in range(times)
    ]
    governor = _governor(*scans)
    governor.grid.refresh(scans[-1].t)
    return governor


def _free(governor, metres, t=0.2, creeping=False):
    """Whether the cells at these distances straight ahead count as seen free."""
    x = np.array(metres)
    _, age = governor.grid.look(x, np.full(len(x), 0.01), t, creeping)
    return (age <= 1.0).tolist()


def test_a_narrow_failure_leaves_no_doubt_where_nothing_would_fit():
    # Two degrees between the rays beside it: 2.5 cm fit from 0.6 m on, 4 cm from 1 m.
    governor = _with_failed([0])
    assert _free(governor, [0.35, 0.8, 1.35, 3.0]) == [True, False, False, False]
    assert _free(governor, [0.35, 0.8, 1.35, 3.0], creeping=True) == [True, True, False, False]


@pytest.mark.parametrize("wide", [3, 10, 40])
def test_the_wider_the_failure_the_nearer_the_doubt(wide):
    governor = _with_failed(range(-wide, wide + 1))
    fits_from = config.VEHICLE_SMALLEST_THING_METRES / math.radians(2 * wide + 2)
    assert _free(governor, [fits_from + 0.1, fits_from + 0.5]) == [False, False]


@pytest.mark.parametrize("radius", [0.013, 0.05, 0.2])
@pytest.mark.parametrize("distance", [0.45, 0.8, 1.5, 3.0])
def test_a_dark_thing_is_never_inside_space_called_free(radius, distance):
    """For every place of the thing between the rays."""
    for part in np.linspace(0.0, 1.0, 9):
        bearing = math.radians(part)
        half = math.asin(radius / distance)
        hidden = [
            d for d in range(-90, 90) if abs(math.radians(d) - bearing) <= half
        ]
        if not hidden:
            continue  # between the rays: covered by the gap rule
        governor = _with_failed(hidden)
        edge = np.linspace(-math.pi, math.pi, 24)
        x = distance * math.cos(bearing) + radius * 0.99 * np.cos(edge)
        y = distance * math.sin(bearing) + radius * 0.99 * np.sin(edge)
        _, age = governor.grid.look(x, y, 0.2)
        assert (age > config.VEHICLE_FREE_VALID_SECONDS).all(), (part, distance, radius)


def test_when_everything_fails_nothing_is_free():
    governor = _with_failed(range(-180, 180))
    for creeping in (False, True):
        assert _free(governor, [0.4, 1.0], creeping=creeping) == [False, False]


@pytest.mark.parametrize("step", [1.0, 1 / 3, 0.225, 0.1125])
def test_fine_scanners_do_not_round_a_dark_post_away(step):
    pick, angles = np.random.default_rng(3), np.radians(np.arange(0.0, 360.0, step))
    for _ in range(25):
        distance, bearing = pick.uniform(0.6, 4.5), pick.uniform(-3.0, 3.0)
        x, y, radius = distance * math.cos(bearing), distance * math.sin(bearing), 0.013
        beside = np.abs(x * np.sin(angles) - y * np.cos(angles))
        towards = x * np.cos(angles) + y * np.sin(angles) > 0
        ranges = np.where((beside <= radius) & towards, math.nan, math.inf)
        if not np.isnan(ranges).any():
            continue
        governor = _governor(from_lidar_scan("l", 0.0, angles, ranges, Mount(z=0.3), max_range=10.0))
        governor.grid.refresh(0.0)
        edge = np.linspace(-math.pi, math.pi, 24)
        _, age = governor.grid.look(
            x + radius * 0.98 * np.cos(edge), y + radius * 0.98 * np.sin(edge), 0.0
        )
        assert np.isinf(age).all(), (step, distance, bearing)


def test_a_dark_box_below_a_visible_wall_stays_unseen_to_a_camera():
    """Its pixels fail, and in the same columns the wall above it is measured."""
    rows, columns, view = 120, 160, CameraView(90.0)
    down = np.asarray(view.across((np.arange(rows) + 0.5) / rows)) * rows / columns
    right = np.asarray(view.across((np.arange(columns) + 0.5) / columns))
    floor = np.where(down > 0, 0.4 / np.maximum(down, 1e-9), 6.0).clip(max=6.0)
    depth = np.repeat(floor[:, None], columns, axis=1)
    box = (np.abs(right) * 1.5 < 0.3)[None, :] & ((0.4 - down * 1.5 < 0.6) & (0.4 - down * 1.5 > 0.0))[:, None]
    depth[box] = math.nan
    governor = Governor(ROVER)
    for i in range(3):
        governor.see(
            from_depth_map("cam", i * 0.1, depth, view, Mount(z=0.4), HeightBand(0.1, 0.5)),
            dataclasses.replace(HERE, t=i * 0.1),
        )
    governor.grid.refresh(0.2)
    for creeping in (False, True):
        assert not any(_free(governor, [0.8, 1.5, 1.8], creeping=creeping))


def test_it_goes_round_directions_that_keep_failing():
    governor = _with_failed([0, 1, -1])
    planner = Planner(ROVER, (7.0, 0.0))
    planner.command(governor.grid, dataclasses.replace(HERE, t=0.2), 0.2)
    aside = [abs(y) for x, y in planner.path if 2.0 < x < 5.0]
    assert min(aside) > 0.25


def test_it_turns_the_shorter_way_when_the_way_changes_sides():
    governor = _governor(_scan())
    governor.grid.refresh(0.0)
    planner = Planner(ROVER, (0.0, 5.0))
    assert planner.command(governor.grid, HERE, 0.0).turn > 0
    planner.goal = (0.0, -5.0)
    assert planner.command(governor.grid, dataclasses.replace(HERE, t=1.0), 1.0).turn < 0
