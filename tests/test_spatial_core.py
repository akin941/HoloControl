"""Sensor-neutral distance and obstacles: conversions and fusion."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import re

import numpy as np
import pytest

from holocontrol import config
from holocontrol.spatial.frames import CameraView, HeightBand, Mount
from holocontrol.spatial.obstacles import SECTOR_NAMES, Footprint, ObstacleMap
from holocontrol.spatial.readings import (
    from_depth_map,
    from_distance,
    from_lidar_scan,
    from_point_cloud,
)

VIEW = CameraView(hfov_deg=70.0)
BAND = HeightBand(0.3, 1.8)
CAM = Mount(z=1.0)
NEAR = config.SPATIAL_NEAR_METRES


def _state(snapshot, name):
    return next(s for s in snapshot.sectors if s.name == name)


def _evaluate(*readings, t=0.0):
    world = ObstacleMap()
    for reading in readings:
        world.add(reading)
    return world.evaluate(t)


def _lidar(ranges, t=0.0, **kwargs):
    n = len(ranges)
    return from_lidar_scan(
        "lidar", t, np.arange(n) * 2 * math.pi / n, np.array(ranges, dtype=float),
        Mount(z=0.2, **kwargs), max_range=10.0
    )


# -- frames ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("mount", "expected"),
    [
        (Mount(), (1, 0, 0)),
        (Mount(x=0.5, y=-0.2, z=1.0), (1.5, -0.2, 1.0)),
        (Mount(yaw_deg=90), (0, 1, 0)),  # turned left
        (Mount(yaw_deg=180), (-1, 0, 0)),
        (Mount(pitch_deg=90), (0, 0, 1)),  # looking up
    ],
)
def test_a_mount_places_a_point_one_metre_ahead(mount, expected):
    assert mount.to_vehicle(np.array([[1.0, 0.0, 0.0]]))[0] == pytest.approx(expected, abs=1e-9)


def test_roll_leans_right():
    # Rolled 90 degrees clockwise as seen from behind: the left side points up.
    assert Mount(roll_deg=90).to_vehicle(np.array([[0.0, 1.0, 0.0]]))[0] == pytest.approx(
        (0, 0, 1), abs=1e-9
    )


def test_image_left_is_vehicle_left_and_image_top_is_up():
    points = VIEW.to_points(np.full((3, 5), 2.0))
    top_left = points.reshape(3, 5, 3)[0, 0]
    assert top_left[0] == pytest.approx(2.0)
    assert top_left[1] > 0 and top_left[2] > 0


# -- one sensor --------------------------------------------------------------


def test_a_wall_two_metres_ahead_of_the_camera():
    reading = from_depth_map("cam", 0.0, np.full((63, 84), 2.0), VIEW, CAM, BAND)
    snapshot = _evaluate(reading)
    ahead = _state(snapshot, "ahead")
    assert ahead.distance == pytest.approx(2.0, abs=0.1)
    assert ahead.sensor == "cam"
    # The camera sees 35 degrees to each side, so nothing beside or behind.
    assert {s.name for s in snapshot.sectors if s.state != "unknown"} == {
        "ahead", "ahead-left", "ahead-right"
    }


def test_an_obstacle_on_the_left_of_the_image_is_reported_on_the_left():
    depth = np.full((63, 84), 6.0)
    depth[:, :12] = 1.0
    snapshot = _evaluate(from_depth_map("cam", 0.0, depth, VIEW, CAM, BAND))
    assert _state(snapshot, "ahead-left").distance < 1.5
    assert _state(snapshot, "ahead-right").distance > 5.0


def test_a_rear_camera_reports_behind():
    mount = Mount(z=1.0, yaw_deg=180)
    snapshot = _evaluate(from_depth_map("rear", 0.0, np.full((63, 84), 2.0), VIEW, mount, BAND))
    assert _state(snapshot, "behind").distance == pytest.approx(2.0, abs=0.1)
    assert _state(snapshot, "ahead").state == "unknown"


def test_the_floor_is_not_an_obstacle():
    # A camera 1 m up over an empty floor: depth = height / tan(angle below horizon).
    h, w = 63, 84
    v = (np.arange(h) + 0.5) / h
    below = (v - 0.5) * 2 * math.tan(math.radians(35)) * h / w
    column = np.where(below > 0, 1.0 / np.maximum(below, 1e-6), 50.0)
    depth = np.repeat(np.minimum(column, 50.0)[:, None], w, axis=1)
    assert _state(_evaluate(from_depth_map("cam", 0.0, depth, VIEW, CAM, BAND)), "ahead").state == "clear"


def test_a_few_stray_pixels_are_not_an_obstacle():
    depth = np.full((63, 84), 5.0)
    depth[30, 40:45] = 0.5
    snapshot = _evaluate(from_depth_map("cam", 0.0, depth, VIEW, CAM, BAND))
    assert _state(snapshot, "ahead").distance == pytest.approx(5.0, abs=0.3)


def test_unusable_depth_pixels_are_not_clear_space():
    depth = np.full((63, 84), np.nan)
    snapshot = _evaluate(from_depth_map("cam", 0.0, depth, VIEW, CAM, BAND))
    assert {s.state for s in snapshot.sectors} == {"unknown"}


def test_a_lidar_scan_sees_all_round():
    ranges = [5.0] * 360
    ranges[88:93] = [0.8] * 5  # 90 degrees: left
    snapshot = _evaluate(_lidar(ranges))
    assert _state(snapshot, "left").state == "near"
    assert _state(snapshot, "left").distance == pytest.approx(0.8, abs=0.01)
    assert _state(snapshot, "behind").distance == pytest.approx(5.0, abs=0.05)


def test_no_return_is_clear_but_a_bad_ray_is_not():
    assert _state(_evaluate(_lidar([math.inf] * 360)), "ahead").state == "clear"
    for bad in (0.0, math.nan, -1.0):
        assert _state(_evaluate(_lidar([bad] * 360)), "ahead").state == "unknown"


def test_a_turned_lidar_still_reports_in_vehicle_directions():
    ranges = [5.0] * 360
    ranges[0:3] = [0.8] * 3
    assert _state(_evaluate(_lidar(ranges, yaw_deg=180)), "behind").state == "near"


def test_a_low_lidar_is_not_dropped_by_the_height_band():
    assert _state(_evaluate(_lidar([1.0] * 360)), "ahead").state == "near"


def test_a_point_cloud_ignores_the_ground():
    ground = np.stack([np.linspace(0.5, 5, 200), np.zeros(200), np.zeros(200)], axis=1)
    post = np.stack([np.full(50, 3.0), np.zeros(50), np.linspace(0.4, 1.5, 50)], axis=1)
    reading = from_point_cloud("cloud", 0.0, np.concatenate([ground, post]), Mount(), BAND)
    assert _state(_evaluate(reading), "ahead").distance == pytest.approx(3.0)


def test_a_distance_sensor_covers_only_its_beam():
    snapshot = _evaluate(from_distance("sonar", 0.0, 0.6, Mount(yaw_deg=-90), beam_deg=20, max_range=10.0))
    assert _state(snapshot, "right").state == "near"
    assert sum(s.state != "unknown" for s in snapshot.sectors) == 1


def test_a_narrow_beam_cannot_declare_a_whole_direction_clear():
    def ahead(*yaws):
        readings = [
            from_distance(f"s{yaw}", 0.0, None, Mount(yaw_deg=yaw), beam_deg=25, max_range=10.0) for yaw in yaws
        ]
        return _state(_evaluate(*readings), "ahead").state

    assert ahead(0) == "unknown"
    assert ahead(-11, 11) == "clear"  # two sensors cover it together


# -- "clear" has to be earned ---------------------------------------------------


@pytest.mark.parametrize("value", [-math.inf, 0.0, -1.0, math.nan])
def test_a_distance_sensor_that_could_not_measure_is_not_clear(value):
    reading = from_distance("sonar", 0.0, value, Mount(), beam_deg=60, max_range=10.0)
    assert _state(_evaluate(reading), "ahead").state == "unknown"


def test_a_single_near_return_is_not_an_obstacle_but_not_clear_either():
    ranges = [math.inf] * 360
    ranges[0] = 0.4
    assert _state(_evaluate(_lidar(ranges)), "ahead").state == "unknown"
    assert _state(_evaluate(_lidar(ranges)), "left").state == "clear"


def test_a_few_near_cloud_points_or_a_thin_pole_are_not_clear():
    far = np.stack([np.full(400, 9.9), np.linspace(-6, 6, 400), np.zeros(400)], axis=1)
    near = np.array([[0.4, 0.0, 1.0]] * 4)
    cloud = from_point_cloud("cloud", 0.0, np.concatenate([far, near]), Mount(), BAND)
    assert _state(_evaluate(cloud), "ahead").state == "unknown"
    depth = np.full((63, 84), 50.0)
    depth[:, 42][:45] = 0.5
    camera = from_depth_map("cam", 0.0, depth, VIEW, CAM, BAND)
    assert _state(_evaluate(camera), "ahead").state == "unknown"


def _room(near_deg=(), near_range=0.4, wall=3.0):
    ranges = [wall] * 360
    for d in near_deg:
        ranges[d] = near_range
    return ranges


def test_a_weak_near_return_is_not_hidden_by_the_wall_behind_it():
    assert _state(_evaluate(_lidar(_room([0]))), "ahead").state == "unknown"
    wall = np.array([[3.0, y, 1.0] for y in np.linspace(-1.2, 1.2, 200)])
    cloud = from_point_cloud(
        "cloud", 0.0, np.concatenate([wall, [[0.4, 0.0, 1.0]] * 4]), Mount(), BAND
    )
    assert _state(_evaluate(cloud), "ahead").state == "unknown"
    depth = np.full((63, 84), 3.0)
    depth[:46, 42] = 0.5  # a pole over 0.87 % of the picture
    camera = from_depth_map("cam", 0.0, depth, VIEW, CAM, BAND)
    assert _state(_evaluate(camera), "ahead").state == "unknown"


def test_a_slanted_wall_is_an_obstacle_not_a_doubt():
    # Its near end has few points, but they belong to the same surface.
    y = np.linspace(-1.5, 1.5, 400)
    cloud = from_point_cloud(
        "cloud", 0.0, np.stack([2.0 + 0.3 * y, y, np.ones(400)], axis=1), Mount(), BAND
    )
    assert _state(_evaluate(cloud), "ahead").state == "obstacle"


def test_a_sensor_that_became_blind_cannot_withdraw_its_warning():
    world, seen = ObstacleMap(), []
    for i in range(60):
        t = i * 0.1
        blind = i >= 10
        world.add(_lidar(_room(range(-15, 15), 0.0 if blind else 0.8, math.inf), t=t))
        low = _lidar([math.inf] * 360, t=t)
        world.add(dataclasses.replace(low, sensor="low"))
        snapshot = world.evaluate(t)
        seen += [e.kind for e in snapshot.events if e.sector == "ahead"]
    assert seen == ["near", "lost"]
    assert _state(snapshot, "ahead").state == "unknown"


def test_one_sensors_doubt_is_not_overruled_by_anothers_open_view():
    close = from_distance("sonar", 0.0, -math.inf, Mount(), beam_deg=40, max_range=10.0)
    assert _state(_evaluate(close, _lidar([math.inf] * 360)), "ahead").state == "unknown"
    assert _state(_evaluate(close, _lidar([5.0] * 360)), "ahead").state == "unknown"


def test_a_corner_sensor_cannot_vouch_for_the_whole_side():
    car = Footprint(length=4.5, width=1.8)
    angles = np.radians(np.arange(-40, 41))
    side = from_lidar_scan(
        "corner", 0.0, angles, np.full(81, math.inf), Mount(x=2.25, y=0.9, z=0.5, yaw_deg=90), max_range=10.0
    )
    world = ObstacleMap(footprint=car)
    world.add(side)
    assert _state(world.evaluate(0.0), "left").state == "unknown"
    # The same view from the middle of the side does see all of it.
    world = ObstacleMap(footprint=car)
    world.add(from_lidar_scan(
        "side", 0.0, np.radians(np.arange(-90, 91)), np.full(181, math.inf),
        Mount(y=0.9, z=0.5, yaw_deg=90), max_range=10.0
    ))
    assert _state(world.evaluate(0.0), "left").state == "clear"


def test_a_sensor_slightly_off_centre_can_still_see_clear():
    for mount in (Mount(x=0.3, z=0.5), Mount(x=-0.1, y=0.1, z=0.5)):
        reading = from_lidar_scan(
            "lidar", 0.0, np.radians(np.arange(360)), np.full(360, math.inf), mount, max_range=10.0
        )
        assert _state(_evaluate(reading), "ahead").state == "clear"


def test_distance_near_a_corner_is_to_the_outline_not_along_the_centre_line():
    for length, width in ((4.5, 1.8), (10.0, 3.0)):
        x, y = length / 2 - 0.5, width / 2 + 1.0  # one metre beside the vehicle
        cloud = from_point_cloud("c", 0.0, np.array([[x, y, 1.0]] * 5), Mount(z=1.0), BAND)
        cloud = dataclasses.replace(cloud, points=np.array([[x, y, 1.0]] * 5))
        world = ObstacleMap(footprint=Footprint(length, width))
        world.add(cloud)
        found = [s for s in world.evaluate(0.0).sectors if s.distance is not None]
        assert [(s.state, s.distance) for s in found] == [("near", pytest.approx(1.0))]


def test_how_near_a_low_thing_can_come_unseen():
    level = CameraView(65.0).low_blind_metres(Mount(z=1.0), 0.3)
    assert level == pytest.approx(1.46, abs=0.02)
    assert CameraView(65.0).low_blind_metres(Mount(z=1.0, pitch_deg=-30), 0.3) < 0.6
    assert CameraView(65.0).low_blind_metres(Mount(z=0.2), 0.3) == 0.0
    assert CameraView(65.0).low_blind_metres(Mount(z=1.0, pitch_deg=40), 0.3) == math.inf


def test_failed_rays_in_the_middle_are_not_clear():
    ranges = [math.inf] * 360
    for d in range(-10, 10):
        ranges[d] = 0.0
    assert _state(_evaluate(_lidar(ranges)), "ahead").state == "unknown"
    mostly_bad = [math.inf if d % 9 == 0 else math.nan for d in range(360)]
    assert {s.state for s in _evaluate(_lidar(mostly_bad)).sectors} == {"unknown"}


def test_one_failed_ray_does_not_hide_a_whole_direction():
    ranges = [math.inf] * 360
    ranges[3] = math.nan
    assert _state(_evaluate(_lidar(ranges)), "ahead").state == "clear"


def test_scattered_failed_rays_do_not_hide_an_off_centre_lidars_view():
    car = Footprint(length=4.5, width=1.8)
    ranges = np.full(360, math.inf)
    ranges[[0, 20, 90, 200]] = math.nan
    for bad_pair, expected in ((False, "clear"), (True, "unknown")):
        if bad_pair:
            ranges[1:8] = math.nan  # several together: something may be there
        world = ObstacleMap(footprint=car)
        world.add(from_lidar_scan(
            "nose", 0.0, np.radians(np.arange(360)), ranges, Mount(x=2.25, z=0.5), max_range=10.0
        ))
        assert _state(world.evaluate(0.0), "ahead").state == expected
    # Too coarse a scanner cannot afford to lose a ray.
    coarse = np.full(36, math.inf)
    coarse[0] = math.nan
    reading = from_lidar_scan("c", 0.0, np.radians(np.arange(36) * 10), coarse, Mount(z=0.2), max_range=10.0)
    assert len(reading.unsure_bearings) == 1


@pytest.mark.parametrize(
    ("car", "mount"),
    [
        (Footprint(), Mount(z=0.5)),
        (Footprint(4.5, 1.8), Mount(x=2.25, z=0.5)),
        (Footprint(4.5, 1.8), Mount(x=2.25, y=0.9, z=0.5)),
        (Footprint(10.0, 3.0), Mount(x=5.0, z=0.5)),
    ],
)
def test_no_gap_wider_than_five_degrees_is_ever_clear(car, mount):
    angles = np.radians(np.arange(360))
    for start in range(-18, 13):
        ranges = np.full(360, math.inf)
        ranges[[(start + k) % 360 for k in range(6)]] = math.nan
        world = ObstacleMap(footprint=car)
        world.add(from_lidar_scan("lidar", 0.0, angles, ranges, mount, max_range=10.0))
        assert _state(world.evaluate(0.0), "ahead").state == "unknown", start


def test_a_half_seen_direction_is_not_clear():
    depth = np.full((63, 84), 50.0)
    snapshot = _evaluate(from_depth_map("cam", 0.0, depth, CameraView(90.0), CAM, BAND))
    assert _state(snapshot, "ahead").state == "clear"
    assert _state(snapshot, "ahead-left").state == "unknown"


def test_seeing_only_the_floor_at_ones_feet_is_not_clear():
    # Looking steeply down, everything visible is floor less than 1 m away.
    depth = np.full((63, 84), 1.0)
    mount = Mount(z=1.0, pitch_deg=-80)
    assert {
        s.state for s in _evaluate(from_depth_map("cam", 0.0, depth, VIEW, mount, BAND)).sectors
    } == {"unknown"}


def test_a_silent_sensors_obstacle_is_not_cleared_by_one_that_cannot_see_it():
    world, events = ObstacleMap(), []
    for i in range(60):
        t = i * 0.1
        if i < 10 or i >= 45:  # the camera sees a table top the lidar passes under
            world.add(from_depth_map("cam", t, np.full((63, 84), 0.8 if i < 10 else 50.0), VIEW, CAM, BAND))
        world.add(_lidar([math.inf] * 360, t=t))
        snapshot = world.evaluate(t)
        events += [e.kind for e in snapshot.events if e.sector == "ahead"]
        if i == 40:
            assert _state(snapshot, "ahead").state == "unknown"
    assert events == ["near", "lost"]
    assert _state(snapshot, "ahead").state == "clear"  # the camera came back and looked


def test_a_removed_sensors_obstacle_stays_unknown():
    world = ObstacleMap()
    world.add(from_distance("sonar", 0.0, 0.5, Mount(), max_range=10.0))
    world.evaluate(0.0)
    world.remove("sonar")
    world.add(_lidar([math.inf] * 360, t=0.1))
    assert _state(world.evaluate(0.1), "ahead").state == "unknown"


def test_an_obstacle_that_gets_too_close_to_measure_is_lost_not_cleared():
    assert _events([1.0, 0.5] + [0.0] * 30) == [("near", "ahead"), ("lost", "ahead")]


def test_distances_are_measured_from_the_vehicles_edge():
    world = ObstacleMap(footprint=Footprint(length=4.0, width=2.0))
    world.add(from_distance("bumper", 0.0, 0.3, Mount(x=2.0), max_range=10.0))
    ahead = _state(world.evaluate(0.0), "ahead")
    assert ahead.state == "near" and ahead.distance == pytest.approx(0.3, abs=0.05)
    world.add(from_distance("side", 0.0, 0.3, Mount(y=1.0, yaw_deg=90), max_range=10.0))
    assert _state(world.evaluate(0.0), "left").distance == pytest.approx(0.3, abs=0.05)


# -- fusion --------------------------------------------------------------------


def test_with_no_sensor_everything_is_unknown():
    snapshot = _evaluate()
    assert [s.name for s in snapshot.sectors] == list(SECTOR_NAMES)
    assert {s.state for s in snapshot.sectors} == {"unknown"}


def test_a_nearer_camera_reading_is_not_cancelled_by_a_precise_lidar():
    camera = from_depth_map("cam", 0.0, np.full((63, 84), 1.2), VIEW, CAM, BAND)
    ahead = _state(_evaluate(camera, _lidar([6.0] * 360)), "ahead")
    assert (ahead.state, ahead.sensor) == ("near", "cam")


def test_the_warning_allows_for_the_sensors_error():
    just_beyond = NEAR * 1.1
    camera = from_depth_map("cam", 0.0, np.full((63, 84), just_beyond), VIEW, CAM, BAND)
    assert _state(_evaluate(camera), "ahead").state == "near"
    assert _state(_evaluate(_lidar([just_beyond] * 360)), "ahead").state == "obstacle"


def test_a_silent_sensor_becomes_unknown_never_clear():
    world = ObstacleMap()
    world.add(_lidar([math.inf] * 360, t=0.0))
    assert _state(world.evaluate(0.1), "ahead").state == "clear"
    assert _state(world.evaluate(10.0), "ahead").state == "unknown"


def test_losing_one_sensor_keeps_the_other():
    world = ObstacleMap()
    world.add(_lidar([4.0] * 360, t=0.0))
    world.add(from_distance("sonar", 9.9, 3.0, Mount(), max_range=10.0))
    ahead = _state(world.evaluate(10.0), "ahead")
    assert (ahead.sensor, ahead.distance) == ("sonar", pytest.approx(3.0))


def test_a_newer_reading_replaces_the_same_sensors_older_one():
    world = ObstacleMap()
    world.add(_lidar([1.0] * 360, t=0.0))
    world.add(_lidar([5.0] * 360, t=0.1))
    assert _state(world.evaluate(0.1), "ahead").distance == pytest.approx(5.0)
    world.remove("lidar")
    assert _state(world.evaluate(0.1), "ahead").state == "unknown"


def _events(distances, dt=0.1):
    world = ObstacleMap()
    out = []
    for i, d in enumerate(distances):
        t = i * dt
        if d is not None:
            world.add(from_distance("sonar", t, d, Mount(), max_range=10.0))
        out += [(e.kind, e.sector) for e in world.evaluate(t).events]
    return out


def test_near_is_reported_at_once_and_once():
    assert _events([4.0, 1.0, 1.0, 1.0]) == [("near", "ahead")]


def test_clearing_needs_real_distance_for_a_while():
    hold = int(config.SPATIAL_CLEAR_SECONDS / 0.1) + 3
    assert _events([1.0] + [NEAR * 1.12] * hold) == [("near", "ahead")]
    assert _events([1.0, 5.0, 1.0, 5.0, 1.0]) == [("near", "ahead")]
    assert _events([1.0] + [5.0] * hold) == [("near", "ahead"), ("cleared", "ahead")]


def test_losing_sight_of_a_near_obstacle_is_not_reported_as_cleared():
    assert _events([1.0] + [None] * 60) == [("near", "ahead"), ("lost", "ahead")]


def test_time_going_backwards_forgets_old_readings():
    world = ObstacleMap()
    world.add(_lidar([1.0] * 360, t=100.0))
    world.evaluate(100.0)
    assert _state(world.evaluate(0.0), "ahead").state == "unknown"


# -- structure -------------------------------------------------------------------


def test_the_core_holds_no_clock_and_knows_no_app_code():
    for path in pathlib.Path("src/holocontrol/spatial").glob("*.py"):
        text = path.read_text()
        assert not re.search(r"^\s*(import time|from time)", text, re.M), path
        assert not re.search(r"^\s*(from|import) holocontrol\.(app|vision|platform|gestures|cursor)", text, re.M), path


def test_nothing_that_drives_input_can_import_spatial_code():
    root = pathlib.Path("src/holocontrol")
    paths = [p for pkg in ("gestures", "cursor", "platform") for p in (root / pkg).rglob("*.py")]
    paths += [root / "app" / "session.py", root / "app" / "outputs.py"]
    for path in paths:
        assert not re.search(r"^\s*(from|import)\s.*(spatial|depth_estimator)", path.read_text(), re.M), path
