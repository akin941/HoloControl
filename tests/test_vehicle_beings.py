"""Regard for people and animals: more careful, never less."""

from __future__ import annotations

import ast
import copy
import dataclasses
import math
import time
from pathlib import Path

import numpy as np
import pytest

from holocontrol import config
from holocontrol.environment import Box, EnvironmentObject
from holocontrol.sim.run import ARRIVED, FINISHED, WAS_HIT, Simulation
from holocontrol.sim.scenario import Scenario, TimedCommand, load_scenario
from holocontrol.sim.view import draw
from holocontrol.sim.world import Obstacle, SimDetector, SimSensor, SimVehicle, World
from holocontrol.spatial.frames import CameraView, Mount
from holocontrol.spatial.readings import from_lidar_scan
from holocontrol.toml_checks import TomlError
from holocontrol.vehicle.beings import Beings, Sighting, sightings_from_picture
from holocontrol.vehicle.commands import PROFILES, DriveCommand, Odometry
from holocontrol.vehicle.controller import VehicleController
from holocontrol.vehicle.governor import CAREFUL, GO, Governor
from holocontrol.vehicle.planner import Planner

ROVER = PROFILES["rover"]
HERE = Odometry(0.0, 0.0, 0.0, 0.0)
FAST = DriveCommand(0.8)


def _governor(*places, profile=ROVER, kind="person"):
    """All free around, and these people."""
    governor = Governor(profile)
    angles = np.radians(np.arange(0.0, 360.0))
    governor.see(
        from_lidar_scan("l", 0.0, angles, np.full(360, math.inf), Mount(z=0.3), max_range=10.0), HERE
    )
    governor.notice([Sighting(0.0, kind, x, y) for x, y in places], HERE)
    return governor


def _decide(governor, wanted=FAST, velocity=None):
    now = dataclasses.replace(HERE, velocity=velocity or DriveCommand())
    return governor.decide(wanted, 0.0, now, 0.0)


# -- how fast --------------------------------------------------------------------


def _steady(governor, profile=ROVER):
    """The fastest speed it is allowed to go on with where it is."""
    for speed in np.linspace(profile.max_speed, 0.0, 41):
        going = DriveCommand(float(speed))
        if speed == 0.0 or _decide(governor, going, going).command == going:
            return float(speed)
    raise AssertionError


@pytest.mark.parametrize("kind", ["person", "animal"])
def test_the_nearer_someone_is_the_slower(kind):
    speeds = [_steady(_governor((x, 0.0), kind=kind)) for x in (6.0, 2.7, 2.3, 1.9, 1.15)]
    assert speeds[0] == 0.8 and speeds[-1] == 0.0
    assert speeds == sorted(speeds, reverse=True) and len(set(speeds)) >= 4
    decision = _decide(_governor((2.2, 0.0), kind=kind), velocity=FAST)
    assert decision.limit == CAREFUL and "person or an animal" in decision.reason


@pytest.mark.parametrize("name", PROFILES)
def test_it_would_stand_before_someone_who_walks_at_it(name):
    """The promise behind the speed, checked by braking from it."""
    profile, tried = PROFILES[name], 0
    for metres in np.linspace(1.0, 12.0, 12):
        x = profile.footprint.length / 2.0 + config.BEING_RADIUS_METRES + metres
        speed = _steady(_governor((x, 0.0), profile=profile), profile)
        if speed <= config.BEING_REDUCED_SPEED:
            continue
        tried += 1
        velocity, went, t = DriveCommand(speed), 0.0, 0.0
        while velocity.forward > 1e-6:
            if t >= profile.reaction:
                velocity = profile.next_velocity(velocity, DriveCommand(), 0.01)
            went, t = went + velocity.forward * 0.01, t + 0.01
        left = metres - went - config.BEING_WALKING_SPEED * t
        assert left > config.BEING_KEEP_METRES - 0.1, (metres, speed)
    assert tried >= 4


def test_slowly_it_may_pass_and_leave_but_not_approach():
    beside = _governor((0.0, 0.95))  # 0.45 m from its side: nearer than it may go
    away = _decide(beside, DriveCommand(0.2))
    assert away.command.forward == 0.2
    towards = _decide(_governor((1.0, 0.0)), DriveCommand(0.2))
    assert towards.command.is_stop and towards.limit == CAREFUL
    assert _decide(_governor((1.0, 0.0)), DriveCommand(-0.2)).command.forward == -0.2


def test_already_fast_it_brakes_when_someone_appears():
    decision = _decide(_governor((1.6, 0.0)), velocity=FAST)
    assert decision.command.forward < 0.3


# -- never less careful -------------------------------------------------------------


def test_people_never_make_it_faster():
    pick = np.random.default_rng(0)
    for _ in range(60):
        obstacles = [Obstacle(*pick.uniform(-4, 4, 2), radius=pick.uniform(0.1, 0.5)) for _ in range(4)]
        sensor = SimSensor("l", "lidar", Mount(z=0.3), 360.0, 10.0, 10.0, 0.0, seed=1)
        (reading,) = sensor.poll(World(obstacles), HERE, 0.0)
        wanted = DriveCommand(pick.uniform(-0.8, 0.8), pick.uniform(-1.5, 1.5))
        moving = DriveCommand(pick.uniform(0.0, 0.5))
        without, knowing = Governor(ROVER), Governor(ROVER)
        for governor in (without, knowing):
            governor.see(reading, HERE)
        knowing.notice([Sighting(0.0, "person", *pick.uniform(-3, 3, 2)) for _ in range(2)], HERE)
        plain, careful = _decide(without, wanted, moving), _decide(knowing, wanted, moving)
        assert abs(careful.command.forward) <= abs(plain.command.forward) + 1e-9
        assert (knowing.grid.free_at == without.grid.free_at).all()


@pytest.mark.parametrize("bad", [
    Sighting(0.0, "person", math.nan, 0.0), Sighting(0.0, "person", 1.0, math.inf),
    Sighting(math.nan, "person", 1.0, 0.0), Sighting(0.0, "chair", 1.0, 0.0),
    Sighting(0.0, "person", 1.5, 0.0, doubt=math.nan),
])
def test_what_is_no_sighting_is_ignored(bad):
    governor = _governor()
    governor.notice([bad], HERE)
    assert _decide(governor).limit == GO


def test_a_boundless_doubt_does_not_fill_the_world():
    governor = _governor()
    governor.notice([Sighting(0.0, "person", 9.0, 0.0, doubt=1e9, radius=1e9)], HERE)
    assert _decide(governor).limit == GO


# -- memory ------------------------------------------------------------------------


def test_someone_is_minded_for_a_while_and_only_once():
    beings = Beings()
    for i in range(10):
        beings.see([Sighting(i * 0.2, "person", 3.0 + 0.1 * i, 0.0)], HERE)
    (one,) = beings.around(2.0)
    assert one.x == pytest.approx(3.9)
    assert beings.around(1.8 + config.BEING_MEMORY_SECONDS) != []
    assert beings.around(1.9 + config.BEING_MEMORY_SECONDS) == []


def test_two_side_by_side_are_not_taken_for_one():
    beings = Beings()
    for i in range(12):
        # Each picture shows only one of them.
        beings.see([Sighting(i * 0.2, "person", 3.0, 0.4 if i % 2 else -0.4)], HERE)
    assert len(beings.around(2.2)) >= 1
    both = Beings()
    both.see([Sighting(0.0, "person", 3.0, 0.4), Sighting(0.0, "person", 3.0, -0.4)], HERE)
    both.see([Sighting(0.2, "person", 3.0, 0.4)], HERE)
    assert sorted(round(b.y, 1) for b in both.around(0.2)) == [-0.4, 0.4]


def test_places_stay_put_while_the_vehicle_turns():
    beings = Beings()
    beings.see([Sighting(0.0, "person", 2.0, 0.0)], Odometry(0.0, 1.0, 0.0, math.pi / 2.0))
    (one,) = beings.around(0.0)
    assert (one.x, one.y) == pytest.approx((1.0, 2.0))


# -- the way ------------------------------------------------------------------------


def test_the_planner_goes_round_people_who_are_near():
    """Further away it does not yet: they will have walked on."""
    def beside(x):
        governor, planner = _governor((x, 0.0)), Planner(ROVER, (6.0, 0.0))
        planner.command(governor.grid, HERE, 0.0, governor.beings.around(0.0))
        assert planner.path[-1] == pytest.approx((6.0, 0.0), abs=0.3)
        return min(math.hypot(px - x, py) for px, py in planner.path)

    keep = config.BEING_KEEP_METRES + config.BEING_RADIUS_METRES + ROVER.footprint.width / 2.0
    assert beside(1.4) >= keep > 0.5 > beside(4.0)


def test_people_all_across_do_not_close_the_way():
    governor, planner = _governor(*((3.0, y * 0.5) for y in range(-20, 21))), Planner(ROVER, (6.0, 0.0))
    planner.command(governor.grid, HERE, 0.0, governor.beings.around(0.0))
    assert planner.path  # the governor decides how near, and they may go


# -- from picture to place -------------------------------------------------------------


def _object(box, group="person", number=1):
    return EnvironmentObject(number, group, group, 0.8, box, 1.0)


def test_a_box_and_a_distance_become_a_place():
    view, mount = CameraView(90.0), Mount(x=0.2, z=1.0, yaw_deg=90.0)
    # Three quarters across a 90-degree picture: half a metre right per metre ahead.
    box = Box(0.7, 0.2, 0.8, 0.9)
    (one,) = sightings_from_picture([_object(box)], {1: 2.0 * math.hypot(1.0, 0.5)}, 5.0, view, mount)
    # The camera looks left, so its right is ahead.
    assert (one.x, one.y) == pytest.approx((0.2 + 1.0, 2.0))
    assert one.t == 5.0 and one.doubt == pytest.approx(0.4) and one.radius == pytest.approx(0.2)


def test_vehicles_are_no_beings_and_thin_boxes_do_no_harm():
    view = CameraView(65.0)
    objects = [_object(Box(0.1, 0.1, 0.5, 0.5), "vehicle"), _object(Box(0.2, 0.3, 0.2, 0.3), number=2)]
    (one,) = sightings_from_picture(objects, {2: math.nan}, 0.0, view, Mount())
    assert one.kind == "person" and math.isfinite(one.x)


# -- the simulator ------------------------------------------------------------------------


def test_a_detector_sees_only_what_is_in_view():
    person = Obstacle(3.0, 0.0, radius=0.25, being="person")
    front = {"mount": Mount(z=1.0), "miss": 0.0, "invent": 0.0, "delay": 0.0}

    def seen(*things, **about):
        return SimDetector("d", **{**front, **about}).poll(World(list(things)), HERE, 0.0)

    (one,) = seen(person)
    assert one.kind == "person" and one.x == pytest.approx(3.0, abs=1.5)
    assert seen(person, Obstacle(1.5, 0.0, radius=0.4)) == []  # behind something
    assert seen(person, mount=Mount(yaw_deg=180.0)) == []
    assert seen(person, max_range=2.0) == [] and seen(person, silent_from=0.0) == []
    assert seen(dataclasses.replace(person, being="")) == []
    assert seen(invent=1.0)[0].kind == "person"


def test_it_keeps_its_distance_and_still_arrives():
    people = (
        Obstacle(3.0, 0.3, radius=0.25, being="person"),
        Obstacle(5.5, -1.5, radius=0.25, being="person", path=((5.5, 2.5),), speed=0.4),
    )
    lidar = SimSensor("roof", "lidar", Mount(z=0.4), 360.0, 10.0, 10.0, 0.0)
    eyes = tuple(
        SimDetector(f"d{a}", Mount(z=1.0, yaw_deg=a), 95.0, seed=a) for a in (0, 90, 180, 270)
    )
    fastest = {}
    for detectors in ((), eyes):
        run = Simulation(Scenario(
            ROVER, (0.0, 0.0, 0.0), (lidar,), people, (8.0, 0.0), (), 90.0, detectors=detectors
        ))
        near = [0.0]
        for _ in run:
            at = run.vehicle.truth()
            if World(list(people)).clearance(ROVER, at, at.t) < 1.0:
                near.append(at.velocity.forward)
        assert run.report.outcome == ARRIVED
        fastest[len(detectors)] = max(near)
    assert fastest[0] > 0.5 > 0.35 > fastest[4]


def test_scenario_file_and_picture(tmp_path):
    file = tmp_path / "s.toml"
    text = (
        '[vehicle]\ntype = "rover"\n[goal]\nx = 6\n[[sensor]]\ntype = "lidar"\nz = 0.3\n'
        '[[detector]]\nmiss = 0\n{}\n[[obstacle]]\nx = 3\ny = 1\nradius = 0.25\nbeing = "{}"\n'
    )
    file.write_text(text.format("z = 1.0", "person"))
    run = Simulation(load_scenario(file))
    steps = iter(run)
    decision = [next(steps) for _ in range(20)][-1]
    # The line is smoothed, so nearly that colour.
    off = np.abs(draw(run, decision).astype(int) - (230, 120, 220)).sum(axis=2)
    assert (off < 60).sum() > 40
    for extra, being in (("miss = 2", "person"), ("colour = 1", "person"), ("fov_deg = 200", "person"), ("z = 1", "robot")):
        file.write_text(text.format(extra, being).replace("miss = 0\nmiss", "miss"))
        with pytest.raises(TomlError):
            load_scenario(file)


def test_an_attentive_person_waits_and_a_blind_one_does_not():
    walker = Obstacle(3.0, 0.0, radius=0.25, path=((-3.0, 0.0),), speed=1.0, being="person")
    outcomes = {}
    for attentive in (False, True):
        person = dataclasses.replace(walker, attentive=attentive)
        run = Simulation(Scenario(
            ROVER, (0.0, 0.0, 0.0),
            (SimSensor("roof", "lidar", Mount(z=0.4), 360.0, 10.0, 10.0, 0.0),), (person,), None,
            (TimedCommand(0.0, DriveCommand()),), 6.0,
        ))
        outcomes[attentive] = run.run().outcome
    assert outcomes == {False: WAS_HIT, True: FINISHED}


def test_the_planner_does_not_run_after_every_step_someone_takes():
    """A wall with two gaps, and someone walking between them, far away."""
    walls = [Obstacle(4.0, y, length=0.2, width=2.0) for y in (-4.4, 0.0, 4.4)]
    lidar = SimSensor("l", "lidar", Mount(z=0.3), 360.0, 10.0, 10.0, 0.0)
    governor, planner, sides = Governor(ROVER), Planner(ROVER, (7.0, 0.1)), []
    for i in range(12):
        # Turning a little: standing still altogether it would look for a way out.
        here = dataclasses.replace(HERE, t=i * 1.0, velocity=DriveCommand(turn=0.2))
        for reading in lidar.poll(World(walls), here, here.t):
            governor.see(reading, here)
        governor.grid.refresh(here.t)
        governor.notice([Sighting(here.t, "person", 3.2, 2.2 if i % 2 else -2.2)], here)
        planner.command(governor.grid, here, here.t, governor.beings.around(here.t))
        sides.append(max((y for x, y in planner.path if 3.5 < x < 4.5), key=abs) > 0)
    assert len(set(sides)) == 1


# -- found by review ---------------------------------------------------------------


@pytest.mark.parametrize("name", ["rover", "drone"])
def test_the_promise_holds_though_the_detector_is_late(name):
    """Someone walks up; the news of where they are is 0.25 s old and comes five
    times a second. At every moment braking must still leave room."""
    profile = PROFILES[name]
    vehicle = SimVehicle(profile, 0.0, 0.0, 0.0)
    controller = VehicleController(vehicle, profile)
    angles, late, person = np.radians(np.arange(0.0, 360.0)), [], profile.max_speed * 2.0 + 6.0
    fast = 0
    for step in range(200):
        t = vehicle.t
        if step > 20:
            person -= config.BEING_WALKING_SPEED * 0.05
        if step % 4 == 0:
            late.append(Sighting(t, "person", person - vehicle.x, 0.0))
        reading = from_lidar_scan(  # which does not see them
            "l", t, angles, np.full(360, math.inf), Mount(z=0.3), max_range=10.0
        )
        controller.want(DriveCommand(profile.max_speed), t)
        controller.step([reading], t, [s for s in late if s.t <= t - 0.25 + 1e-9])
        late = [s for s in late if s.t > t - 0.25 + 1e-9]
        speed = vehicle.truth().velocity.forward
        if person - vehicle.x < profile.footprint.length / 2.0 + 0.6:
            break  # they have reached it
        if speed > config.BEING_REDUCED_SPEED + 0.02:
            fast += 1
            told = copy.deepcopy(vehicle)  # to stop, now
            told.send(DriveCommand())
            while told.truth().velocity.forward > 0.0:
                told.advance(0.01)
            gap = person - config.BEING_WALKING_SPEED * (told.t - t) - told.x
            assert gap - profile.footprint.length / 2.0 - config.BEING_RADIUS_METRES > 0.35
        for _ in range(5):
            vehicle.advance(0.01)
    assert fast > 20 and step > 60


def test_it_does_not_edge_up_millimetre_by_millimetre():
    vehicle = SimVehicle(ROVER, 0.0, 0.0, 0.0)
    controller, angles = VehicleController(vehicle, ROVER), np.radians(np.arange(0.0, 360.0))
    x, y = 1.15, 0.1
    pick = np.random.default_rng(2)
    for step in range(800):
        t, at = vehicle.t, vehicle.truth()
        c, s = math.cos(at.yaw), math.sin(at.yaw)
        seen = Sighting(t, "person", c * (x - at.x) + s * (y - at.y), -s * (x - at.x) + c * (y - at.y))
        reading = from_lidar_scan("l", t, angles, np.full(360, math.inf), Mount(z=0.3), max_range=10.0)
        if step % 6 == 0:
            command = DriveCommand(pick.uniform(0.02, 0.12), pick.uniform(-0.3, 0.3))
        controller.want(command, t)
        controller.step([reading], t, [seen])
        for _ in range(5):
            vehicle.advance(0.01)
    person = World([Obstacle(x, y, radius=config.BEING_RADIUS_METRES)])
    assert person.clearance(ROVER, vehicle.truth(), 0.0) > config.BEING_KEEP_METRES - 0.03


@pytest.mark.parametrize("bad", [
    None, "person", Sighting(None, "person", 1.0, 0.0), Sighting(0.0, "person", None, 0.0),
    Sighting(0.0, "person", "1", 0.0), Sighting("0", "person", 1.0, 0.0), Sighting(0.0, "person", 10**400, 0.0),
    Sighting(0.0, None, 1.0, 0.0),
])
def test_nonsense_does_not_stop_the_control_loop(bad):
    controller = VehicleController(SimVehicle(ROVER, 0.0, 0.0, 0.0), ROVER)
    controller.step([], 0.0, [bad])
    controller.step([], 0.0, None)
    assert controller.governor.beings.around(0.0) == []


def test_the_nearest_are_remembered_not_the_last():
    governor = _governor((1.5, 0.0), *((20.0 + 0.1 * i, 5.0) for i in range(80)))
    assert min(b.x for b in governor.beings.around(0.0)) == pytest.approx(1.5)


def test_nobody_takes_the_place_of_someone_nearer_or_of_another_kind():
    beings = Beings()
    beings.see([Sighting(0.0, "person", 2.0, 0.0)], HERE)
    beings.see([Sighting(1.5, "person", 5.5, 0.0)], HERE)
    beings.see([Sighting(1.7, "animal", 2.2, 0.0)], HERE)
    assert sorted((b.kind, round(b.x, 1)) for b in beings.around(1.7)) == [
        ("animal", 2.2), ("person", 2.0), ("person", 5.5)
    ]


@pytest.mark.parametrize(("box", "really"), [
    (Box(0.1, 0.0, 0.9, 1.0), 0.5),  # fills the picture
    (Box(0.3, 0.55, 0.7, 0.73), 2.0),  # lying down
    (Box(0.4, 0.4, 0.6, 0.71), 2.0),  # the upper body behind a sofa
])
def test_without_a_distance_nobody_is_taken_to_be_further_than_they_are(box, really):
    (one,) = sightings_from_picture([_object(box)], {}, 0.0, CameraView(65.0), Mount())
    assert 0.0 < one.x <= really


def test_the_desktop_app_knows_nothing_of_it():
    root = Path("src/holocontrol")
    for package in ("app", "gestures", "cursor", "platform", "vision", "server"):
        for file in (root / package).rglob("*.py"):
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.ImportFrom):
                    assert not (node.module or "").startswith(("holocontrol.vehicle", "holocontrol.sim")), file


def test_one_person_seen_by_two_overlapping_cameras_stays_one():
    beings, pick = Beings(), np.random.default_rng(5)
    for i in range(50):
        looks = [
            Sighting(i * 0.2, "person", 4.0 * (1.0 + pick.normal(0.0, 0.1)), 0.0, 0.8, detector=name)
            for name in ("left", "right") if pick.random() > 0.3
        ]
        beings.see(looks, HERE)
        assert len(beings.around(i * 0.2)) <= 3
    assert len(beings.around(9.8)) <= 2


def test_two_once_seen_together_stay_two():
    beings = Beings()
    beings.see([Sighting(0.0, "person", 3.0, 0.5, 0.6), Sighting(0.0, "person", 3.0, -0.5, 0.6)], HERE)
    for i in range(1, 14):
        beings.see([Sighting(i * 0.2, "person", 3.0, 0.5, 0.6)], HERE)
        assert sorted(b.y for b in beings.around(i * 0.2)) == [-0.5, 0.5], i


def test_someone_nearer_is_not_forgotten_for_someone_further():
    """With the doubt real distances have, they could be one by the numbers."""
    beings = Beings()
    beings.see([Sighting(0.0, "person", 2.0, 0.0, 0.4)], HERE)
    beings.see([Sighting(0.5, "person", 4.0, 0.0, 0.8)], HERE)
    assert min(b.x for b in beings.around(0.5)) == 2.0


@pytest.mark.parametrize("offset", [0.0, 0.05])
def test_at_the_border_of_two_cameras_the_nearer_one_stays(offset):
    beings = Beings()
    for i in range(20):
        beings.see([Sighting(i * 0.2, "person", 2.0, 0.0, 0.4, detector="front")], HERE)
        beings.see([Sighting(i * 0.2 + offset, "person", 2.9, 0.0, 0.6, detector="right")], HERE)
        nearest = min(b.x for b in beings.around(i * 0.2 + offset))
        assert nearest == 2.0


def test_a_flood_is_bounded():
    beings = Beings()
    began = time.perf_counter()
    for t in (0.0, 0.2, 0.4):
        beings.see([Sighting(t, "person", 1.5 + 0.01 * i, 0.0) for i in range(3000)], HERE)
    assert time.perf_counter() - began < 0.5  # a tenth of this when nothing else is running
    assert min(b.x for b in beings.around(0.4)) == 1.5


def test_a_flood_does_not_hold_up_the_control_step():
    controller = VehicleController(SimVehicle(PROFILES["car"], 0.0, 0.0, 0.0), PROFILES["car"])
    controller.step([], 0.0)
    many = [Sighting(-0.0001 * (i % 50), "person", 3.0 + 0.01 * i, 0.0) for i in range(2000)]
    same = [Sighting(0.0, "person", 3.0 + 0.01 * i, 0.0) for i in range(2000)]
    for sightings in (many, same):
        began = time.perf_counter()
        controller.step([], 0.0, sightings)
        assert time.perf_counter() - began < 0.25  # a fifth of this when nothing else runs
    assert min(b.x for b in controller.governor.beings.around(0.0)) == pytest.approx(3.0)


def test_nearer_means_nearer_to_the_body():
    """1.0 m ahead of a car is nearer than 1.1 m beside it, though not from its middle."""
    beings = Beings(PROFILES["car"].footprint)
    beings.see([Sighting(0.0, "person", 3.2, 0.0, 0.8, detector="front")], HERE)
    beings.see([Sighting(0.0, "person", 2.2, 2.0, 0.8, detector="left")], HERE)
    assert 3.2 in {b.x for b in beings.around(0.0)}
