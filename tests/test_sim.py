"""The simulator, and the vehicle layer driven through whole runs in it."""

from __future__ import annotations

import dataclasses
import math
import random
from pathlib import Path

import numpy as np
import pytest

from holocontrol.sim.cli import main
from holocontrol.sim.run import (
    ARRIVED,
    BLOCKED,
    COLLISION,
    FINISHED,
    MET_MOVING,
    WAS_HIT,
    Simulation,
)
from holocontrol.sim.scenario import Scenario, TimedCommand, load_scenario
from holocontrol.sim.view import draw
from holocontrol.sim.world import Obstacle, SimSensor, SimVehicle, World
from holocontrol.spatial.frames import Mount
from holocontrol.toml_checks import TomlError
from holocontrol.vehicle.commands import PROFILES, DriveCommand, Odometry
from holocontrol.vehicle.governor import Decision

EXAMPLES = sorted(Path("examples/sim").glob("*.toml"))


def _lidar(**kwargs):
    return SimSensor("roof", "lidar", Mount(z=1.0), 360.0, 10.0, 10.0, 0.05, **kwargs)


def _drive(profile, obstacles, command, seconds=12.0, sensors=None):
    return Scenario(
        PROFILES[profile], (0.0, 0.0, 0.0), sensors or (_lidar(),), tuple(obstacles), None,
        (TimedCommand(0.0, command),), seconds,
    )


# -- the world itself ------------------------------------------------------------


def test_rays_and_clearance_agree_with_geometry():
    world = World([Obstacle(3.0, 0.0, length=1.0, width=2.0), Obstacle(0.0, 4.0, radius=0.5)])
    ranges = world.cast(0.0, 0.0, np.radians([0, 90, 180]), 0.0)
    assert ranges[0] == pytest.approx(2.5)
    assert ranges[1] == pytest.approx(3.5, abs=0.01)
    assert math.isinf(ranges[2])
    gap = world.clearance(PROFILES["rover"], Odometry(0, 0, 0, 0), 0.0)
    assert gap == pytest.approx(2.2, abs=0.01)
    assert world.clearance(PROFILES["rover"], Odometry(0, 2.4, 0, 0), 0.0) == 0.0


def test_a_moving_obstacle_walks_there_and_back():
    walker = Obstacle(0.0, 0.0, radius=0.2, path=((2.0, 0.0),), speed=1.0)
    assert [round(walker.centre(t)[0], 3) for t in (0, 1, 2, 3, 4, 5)] == [0, 1, 2, 1, 0, 1]


def test_the_vehicle_stops_by_itself_when_commands_cease():
    vehicle = SimVehicle(PROFILES["rover"], 0.0, 0.0, 0.0)
    for _ in range(100):
        vehicle.send(DriveCommand(0.8))
        vehicle.advance(0.01)
    assert vehicle.odometry().velocity.forward > 0.5
    for _ in range(200):
        vehicle.advance(0.01)
    assert vehicle.odometry().velocity.forward == 0.0


# -- whole runs --------------------------------------------------------------------


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_the_examples_end_well(path):
    report = Simulation(load_scenario(path)).run()
    assert report.outcome in (ARRIVED, FINISHED)
    assert report.nearest > 0.1


@pytest.mark.parametrize("profile", PROFILES)
def test_told_to_drive_into_a_wall_it_stops_before_it(profile):
    wall = Obstacle(12.0, 0.0, length=0.2, width=30.0)
    sim = Simulation(_drive(profile, [wall], DriveCommand(9.0), seconds=18.0))
    report = sim.run()
    assert report.outcome == FINISHED
    assert PROFILES[profile].margin * 0.8 < report.nearest < 1.5
    assert sim.vehicle.odometry().velocity.forward == 0.0


@pytest.mark.parametrize("profile", PROFILES)
def test_a_sensor_that_dies_on_the_way_stops_it(profile):
    sim = Simulation(_drive(profile, [], DriveCommand(9.0), sensors=(_lidar(silent_from=3.0),)))
    report = sim.run()
    assert sim.vehicle.odometry().velocity.forward == 0.0
    assert report.limits["stopped"] > 50


def test_a_shut_in_vehicle_reports_that_it_is_blocked():
    walls = [
        Obstacle(1.5, 0, length=0.1, width=3.1), Obstacle(-1.5, 0, length=0.1, width=3.1),
        Obstacle(0, 1.5, length=3.1, width=0.1), Obstacle(0, -1.5, length=3.1, width=0.1),
    ]
    scenario = dataclasses.replace(
        _drive("rover", walls, DriveCommand()), goal=(5.0, 0.0), commands=(), seconds=60.0
    )
    assert Simulation(scenario).run().outcome == BLOCKED


def test_being_run_into_is_told_apart_from_running_into():
    walker = Obstacle(3.0, 0.0, radius=0.3, path=((-3.0, 0.0),), speed=1.0)
    assert Simulation(_drive("rover", [walker], DriveCommand())).run().outcome == WAS_HIT


def test_contact_while_driving_is_never_called_being_hit():
    wall = Obstacle(2.0, 0.0, length=0.2, width=4.0)
    walker = Obstacle(4.0, 0.0, radius=0.3, path=((-4.0, 0.0),), speed=0.4)
    for thing, expected in ((wall, COLLISION), (walker, MET_MOVING)):
        for speed in (0.8, 0.03):
            sim = Simulation(_drive("rover", [thing], DriveCommand(speed), seconds=90.0))
            # Without the governor, to have something to report.
            sim.controller.step = lambda readings, t, seen, s=sim, v=speed: _ungoverned(s, v)
            assert sim.run().outcome == expected
            assert sim.report.contact_speed == pytest.approx(speed, abs=0.01)
            assert "contact at" in sim.report.lines()[-1]


def _ungoverned(sim, speed):
    command = DriveCommand(speed)
    sim.vehicle.send(command)
    return Decision(command, command, "go")


def test_what_each_sensor_misses():
    low = Obstacle(2.0, 0.0, length=0.4, width=2.0, height=0.5)
    dark = Obstacle(2.0, 0.0, length=0.4, width=2.0, surface="dark")
    glass = Obstacle(2.0, 0.0, length=0.4, width=2.0, surface="glass")
    here = Odometry(0.0, 0.0, 0.0, 0.0)

    def ahead(kind, obstacle, z):
        sensor = SimSensor("s", kind, Mount(z=z), 60.0, 6.0, 10.0, 0.0, seed=1)
        reading = sensor.poll(World([obstacle]), here, 0.0)[0]
        near = np.hypot(reading.points[:, 0], reading.points[:, 1])
        near = near[near < 5.0]
        return round(float(np.median(near)), 1) if len(near) else None

    assert ahead("lidar", low, 0.3) == pytest.approx(1.8, abs=0.2)
    assert ahead("lidar", low, 1.0) is None  # looks over it
    assert ahead("lidar", dark, 0.3) is None and ahead("lidar", glass, 0.3) is None
    assert ahead("distance", glass, 0.3) == pytest.approx(1.8, abs=0.1)
    assert ahead("camera", low, 0.4) == pytest.approx(1.9, abs=0.4)
    assert ahead("camera", dark, 0.4) == pytest.approx(1.9, abs=0.4)


def test_a_command_takes_a_moment_to_act():
    vehicle = SimVehicle(PROFILES["rover"], 0.0, 0.0, 0.0, delay=0.2)
    vehicle.send(DriveCommand(0.8))
    for _ in range(19):
        vehicle.advance(0.01)
    assert vehicle.odometry().velocity.forward == 0.0
    for _ in range(10):
        vehicle.advance(0.01)
    assert vehicle.odometry().velocity.forward > 0.0


def test_glass_needs_a_second_kind_of_sensor():
    pane = Obstacle(3.0, 0.0, length=0.05, width=6.0, surface="glass")
    lidar = SimSensor("roof", "lidar", Mount(z=0.4), 360.0, 10.0, 10.0, 0.05)
    bumper = SimSensor("bumper", "distance", Mount(x=0.3, z=0.2), 60.0, 3.0, 10.0, 0.02)
    # The lidar alone cannot know better. This documents a limit, not a wish.
    assert Simulation(_drive("rover", [pane], DriveCommand(0.8), sensors=(lidar,))).run().outcome == COLLISION
    both = Simulation(_drive("rover", [pane], DriveCommand(0.8), sensors=(lidar, bumper))).run()
    assert both.outcome == FINISHED and both.nearest > 0.05


def _random_scenario(profile_name, seed):
    """Clutter, some of it moving; wild commands; weak brakes; failing sensors."""
    pick = random.Random(seed)
    profile = PROFILES[profile_name]
    size = min(2.6, max(1.0, profile.footprint.length))
    obstacles = []
    for _ in range(pick.randint(3, 9)):
        x, y = pick.uniform(-3, 10) * size, pick.uniform(-5, 5) * size
        if pick.random() < 0.5:
            thing = Obstacle(x, y, radius=pick.uniform(0.05, 0.6))
        else:
            thing = Obstacle(
                x, y, length=pick.uniform(0.1, 3) * size, width=pick.uniform(0.05, 0.8),
                yaw=pick.uniform(0, 3),
            )
        thing = dataclasses.replace(
            thing, height=pick.uniform(1.1, 2.0), surface=pick.choice(["plain"] * 11 + ["dark"])
        )
        if pick.random() < 0.3:
            there = (x + pick.uniform(-3, 3), y + pick.uniform(-3, 3))
            thing = dataclasses.replace(thing, path=(there,), speed=pick.uniform(0.1, 0.8))
        if World([thing]).clearance(profile, Odometry(0, 0, 0, 0), 0.0) > profile.margin + 0.2:
            obstacles.append(thing)
    dies = pick.uniform(3, 15) if pick.random() < 0.3 else math.inf
    commands = tuple(
        TimedCommand(t, DriveCommand(
            pick.uniform(-0.5, 1.3) * profile.max_speed, pick.uniform(-1, 1) * profile.max_turn,
            pick.uniform(-1, 1) * profile.max_speed,
        ))
        for t in range(0, 12, 3)
    )
    return Scenario(
        profile, (0.0, 0.0, 0.0), (_lidar(seed=seed, silent_from=dies),), tuple(obstacles),
        None, commands, 12.0,
    )


@pytest.mark.parametrize("profile", PROFILES)
def test_no_command_makes_it_run_into_anything(profile):
    travelled = 0.0
    for seed in range(3):
        sim = Simulation(_random_scenario(profile, seed))
        sim.vehicle._strength = 0.85
        report = sim.run()
        assert report.outcome != COLLISION, f"{profile} seed {seed}"
        if report.outcome == MET_MOVING:  # not predicted; at least it was slowing down
            assert report.contact_speed <= PROFILES[profile].max_speed * 0.75
        travelled += report.metres
    assert travelled > 2.0  # standing still would prove nothing


# -- files and command ----------------------------------------------------------------


_OK = '[vehicle]\ntype="rover"\n[goal]\nx=1\n'


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[", "not valid TOML"),
        ("[goal]\nx=1\n", "type must be one of"),
        ('[vehicle]\ntype="rover"\n', "either a \\[goal\\] or"),
        (_OK + "[[command]]\nforward=1\n", "either a \\[goal\\] or"),
        (_OK + '[[sensor]]\ntype="radar"\n', "type must be one of"),
        (_OK + '[[sensor]]\ntype="lidar"\nhz=0\n', "above 0"),
        (_OK + '[[sensor]]\ntype="lidar"\ndelay=5\n', "delay"),
        (_OK + '[[sensor]]\nname="a"\ntype="lidar"\n[[sensor]]\nname="a"\ntype="lidar"\n', "same name"),
        (_OK + "[[obstacle]]\nx=1\n", "radius"),
        (_OK + "[[obstacle]]\nradius=1\npath=[1]\n", "path"),
        (_OK + "[[obstacle]]\nradius=1\ncolour=2\n", "colour"),
        (_OK + "[run]\nseconds=0\n", "seconds"),
        (_OK + '[[obstacle]]\nradius=1\nsurface="soft"\n', "surface"),
        (_OK + '[[sensor]]\ntype="camera"\npitch_deg=-10\n', "looks level"),
        (_OK + '[[sensor]]\ntype="lidar"\nstep_deg=0\n', "step_deg"),
        (_OK + "[obstacle]\nradius=1\n", "two brackets"),
    ],
)
def test_mistakes_in_a_scenario_are_named(tmp_path, text, message):
    path = tmp_path / "s.toml"
    path.write_text(text)
    with pytest.raises(TomlError, match=message):
        load_scenario(path)


def test_the_command_reports_and_refuses(tmp_path, capsys):
    assert main(["examples/sim/commands.toml", "--headless"]) == 0
    assert "finished after 20.0 s" in capsys.readouterr().out
    assert main([str(tmp_path / "missing.toml"), "--headless"]) == 2
    assert "missing.toml" in capsys.readouterr().err


def test_a_run_repeats_exactly():
    def end():
        sim = Simulation(load_scenario(Path("examples/sim/room.toml"), seed=3))
        steps = iter(sim)
        for _ in range(120):
            next(steps)
        return sim.vehicle.odometry()

    assert end() == end()


def test_the_picture_shows_vehicle_and_memory():
    sim = Simulation(load_scenario(Path("examples/sim/room.toml")))
    steps = iter(sim)
    decision = [next(steps) for _ in range(40)][-1]
    picture = draw(sim, decision)
    assert picture.shape == (1024, 900, 3)
    assert (picture == (60, 60, 230)).all(axis=2).any()  # remembered obstacles


@pytest.mark.parametrize("radius", [0.02, 0.03])
@pytest.mark.parametrize("aside", [-0.15, 0.0, 0.12])
def test_it_does_not_creep_into_a_dark_post_it_started_beside(radius, aside):
    rover = PROFILES["rover"]
    post = Obstacle(0.3 + rover.margin + 0.15, aside, radius=radius, surface="dark")
    for turn in (0.0, 0.15):
        scenario = Scenario(
            rover, (0.0, 0.0, 0.0), (_lidar(),), (post,), None,
            (TimedCommand(0.0, DriveCommand(0.5, turn)),), 8.0,
        )
        assert Simulation(scenario).run().outcome == FINISHED


@pytest.mark.parametrize(("post", "turn", "mount", "step"), [
    (Obstacle(-0.224, -0.286, radius=0.0244, surface="dark"), 0.571,
     Mount(x=0.020, y=-0.189, z=0.4, yaw_deg=271.26), 0.25),
    (Obstacle(-0.301, 0.177, radius=0.0215, surface="dark"), 1.390,
     Mount(x=-0.174, y=-0.198, z=0.4, yaw_deg=299.02), 1.0),
])
def test_turning_it_does_not_touch_a_dark_post_within_its_margin(post, turn, mount, step):
    """Its corners reach further out than its sides, and the scanner sits aside."""
    scenario = Scenario(
        PROFILES["drone"], (0.0, 0.0, 0.0),
        (SimSensor("l", "lidar", mount, 360.0, 10.0, 10.0, 0.0, step_deg=step),), (post,), None,
        (TimedCommand(0.0, DriveCommand(turn=turn)),), 3.0,
    )
    assert Simulation(scenario).run().outcome == FINISHED
