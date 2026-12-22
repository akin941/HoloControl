"""Finding the position again, and what must never depend on it."""

from __future__ import annotations

import ast
import dataclasses
import math
import time
from pathlib import Path

import numpy as np
import pytest

from holocontrol.sim.run import ARRIVED, MISSED, Simulation
from holocontrol.sim.scenario import Scenario, load_scenario
from holocontrol.sim.world import Drift, Obstacle, SimSensor, World
from holocontrol.spatial.frames import Mount
from holocontrol.toml_checks import TomlError
from holocontrol.vehicle.commands import PROFILES, Odometry
from holocontrol.vehicle.localizer import Localizer, Shift
from holocontrol.vehicle.movers import Mover

ROVER = PROFILES["rover"]
ROOM = (
    Obstacle(3.0, 4.0, length=12.0, width=0.2), Obstacle(3.0, -4.0, length=12.0, width=0.2),
    Obstacle(9.0, 0.0, length=0.2, width=8.0), Obstacle(-3.0, 0.0, length=0.2, width=8.0),
    Obstacle(4.0, 2.0, length=1.0, width=0.6, yaw=0.5), Obstacle(1.0, -2.0, radius=0.4),
)


def _lidar():
    return SimSensor("roof", "lidar", Mount(z=0.4), 360.0, 10.0, 10.0, 0.0)


def _drive(world, way, count, movers=lambda t: []):
    """Follow ``way(t)`` for 8 s; the vehicle counts ``count(x, y, yaw)`` instead."""
    localizer, sensor, matches = Localizer(), _lidar(), []
    for i in range(80):
        t = i * 0.1
        x, y, yaw = way(t)
        true, own = Odometry(t, x, y, yaw), Odometry(t, *count(x, y, yaw))
        for reading in sensor.poll(world, true, t):
            matches.append(localizer.see(reading, own, movers(t)))
    found = localizer.to_map(own)
    return localizer, matches, math.hypot(found.x - x, found.y - y), found.yaw - yaw


def test_shifts_undo_and_follow_each_other():
    one, two = Shift(1.0, 2.0, 0.5), Shift(-3.0, 0.5, -1.2)
    points = np.array([[1.0, 1.0], [4.0, -2.0]])
    assert two.after(one).apply(points) == pytest.approx(two.apply(one.apply(points)))
    assert one.inverse().apply(one.apply(points)) == pytest.approx(points)


def test_a_drifting_count_is_corrected():
    _, matches, off, turned = _drive(
        World(list(ROOM)), lambda t: (0.5 * t, 0.1 * t, 0.1 * t),
        lambda x, y, yaw: (1.06 * x, 0.94 * y + 0.03 * x, 1.05 * yaw + 0.02 * x),
    )
    assert all(m.believed for m in matches)
    assert off < 0.05 and abs(turned) < math.radians(1.0)


def test_along_a_bare_corridor_it_keeps_its_own_count():
    walls = [Obstacle(0.0, y, length=100.0, width=0.2) for y in (-1.5, 1.5)]
    localizer, _, _, turned = _drive(
        World(walls), lambda t: (0.5 * t, 0.0, 0.0),
        lambda x, y, yaw: (1.05 * x, 0.04 * x, 0.02 * x),
    )
    found = localizer.to_map(Odometry(7.9, 1.05 * 3.95, 0.04 * 3.95, 0.02 * 3.95))
    assert abs(found.y) < 0.05 and abs(turned) < math.radians(1.0)  # the walls fix these
    assert found.x == pytest.approx(1.05 * 3.95, abs=0.15)  # nothing fixes this


def test_other_surroundings_are_not_believed():
    localizer, sensor = Localizer(), _lidar()
    here = Odometry(0.0, 0.0, 0.0, 0.0)
    (first,) = sensor.poll(World(list(ROOM)), here, 0.0)
    assert localizer.see(first, here, []).believed
    elsewhere = World([Obstacle(2.0, 2.2, length=3.0, width=1.0, yaw=0.9), Obstacle(-1.8, 1.0, radius=0.7)])
    (second,) = _lidar().poll(elsewhere, here, 0.0)
    match = localizer.see(dataclasses.replace(second, t=0.1), dataclasses.replace(here, t=0.1), [])
    assert not match.believed and match.reason
    assert localizer.correction == Shift()


def test_open_space_is_said_to_be_too_little():
    localizer, sensor = Localizer(), _lidar()
    here = Odometry(0.0, 0.0, 0.0, 0.0)
    (reading,) = sensor.poll(World([Obstacle(5.0, 0.0, radius=0.1)]), here, 0.0)
    assert localizer.see(reading, here, []).reason == "too little to go by"


def test_a_passing_ship_does_not_take_it_along():
    """It fills most of the view, and nobody has said that it moves."""
    localizer, here = Localizer(), Odometry(0.0, 0.0, 0.0, 0.0)
    ship = Obstacle(0.0, 3.0, length=6.0, width=1.5, path=((12.0, 3.0),), speed=0.4)
    world, sensor = World([ship, Obstacle(0.0, -4.0, radius=0.3)]), _lidar()
    for i in range(100):
        now = dataclasses.replace(here, t=i * 0.1)
        for reading in sensor.poll(world, now, now.t):
            localizer.see(reading, now, [])
    found = localizer.to_map(now)
    assert math.hypot(found.x, found.y) < 0.15  # the ship went 4 m


def test_what_moves_is_left_out():
    crowd = [
        Obstacle(2.0 + 0.7 * i, -1.5, radius=0.3, path=((2.0 + 0.7 * i, 3.0),), speed=0.6)
        for i in range(4)
    ]
    world = World([*ROOM, *crowd])

    def movers(t):
        return [
            Mover(np.array([[x - 0.3, y - 0.3], [x + 0.3, y + 0.3]]), np.array([x, y]), t)
            for x, y in (c.centre(t) for c in crowd)
        ]

    _, _, off, _ = _drive(world, lambda t: (0.3 * t, 0.0, 0.0), lambda x, y, yaw: (1.04 * x, y, yaw), movers)
    assert off < 0.05


def test_a_part_of_the_same_scan_is_not_a_new_look():
    localizer, here = Localizer(), Odometry(0.0, 0.0, 0.0, 0.0)
    (reading,) = _lidar().poll(World(list(ROOM)), here, 0.0)
    first = localizer.see(reading, here, [])
    assert localizer.see(reading, here, []) is first
    assert len(localizer._kept) == 1


def test_a_clock_set_back_does_not_freeze_the_correction():
    localizer = Localizer()
    for t in (100.0, 0.0, 0.1):
        here = Odometry(t, 0.0, 0.0, 0.0)
        (reading,) = _lidar().poll(World(list(ROOM)), here, t)
        localizer.see(reading, here, [])
        assert localizer._seen_at == t


def test_how_long_it_takes_does_not_depend_on_the_scanner():
    localizer, slowest = Localizer(), 0.0
    sensor = SimSensor("fine", "lidar", Mount(z=0.4), 360.0, 10.0, 10.0, 0.0, step_deg=0.1)
    for i in range(20):
        here = Odometry(i * 0.1, i * 0.1, 0.0, 0.0)
        (reading,) = sensor.poll(World(list(ROOM)), here, i * 0.1)
        began = time.perf_counter()
        localizer.see(reading, here, [])
        slowest = max(slowest, time.perf_counter() - began)
    assert slowest < 0.25  # about a tenth of this when nothing else is running


def test_an_error_while_navigating_stops_the_vehicle(monkeypatch):
    simulation = Simulation(Scenario(
        ROVER, (0.0, 0.0, 0.0), (_lidar(),), ROOM, (7.0, -2.0), (), 40.0,
    ))
    sent = []
    send = simulation.vehicle.send
    monkeypatch.setattr(simulation.vehicle, "send", lambda c: (sent.append(c), send(c)))

    def broken(*args):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        for _ in simulation:
            if simulation.vehicle.t > 2.0:
                monkeypatch.setattr(simulation.navigator.localizer, "see", broken)
    assert not sent[-2].is_stop and sent[-1].is_stop


def _run(drift, localize):
    return Simulation(Scenario(
        ROVER, (0.0, 0.0, 0.0), (_lidar(),), ROOM, (7.0, -2.0), (), 40.0,
        Drift(drift, drift, drift / 2.0), localize=localize,
    )).run()


def test_with_a_bad_count_the_goal_is_found_only_by_looking():
    assert _run(0.08, True).outcome == ARRIVED
    lost = _run(0.08, False)
    assert lost.goal_error > 0.6 and lost.outcome != ARRIVED
    assert _run(0.0, False).outcome == ARRIVED


def test_stopping_elsewhere_is_not_called_arriving():
    empty = Scenario(
        ROVER, (0.0, 0.0, 0.0), (_lidar(),), (), (6.0, 0.0), (), 40.0, Drift(distance=0.3)
    )
    assert Simulation(empty).run().outcome == MISSED


def test_the_safety_code_does_not_know_the_corrected_position():
    vehicle = Path("src/holocontrol/vehicle")
    for name in ("governor", "grid", "controller", "movers", "commands"):
        for node in ast.walk(ast.parse((vehicle / f"{name}.py").read_text())):
            names = (
                [node.module or ""] if isinstance(node, ast.ImportFrom)
                else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            )
            assert not any("localizer" in n or "navigator" in n for n in names), name


def test_drift_in_a_scenario_file(tmp_path):
    file = tmp_path / "s.toml"
    text = '[vehicle]\ntype = "rover"\ndrift = {{ distance = {} }}\n[goal]\nx = 3\n'
    file.write_text(text.format("0.05"))
    assert load_scenario(file).drift == Drift(distance=0.05)
    file.write_text(text.format("0.9"))
    with pytest.raises(TomlError, match="within"):
        load_scenario(file)
