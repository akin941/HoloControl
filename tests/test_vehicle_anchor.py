"""Satellite positions: smoothing, drift, nonsense and gaps."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from holocontrol.sim.run import ARRIVED, Simulation
from holocontrol.sim.scenario import Scenario, load_scenario
from holocontrol.sim.world import Drift, SimGps, SimSensor
from holocontrol.spatial.frames import Mount
from holocontrol.toml_checks import TomlError
from holocontrol.vehicle.anchor import Anchor, PositionFix, fix_from_latlon
from holocontrol.vehicle.commands import PROFILES, Odometry


def _drive(anchor, gps, *, seconds=120.0, yaw_off=0.0, scale=1.0, tamper=lambda fix: fix):
    """Drive a wide bend at 1.5 m/s; the vehicle counts with a wrong heading and
    scale. Returns how far off the anchored position was at each second."""
    x = y = yaw = 0.0
    mx = my = 0.0
    off = []
    for i in range(int(seconds * 10)):
        t = i * 0.1
        x, y = x + 0.15 * math.cos(yaw), y + 0.15 * math.sin(yaw)
        mx += 0.15 * scale * math.cos(yaw + yaw_off)
        my += 0.15 * scale * math.sin(yaw + yaw_off)
        yaw += 0.002
        here = Odometry(t, mx, my, yaw + yaw_off)
        anchor.move(here, recognized=False)
        for fix in gps.poll(Odometry(t, x, y, yaw)):
            anchor.fix(tamper(fix), here)
        if i % 10 == 0:
            off.append(math.dist(anchor.to_earth(here), (x, y)))
    return np.array(off)


def test_a_wrong_heading_and_count_are_corrected():
    # Uncorrected it would end 30 m away.
    off = _drive(Anchor(), SimGps(0.5, 0.0, seed=1), yaw_off=0.15, scale=1.05)
    assert off[30:].max() < 1.5 and np.median(off[30:]) < 0.6


def test_it_is_steadier_than_the_receiver():
    anchor, gps = Anchor(), SimGps(1.5, 0.0, seed=2)
    off = _drive(anchor, gps)
    assert np.median(off[20:]) < 0.75  # single fixes are 1.8 m off
    assert 0.0 < anchor.sigma < 1.5


def test_through_a_gap_it_goes_on_counting():
    off = _drive(Anchor(), SimGps(0.5, 0.5, gaps=((60.0, 90.0),), seed=3), scale=1.03)
    assert off[60:90].max() < 3.0 and off[100:].max() < 2.0


def test_single_nonsense_is_not_believed():
    pick = np.random.default_rng(4)

    def tamper(fix):
        if pick.random() < 0.05:
            return PositionFix(fix.t, fix.x + 60.0, fix.y - 40.0, fix.sigma)
        return fix

    assert _drive(Anchor(), SimGps(0.5, 0.5, seed=4), tamper=tamper)[20:].max() < 2.5


def test_when_many_agree_it_was_the_vehicle_that_was_lost():
    anchor = Anchor()
    here = Odometry(0.0, 0.0, 0.0, 0.0)
    believed = [anchor.fix(PositionFix(i * 0.2, 25.0, 0.0, 1.0), here) for i in range(60)]
    assert not any(believed[:14]) and believed[-1]
    assert math.dist(anchor.to_earth(here), (25.0, 0.0)) < 2.0


@pytest.mark.parametrize("bad", [
    PositionFix(0.0, math.nan, 0.0, 1.0), PositionFix(0.0, 0.0, math.inf, 1.0),
    PositionFix(0.0, 0.0, 0.0, 0.0), PositionFix(0.0, 0.0, 0.0, math.nan),
    PositionFix(0.0, 1.7e308, 0.0, 1.0), PositionFix(0.0, 0.0, 1e200, 1.0),
    PositionFix(0.0, 0.0, 0.0, 1e200), PositionFix(0.0, 0.0, 0.0, 1e-200),
    PositionFix(0.0, 0.0, 0.0, None),
])
def test_what_is_no_position_changes_nothing(bad):
    anchor = Anchor()
    before = anchor.shift
    assert not anchor.fix(bad, Odometry(0.0, 0.0, 0.0, 0.0)) and anchor.shift == before


def test_there_and_back():
    anchor = Anchor()
    here = Odometry(0.0, 3.0, -1.0, 0.4)
    anchor.move(here, True)
    anchor.fix(PositionFix(0.0, 3.5, -0.5, 0.5), here)
    x, y = anchor.to_earth(here)
    assert anchor.from_earth(x, y) == pytest.approx((3.0, -1.0))


def test_degrees_become_metres():
    fix = fix_from_latlon(1.0, 41.001, 29.001, 1.5, (41.0, 29.0))
    assert (fix.t, fix.sigma) == (1.0, 1.5)
    assert fix.y == pytest.approx(111.19, abs=0.1)
    assert fix.x == pytest.approx(111.19 * math.cos(math.radians(41.0)), abs=0.1)


def test_a_boat_on_open_water_finds_its_goal_only_with_satellites():
    lidar = SimSensor("mast", "lidar", Mount(z=1.0), 360.0, 10.0, 10.0, 0.0)

    def sail(gps):
        return Simulation(Scenario(
            PROFILES["boat"], (0.0, 0.0, 0.0), (lidar,), (), (45.0, 15.0), (), 90.0,
            Drift(0.06, 0.05, 0.01), gps,
        )).run()

    assert sail(None).goal_error > 5.0
    found = sail(SimGps(0.4, 0.4, seed=5))
    assert found.outcome == ARRIVED, found.goal_error


def test_a_scenario_file_may_have_a_receiver(tmp_path):
    file = tmp_path / "s.toml"
    text = '[vehicle]\ntype = "boat"\n[goal]\nx = 9\n[gps]\n{}\n'
    file.write_text(text.format("noise = 0.8\ngaps = [[5, 9]]"))
    gps = load_scenario(file).gps
    assert (gps.noise, gps.wander, gps.gaps) == (0.8, 1.0, ((5.0, 9.0),))
    for wrong in ("noise = 0", "gaps = [4]", "colour = 1"):
        file.write_text(text.format(wrong))
        with pytest.raises(TomlError):
            load_scenario(file)


def test_the_safety_code_does_not_know_it():
    vehicle = Path("src/holocontrol/vehicle")
    for name in ("governor", "grid", "controller", "movers", "commands", "planner"):
        tree = ast.parse((vehicle / f"{name}.py").read_text())
        froms = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any("anchor" in m for m in froms), name
