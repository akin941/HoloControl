"""A vehicle that goes after somebody: a place that moves like a person, never which one."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from holocontrol import config
from holocontrol.sim.run import FINISHED, Simulation
from holocontrol.sim.scenario import Scenario, load_scenario
from holocontrol.sim.world import Obstacle, SimDetector, SimSensor, World
from holocontrol.spatial.frames import Mount
from holocontrol.toml_checks import TomlError
from holocontrol.vehicle.beings import Being
from holocontrol.vehicle.commands import PROFILES, STOP, Odometry
from holocontrol.vehicle.controller import VehicleController
from holocontrol.vehicle.follower import FOLLOWING, LOOKING, LOST, WAITING, Follower

ROVER = PROFILES["rover"]


class Bench:
    """A follower that stands still in a free place, and people told to it."""

    def __init__(self, distance=1.5):
        controller = VehicleController(object(), ROVER)  # type: ignore[arg-type]
        controller.governor.grid.follow(0.0, 0.0)
        self.controller, self.follower, self.t = controller, Follower(controller, distance), 0.0
        self.here = Odometry(0.0, 0.0, 0.0, 0.0)

    def look(self, *people, kind="person", dt=0.2):
        self.t += dt
        grid = self.controller.governor.grid
        grid.free_at[:] = self.t
        self.controller._history.append(dataclasses.replace(self.here, t=self.t))
        self.controller.governor.beings._seen = [Being(kind, x, y, 0.3, self.t) for x, y in people]
        return self.follower.wish(self.t)


def test_it_takes_the_nearest_in_front_and_waits_for_somebody():
    bench = Bench()
    assert bench.look() == STOP and bench.follower.state == WAITING
    bench.look((-1.0, 0.0))  # behind
    assert bench.follower.state == WAITING
    bench.look((3.0, 0.0), kind="animal")
    assert bench.follower.state == WAITING
    wish = bench.look((5.0, 0.5), (3.0, 0.0), (-1.0, 0.0))
    assert bench.follower.state == FOLLOWING and bench.follower.at == (3.0, 0.0) and wish.forward > 0.0


def test_it_stays_with_the_one_it_began_with():
    bench = Bench()
    for i in range(40):  # one walks away, another one comes and stands nearer
        bench.look((3.0 + 0.1 * i, 0.0), (2.0, max(1.8, 5.0 - 0.1 * i)))
    assert bench.follower.at == pytest.approx((6.9, 0.0), abs=0.4)


def test_near_enough_it_stands_and_turns_towards_them():
    bench = Bench(distance=2.0)
    assert bench.look((1.5, 0.0)) == STOP
    for i in range(12):
        wish = bench.look((1.5 * math.cos(0.1 * i), 1.5 * math.sin(0.1 * i)))
    assert wish.forward == 0.0 and wish.turn > 0.0


def test_one_ghost_far_off_does_not_lead_it_away():
    bench = Bench()
    for _ in range(5):
        bench.look((3.0, 0.0))
    bench.look((3.0, -2.5))  # nobody is that fast
    for _ in range(6):
        bench.look()
    bench.look((3.0, -2.0))
    assert bench.follower.at == pytest.approx((3.0, 0.0), abs=0.01)
    bench.look((3.0, -2.1))  # twice: they are there after all
    assert bench.follower.at[1] < -0.5


def test_whoever_is_gone_is_looked_for_and_then_it_stands():
    bench = Bench()
    for _ in range(5):
        bench.look((2.0, 0.0))
    states, wish = [], None
    for _ in range(300):
        wish = bench.look()
        states.append(bench.follower.state)
        if bench.follower.state == LOOKING and bench.here.x == 0.0:
            assert wish.forward >= 0.0
            bench.here = dataclasses.replace(bench.here, x=1.5)  # it got there
    assert list(dict.fromkeys(states)) == [FOLLOWING, LOOKING, LOST] and wish == STOP
    bench.look((2.5, 0.0))
    assert bench.follower.state == LOST  # not again without being told


def test_it_does_not_look_for_them_behind_a_wall():
    bench = Bench()
    for i in range(10):
        bench.look((2.0 + 0.2 * i, 0.0))
    grid = bench.controller.governor.grid
    ix, iy, _ = grid.index(np.full(41, 4.4), np.linspace(-2.0, 2.0, 41))
    grid.occupied[ix, iy] = True
    bench.follower.state = LOOKING
    assert bench.follower._goal(bench.here)[0] < 4.4


@pytest.mark.parametrize("distance", [0.1, 50.0, math.nan])
def test_a_distance_that_makes_no_sense_is_refused(distance):
    with pytest.raises(ValueError):
        Bench(distance)


def test_it_follows_through_a_room_and_keeps_away():
    one = Obstacle(2.0, 0.0, radius=0.25, being="person", path=((7.0, 0.0), (7.0, 4.0)), speed=0.3)
    lidar = SimSensor("roof", "lidar", Mount(z=0.4), 360.0, 10.0, 10.0, 0.05)
    eyes = tuple(SimDetector(f"d{a}", Mount(z=0.5, yaw_deg=a), 95.0, seed=a) for a in (0, 180))
    run = Simulation(Scenario(ROVER, (0, 0, 0), (lidar,), (one,), None, (), 26.0, detectors=eyes, follow=1.5))
    for _ in run:
        pass
    here = run.vehicle.truth()
    assert run.report.outcome == FINISHED and run.follower.state == FOLLOWING
    assert World([one]).clearance(ROVER, here, here.t) < 4.0 and run.report.metres > 4.0
    assert run.report.nearest > config.BEING_KEEP_METRES


def test_in_a_scenario_file(tmp_path):
    file = tmp_path / "s.toml"
    file.write_text('[vehicle]\ntype="rover"\n[follow]\ndistance=2\n')
    assert load_scenario(file).follow == 2.0
    file.write_text('[vehicle]\ntype="rover"\n[follow]\ndistance=0.1\n')
    with pytest.raises(TomlError, match="distance must be within"):
        load_scenario(file)
    file.write_text('[vehicle]\ntype="rover"\n[follow]\n[goal]\nx=1\n')
    with pytest.raises(TomlError, match="or \\[follow\\]"):
        load_scenario(file)
