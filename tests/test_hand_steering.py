"""Steering a simulated vehicle with the hand: only while pinched, and through the governor."""

from __future__ import annotations

import ast
import math
import threading
from pathlib import Path

import numpy as np
import pytest

from holocontrol import config
from holocontrol.app.intent_socket import IntentSocket
from holocontrol.protocol.intents import IntentStream
from holocontrol.sim.cli import main
from holocontrol.sim.hand_link import HandLink
from holocontrol.sim.run import FINISHED, Simulation
from holocontrol.sim.scenario import Scenario
from holocontrol.sim.world import Obstacle, SimSensor
from holocontrol.spatial.frames import Mount
from holocontrol.vehicle import hand_steering
from holocontrol.vehicle.commands import PROFILES, STOP
from holocontrol.vehicle.hand_steering import HandSteering
from tests.test_two_hands import OPEN, SHUT, R, Stage, _hand

ROVER = PROFILES["rover"]


def _state(pressed, x=0.5, y=0.5):
    return {"type": "state", "pressed": pressed, "x": x, "y": y}


def _held(x=0.5, y=0.5):
    one = HandSteering(ROVER)
    one.hear(_state(False), 0.0)
    one.hear(_state(True, x, y), 0.03)
    assert one.held and one.command(0.03) == STOP  # taking the stick is no wish yet
    return one


@pytest.mark.parametrize("dx, dy, forward, turn", [
    (0.0, -0.4, 1.0, 0.0), (0.0, 0.4, -1.0, 0.0), (-0.4, 0.0, 0.0, 1.0), (0.4, 0.0, 0.0, -1.0),
    (0.02, -0.02, 0.0, 0.0),
])
def test_the_stick(dx, dy, forward, turn):
    one = _held()
    one.hear(_state(True, 0.5 + dx, 0.5 + dy), 0.06)
    wish = one.command(0.06)
    assert wish.forward == pytest.approx(forward * ROVER.max_speed)
    assert wish.turn == pytest.approx(turn * ROVER.max_turn * config.STEERING_TURN_SHARE)


@pytest.mark.parametrize("end", [
    _state(False), {"type": "release", "why": "lost"}, {"type": "hand", "seen": False}, {"type": "hand"},
    {"type": "state", "pressed": True}, _state(True, math.nan), _state(True, "a"), _state(True, None),
    {"type": "state", "pressed": 1, "x": 0.5, "y": 0.0}, None,
])
def test_whatever_ends_the_pinch_stops_it_at_once(end):
    one = _held()
    one.hear(_state(True, 0.5, 0.1), 0.06)
    assert one.command(0.06) != STOP
    if end is None:
        one.lost()
    else:
        one.hear(end, 0.09)
    assert one.command(0.09) == STOP and not one.held


def test_silence_stops_it_and_a_pinch_from_before_does_not_count():
    one = _held()
    one.hear(_state(True, 0.5, 0.1), 0.06)
    assert one.command(0.06 + config.STEERING_SILENT_SECONDS) != STOP
    late = 0.07 + config.STEERING_SILENT_SECONDS
    assert one.command(late) == STOP
    for i in range(5):
        one.hear(_state(True, 0.5, 0.1), late + 0.03 * i)
        assert one.command(late + 0.03 * i) == STOP
    one.hear(_state(False), late + 0.2)
    one.hear(_state(True, 0.5, 0.5), late + 0.23)
    one.hear(_state(True, 0.5, 0.1), late + 0.26)
    assert one.command(late + 0.26) != STOP
    assert one.command(0.0) == STOP  # the clock was set back
    fresh = HandSteering(ROVER)  # connected while somebody was pinching
    fresh.hear(_state(True, 0.5, 0.5), 0.0)
    fresh.hear(_state(True, 0.5, 0.1), 0.03)
    assert fresh.command(0.03) == STOP


def _world(seconds=25.0):
    lidar = SimSensor("l", "lidar", Mount(z=0.3), 360.0, 10.0, 10.0, 0.0)
    wall = Obstacle(4.0, 0.0, length=0.2, width=8.0)
    return Scenario(ROVER, (0.0, 0.0, 0.0), (lidar,), (wall,), (3.0, 3.0), (), seconds)


def test_told_to_drive_into_a_wall_the_governor_still_stops_it():
    one, now = _held(), [0.03]

    def driver(t):
        now[0] = t + 0.06
        one.hear(_state(True, 0.5, 0.0), now[0])
        return one.command(now[0])

    report = Simulation(_world(), driver).run()
    assert report.outcome == FINISHED and report.metres > 2.0 and report.nearest > 0.05
    assert report.top_speed > 0.6


def test_from_the_hand_to_the_wheels_through_the_socket(short_path):
    stream, clock = IntentStream(), [0.0]
    door = IntentSocket(short_path / "i.sock", stream.hello())
    link, stage = HandLink(door.path, ROVER, lambda: clock[0]), Stage()
    speeds, y = {}, 0.6
    for i in range(110):
        shape = SHUT if 20 <= i < 80 else OPEN
        y -= 0.012 if 30 <= i < 45 else 0.0
        clock[0] += 1.0 / 30.0
        if i < 100:
            door.publish(stream.messages(stage.step([_hand("RIGHT", shape, R, y)])))
        speeds[i] = link.wish(0.0).forward
    assert speeds[19] == 0.0 and speeds[70] > 0.3 and speeds[90] == 0.0
    door.close()
    assert link.wish(0.0) == STOP and not link.connected


def test_nonsense_and_a_lost_connection_stop_it(short_path):
    door = IntentSocket(short_path / "i.sock", {"type": "hello"})
    link = HandLink(door.path, ROVER, lambda: 0.1)

    def go():
        door.publish([_state(False), _state(True), _state(True, 0.5, 0.0)])
        assert link.wish(0.0) != STOP

    door.publish([])
    go()
    door._listeners[0].send(b"not json\n")
    assert link.wish(0.0) == STOP
    go()
    door._listeners[0].send(b"[1, 2]\n")
    assert link.wish(0.0) == STOP
    pick = np.random.default_rng(1)
    for _ in range(200):
        door._listeners[0].send(pick.integers(0, 255, 60, np.uint8).tobytes())
        link.wish(0.0)
    door._listeners[0].send(b"\n")
    go()
    for nonsense in (b"[" * 40_000 + b"\n", b'{"type":"state","pressed":true,"x":1' + b"0" * 400 + b',"y":0}\n'):
        door._listeners[0].setblocking(True)
        thread = threading.Thread(target=door._listeners[0].sendall, args=(nonsense,))
        thread.start()
        while thread.is_alive():
            link.wish(0.0)
        assert link.wish(0.0) == STOP
        go()
    door.close()
    assert link.wish(0.0) == STOP


def test_without_a_hand_to_listen_to_it_says_what_to_start(tmp_path, capsys):
    assert main(["examples/sim/room.toml", "--hand", str(tmp_path / "none")]) == 2
    assert "--intents" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["examples/sim/room.toml", "--hand", "--headless"])


def test_it_knows_neither_the_governor_nor_the_outside():
    code = ast.parse(Path(hand_steering.__file__).read_text())
    names = [n.module for n in ast.walk(code) if isinstance(n, ast.ImportFrom)]
    assert set(names) == {"__future__", "collections.abc", "typing", "holocontrol", "holocontrol.vehicle.commands"}
