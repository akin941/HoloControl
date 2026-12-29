"""What other programs are told, and through which door."""

from __future__ import annotations

import ast
import json
import os
import re
import socket
import stat
import threading
from pathlib import Path

import numpy as np
import pytest

from holocontrol.app import intent_socket
from holocontrol.app.intent_socket import IntentSocket, IntentSocketError
from holocontrol.protocol import intents
from holocontrol.protocol.intents import IntentStream
from tests.test_two_hands import FAST, FIST, OPEN, SHUT, L, R, Stage, _hand, _swung


def _told(stage):
    stream = IntentStream()
    return [m for f in stage.frames for m in stream.messages(f)]


def _events(messages):
    return [m for m in messages if m["type"] != "state"]


def test_a_press_and_its_release():
    stage = Stage()
    stage.run(8, (OPEN, R))
    stage.run(10, (SHUT, R))
    stage.run(8, (OPEN, R))
    events = _events(_told(stage))
    assert [e["type"] for e in events] == ["hand", "press", "release"] and events[2]["why"] == "opened"
    states = [m for m in _told(stage) if m["type"] == "state"]
    assert len(states) == 26 and any(s["pressed"] and s["doing"] == "PRESSED" for s in states)
    assert all(0.0 <= s["x"] <= 1.0 for s in states if "x" in s)


def test_a_throw_with_two_hands():
    messages = _told(_swung((FAST, 0.0)))
    assert [e["type"] for e in _events(messages)] == ["hand", "grip", "grip_end"]
    assert _events(messages)[-1]["thrown"] == "RIGHT"
    assert any(m.get("grip", {}).get("dx", 0.0) > 0.01 for m in messages)


def test_whatever_happens_everything_that_begins_ends_and_no_number_is_missing():
    pick = np.random.default_rng(11)
    for _ in range(25):
        stage, x, stream, messages = Stage(), 0.3, IntentStream(), []
        for _ in range(20):
            right = [OPEN, SHUT, SHUT, FIST, None][pick.integers(5)]
            left = [None, OPEN, SHUT][pick.integers(3)]
            move, gap = pick.uniform(-0.03, 0.03), pick.random() < 0.1
            if gap:
                stage.t += 0.5
                if pick.random() < 0.5:
                    messages += stream.silence(stage.t)
            for _ in range(int(pick.integers(1, 9))):
                x = float(np.clip(x + move, 0.05, 0.55))
                hands = [_hand("RIGHT", right, x)] if right else []
                messages += stream.messages(stage.step(hands + ([_hand("LEFT", left, 0.8)] if left else [])))
        messages += stream.silence(stage.t + 1.0)
        assert stream.silence(stage.t + 2.0) == []
        assert [m["n"] for m in messages] == list(range(1, len(messages) + 1))
        for begin, end in (("press", "release"), ("grip", "grip_end")):
            order = [m["type"] for m in messages if m["type"] in (begin, end)]
            assert order == [begin, end] * (len(order) // 2)
        assert not [m for m in messages if m["type"] == "hand"][-1]["seen"]
        json.dumps(messages, allow_nan=False)


def test_a_button_is_never_pressed_without_the_programs_being_told():
    stage = Stage()
    pick = np.random.default_rng(4)
    for _ in range(60):
        stage.run(int(pick.integers(2, 9)), [(OPEN, R), (SHUT, R), None][pick.integers(3)], [None, (OPEN, L)][pick.integers(2)])
    stream = IntentStream()
    for frame in stage.frames:
        told = [m["type"] for m in stream.messages(frame)]
        assert ("press" in told) == (frame.button_event == "LEFT_DOWN")


@pytest.mark.parametrize("button", [False, True])
@pytest.mark.parametrize("left_closes_after", [-8, 0, 1, 2, 3, 4, 6, 9])
def test_when_the_pointing_hand_is_gone_the_other_one_does_not_go_on(button, left_closes_after):
    """Without a real button nobody else notices. A vehicle would drive on."""
    stage = Stage()
    if not button:
        stage.session._button = stage.session._clicks = None
    left_shut = 0
    for i in range(70):
        gone = i >= 30
        right = [] if gone else [_hand("RIGHT", SHUT if i >= 14 else OPEN, R)]
        shut = i >= 30 + left_closes_after
        left_shut += shut
        stage.step([*right, _hand("LEFT", SHUT if shut else OPEN, L)])
    stream, told = IntentStream(), []
    for i, frame in enumerate(stage.frames):
        told += [(i, m) for m in stream.messages(frame)]
    kinds = [(i, m["type"]) for i, m in told if m["type"] in ("press", "release")]
    assert kinds[0][1] == "press" and kinds[0][0] < 30 and kinds[1][1] == "release" and kinds[1][0] < 40
    assert [k for _, k in kinds] == ["press", "release"] * (len(kinds) // 2) + ["press"] * (len(kinds) % 2)
    if left_closes_after <= 0:
        assert not told[-1][1]["pressed"] and len(kinds) == 2


def test_a_grip_that_a_silence_ended_does_not_go_on_by_itself():
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.run(8, (OPEN, R), (SHUT, L))
    assert stage.frames[-1].grip.holding
    stage.t += 2.0
    stage.run(20, (OPEN, R), (SHUT, L))
    assert not any(f.grip.holding for f in stage.frames[-20:])
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.run(8, (OPEN, R), (SHUT, L))
    assert stage.frames[-1].grip.holding


def test_the_document_names_every_message_and_the_code_knows_nothing_private():
    text = Path("docs/PROTOCOL.md").read_text()
    code = Path(intents.__file__).read_text()
    for kind in set(re.findall(r'"type": "(\w+)"', code)):
        assert f"| `{kind}` |" in text
    assert not re.search(r"\.face|environment|\.points|landmark", code.split('"""', 2)[2])


# -- the door ----------------------------------------------------------------------------


def _listen(path):
    one = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    one.settimeout(2.0)
    one.connect(str(path))
    return one


def test_only_this_user_can_open_it_and_everybody_hears_the_same(short_path):
    path = short_path / "inner" / "i.sock"
    door = IntentSocket(path, {"type": "hello"})
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    listeners = [_listen(path) for _ in range(3)]
    door.publish([{"type": "state", "n": 1}])
    with pytest.raises(OSError):  # nobody reads that
        for _ in range(3):
            listeners[0].sendall(b'{"type":"press"}\n')
    assert door.listeners == 3
    for one in listeners:
        assert one.recv(1000) == b'{"type":"hello"}\n{"type":"state","n":1}\n'
    door.close()
    assert listeners[0].recv(10) == b"" and not path.exists()


def test_the_folder_it_makes_can_be_entered(short_path):
    door = IntentSocket(short_path / "a" / "b" / "i.sock", {})
    for folder in (short_path / "a", short_path / "a" / "b"):
        assert stat.S_IMODE(folder.stat().st_mode) & 0o700 == 0o700
    door.close()
    (short_path / "file").write_text("x")
    with pytest.raises(IntentSocketError):
        IntentSocket(short_path / "file" / "i.sock", {})


def test_who_does_not_listen_is_cut_off_within_a_second_or_two(short_path):
    door, stage = IntentSocket(short_path / "i.sock", {"type": "hello"}), Stage()
    _listen_ = _listen(door.path)
    stage.run(200, (OPEN, R))
    stream = IntentStream()
    for heard, frame in enumerate(stage.frames):
        door.publish(stream.messages(frame))
        if heard and not door.listeners:
            break
    assert heard < 60
    _listen_.close()
    door.close()


def test_only_its_own_socket_is_taken_away(short_path):
    door = IntentSocket(short_path / "i.sock", {})
    door.path.unlink()
    door.path.write_text("mine")
    door.close()
    assert (short_path / "i.sock").read_text() == "mine"


def test_a_slow_listener_is_cut_off_and_holds_up_nobody(short_path):
    door = IntentSocket(short_path / "i.sock", {"type": "hello"})
    slow, quick = _listen(door.path), _listen(door.path)
    heard = []
    thread = threading.Thread(target=lambda: [heard.append(d) for d in iter(lambda: quick.recv(1 << 20), b"")])
    thread.start()
    message = {"type": "state", "x": "y" * 2000}
    for i in range(3000):
        door.publish([message])
        if i % 50 == 0:
            threading.Event().wait(0.002)
    assert door.listeners <= 1
    door.close()
    thread.join(5.0)
    whole = b"".join(iter(lambda: slow.recv(1 << 20), b""))
    assert whole.endswith(b"\n")  # never half a message
    assert sum(map(len, heard)) > len(whole)


def test_more_than_eight_and_those_who_left(short_path):
    door = IntentSocket(short_path / "i.sock", {"type": "hello"})
    many = [_listen(door.path) for _ in range(8)]
    door.publish([])
    assert door.listeners == 8
    ninth = _listen(door.path)
    door.publish([])
    assert ninth.recv(10) == b"" and door.listeners == 8
    for one in many[:5]:
        one.close()
    for _ in range(3):
        door.publish([{"type": "state"}])
    assert door.listeners == 3
    door.close()


def test_what_a_crash_left_is_taken_away_and_nothing_else(short_path):
    path = short_path / "i.sock"
    left = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    left.bind(str(path))
    left.close()
    door = IntentSocket(path, {})
    with pytest.raises(IntentSocketError, match="already listening"):
        IntentSocket(path, {})
    assert path.exists()
    door.close()
    path.write_text("mine")
    with pytest.raises(IntentSocketError, match="left alone"):
        IntentSocket(path, {})
    assert path.read_text() == "mine"
    os.symlink(path, short_path / "link")
    with pytest.raises(IntentSocketError):
        IntentSocket(short_path / "link", {})
    with pytest.raises(IntentSocketError, match="cannot listen"):
        IntentSocket(short_path / ("x" * 150), {})


def test_it_never_reads_and_never_uses_a_network():
    code = Path(intent_socket.__file__).read_text()
    names = {n.attr for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Attribute)}
    assert not names & {"recv", "recvfrom", "makefile", "AF_INET", "AF_INET6"}


def test_the_example_stops_when_nothing_comes(short_path):
    import subprocess
    import sys
    import time

    door = IntentSocket(short_path / "i.sock", IntentStream().hello())
    run = subprocess.Popen(
        [sys.executable, "examples/intents_client.py", str(door.path)], stdout=subprocess.PIPE, text=True
    )
    until = time.monotonic() + 10.0
    while door.listeners == 0 and time.monotonic() < until:
        door.publish([])
        time.sleep(0.01)
    door.publish([{"type": "press", "n": 1, "t": 0.0}])
    time.sleep(0.6)
    door.close()
    out, _ = run.communicate(timeout=5.0)
    assert "'press'" in out and "STOP: nothing heard" in out and out.strip().endswith("STOP: HoloControl has ended")
