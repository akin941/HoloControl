"""When signs of fire become a warning, and when they do not."""

from __future__ import annotations

import pathlib
import re

from holocontrol import config
from holocontrol.environment import Box
from holocontrol.fire import FireLook, FireWatch

HERE = Box(0.25, 0.25, 0.75, 0.75)
FLAME = FireLook({"fire": 0.9, "smoke": 0.1}, frozenset({"fire"}), {"fire": HERE})
NOTHING = FireLook({"fire": 0.1, "smoke": 0.1})


def _feed(watch, pattern, start=0.0, step=1.0):
    events = []
    for i, seen in enumerate(pattern):
        events += [(e.kind, e.warning, e.t) for e in watch.update(FLAME if seen else NOTHING, start + i * step)]
    return events


def _state(watch, t, kind="fire"):
    return next(s for s in watch.states(t) if s.kind == kind)


def test_a_lasting_flame_is_a_warning_once():
    watch = FireWatch()
    assert _feed(watch, [True] * 12) == [("fire", True, 4.0)]
    state = _state(watch, 11.0)
    assert (state.state, state.where, state.seconds) == ("warning", HERE, 11.0)
    assert _state(watch, 11.0, "smoke").state == "clear"


def test_one_picture_or_a_flicker_is_only_a_suspicion():
    watch = FireWatch()
    assert _feed(watch, [True]) == []
    assert _state(watch, 0.0).state == "suspected"
    assert _feed(FireWatch(), [True, False] * 20) == []


def test_one_missed_look_does_not_matter():
    assert _feed(FireWatch(), [True, True, False, True, True, True]) == [("fire", True, 5.0)]


def test_a_warning_ends_only_after_a_while_without_signs():
    watch = FireWatch()
    quiet = int(config.FIRE_CLEAR_SECONDS)
    pattern = [True] * 6 + [False] * (quiet - 1) + [True] + [False] * (quiet + 1)
    assert [e[:2] for e in _feed(watch, pattern)] == [("fire", True), ("fire", False)]
    assert _state(watch, len(pattern) - 1.0).state == "clear"


def test_not_looking_is_not_clear_and_does_not_end_a_warning():
    watch = FireWatch()
    assert {s.state for s in watch.states(0.0)} == {"unknown"}
    watch.update(NOTHING, 0.0)
    assert _state(watch, 1.0).state == "clear"
    assert _state(watch, 60.0).state == "unknown"
    _feed(watch, [True] * 6, start=100.0)
    assert _state(watch, 500.0).state == "warning"


def test_a_clock_set_back_starts_over():
    watch = FireWatch()
    _feed(watch, [True] * 4, start=100.0)
    assert _feed(watch, [True] * 4) == []


def test_looks_far_apart_do_not_add_up():
    assert _feed(FireWatch(), [True] * 20, step=config.FIRE_STALE_SECONDS + 1.0) == []


def test_a_slow_machine_still_warns():
    assert _feed(FireWatch(), [True] * 6, step=3.0) == [("fire", True, 12.0)]


def test_time_without_looks_is_not_time_without_fire():
    watch = FireWatch()
    _feed(watch, [True] * 8)
    assert _feed(watch, [False], start=60.0) == []
    assert _state(watch, 60.0).state == "warning"
    assert _feed(watch, [False] * 10, start=61.0) == [("fire", False, 70.0)]


def test_it_holds_no_clock_and_nothing_that_drives_input_knows_it():
    root = pathlib.Path("src/holocontrol")
    assert "import time" not in (root / "fire.py").read_text()
    paths = [p for pkg in ("gestures", "cursor", "platform") for p in (root / pkg).rglob("*.py")]
    paths += [root / "app" / "session.py", root / "app" / "outputs.py"]
    for path in paths:
        assert not re.search(r"^\s*(from|import)\s.*\bfire", path.read_text(), re.M), path
