"""The holographic desktop finds its things where they were left."""

from __future__ import annotations

import json
import math

import pytest

from holocontrol.app.desk_layout import bring_back, keep
from holocontrol.app.holo_desk import CLOCK, HANDS, NOTES, SOLID, HoloDesk
from holocontrol.gestures.two_hands import GripFrame
from holocontrol.gestures.types import Action


def _step(desk, t, cursor=None, action=Action.NONE):
    desk.step(GripFrame(), cursor, action, t)


def _used(tmp_path):
    desk = HoloDesk()
    clock = next(w for w in desk.windows if w.name == CLOCK)
    clock.x, clock.y, clock.w, clock.h, clock.before = 0.5, 0.3, 0.4, 0.4, (0.1, 0.1, 0.2, 0.2)
    x, y, w, h = desk.shelf(HANDS)
    _step(desk, 0.0, (x + w / 2, y + h / 2), Action.PINCH_START)  # it comes out, and is on its way
    desk.pages[NOTES], desk.solid.shape = 3, 2
    path = tmp_path / "sub" / "layout.json"
    keep(desk, path)
    return desk, path


def test_everything_is_where_it_was(tmp_path):
    desk, path = _used(tmp_path)
    again = HoloDesk()
    assert bring_back(again, path)
    assert [w.name for w in again.windows] == [w.name for w in desk.windows] and HANDS not in again.away
    clock = next(w for w in again.windows if w.name == CLOCK)
    assert (clock.x, clock.w, clock.before) == (0.5, 0.4, (0.1, 0.1, 0.2, 0.2))
    hands = again.windows[-1]
    assert hands.name == HANDS and (hands.x, hands.y) == (0.70, 0.60)  # where it was flying to
    assert again.pages[NOTES] == 3 and again.solid.shape == 2
    assert not (tmp_path / "sub" / "layout.new").exists()


def test_one_on_its_way_to_the_shelf_is_put_away(tmp_path):
    desk = HoloDesk()
    x, y, w, h = desk.shelf(SOLID)
    _step(desk, 0.0, (x + w / 2, y + h / 2), Action.PINCH_START)
    keep(desk, tmp_path / "l.json")
    again = HoloDesk()
    assert bring_back(again, tmp_path / "l.json")
    assert SOLID in again.away and again.away[SOLID].w == pytest.approx(0.32)


@pytest.mark.parametrize("damage", [
    lambda d: d.pop("out"), lambda d: d["out"].pop(), lambda d: d["out"][0].update(at=[5, 5, 0.2, 0.2]),
    lambda d: d["out"][0].update(at=[0.1, 0.1, 0.0, 0.2]), lambda d: d["out"][0].update(at=[math.nan] * 4),
    lambda d: d["out"][0].update(name="OTHER"), lambda d: d.update(shape=9), lambda d: d.update(pages=[]),
    lambda d: d["pages"].update(NOTES=-1), lambda d: d["out"][0].update(at="abcd"),
])
def test_what_does_not_fit_changes_nothing(tmp_path, damage):
    _, path = _used(tmp_path)
    data = json.loads(path.read_text())
    damage(data)
    path.write_text(json.dumps(data))
    desk = HoloDesk()
    assert not bring_back(desk, path) and desk.arrangement() == HoloDesk().arrangement()


@pytest.mark.parametrize("text", ["", "[]", "7", "{", "[" * 50_000, "x" * 300_000])
def test_a_broken_file_is_no_reason_to_stop(tmp_path, text):
    path = tmp_path / "l.json"
    path.write_text(text)
    assert not bring_back(HoloDesk(), path)
    assert not bring_back(HoloDesk(), tmp_path / "none.json")


def test_what_is_kept_names_no_file_of_the_owner(tmp_path):
    _, path = _used(tmp_path)
    assert set(json.loads(path.read_text())) == {"out", "away", "pages", "shape"}
