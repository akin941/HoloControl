"""Watched places: in, out, and still there."""

from __future__ import annotations

from pathlib import Path

import pytest

from holocontrol.environment import Box, EnvironmentObject
from holocontrol.toml_checks import TomlError
from holocontrol.zones import INTO, OUT_OF, STAYS, Zone, ZoneWatch, describe_zone_event, load_zones

DOOR = Zone("door", ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)))


def _someone(x, number=1, group="person", y=0.8):
    return EnvironmentObject(number, group, group, 0.8, Box(x - 0.05, y - 0.4, x + 0.05, y), 1.0)


def _watch(zone, places, dt=0.2):
    """``places``: x at every look, or ``None`` when out of the picture."""
    watch, events = ZoneWatch([zone]), []
    for i, x in enumerate(places):
        events += watch.update([] if x is None else [_someone(x)], i * dt)
    return watch, events


def test_in_and_out_with_the_time_between():
    _, events = _watch(DOOR, [0.9] * 5 + [0.3] * 20 + [0.9] * 10)
    assert [e.kind for e in events] == [INTO, OUT_OF]
    assert events[1].seconds == pytest.approx(19 * 0.2)
    assert describe_zone_event(events[0]) == "door: person #1 came in"
    assert describe_zone_event(events[1]) == "door: person #1 went out after 4 s"


def test_leaving_the_picture_is_leaving_the_place():
    watch, events = _watch(DOOR, [0.3] * 5 + [None])
    assert [e.kind for e in events] == [INTO, OUT_OF] and watch.inside() == {"door": 0}


def test_trembling_on_the_line_says_nothing_twice():
    _, events = _watch(DOOR, [0.45] * 5 + [0.52, 0.48] * 20)
    assert [e.kind for e in events] == [INTO]
    assert _watch(DOOR, [0.9, 0.9, 0.48, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9] * 4)[1] == []


def test_staying_is_said_once():
    zone = Zone("sofa", DOOR.corners, stay=3.0)
    _, events = _watch(zone, [0.3] * 60)
    assert [e.kind for e in events] == [INTO, STAYS] and events[1].seconds == pytest.approx(3.0)
    assert describe_zone_event(events[1]) == "sofa: person #1 has been there for 3 s"


def test_only_those_it_watches_for_and_everyone_by_themselves():
    watch = ZoneWatch([Zone("pets", DOOR.corners, ("animal",)), DOOR])
    for i in range(5):
        watch.update([_someone(0.2, 1), _someone(0.3, 2), _someone(0.4, 3, "animal")], i * 0.2)
    assert watch.inside() == {"pets": 1, "door": 3}


def test_feet_or_middle():
    floor = ((0.0, 0.7), (1.0, 0.7), (1.0, 1.0), (0.0, 1.0))
    someone = Box(0.4, 0.3, 0.6, 1.0)
    assert Zone("floor", floor).holds(someone)
    assert not Zone("floor", floor, at="middle").holds(someone)


def test_any_shape_and_its_mirror():
    hook = Zone("L", ((0.0, 0.0), (0.2, 0.0), (0.2, 0.8), (1.0, 0.8), (1.0, 1.0), (0.0, 1.0)))

    def at(x, y):
        return Box(x - 0.01, y - 0.1, x + 0.01, y)

    assert hook.holds(at(0.1, 0.3)) and hook.holds(at(0.8, 0.9)) and not hook.holds(at(0.8, 0.3))
    assert hook.mirrored().holds(at(0.9, 0.3)) and not hook.mirrored().holds(at(0.1, 0.3))


def test_a_restarted_source_does_not_begin_anew():
    watch = ZoneWatch([DOOR])
    for t in (100.0, 100.2, 100.4, 1.0, 1.2):
        events = watch.update([_someone(0.3)], t)
    assert events == [] and watch.inside() == {"door": 1}


def test_the_example_can_be_read():
    door, sofa = load_zones(Path("examples/zones.toml"))
    assert door.groups == ("person", "animal") and sofa.stay == 20 and sofa.at == "middle"


@pytest.mark.parametrize(("text", "message"), [
    ("", "at least one"),
    ("[", "not valid TOML"),
    ("[zone]\nname='a'", "two brackets"),
    ("[[zone]]\ncorners=[[0,0],[1,0],[1,1]]", "name must be"),
    ("[[zone]]\nname='<b>'\ncorners=[[0,0],[1,0],[1,1]]", "name must be"),
    ("[[zone]]\nname='a'\ncorners=[[0,0],[1,0]]", "3 to"),
    ("[[zone]]\nname='a'\ncorners=[[0,0],[100,0],[1,1]]", "shares of the picture"),
    ("[[zone]]\nname='a'\ncorners=[[0,0],[nan,0],[1,1]]", "shares of the picture"),
    ("[[zone]]\nname='a'\ncorners=[[0,0],[1,0],[1,1]]\nwatch=['robot']", "watch must list"),
    ("[[zone]]\nname='a'\ncorners=[[0,0],[1,0],[1,1]]\nstay=0", "above 0"),
    ("[[zone]]\nname='a'\ncorners=[[0,0],[1,0],[1,1]]\nat='head'", "feet or middle"),
    ("[[zone]]\nname='a'\ncolour='red'", "colour"),
    ("[[zone]]\nname='a'\ncorners=[[0,0],[1,0],[1,1]]\n" * 2, "same name"),
])
def test_mistakes_in_the_file_are_named(tmp_path, text, message):
    file = tmp_path / "zones.toml"
    file.write_text(text, encoding="utf-8")
    with pytest.raises(TomlError, match=message):
        load_zones(file)


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(TomlError, match="cannot read"):
        load_zones(tmp_path / "none.toml")
