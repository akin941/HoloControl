"""Places in the picture that are watched: who comes in, who goes out, who stays long.

"Who" is a person, an animal or a vehicle with a number, as everywhere here: never which
person. It tells; it calls nobody and drives nothing. A camera overlooks things, so a quiet
place is no proof that nobody is there.

Pure: fed with what ``environment.EnvironmentTracker`` found, time passed in.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from holocontrol import config
from holocontrol.environment import ANIMAL, PERSON, VEHICLE, Box, EnvironmentObject
from holocontrol.toml_checks import TomlError, number, reject_unknown, table

INTO = "into"
OUT_OF = "out of"
STAYS = "stays"

FEET, MIDDLE = "feet", "middle"
_GROUPS = (PERSON, ANIMAL, VEHICLE)
_MOST_ZONES = 20
_MOST_CORNERS = 50


@dataclass(frozen=True)
class Zone:
    name: str
    corners: tuple[tuple[float, float], ...]
    """Shares of the picture, 0 to 1, from its top left."""
    groups: tuple[str, ...] = _GROUPS
    stay: float | None = None
    """Seconds after which it is said that somebody is still there."""
    at: str = FEET
    """Which point of an object has to be inside: where it stands, or its middle."""

    def mirrored(self) -> Zone:
        return replace(self, corners=tuple((1.0 - x, y) for x, y in self.corners))

    def holds(self, box: Box) -> bool:
        x = (box.x0 + box.x1) / 2.0
        y = box.y1 if self.at == FEET else (box.y0 + box.y1) / 2.0
        # Feet at the lower edge of the picture are at the edge of the zone there too.
        y = min(y, 1.0 - 1e-6)
        inside = False
        for (ax, ay), (bx, by) in zip(self.corners, (*self.corners[1:], self.corners[0]), strict=True):
            if (ay > y) != (by > y) and x < ax + (y - ay) / (by - ay) * (bx - ax):
                inside = not inside
        return inside


@dataclass(frozen=True)
class ZoneEvent:
    kind: str
    """``into``, ``out of`` or ``stays``."""
    zone: str
    id: int
    label: str
    t: float
    seconds: float
    """How long it had been there."""


@dataclass
class _Visit:
    label: str
    since: float
    """When it was first seen inside."""
    inside_at: float
    """When it was last seen inside."""
    looks: int = 1
    told: bool = False
    told_long: bool = False


@dataclass
class _Watched:
    zone: Zone
    visits: dict[int, _Visit] = field(default_factory=dict)


class ZoneWatch:
    """Feed it every snapshot, in order. Make a new one when perception was off: nobody
    was seen leaving."""

    def __init__(self, zones: Iterable[Zone]) -> None:
        self._watched = [_Watched(z) for z in zones]
        self._last_t: float | None = None

    def inside(self) -> dict[str, int]:
        """How many are in each place now."""
        return {w.zone.name: sum(v.told for v in w.visits.values()) for w in self._watched}

    def update(self, objects: Iterable[EnvironmentObject], t: float) -> list[ZoneEvent]:
        objects = tuple(objects)
        if self._last_t is not None and t < self._last_t:  # a restarted source
            shift = t - self._last_t
            for visit in (v for w in self._watched for v in w.visits.values()):
                visit.since += shift
                visit.inside_at += shift
        self._last_t = t
        events: list[ZoneEvent] = []
        for watched in self._watched:
            events += self._look(watched, objects, t)
        return events

    def _look(self, watched: _Watched, objects: tuple[EnvironmentObject, ...], t: float) -> list[ZoneEvent]:
        zone, visits, events = watched.zone, watched.visits, []
        here = {o.id: o for o in objects}
        for o in objects:
            if o.group not in zone.groups or not zone.holds(o.box):
                continue
            visit = visits.get(o.id)
            if visit is None:
                visits[o.id] = visit = _Visit(o.label, t, t)
            else:
                visit.looks += 1
            visit.label, visit.inside_at = o.label, t
            if not visit.told and visit.looks >= config.ZONE_LOOKS:
                visit.told = True
                events.append(ZoneEvent(INTO, zone.name, o.id, o.label, t, t - visit.since))
            if zone.stay is not None and visit.told and not visit.told_long and t - visit.since >= zone.stay:
                visit.told_long = True
                events.append(ZoneEvent(STAYS, zone.name, o.id, o.label, t, t - visit.since))
        for number_, visit in list(visits.items()):
            # On the line between in and out a box trembles; and what is gone from the
            # picture has been waited for already.
            if number_ in here and t - visit.inside_at <= config.ZONE_LEAVE_SECONDS:
                continue
            del visits[number_]
            if visit.told:
                events.append(ZoneEvent(
                    OUT_OF, zone.name, number_, visit.label, t, visit.inside_at - visit.since
                ))
        return events


def describe_zone_event(event: ZoneEvent) -> str:
    """One line for the log, the overlay and the page."""
    who = f"{event.label} #{event.id}"
    if event.kind == INTO:
        return f"{event.zone}: {who} came in"
    if event.kind == STAYS:
        return f"{event.zone}: {who} has been there for {event.seconds:.0f} s"
    return f"{event.zone}: {who} went out after {event.seconds:.0f} s"


def load_zones(path: Path) -> tuple[Zone, ...]:
    """See ``examples/zones.toml``."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TomlError(f"cannot read zones {path}: {exc.strerror}") from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise TomlError(f"{path} is not valid TOML: {exc}") from exc
    reject_unknown(data, ("zone",), str(path))
    raw = data.get("zone", [])
    if not isinstance(raw, list) or not raw:
        raise TomlError(f"{path}: needs at least one [[zone]], with two brackets")
    if len(raw) > _MOST_ZONES:
        raise TomlError(f"{path}: at most {_MOST_ZONES} zones")
    zones = tuple(_zone(table(b, f"{path}: zone {i}"), f"{path}: zone {i}") for i, b in enumerate(raw, 1))
    if len({z.name for z in zones}) != len(zones):
        raise TomlError(f"{path}: two zones have the same name")
    return zones


def _zone(raw: dict[str, Any], where: str) -> Zone:
    reject_unknown(raw, ("name", "corners", "watch", "stay", "at"), where)
    name = raw.get("name")
    # It is shown on the control page, too: nothing there may be taken for markup.
    if not isinstance(name, str) or not 0 < len(name.strip()) <= 40 or not name.isprintable() or set(name) & set("<>&"):
        raise TomlError(f"{where}: name must be 1 to 40 letters, without < > &")
    try:
        corners = tuple((float(x), float(y)) for x, y in raw.get("corners", []))
    except (TypeError, ValueError):
        raise TomlError(f"{where}: corners must be a list of [x, y] points") from None
    if not 3 <= len(corners) <= _MOST_CORNERS:
        raise TomlError(f"{where}: needs 3 to {_MOST_CORNERS} corners")
    if not all(0.0 <= v <= 1.0 for corner in corners for v in corner):
        raise TomlError(f"{where}: corners are shares of the picture, from 0 to 1")
    watch = raw.get("watch", list(_GROUPS))
    if not isinstance(watch, list) or not watch or any(g not in _GROUPS for g in watch):
        raise TomlError(f"{where}: watch must list one or more of {', '.join(_GROUPS)}")
    stay = number(raw, "stay", 0.0, where) if "stay" in raw else None
    if stay is not None and stay <= 0:
        raise TomlError(f"{where}: stay must be above 0 seconds")
    at = raw.get("at", FEET)
    if at not in (FEET, MIDDLE):
        raise TomlError(f"{where}: at must be feet or middle")
    return Zone(name.strip(), corners, tuple(watch), stay, at)
