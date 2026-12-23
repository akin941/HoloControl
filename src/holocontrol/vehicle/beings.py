"""Remembers where people and animals were seen, so that the governor minds them.

A detector says so, and detectors err both ways. Therefore this may only add
caution: docs/superpowers/specs/2026-12-22-mindful-driving-design.md.

Pure: sightings and positions in, places out. It knows that there is a person,
never who.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Real

import numpy as np

from holocontrol import config
from holocontrol.environment import ANIMAL, PERSON, EnvironmentObject
from holocontrol.spatial.frames import CameraView, Mount
from holocontrol.spatial.obstacles import Footprint
from holocontrol.vehicle.commands import Odometry

KINDS = (PERSON, ANIMAL)

_MOST = 50

# How much of one is taken to be in the box, metres of height, if its distance is
# not known: someone lying down or behind a sofa, a cat. Too small means too near,
# which is safe: without a distance whoever is recognized counts as close by.
_HEIGHTS = {PERSON: 0.3, ANIMAL: 0.15}
# A box cut off by the picture's edge says nothing about height.
_CUT_OFF_METRES = 0.5
_EDGE = 0.02
# Taller than this and so many times taller than wide is nobody who sits or lies: even
# lying away from the camera they look less than 1 m tall from 2 m on.
_UPRIGHT_METRES = 1.2
_UPRIGHT_SHAPE = 2.0
# A camera lower than this may look up at someone lying there.
_UPRIGHT_FROM_METRES = 0.5


@dataclass(frozen=True)
class Sighting:
    """One person or animal, in the vehicle's frame (x forward, y left)."""

    t: float
    kind: str
    x: float
    y: float
    doubt: float = 0.0
    """Metres it may be nearer than that."""
    radius: float = config.BEING_RADIUS_METRES
    """Half its width, metres."""
    detector: str = ""
    """Whose picture it was in. Two in one picture are two; the same place in the
    pictures of two cameras is one."""
    eye: tuple[float, float] | None = None
    """Where that camera sits. From there the direction is known well, the distance not."""
    upright: bool = False
    """Surely stands or walks, and does not lie or sit: a scan at the height of legs
    cannot overlook them."""


@dataclass(frozen=True)
class Being:
    """The same, where the vehicle counts itself to be."""

    kind: str
    x: float
    y: float
    reach: float
    """Metres around that place it may take up: half its width, and the doubt."""
    seen_at: float
    detector: str = ""
    apart: bool = False
    """Was in one picture together with another one: surely two."""
    eye: tuple[float, float] | None = None
    """Where the camera was, if a scan may be used to find out where they are."""
    before: tuple[Being, ...] = field(default=(), compare=False)
    """The sightings this one took the place of, and those they had taken the place of,
    newest first. They may have been of somebody else, or this one of nobody."""
    direct: int = field(default=0, compare=False)
    """How many of ``before``, from the first, it replaced itself."""


class Beings:
    def __init__(self, footprint: Footprint | None = None) -> None:
        """``footprint``: who is nearest is asked from the vehicle's outline, which
        for a long one is not the same as from its middle."""
        self._ahead = footprint.length / 2.0 if footprint else 0.0
        self._aside = footprint.width / 2.0 if footprint else 0.0
        self._seen: list[Being] = []

    def _far(self, x: float, y: float) -> float:
        """Metres from the outline to a place in the vehicle's frame."""
        return math.hypot(max(0.0, abs(x) - self._ahead), max(0.0, abs(y) - self._aside))

    def see(self, sightings: Iterable[Sighting], at: Odometry) -> None:
        """``at``: where the vehicle was when the picture was taken."""
        c, s = math.cos(at.yaw), math.sin(at.yaw)
        usable = sorted(filter(usable_sighting, sightings), key=lambda o: self._far(o.x, o.y))
        for one in usable[:_MOST]:  # the nearest: there is no time for a flood
            self._take(Being(
                one.kind, at.x + c * one.x - s * one.y, at.y + s * one.x + c * one.y,
                min(max(config.BEING_RADIUS_METRES, one.radius), config.BEING_MAX_RADIUS_METRES)
                + min(max(0.0, one.doubt), config.BEING_MAX_DOUBT_METRES),
                one.t, one.detector,
                eye=(
                    at.x + c * one.eye[0] - s * one.eye[1], at.y + s * one.eye[0] + c * one.eye[1]
                ) if one.eye and one.upright and one.kind == PERSON else None,
            ), at)

    def _take(self, new: Being, at: Odometry) -> None:
        """Decide whom ``new`` is. Taking two people for one could let the vehicle be
        too fast near the other; taking one for two only makes it slower."""
        c, s = math.cos(at.yaw), math.sin(at.yaw)

        def far(one: Being) -> float:
            dx, dy = one.x - at.x, one.y - at.y
            return self._far(c * dx + s * dy, -s * dx + c * dy)

        seen = [b for b in self._seen if new.seen_at - b.seen_at <= config.BEING_MEMORY_SECONDS]
        # In the pictures of two cameras at the same moment: once, where it is nearer.
        twins = [b for b in seen if b.detector != new.detector and _at_once(b, new)]
        if any(far(b) - b.reach <= far(new) - new.reach for b in twins):
            return
        seen = [b for b in seen if b not in twins]
        # The same one again: the nearest of the older ones that could have come here.
        # But nobody takes the place of someone nearer than wrong distances explain,
        # and nobody that of someone nearer in another camera's picture.
        old = min(
            (
                b for b in seen
                if _same(b, new) and far(new) <= far(b) + (1.0 if b.detector == new.detector else 0.0)
            ),
            key=lambda b: math.hypot(b.x - new.x, b.y - new.y), default=None,
        )
        # Two in one picture are two people, and stay so.
        mates = [
            b for b in seen
            if b.seen_at == new.seen_at and b.detector == new.detector and b.kind == new.kind
        ]
        kept: list[Being] = []
        direct: list[Being] = []
        earlier: list[Being] = []
        for b in seen:
            stale = new.seen_at - b.seen_at > config.BEING_BLINK_SECONDS and _same(b, new)
            if b is old or (stale and not b.apart):
                direct.append(replace(b, before=(), direct=0))
                earlier += b.before
                continue  # an older, less exact sighting of the same one
            kept.append(replace(b, apart=True) if b in mates else b)
        apart = bool(mates) or (old is not None and old.apart)
        earlier = [b for b in earlier if new.seen_at - b.seen_at <= config.BEING_MEMORY_SECONDS]
        earlier.sort(key=lambda b: -b.seen_at)
        self._seen = [*kept, replace(
            new, apart=apart, before=(*direct, *earlier)[:_MOST], direct=len(direct)
        )]
        if len(self._seen) > _MOST:
            self._seen.remove(max(self._seen, key=far))

    def around(self, t: float) -> list[Being]:
        return [b for b in self._seen if 0.0 <= t - b.seen_at <= config.BEING_MEMORY_SECONDS]


def usable_sighting(one: object) -> bool:
    """Whatever a detector's adapter hands over must not stop the vehicle."""
    if not isinstance(one, Sighting) or one.kind not in KINDS:
        return False
    try:
        values = (one.t, one.x, one.y, one.doubt, one.radius, *(one.eye or ()))
        fine = all(isinstance(v, Real) and math.isfinite(v) for v in values)
        return fine and (one.eye is None or len(one.eye) == 2)
    except (OverflowError, TypeError):
        return False


def _could_be(old: Being, new: Being) -> bool:
    """Whether someone could have walked from the one place to the other."""
    could = config.BEING_WALKING_SPEED * (new.seen_at - old.seen_at) + max(old.reach, new.reach)
    return old.kind == new.kind and math.hypot(old.x - new.x, old.y - new.y) <= could


def _same(old: Being, new: Being) -> bool:
    return old.seen_at < new.seen_at and _could_be(old, new)


def _at_once(old: Being, new: Being) -> bool:
    since = new.seen_at - old.seen_at
    return 0.0 <= since < config.BEING_SAME_MOMENT_SECONDS and _could_be(old, new)


def gaps(
    beings: Sequence[Being], outline_distance: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x: np.ndarray, y: np.ndarray, yaw: np.ndarray,
) -> np.ndarray:
    """(beings, places) metres between the vehicle's outline at places ``x, y, yaw``
    and each being, taken to be as near as its doubt allows."""
    bx = np.array([b.x for b in beings])[:, None] - x[None, :]
    by = np.array([b.y for b in beings])[:, None] - y[None, :]
    c, s = np.cos(yaw)[None, :], np.sin(yaw)[None, :]
    body = np.array([b.reach for b in beings])[:, None]
    return np.asarray(outline_distance(c * bx + s * by, -s * bx + c * by) - body)


def sightings_from_picture(
    objects: Iterable[EnvironmentObject], distances: Mapping[int, float], t: float,
    view: CameraView, mount: Mount, aspect: float = 0.75,
) -> list[Sighting]:
    """``distances``: metres from the camera by object number, where known, as
    ``SpatialRuntime.distance_of`` gives them.
    ``aspect``: image height over width.

    Someone counts as upright only if all of them is in the picture, clearly taller than
    wide and as tall as a grown person's shoulders, and reaches up to the height of the
    camera: whoever lies on the ground is below that, however wrong the distance is."""
    found = []
    for one in objects:
        if one.group not in KINDS:
            continue
        left, right = float(view.across(one.box.x0)), float(view.across(one.box.x1))
        middle = (left + right) / 2.0
        metres, doubt_share = distances.get(one.id), config.SPATIAL_CAMERA_ERROR
        if metres is not None and math.isfinite(metres) and metres > 0.0:
            ahead = metres / math.hypot(1.0, middle)
        else:
            tall = max(1e-3, one.box.y1 - one.box.y0) * aspect
            ahead = _HEIGHTS[one.group] / (2.0 * tall * math.tan(math.radians(view.hfov_deg) / 2.0))
            if one.box.y0 <= _EDGE or one.box.y1 >= 1.0 - _EDGE:
                ahead = min(ahead, _CUT_OFF_METRES)
            doubt_share = 0.0  # taken near already
        widened = 2.0 * math.tan(math.radians(view.hfov_deg) / 2.0)
        height = (one.box.y1 - one.box.y0) * aspect * widened * ahead
        whole = one.box.y0 > _EDGE and one.box.y1 < 1.0 - _EDGE
        top = math.degrees(math.atan((0.5 - one.box.y0) * aspect * widened)) + mount.pitch_deg
        upright = (
            doubt_share > 0.0 and whole
            and mount.z >= _UPRIGHT_FROM_METRES and abs(mount.roll_deg) <= 2.0 and top >= 0.0
            and height >= max(_UPRIGHT_METRES, _UPRIGHT_SHAPE * (right - left) * ahead)
        )
        place = mount.to_vehicle(np.array([[ahead, -middle * ahead, 0.0]]))[0]
        found.append(
            Sighting(
                t, one.group, float(place[0]), float(place[1]), doubt_share * ahead,
                (right - left) * ahead / 2.0, eye=(mount.x, mount.y), upright=upright,
            )
        )
    return found
