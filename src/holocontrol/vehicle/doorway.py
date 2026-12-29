"""Lines up before a narrow passage and goes through it straight.

Following a way that bends towards a door, a vehicle comes to it at a slant, and a slanting
box is wider than a straight one. So: to a place right in front of it, turn, straight on.
Only for vehicles that turn on the spot. Only asks, like everything but the governor.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from holocontrol.vehicle.commands import Odometry, VehicleProfile
from holocontrol.vehicle.grid import CELL, LocalGrid
from holocontrol.vehicle.maneuver import BACK, FORWARD, TURN, Leg

# With this much to spare beside the margins, metres, there is no need for it.
_ROOMY = 0.5
# Between a corner and the passage while turning, beside the margin: also the way on which it
# comes back to the middle line if it is _ASIDE of it.
_BEFORE = 0.5
_SOON = 1.2
_ASIDE = 0.1  # metres off its middle line, and radians, that are good enough
_TURNED = 0.09
_POSE_STEP = 0.05
_LOOK_AHEAD = 2.0  # metres of the way that are searched, beside the vehicle's own length


@dataclass(frozen=True)
class Doorway:
    x: float
    y: float
    """Its middle."""
    yaw: float
    """The way through."""
    width: float

    def aside(self, x: float, y: float) -> float:
        return -math.sin(self.yaw) * (x - self.x) + math.cos(self.yaw) * (y - self.y)

    def beyond(self, x: float, y: float) -> float:
        """Metres past it; below 0: still before it."""
        return math.cos(self.yaw) * (x - self.x) + math.sin(self.yaw) * (y - self.y)


def _narrow(profile: VehicleProfile) -> float:
    return profile.footprint.width + 2.0 * profile.margin + _ROOMY


def _stand(profile: VehicleProfile) -> float:
    """How far before it the middle of the vehicle is while it lines up: the corners must
    not reach the wall as it turns."""
    return max(profile.radius, profile.footprint.length / 2.0) + profile.margin + _BEFORE


def near(profile: VehicleProfile) -> float:
    """From this far before it on, it is time to line up."""
    return _stand(profile) + _SOON


def find(
    path: Sequence[tuple[float, float]], grid: LocalGrid, profile: VehicleProfile, now: Odometry
) -> Doorway | None:
    """The first narrow passage on the way, if it is near."""
    narrow = _narrow(profile)
    ix, iy = np.nonzero(grid.occupied)
    cells = (np.stack([ix, iy], axis=1) + grid.corner + 0.5) * CELL
    far = _LOOK_AHEAD + profile.footprint.length + narrow
    cells = cells[np.abs(cells - (now.x, now.y)).max(axis=1) <= far]
    if len(cells) < 2:
        return None
    gone = 0.0
    for k in range(1, len(path)):
        gone += math.dist(path[k - 1], path[k])
        if gone > far - narrow:
            return None
        ahead, behind = path[min(k + 2, len(path) - 1)], path[max(0, k - 2)]
        way = math.atan2(ahead[1] - behind[1], ahead[0] - behind[0])
        found = _between(cells, path[k], way, narrow)
        if found is not None and found.beyond(now.x, now.y) < 0.0:
            # The way may come to it at a slant. From straight before it its edges are others.
            for _ in range(2):
                found = _between(cells, (found.x, found.y), found.yaw, narrow) or found
            return found
    return None


def _between(
    cells: np.ndarray, at: tuple[float, float], way: float, narrow: float
) -> Doorway | None:
    off = cells - at
    near = np.hypot(off[:, 0], off[:, 1]) <= narrow
    cells, off = cells[near], off[near]
    aside = -math.sin(way) * off[:, 0] + math.cos(way) * off[:, 1]
    along = np.abs(math.cos(way) * off[:, 0] + math.sin(way) * off[:, 1])
    left, right = cells[(aside > 0.0) & (along <= aside)], cells[(aside < 0.0) & (along <= -aside)]
    if not len(left) or not len(right):
        return None
    apart = np.hypot(*(left[:, None] - right[None, :]).transpose(2, 0, 1))
    least = float(apart.min())
    if least - CELL >= narrow:
        return None
    # All pairs that are about as near: the jambs of a wall that is thicker than a cell.
    i, j = np.nonzero(apart <= least + CELL / 2.0)
    a, b = left[np.unique(i)].mean(axis=0), right[np.unique(j)].mean(axis=0)
    middle, across = (a + b) / 2.0, a - b
    yaw = math.atan2(-across[0], across[1])  # to the right of the line from b to a
    return Doorway(float(middle[0]), float(middle[1]), yaw, least - CELL)


def look_again(door: Doorway, grid: LocalGrid, profile: VehicleProfile) -> Doorway:
    """The same one, from near: from afar only bits of its edges are seen."""
    ix, iy = np.nonzero(grid.occupied)
    cells = (np.stack([ix, iy], axis=1) + grid.corner + 0.5) * CELL
    return _between(cells, (door.x, door.y), door.yaw, _narrow(profile)) or door


def line_up(door: Doorway, profile: VehicleProfile, now: Odometry) -> list[Leg]:
    """To the place before it, and turned towards it; empty if it stands well already."""
    stand, yaw = _stand(profile), now.yaw
    if (
        abs(door.aside(now.x, now.y)) <= _ASIDE and -door.beyond(now.x, now.y) <= near(profile)
        and abs(math.remainder(door.yaw - yaw, 2.0 * math.pi)) <= _TURNED
    ):
        return []
    x, y = door.x - stand * math.cos(door.yaw), door.y - stand * math.sin(door.yaw)
    legs: list[Leg] = []
    if math.dist((now.x, now.y), (x, y)) > _ASIDE:
        off = math.remainder(math.atan2(y - now.y, x - now.x) - yaw, 2.0 * math.pi)
        # Backwards if that is less of a turn.
        back = abs(off) > math.pi / 2.0
        if back:
            off = math.remainder(off + math.pi, 2.0 * math.pi)
        if abs(off) > _TURNED:
            legs.append(_turn(now.x, now.y, yaw, off))
            yaw += off
        legs.append(_line(now.x, now.y, x, y, yaw, BACK if back else FORWARD))
    off = math.remainder(door.yaw - yaw, 2.0 * math.pi)
    if abs(off) > _TURNED or not legs:
        legs.append(_turn(x, y, yaw, off))
    return legs


def straight_through(door: Doorway, profile: VehicleProfile, now: Odometry) -> list[Leg]:
    beyond = profile.footprint.length / 2.0 + profile.margin + 0.15
    start = max(0.0, -door.beyond(now.x, now.y))  # along its middle line, from beside the vehicle
    c, s = math.cos(door.yaw), math.sin(door.yaw)
    return [_line(
        door.x - start * c, door.y - start * s, door.x + beyond * c, door.y + beyond * s, door.yaw, FORWARD
    )]


def _turn(x: float, y: float, yaw: float, by: float) -> Leg:
    n = max(2, math.ceil(abs(by) / 0.05))
    return Leg(TURN, tuple((x, y, yaw + by * i / n) for i in range(n + 1)))


def _line(x: float, y: float, to_x: float, to_y: float, yaw: float, gear: int) -> Leg:
    n = max(2, math.ceil(math.dist((x, y), (to_x, to_y)) / _POSE_STEP))
    return Leg(gear, tuple((x + (to_x - x) * i / n, y + (to_y - y) * i / n, yaw) for i in range(n + 1)))
