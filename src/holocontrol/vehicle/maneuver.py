"""Gets a vehicle out of where it cannot simply drive on: back, turn, forth again.

Asked for only when it has stood still for a while with somewhere to go. Searches over
places AND headings, with movements the vehicle can really make, a little in every control
step. Like the planner it is not trusted with safety: every command still goes through the
governor, which looks backwards just as it looks ahead.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np

from holocontrol import config
from holocontrol.vehicle.beings import Being
from holocontrol.vehicle.commands import STOP, DriveCommand, Odometry, VehicleProfile, body_outline
from holocontrol.vehicle.grid import CELL, LocalGrid

FORWARD, BACK, TURN = 1, -1, 0
_START = 9  # no gear yet

_HEADINGS = 36
_ANGLE = 2.0 * math.pi / _HEADINGS
_FIELD = 2  # cells of the field of distances are this many grid cells wide

# What a place costs, by what the outline would touch there: nothing, the unseen, almost
# something. The governor drives slowly or not at all in the last two.
_PRICE = (1.0, 1.5, 2.0)
_BLOCKED = 3
_BACK_PRICE = 1.4
_WORTH_METRES = 0.5  # nearer to the goal, for a way that does not lead all the way out
_TURNED = 0.08  # radians
_REACHED = 0.06  # metres
_GUESS = 1.3
"""Above 1: finds a way sooner, not always the shortest one."""


@dataclass(frozen=True)
class Leg:
    """A part of the way without a change of direction."""

    gear: int
    poses: tuple[tuple[float, float, float], ...]
    """x, y, yaw in the vehicle's own count, close together."""


class Search:
    """One search. Takes a picture of the grid, then thinks in portions."""

    def __init__(
        self, profile: VehicleProfile, grid: LocalGrid, now: Odometry, t: float,
        goal: tuple[float, float], beings: Sequence[Being] = (),
        refused: Collection[tuple[int, int]] = (), avoid: Collection[tuple[float, float, float]] = (),
    ) -> None:
        """``refused``: ways to begin (``Maneuver.first``) that were not allowed just now.
        ``avoid``: x, y and reach of places where it failed several times."""
        self.legs: list[Leg] = []
        self.done = False
        self._refused = frozenset(refused)
        foot = profile.footprint
        self._corner = (int(grid.corner[0]), int(grid.corner[1]))
        self._size = grid.cells
        self._yaw = now.yaw
        # Two outlines, as the governor has them. What is within the margin already must
        # not be touched; what is not yet must stay outside of it.
        self._body = np.array(body_outline(foot, CELL / 2.0, CELL * 0.9))
        self._wide = np.array(body_outline(foot, profile.margin, CELL * 0.9))
        self._step = max(2.0 * CELL, 1.1 * profile.min_turn_radius * _ANGLE)
        self._same = self._step / 2.0
        self._turns_on_the_spot = profile.min_turn_radius == 0.0
        self._radius = profile.radius
        self._change = foot.length / 2.0
        self._levels(grid, now, t, beings, profile)
        self._field = self._distances(grid, goal, foot.width / 2.0, avoid)
        if avoid and math.isinf(self._to_go(now.x, now.y)):
            self._field = self._distances(grid, goal, foot.width / 2.0)  # there is no other way
        self._goal = goal
        self._near_goal = max(0.3, foot.length / 4.0)
        self._tables: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._enough = self._to_go(now.x, now.y) - max(1.5, 2.0 * foot.length)
        start = (now.x, now.y, 0)
        self._came: dict[tuple[int, int, int], tuple[tuple[int, int, int], int, int, tuple[float, float, int]]] = {}
        self._best = {self._key(*start): 0.0}
        self._closed: set[tuple[int, int, int]] = set()
        self._queue: list[tuple[float, int, float, float, float, int, int]] = []
        self._count = 0
        self._first = start
        rest = self._to_go(now.x, now.y)
        self._least = rest - _WORTH_METRES
        self._furthest: tuple[int, int, int] | None = None
        if math.isfinite(rest):
            self._queue.append((rest, 0, 0.0, *start, _START))
        else:
            self.done = True

    # -- what is in the way ----------------------------------------------------

    def _levels(
        self, grid: LocalGrid, now: Odometry, t: float, beings: Sequence[Being], profile: VehicleProfile
    ) -> None:
        n = grid.cells
        axis_x = (np.arange(n) + self._corner[0] + 0.5) * CELL
        axis_y = (np.arange(n) + self._corner[1] + 0.5) * CELL
        dx, dy = axis_x[:, None] - now.x, axis_y[None, :] - now.y
        c, s = math.cos(now.yaw), math.sin(now.yaw)
        off = profile.footprint.distance(c * dx + s * dy, c * dy - s * dx)
        unseen = (t - grid.free_at > config.VEHICLE_FREE_VALID_SECONDS) & (off > CELL)
        level = np.where(unseen, 1, 0).astype(np.uint8)
        level[_wider(grid.occupied)] = 2
        body, wide = level.copy(), level
        body[grid.occupied] = _BLOCKED
        wide[grid.occupied & (off > profile.margin + 1.5 * CELL)] = _BLOCKED
        self._foot = profile.footprint
        far = 12.0 + profile.radius
        self._beings = np.array(
            [(b.x, b.y, b.reach) for b in beings if math.dist((b.x, b.y), (now.x, now.y)) < far]
        ).reshape(-1, 3)
        # Beyond the grid nothing is known.
        self._flat = [np.pad(a, ((0, 1), (0, 1)), constant_values=_BLOCKED).ravel() for a in (body, wide)]

    def _distances(
        self, grid: LocalGrid, goal: tuple[float, float], half: float,
        avoid: Collection[tuple[float, float, float]] = (),
    ) -> np.ndarray:
        """Metres to the goal from every place, round what is in the way."""
        n = grid.cells // _FIELD
        cell = CELL * _FIELD
        walls = grid.occupied[: n * _FIELD, : n * _FIELD].reshape(n, _FIELD, n, _FIELD).any(axis=(1, 3))
        reach = max(0, math.floor((half - cell / 2.0) / cell))
        for _ in range(reach):
            walls = _wider(walls)
        middle = [(np.arange(n) + 0.5) * cell + c * CELL for c in self._corner]
        for x, y, radius in avoid:
            walls |= np.hypot(middle[0][:, None] - x, middle[1][None, :] - y) <= radius
        far = np.full((n + 2, n + 2), np.inf)
        at = [min(n - 1, max(0, (math.floor(v / CELL) - c) // _FIELD)) for v, c in zip(goal, self._corner, strict=True)]
        if walls[at[0], at[1]]:
            free = np.argwhere(~walls)
            if not len(free):
                return far
            at = list(free[((free - np.array(at)) ** 2).sum(axis=1).argmin()])
        far[at[0] + 1, at[1] + 1] = 0.0
        steps = [(i, j, cell * math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        # Only around what changed last can anything change next.
        low, high = np.array(at) + 1, np.array(at) + 2
        for _ in range(4 * n):
            (a, b), (c, d) = np.maximum(low - 1, 1), np.minimum(high + 1, n + 1)
            nearest = np.minimum.reduce([far[a + i : c + i, b + j : d + j] + far_by for i, j, far_by in steps])
            nearest[walls[a - 1 : c - 1, b - 1 : d - 1]] = np.inf
            inner = far[a:c, b:d]
            nearer = nearest < inner - 1e-9
            if not nearer.any():
                break
            inner[nearer] = nearest[nearer]
            rows, columns = np.flatnonzero(nearer.any(axis=1)), np.flatnonzero(nearer.any(axis=0))
            low = np.array([a + rows[0], b + columns[0]])
            high = np.array([a + rows[-1] + 1, b + columns[-1] + 1])
        return far

    def _to_go(self, x: float, y: float) -> float:
        i = (math.floor(x / CELL) - self._corner[0]) // _FIELD + 1
        j = (math.floor(y / CELL) - self._corner[1]) // _FIELD + 1
        if not (0 < i < len(self._field) - 1 and 0 < j < len(self._field) - 1):
            return math.inf
        here = float(self._field[i, j])
        if math.isinf(here):  # beside a wall: the nearest open place counts
            here = float(self._field[i - 1 : i + 2, j - 1 : j + 2].min()) + CELL * _FIELD
        return here

    # -- movements -------------------------------------------------------------

    def _movement(self, heading: int, gear: int, bend: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Places on the way (x, y, yaw from the start of it) and both outlines there."""
        known = self._tables.get((heading, gear, bend))
        if known is not None:
            return known
        yaw = self._yaw + heading * _ANGLE
        length = self._radius * _ANGLE if gear == TURN else self._step
        parts = max(2, math.ceil(length / CELL))
        share = np.arange(1, parts + 1) / parts
        swing = bend * _ANGLE * share
        if gear == TURN:
            x = y = np.zeros(parts)
        elif bend == 0:
            x, y = gear * self._step * share * math.cos(yaw), gear * self._step * share * math.sin(yaw)
        else:
            curve = bend * gear * _ANGLE / self._step  # radians per metre forwards
            x = (np.sin(yaw + swing) - math.sin(yaw)) / curve
            y = (math.cos(yaw) - np.cos(yaw + swing)) / curve
        poses = np.stack([x, y, yaw + swing], axis=1)
        c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
        outlines = [
            np.stack([(x[:, None] + c * o[:, 0] - s * o[:, 1]).ravel(), (y[:, None] + s * o[:, 0] + c * o[:, 1]).ravel()])
            for o in (self._body, self._wide)
        ]
        self._tables[heading, gear, bend] = known = (poses, outlines[0], outlines[1])
        return known

    def _touches(self, x: float, y: float, outlines: Sequence[np.ndarray]) -> int:
        worst, n = 0, self._size
        for points, flat in zip(outlines, self._flat, strict=True):
            i = np.floor((points[0] + x) / CELL).astype(np.int64) - self._corner[0]
            j = np.floor((points[1] + y) / CELL).astype(np.int64) - self._corner[1]
            # Outside, the border row is looked at, and that is blocked.
            inside = (i >= 0) & (i < n) & (j >= 0) & (j < n)
            worst = max(worst, int(flat[np.where(inside, i * (n + 1) + j, n)].max()))
            if worst == _BLOCKED:
                break
        return worst

    def _too_near(self, x: float, y: float, yaw: float, poses: np.ndarray) -> bool:
        """The governor's rule for people and animals, at low speed: keep the distance, or
        at least do not come any nearer than at the start of the movement."""
        if not len(self._beings):
            return False
        way = np.vstack([(x, y, yaw), poses + np.array([x, y, 0.0])])
        dx = self._beings[:, None, 0] - way[None, :, 0]
        dy = self._beings[:, None, 1] - way[None, :, 1]
        c, s = np.cos(way[:, 2]), np.sin(way[:, 2])
        gap = self._foot.distance(c * dx + s * dy, c * dy - s * dx) - self._beings[:, None, 2]
        keep = config.BEING_KEEP_METRES + CELL
        return bool(((gap < keep) & (gap < gap[:, :1] - 1e-6)).any())

    # -- searching -------------------------------------------------------------

    def _key(self, x: float, y: float, heading: int) -> tuple[int, int, int]:
        return round(x / self._same), round(y / self._same), heading

    def work(self, places: int) -> None:
        """Look at up to this many more. ``done`` tells when it is over; ``legs`` is
        then the way, or empty."""
        moves = [(gear, bend) for gear in (FORWARD, BACK) for bend in (-1, 0, 1)]
        if self._turns_on_the_spot:
            moves = [(FORWARD, 0), (BACK, 0), (TURN, 1), (TURN, -1)]
        for _ in range(places):
            if not self._queue or len(self._closed) > config.VEHICLE_MANEUVER_PLACES:
                # Out of time, not out of ways: as far as it got, things look different.
                if self._queue and self._furthest is not None:
                    self.legs = self._way(self._furthest)
                self.done = True
                return
            _, _, cost, x, y, heading, gear = heapq.heappop(self._queue)
            key = self._key(x, y, heading)
            if key in self._closed:
                continue
            self._closed.add(key)
            if gear != BACK and (left := self._to_go(x, y)) < self._least - self._step:
                self._least, self._furthest = left, key
            if gear != BACK and self._good_enough(x, y, heading):
                self.legs, self.done = self._way(key), True
                return
            for next_gear, bend in moves:
                if gear == _START and (next_gear, bend if next_gear == TURN else 0) in self._refused:
                    continue
                poses, body, wide = self._movement(heading, next_gear, bend)
                to = (x + float(poses[-1, 0]), y + float(poses[-1, 1]), (heading + bend) % _HEADINGS)
                there = self._key(*to)
                if there in self._closed:
                    continue
                rest = self._to_go(to[0], to[1])
                if math.isinf(rest):
                    continue
                level = self._touches(x, y, (body, wide))
                if level == _BLOCKED or self._too_near(x, y, self._yaw + heading * _ANGLE, poses):
                    continue
                length = self._radius * _ANGLE if next_gear == TURN else self._step
                price = cost + length * _PRICE[level] * (_BACK_PRICE if next_gear == BACK else 1.0)
                if next_gear != gear and gear != _START:
                    price += self._change
                if price >= self._best.get(there, math.inf):
                    continue
                self._best[there] = price
                self._came[there] = (key, next_gear, bend, (x, y, heading))
                self._count += 1
                heapq.heappush(self._queue, (price + _GUESS * rest, self._count, price, *to, next_gear))

    def _good_enough(self, x: float, y: float, heading: int) -> bool:
        """At the goal, or on the way there and headed along it."""
        if math.dist((x, y), self._goal) <= self._near_goal:
            return True
        if self._to_go(x, y) > self._enough:
            return False
        ahead = max(1.0, self._step)
        yaw = self._yaw + heading * _ANGLE
        rest = self._to_go(x, y)
        return rest - self._to_go(x + ahead * math.cos(yaw), y + ahead * math.sin(yaw)) > 0.8 * ahead

    def _way(self, key: tuple[int, int, int]) -> list[Leg]:
        moves = []
        while key in self._came:
            before, gear, bend, start = self._came[key]
            moves.append((gear, bend, start))
            key = before
        legs: list[Leg] = []
        for gear, bend, (x, y, heading) in reversed(moves):
            poses = tuple((x + float(a), y + float(b), float(c)) for a, b, c in self._movement(heading, gear, bend)[0])
            if legs and legs[-1].gear == gear:
                legs[-1] = Leg(gear, legs[-1].poses + poses)
            else:
                first = (x, y, self._yaw + heading * _ANGLE)
                legs.append(Leg(gear, (first, *poses)))
        # Headings are counted round and round; along a leg they must not jump.
        return [
            Leg(leg.gear, tuple(
                (x, y, float(yaw))
                for (x, y, _), yaw in zip(leg.poses, np.unwrap([p[2] for p in leg.poses]), strict=True)
            )) for leg in legs
        ]


class Maneuver:
    """Drives the legs, one after the other."""

    def __init__(self, profile: VehicleProfile, legs: Sequence[Leg], *, brisk: bool = False) -> None:
        """``brisk``: through open space, as fast as usual."""
        self._profile = profile
        self._most = profile.max_speed if brisk else min(
            config.VEHICLE_MANEUVER_SPEED, 0.6 * profile.max_speed
        )
        self._legs = list(legs)
        self.lost = False
        """It is no longer where the way is."""

    @property
    def over(self) -> bool:
        return not self._legs

    @property
    def first(self) -> tuple[int, int]:
        """What it is doing: the gear, and for a turn on the spot which way round."""
        leg = self._legs[0]
        turn = leg.poses[-1][2] - leg.poses[0][2] if leg.gear == TURN else 0.0
        return leg.gear, (turn > 0.0) - (turn < 0.0)

    @property
    def points(self) -> list[tuple[float, float]]:
        return [(x, y) for leg in self._legs for x, y, _ in leg.poses]

    def command(self, now: Odometry) -> DriveCommand:
        p = self._profile
        still = math.hypot(now.velocity.forward, now.velocity.left) < 0.02 and abs(now.velocity.turn) < 0.05
        while self._legs:
            leg = self._legs[0]
            x, y, yaw = leg.poses[-1]
            if leg.gear == TURN:
                rest = math.remainder(yaw - now.yaw, 2.0 * math.pi)
                # The way round that was looked at, not the shorter one.
                way = leg.poses[-1][2] - leg.poses[0][2]
                if abs(rest) > 0.5 * math.pi and rest * way < 0.0:
                    rest += math.copysign(2.0 * math.pi, way)
                if abs(rest) < _TURNED:
                    if not still:
                        return STOP
                    self._legs.pop(0)
                    continue
                speed = min(0.6 * p.max_turn, _to_stop_within(abs(rest), p.turn_accel, p.reaction))
                return DriveCommand(0.0, math.copysign(speed, rest))
            # What is left of this leg, along its last direction.
            left = leg.gear * (math.cos(yaw) * (x - now.x) + math.sin(yaw) * (y - now.y))
            gaps = [math.hypot(a - now.x, b - now.y) for a, b, _ in leg.poses]
            nearest = min(range(len(gaps)), key=gaps.__getitem__)
            self.lost = gaps[nearest] > max(3.0 * CELL, p.footprint.length / 6.0)
            if nearest >= len(gaps) - 3 and left < _REACHED:
                if not still:
                    return STOP
                self._legs.pop(0)
                continue
            return self._drive(leg, now, nearest, gaps, left)
        return STOP

    def _drive(
        self, leg: Leg, now: Odometry, nearest: int, gaps: list[float], left: float
    ) -> DriveCommand:
        p = self._profile
        ahead = max(0.35, p.footprint.length * 0.35)
        target = next((i for i in range(nearest, len(gaps)) if gaps[i] >= ahead), -1)
        x, y, yaw = leg.poses[target]
        if target == -1:  # beyond the end, straight on
            x += leg.gear * ahead * math.cos(yaw)
            y += leg.gear * ahead * math.sin(yaw)
        # Backwards it is a vehicle that faces the other way.
        facing = now.yaw + (math.pi if leg.gear == BACK else 0.0)
        off = math.remainder(math.atan2(y - now.y, x - now.x) - facing, 2.0 * math.pi)
        curve = 2.0 * math.sin(off) / max(0.2, math.hypot(x - now.x, y - now.y))
        if p.min_turn_radius > 0.0:
            curve = max(-1.0 / p.min_turn_radius, min(1.0 / p.min_turn_radius, curve))
        rest = max(left, sum(math.dist(a[:2], b[:2]) for a, b in zip(leg.poses[nearest:], leg.poses[nearest + 1 :], strict=False)))
        speed = min(
            self._most, _to_stop_within(max(_REACHED, rest), p.brake, p.reaction),
            p.max_turn / max(1e-6, abs(curve)),
        )
        return DriveCommand(leg.gear * speed, speed * curve)


def make_room(profile: VehicleProfile, grid: LocalGrid, now: Odometry) -> list[Leg]:
    """A few steps straight ahead or back, to where it can turn: half out of a door its tail
    is still between the posts. Empty if there is no more room there than here."""
    ix, iy = np.nonzero(grid.occupied)
    cells = (np.stack([ix, iy], axis=1) + grid.corner + 0.5) * CELL
    c, s = math.cos(now.yaw), math.sin(now.yaw)
    enough = profile.radius + profile.margin + 2.0 * CELL

    def room(gone: float) -> float:
        apart = np.hypot(cells[:, 0] - now.x - gone * c, cells[:, 1] - now.y - gone * s)
        return min(enough, float(apart.min(initial=np.inf)))

    outline = np.array(body_outline(profile.footprint, profile.margin, CELL * 0.9))
    best, legs = room(0.0) + CELL / 2.0, []
    for way in (FORWARD, BACK):
        for far in np.arange(1, 7) * CELL:
            x, y = now.x + way * far * c, now.y + way * far * s
            there, age = grid.look(
                x + c * outline[:, 0] - s * outline[:, 1], y + s * outline[:, 0] + c * outline[:, 1], now.t
            )
            if there.any() or (age > config.VEHICLE_FREE_VALID_SECONDS).mean() > 0.5:
                break
            if (now_room := room(way * far)) > best:
                best = now_room
                n = round(far / CELL) * 2
                legs = [Leg(way, tuple(
                    (now.x + (x - now.x) * k / n, now.y + (y - now.y) * k / n, now.yaw) for k in range(n + 1)
                ))]
    return legs


def _to_stop_within(rest: float, brake: float, reaction: float) -> float:
    """The speed from which it stands after ``rest``, though it obeys late and brakes a
    little worse than it says. Without that it swings to and fro around where it is to stop."""
    slow = 0.7 * brake
    return math.sqrt((slow * reaction) ** 2 + 2.0 * slow * rest) - slow * reaction


def _wider(cells: np.ndarray) -> np.ndarray:
    """With the eight around each."""
    padded = np.pad(cells, 1)
    n, m = cells.shape
    out = np.zeros_like(cells)
    for i in range(3):
        for j in range(3):
            out |= padded[i : i + n, j : j + m]
    return out
