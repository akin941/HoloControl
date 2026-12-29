"""Finds a way to a point and turns it into commands.

Not trusted with safety: whatever it asks for still goes through the governor.
It plans on a coarser copy of the grid, treating unseen places as passable but
costly, so that it explores without preferring to. Every vehicle, a drone too,
is turned to face its way, because that is where most sensors look.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence

import numpy as np

from holocontrol import config
from holocontrol.vehicle import doorway
from holocontrol.vehicle.beings import Being
from holocontrol.vehicle.commands import STOP, DriveCommand, Odometry, VehicleProfile
from holocontrol.vehicle.failures import Failures
from holocontrol.vehicle.grid import CELL, LocalGrid
from holocontrol.vehicle.maneuver import TURN, Maneuver, Search, make_room

# Further ahead than this nobody goes on in a straight line.
_FORESIGHT_SECONDS = 10.0

_COARSE = 2  # planning cells are this many grid cells wide
_STEP = CELL * _COARSE
_UNSEEN_COST = 1.0
_NEAR_COST = 3.0
_TIGHT_COST = 6.0
_DOUBT_COST = 8.0  # in directions where a sensor keeps failing: it will be held up
_TOO_NEAR_COST = 15.0  # where the governor would stop for a person or an animal
_SLOW_COST = 4.0  # around that, falling to nothing over _BERTH_METRES
_BERTH_METRES = 1.5
_SWITCH_COST = 1.0
_REMEMBERED_COST = 100.0  # a wall seen before: any way round it is better
_WALKED_ON_SECONDS = 3.0
_REFUSED_SECONDS = 20.0
_FAILED_COST = 60.0
_MOST_ROUNDS = 3
_PLAN_SECONDS = 0.5
_AHEAD_SECONDS = 0.15
_MEET_COST = 10.0  # where something will be when the vehicle gets there


class Planner:
    def __init__(self, profile: VehicleProfile, goal: tuple[float, float]) -> None:
        self._profile = profile
        self.goal = goal
        self.by_way_of: list[tuple[float, float]] = []
        """The first part of the way to a goal out of the grid's sight, if one is known."""
        self.remembered: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
        """Whether a wall is remembered at places (x, y) of which the grid may know nothing
        any more."""
        self._near = max(0.3, profile.footprint.length / 4.0)
        self.path: list[tuple[float, float]] = []
        """World points from the vehicle to the goal; empty when there is no way."""
        self._planned_at = -math.inf
        self._turning = 0
        self._still_since: float | None = None
        self._search: Search | None = None
        self._maneuver: Maneuver | None = None
        self._again_at = -math.inf
        self._refused: dict[tuple[int, int], float] = {}
        """What the governor did not allow, and when: something else is tried next."""
        self._helped_at = -math.inf
        self.failures = Failures(profile)
        self._door: doorway.Doorway | None = None
        self._door_rounds = 0
        """How often it has moved to stand better before it."""
        self._door_tried: tuple[doorway.Doorway, float] | None = None
        self._stuck_since: float | None = None
        """Not even turning, unlike ``_still_since``."""

    def arrived(self, now: Odometry) -> bool:
        return math.hypot(self.goal[0] - now.x, self.goal[1] - now.y) <= self._near

    def command(
        self, grid: LocalGrid, now: Odometry, t: float, beings: Sequence[Being] = ()
    ) -> DriveCommand:
        if self.arrived(now):
            self._search = self._maneuver = None
            self._still_since = self._stuck_since = None  # it stands because it is there
            return STOP
        moving = math.hypot(now.velocity.forward, now.velocity.left) > 0.02
        if moving or self._still_since is None or t < self._still_since:
            self._still_since = t
        if moving or abs(now.velocity.turn) > 0.05 or self._stuck_since is None or t < self._stuck_since:
            self._stuck_since = t
        way_out = self._way_out(grid, now, t, beings)
        if way_out is not None:
            return way_out
        if not 0.0 <= t - self._planned_at < _PLAN_SECONDS:
            self._plan_anew(grid, now, t, beings)
        if self._door is not None:
            if self._door_rounds and (moving or abs(now.velocity.turn) > 0.05):
                return STOP  # stand to look, before it goes in
            self._door = door = doorway.look_again(self._door, grid, self._profile)
            legs = doorway.line_up(door, self._profile, now) if self._door_rounds < _MOST_ROUNDS else []
            self._door_rounds += 1
            lining_up = bool(legs)
            if not lining_up:
                legs = doorway.straight_through(door, self._profile, now)
                self._door, self._door_tried = None, (door, t)
            self._maneuver, self._stuck_since = Maneuver(self._profile, legs, brisk=lining_up), t
            return self._maneuver.command(now)
        # Asked to go and not allowed to: face the way first, where possible.
        return self._follow(now, held_up=self._is_held_up(t)) if self.path else STOP

    def _plan_anew(
        self, grid: LocalGrid, now: Odometry, t: float, beings: Sequence[Being]
    ) -> None:
        self._planned_at = t
        self.path = self._plan(grid, now, t, beings)
        if self._door is None:
            self._door, self._door_rounds = self._door_ahead(grid, now, t), 0

    def think_ahead(
        self, grid: LocalGrid, now: Odometry, t: float, beings: Sequence[Being] = ()
    ) -> None:
        """Do now what ``command`` would have to do soon. For steps that have little else to
        do: together with a new scan it would take too long. May be left out."""
        self._helped_at = t
        if self._search is not None:
            self._search.work(config.VEHICLE_MANEUVER_PLACES_A_STEP)
        elif (
            self._maneuver is None and not self.arrived(now)
            and t - self._planned_at >= _PLAN_SECONDS - _AHEAD_SECONDS
        ):
            self._plan_anew(grid, now, t, beings)

    def _door_ahead(self, grid: LocalGrid, now: Odometry, t: float) -> doorway.Doorway | None:
        """The narrow passage it is stuck at. Most are gone through without this, and
        faster: it was tried to line up before every one."""
        if self._profile.min_turn_radius > 0.0 or not self.path or not self._is_held_up(t):
            return None
        found = doorway.find(self.path, grid, self._profile, now)
        if found is None or -found.beyond(now.x, now.y) > doorway.near(self._profile):
            return None
        if self._door_tried is not None:
            before, at = self._door_tried
            if 0.0 <= t - at < _REFUSED_SECONDS and math.dist((before.x, before.y), (found.x, found.y)) < 0.5:
                return None
        return found

    def _is_held_up(self, t: float) -> bool:
        return self._still_since is not None and t - self._still_since > 1.5

    # -- when there is no way ahead ----------------------------------------

    @property
    def maneuvering(self) -> bool:
        return self._maneuver is not None

    @property
    def searching(self) -> bool:
        return self._search is not None

    def _way_out(
        self, grid: LocalGrid, now: Odometry, t: float, beings: Sequence[Being]
    ) -> DriveCommand | None:
        """Back, turn, forth again; ``None`` while the usual way of driving will do."""
        stood = t - (self._stuck_since if self._stuck_since is not None else t)
        if self._maneuver is not None:
            wish = self._maneuver.command(now)
            if not (self._maneuver.over or self._maneuver.lost) and stood < config.VEHICLE_MANEUVER_AGAIN_SECONDS:
                self.path = self._maneuver.points
                return wish
            # Done, off the way, or not allowed to go on.
            if self._maneuver.over:
                self._refused.clear()
            elif not self._maneuver.lost:
                self._refused[self._maneuver.first] = t
                self.failures.add(now, self._maneuver.first[0], t)
                if self._maneuver.first[0] == TURN and (room := make_room(self._profile, grid, now)):
                    self._maneuver, self._stuck_since = Maneuver(self._profile, room), t
                    self._refused.clear()
                    return STOP
            over, self._maneuver, self._planned_at = self._maneuver.over, None, -math.inf
            self._still_since = self._stuck_since = t
            if not over:  # look for another one at once
                if self._door is not None:
                    self._door_tried = self._door, t
                    self._door = None
                self._stuck_since = t - config.VEHICLE_MANEUVER_AFTER_SECONDS
            return STOP
        if self._search is not None:
            helped = 0.0 <= t - self._helped_at <= 2.0 * _AHEAD_SECONDS
            self._search.work(config.VEHICLE_MANEUVER_PLACES_A_STEP // (3 if helped else 1))
            if not self._search.done:
                return STOP
            legs, self._search = self._search.legs, None
            if legs:
                self._maneuver, self._stuck_since = Maneuver(self._profile, legs), t
            else:
                self._again_at = t + config.VEHICLE_MANEUVER_AGAIN_SECONDS
                self._refused.clear()
            return STOP
        if 0.0 < self._again_at - t < 60.0:
            return None
        circling = self._inside_its_circle(now)
        if circling and (abs(now.velocity.forward) > 0.02 or abs(now.velocity.turn) > 0.05):
            return STOP  # first stand, then think
        if circling or stood >= config.VEHICLE_MANEUVER_AFTER_SECONDS:
            self._search = Search(self._profile, grid, now, t, self.by_way_of[-1] if self.by_way_of else self.goal, beings,
                [move for move, at in self._refused.items() if 0.0 <= t - at < _REFUSED_SECONDS],
                [(x, y, self.failures.reach) for x, y in self.failures.places(t)],
            )
            return STOP
        return None

    def _inside_its_circle(self, now: Odometry) -> bool:
        """Whether the goal is too near and too far aside for the tightest bend: it would
        go round it for ever."""
        r = self._profile.min_turn_radius
        if r == 0.0:
            return False
        dx, dy = self.goal[0] - now.x, self.goal[1] - now.y
        ahead = math.cos(now.yaw) * dx + math.sin(now.yaw) * dy
        aside = abs(math.cos(now.yaw) * dy - math.sin(now.yaw) * dx)
        return math.hypot(ahead, aside - r) < r - self._near

    # -- finding a way -----------------------------------------------------

    def _plan(
        self, grid: LocalGrid, now: Odometry, t: float, beings: Sequence[Being]
    ) -> list[tuple[float, float]]:
        n = grid.cells // _COARSE
        blocks = (n, _COARSE, n, _COARSE)
        size = n * _COARSE
        occupied = grid.occupied[:size, :size].reshape(blocks).any(axis=(1, 3))
        unseen = (t - grid.free_at[:size, :size] > 30.0).reshape(blocks).any(axis=(1, 3))
        # Doubtful is worth avoiding only where nobody saw it free.
        doubt = (grid.doubtful & (t - grid.free_at > config.VEHICLE_FREE_VALID_SECONDS))[
            :size, :size
        ].reshape(blocks).any(axis=(1, 3))
        half = self._profile.footprint.width / 2.0 + self._profile.margin + CELL
        # Half a cell more or less decides about a door 0.9 m wide, so what is only just
        # too narrow is dear, not closed. The governor measures it exactly.
        walls, tight = _grown(occupied, half - CELL), _grown(occupied, half)
        close = _grown(occupied, half + 0.4 + self._profile.footprint.length / 10.0)

        def cell(x: float, y: float) -> tuple[int, int]:
            i = (math.floor(x / CELL) - int(grid.corner[0])) // _COARSE
            j = (math.floor(y / CELL) - int(grid.corner[1])) // _COARSE
            return max(0, min(n - 1, i)), max(0, min(n - 1, j))

        start = cell(now.x, now.y)
        # A goal beyond the grid is approached through the edge nearest to it, unless the
        # way there is known.
        goal = cell(*self.goal)
        known = [c for c in (cell(*p) for p in self.by_way_of) if not walls[c]]
        if known:
            goal = known[-1]
        if walls[goal]:
            open_cells = np.argwhere(~walls)
            if not len(open_cells):
                return []
            goal = tuple(open_cells[np.abs(open_cells - np.array(goal)).sum(axis=1).argmin()])
        cost = 1.0 + _UNSEEN_COST * unseen + _NEAR_COST * close + _TIGHT_COST * tight
        cost += _DOUBT_COST * _grown(doubt, half)
        cost += _MEET_COST * self._meets(grid, now, t, n, half)
        cost += self._regard(grid, now, beings, n)
        if self.remembered is not None:
            # Dear, not closed: whoever stood there may have gone.
            x = (np.arange(n)[:, None] + 0.5) * _STEP + grid.corner[0] * CELL
            y = (np.arange(n)[None, :] + 0.5) * _STEP + grid.corner[1] * CELL
            old = self.remembered(np.broadcast_to(x, (n, n)), np.broadcast_to(y, (n, n)))
            cost += _REMEMBERED_COST * _grown(old & ~occupied, half - _STEP)
        for x, y in self.failures.places(t):
            away = np.hypot(
                (np.arange(n)[:, None] + 0.5) * _STEP + grid.corner[0] * CELL - x,
                (np.arange(n)[None, :] + 0.5) * _STEP + grid.corner[1] * CELL - y,
            )
            cost[away <= self.failures.reach] += _FAILED_COST
        if self.path and beings and not self._is_held_up(t):
            # Stay with the way chosen unless another one is clearly better. Someone
            # walking about would otherwise make it turn round again and again. But
            # not where the governor will not let it go on.
            chosen = np.zeros((n, n), dtype=bool)
            for x, y in self.path:
                chosen[cell(x, y)] = True
            cost += _SWITCH_COST * ~_grown(chosen, 2.0 * _STEP)
        cells = _cheapest(walls, cost, start, goal)
        return [
            ((i + 0.5) * _STEP + grid.corner[0] * CELL, (j + 0.5) * _STEP + grid.corner[1] * CELL)
            for i, j in cells
        ]

    def _regard(
        self, grid: LocalGrid, now: Odometry, beings: Sequence[Being], n: int
    ) -> np.ndarray:
        """Dear where the governor would not pass, less so where it would go slowly.
        Never closed: the one who said so may be wrong."""
        cost = np.zeros((n, n))
        x = (np.arange(n)[:, None] + 0.5) * _STEP + grid.corner[0] * CELL
        y = (np.arange(n)[None, :] + 0.5) * _STEP + grid.corner[1] * CELL
        # Where the vehicle gets to later, whoever stands there now has walked on:
        # going round them already would make it run after every step they take.
        arrives = 1.5 * np.hypot(x - now.x, y - now.y) / self._profile.max_speed
        stays = np.clip((_WALKED_ON_SECONDS - arrives) / (_WALKED_ON_SECONDS / 2.0), 0.0, 1.0)
        for one in beings:
            gap = np.hypot(x - one.x, y - one.y) - one.reach - self._profile.footprint.width / 2.0
            keep = config.BEING_KEEP_METRES + _STEP
            cost = np.maximum(cost, stays * np.where(
                gap < keep, _TOO_NEAR_COST,
                _SLOW_COST * np.clip(1.0 - (gap - keep) / _BERTH_METRES, 0.0, 1.0),
            ))
        return cost

    def _meets(self, grid: LocalGrid, now: Odometry, t: float, n: int, half: float) -> np.ndarray:
        """Planning cells where something that moves will be about when the vehicle
        could be there. Costly, not closed: this is a guess."""
        out = np.zeros((n, n), dtype=bool)
        x = (np.arange(n)[:, None] + 0.5) * _STEP + grid.corner[0] * CELL
        y = (np.arange(n)[None, :] + 0.5) * _STEP + grid.corner[1] * CELL
        # Rarely straight and rarely at full speed.
        arrives = 1.5 * np.hypot(x - now.x, y - now.y) / self._profile.max_speed
        for mover in grid.movers(t):
            low, high = mover.points.min(axis=0), mover.points.max(axis=0)
            later = np.minimum(arrives, _FORESIGHT_SECONDS) + t - mover.seen_at
            away_x = x - mover.velocity[0] * later
            away_y = y - mover.velocity[1] * later
            gap = np.hypot(
                np.maximum(0.0, np.maximum(low[0] - away_x, away_x - high[0])),
                np.maximum(0.0, np.maximum(low[1] - away_y, away_y - high[1])),
            )
            out |= (arrives <= _FORESIGHT_SECONDS) & (gap <= half + 0.3 + 0.1 * later)
        return out

    # -- following it ------------------------------------------------------

    def _follow(self, now: Odometry, held_up: bool) -> DriveCommand:
        p = self._profile
        ahead = max(0.6, p.footprint.length * 0.8, p.min_turn_radius * 0.6)
        distances = [math.hypot(x - now.x, y - now.y) for x, y in self.path]
        nearest = min(range(len(distances)), key=distances.__getitem__)
        target = next((i for i in range(nearest, len(distances)) if distances[i] >= ahead), -1)
        x, y = self.path[target]
        off = math.remainder(math.atan2(y - now.y, x - now.x) - now.yaw, 2.0 * math.pi)
        reach = max(0.2, distances[target])
        left_to_go = math.hypot(self.goal[0] - now.x, self.goal[1] - now.y)
        speed = min(p.max_speed, math.sqrt(p.brake * max(0.05, left_to_go)))

        most_off = math.radians(10.0 if held_up else 50.0)
        if p.min_turn_radius == 0.0 and abs(off) > most_off:
            # Keep turning the way it started while the target is about straight
            # behind, or it would dither there.
            if self._turning == 0 or abs(off) < math.radians(130.0):
                self._turning = 1 if off > 0 else -1
            return DriveCommand(0.0, self._turning * p.max_turn * 0.6)
        self._turning = 0
        curve = 2.0 * math.sin(off) / reach
        if p.min_turn_radius > 0.0:
            most = 1.0 / p.min_turn_radius
            if abs(off) > math.pi / 2.0:
                curve = math.copysign(most, off)
            curve = max(-most, min(most, curve))
        # Slow enough for the turn rate, and slower in bends.
        speed = min(speed, p.max_turn / max(1e-6, abs(curve)), p.max_speed / (1.0 + abs(curve)))
        return DriveCommand(speed, speed * curve)


def _grown(cells: np.ndarray, metres: float) -> np.ndarray:
    """Every planning cell whose centre is within ``metres`` of a marked one."""
    reach = math.ceil(metres / _STEP)
    padded = np.pad(cells, reach)
    out = np.zeros_like(cells)
    n = len(cells)
    for di in range(-reach, reach + 1):
        for dj in range(-reach, reach + 1):
            if math.hypot(di, dj) * _STEP <= metres:
                out |= padded[reach + di : reach + di + n, reach + dj : reach + dj + n]
    return out


def _cheapest(
    walls: np.ndarray, cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> list[tuple[int, int]]:
    """A* over eight neighbours. The start may lie in a grown wall.

    Cells are plain numbers, with a closed row and column around: this is the longest single
    piece of work in a control step."""
    n = len(walls)
    wide = n + 2
    closed = np.ones((wide, wide), dtype=bool)
    closed[1:-1, 1:-1] = False
    edge = closed.ravel().tolist()
    blocked = np.pad(walls, 1, constant_values=True).ravel().tolist()
    price = np.pad(cost, 1).ravel().tolist()
    first, last = ((i + 1) * wide + j + 1 for i, j in (start, goal))
    goal_i, goal_j = divmod(last, wide)
    best = [math.inf] * (wide * wide)
    best[first] = 0.0
    came = [-1] * (wide * wide)
    done = bytearray(wide * wide)
    steps = [(di * wide + dj, 1.414 if di and dj else 1.0) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    queue = [(0.0, first)]
    pop, push, hypot = heapq.heappop, heapq.heappush, math.hypot
    while queue:
        _, here = pop(queue)
        if here == last:
            cells = []
            while here >= 0:
                i, j = divmod(here, wide)
                cells.append((i - 1, j - 1))
                here = came[here]
            return cells[::-1]
        if done[here]:
            continue
        done[here] = 1
        leaving, so_far = blocked[here], best[here]
        for by, length in steps:
            there = here + by
            wall = blocked[there]
            # From inside a grown wall it may move on, to get away from it.
            if (wall and not leaving) or edge[there]:
                continue
            step = length * price[there]
            total = so_far + (step * 5.0 if wall else step)
            if total < best[there]:
                best[there] = total
                came[there] = here
                i, j = divmod(there, wide)
                push(queue, (total + hypot(goal_i - i, goal_j - j), there))
    return []
