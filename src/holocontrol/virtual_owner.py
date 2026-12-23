"""Somebody who clicks, drags, carries and throws all day, in front of a camera that errs.

Pure. A person's movements take their time and are never twice the same; a camera shows
them blurred, trembling, late, sometimes not at all, and sometimes takes one hand for the
other. This makes both up, as recordings that ``Session`` cannot tell from real ones, and
counts what becomes of every gesture. It finds what goes wrong in timing and between the
parts. It cannot say how a real camera sees a real hand: the numbers in ``Camera`` are
ASSUMPTIONS, so compare two versions with each other, never a rate here with real life.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from holocontrol.app.session import Session, SessionFrame
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.synthetic import make_hand_3d, make_posed_hand
from holocontrol.vision.landmarks import MIDDLE_FINGER_MCP, WRIST, Hand, Point3D

# The owner's calibrated profile (pinch_profile_v3.json).
PROFILE = CalibrationProfile(
    contact_enter_2d=0.2974, contact_exit_2d=0.3699, local_gap_enter=1.0,
    min_pose_score=0.771, pose_min_margin=0.15,
)
OPEN, PINCH, FIST = "open_pinch", "pinch", "fist"
_SIZE = 0.18
"""Wrist to knuckles in the picture: somebody 50 to 60 cm away."""


@dataclass(frozen=True)
class Camera:
    """How a picture differs from the hand. ``hard`` multiplies all of it."""

    fps: float = 30.0
    hard: float = 1.0
    drift: float = 0.0015
    """The whole hand, picture widths, changing slowly."""
    tremble: float = 0.0018
    """Every landmark by itself: about 2 mm."""
    blur: float = 0.04
    """More of it when the hand moves: share of the way it goes in one picture."""
    missed: float = 0.008
    missed_fast: float = 0.12
    """Chance not to be found, at rest and at two picture widths a second."""
    misnamed: float = 0.004
    late: float = 0.1
    """Pictures come early or late by up to this share."""
    stall: float = 0.001


@dataclass
class _Seen:
    """What the camera remembers of one hand between two pictures."""

    drift: list[float] = field(default_factory=lambda: [0.0, 0.0])
    each: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0] for _ in range(21)])
    before: tuple[float, float] | None = None
    gone_for: int = 0


@dataclass
class _HandNow:
    x: float
    y: float
    shape: dict[str, float]
    """Shares of the shapes; they add up to one."""


def _shapes(pick: random.Random) -> dict[str, Hand]:
    """One owner's hand, a little different each day.

    MEASURED, docs/analysis/REAL_SESSION_2026_10.md: in the owner's fists the thumb is 1.56
    from the index finger and that finger reaches 0.33 (one in ten 0.45); the fist below
    reads 1.58 and 0.32. Their held pinches read 0.12 to 0.30.
    """
    bend = min(100.0, max(62.0, pick.gauss(84.0, 8.0)))
    curled = dict.fromkeys(("index", "middle", "ring", "pinky"), (bend, bend + 20.0, bend - 15.0))
    opened, closed = make_hand_3d("open_pinch"), make_hand_3d("pinch")
    return {
        OPEN: opened, PINCH: _between(closed, opened, pick.uniform(0.0, 0.35)),
        FIST: _on(make_posed_hand(curled, thumb="folded"), opened),
    }


def _mix(a: Point3D, b: Point3D, share: float) -> Point3D:
    return Point3D(a.x + share * (b.x - a.x), a.y + share * (b.y - a.y), a.z + share * (b.z - a.z))


def _between(a: Hand, b: Hand, share: float) -> Hand:
    assert a.world_landmarks is not None and b.world_landmarks is not None
    return replace(
        a, points=tuple(_mix(p, q, share) for p, q in zip(a.points, b.points, strict=True)),
        world_landmarks=tuple(_mix(p, q, share) for p, q in zip(a.world_landmarks, b.world_landmarks, strict=True)),
    )


def _on(hand: Hand, like: Hand) -> Hand:
    """As large as ``like`` and with the knuckles at the same place, so that a hand that
    changes its shape stays where it is."""
    def knuckle(points: tuple[Point3D, ...]) -> tuple[Point3D, float]:
        a, b = points[MIDDLE_FINGER_MCP], points[WRIST]
        return a, math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))

    def moved(points: tuple[Point3D, ...], to: tuple[Point3D, ...]) -> tuple[Point3D, ...]:
        (a, long), (b, wanted) = knuckle(points), knuckle(to)
        k = wanted / long
        return tuple(Point3D(b.x + k * (p.x - a.x), b.y + k * (p.y - a.y), b.z + k * (p.z - a.z)) for p in points)

    assert hand.world_landmarks is not None and like.world_landmarks is not None
    return replace(
        hand, points=moved(hand.points, like.points),
        world_landmarks=moved(hand.world_landmarks, like.world_landmarks),
    )


class Owner:
    """Two hands and a clock. Every method lasts as long as the movement does."""

    def __init__(self, seed: int, camera: Camera | None = None, **options: Any) -> None:
        self.pick = random.Random(seed)
        self.camera = camera or Camera()
        self.session = Session(profile=PROFILE, button_enabled=True, mirror=False, **options)
        self.t = 0.0
        self.frames: list[SessionFrame] = []
        self.records: list[dict[str, Any]] = []
        self.right = _HandNow(0.35, 0.55, {OPEN: 1.0})
        self.left: _HandNow | None = None
        self._seen = {"RIGHT": _Seen(), "LEFT": _Seen()}
        self._shapes = _shapes(self.pick)

    # -- movements ---------------------------------------------------------

    def wait(self, seconds: float) -> None:
        self.act(seconds)

    def act(
        self, seconds: float, *,
        right: str = "", left: str = "",
        move_right: tuple[float, float] = (0.0, 0.0), move_left: tuple[float, float] = (0.0, 0.0),
        even: bool = False,
    ) -> None:
        """Both hands go to new shapes and places within ``seconds``, as people do: slowly
        away, fast, slowly there. ``even``: at one speed, as in the middle of a swing."""
        starts = [(h.x, h.y, dict(h.shape)) if h is not None else None for h in (self.right, self.left)]
        began = self.t
        while self.t < began + seconds - 1e-9:
            share = min(1.0, (self.t + 1.0 / self.camera.fps - began) / seconds)
            way = share if even else share**3 * (10.0 - 15.0 * share + 6.0 * share**2)
            for hand, start, shape, move in (
                (self.right, starts[0], right, move_right), (self.left, starts[1], left, move_left),
            ):
                if hand is None or start is None:
                    continue
                hand.x, hand.y = start[0] + way * move[0], start[1] + way * move[1]
                if shape:
                    hand.shape = {k: v * (1.0 - way) for k, v in start[2].items()}
                    hand.shape[shape] = hand.shape.get(shape, 0.0) + way
            self._picture()

    # -- the camera --------------------------------------------------------

    def _picture(self) -> None:
        c, pick = self.camera, self.pick
        dt = (1.0 / c.fps) * (1.0 + pick.uniform(-c.late, c.late) * min(1.0, c.hard))
        if pick.random() < c.stall * c.hard:
            dt += pick.uniform(0.05, 0.15)
        self.t += dt
        hands = [
            seen for name, hand in (("RIGHT", self.right), ("LEFT", self.left))
            if hand is not None and (seen := self._see(name, hand, dt)) is not None
        ]
        if pick.random() < c.misnamed * c.hard:
            other = {"RIGHT": "LEFT", "LEFT": "RIGHT"}
            both = pick.random() < 0.5
            hands = [replace(h, handedness=other[h.handedness] if both or i == 0 else h.handedness)
                     for i, h in enumerate(hands)]
        self.records.append(_record(len(self.records), self.t, dt, hands))
        self.frames.append(self.session.step(
            hands, self.t, dt, len(self.frames), cursor_position=(500.0, 500.0)
        ))

    def _see(self, name: str, hand: _HandNow, dt: float) -> Hand | None:
        c, pick, seen = self.camera, self.pick, self._seen[name]
        at = (hand.x, hand.y)
        step = math.dist(at, seen.before) if seen.before is not None else 0.0
        lag = seen.before if seen.before is not None else at
        seen.before = at
        fast = min(1.0, step / dt / 2.0)
        if seen.gone_for > 0:
            seen.gone_for -= 1
            return None
        if pick.random() < (c.missed + c.missed_fast * fast) * c.hard:
            seen.gone_for = pick.choice((0, 0, 0, 1, 1, 2))
            return None
        # A moving hand is smeared over the time the picture is exposed.
        x, y = (0.8 * at[0] + 0.2 * lag[0], 0.8 * at[1] + 0.2 * lag[1])
        keep = 0.8
        for i in range(2):
            seen.drift[i] = keep * seen.drift[i] + pick.gauss(0.0, c.drift * c.hard * math.sqrt(1 - keep**2))
        points = []
        shapes = [(self._shapes[k], v) for k, v in hand.shape.items() if v > 0.0]
        template = self._shapes[OPEN].points
        size = _SIZE / math.dist(
            (template[WRIST].x, template[WRIST].y), (template[MIDDLE_FINGER_MCP].x, template[MIDDLE_FINGER_MCP].y)
        )
        for i in range(21):
            px = sum(s.points[i].x * v for s, v in shapes)
            py = sum(s.points[i].y * v for s, v in shapes)
            pz = sum(s.points[i].z * v for s, v in shapes)
            each = seen.each[i]
            for k in range(2):
                each[k] = 0.5 * each[k] + pick.gauss(
                    0.0, (c.tremble * math.sqrt(0.75) + c.blur * step) * c.hard
                )
            middle = template[MIDDLE_FINGER_MCP]
            points.append(Point3D(
                x + (px - middle.x) * size + seen.drift[0] + each[0],
                y + (py - middle.y) * size + seen.drift[1] + each[1], pz * size,
            ))
        world = None
        if all(s.world_landmarks is not None for s, _ in shapes):
            grain = 0.10 * c.hard / _SIZE  # metres for the same share of the hand
            world = tuple(
                Point3D(
                    sum(s.world_landmarks[i].x * v for s, v in shapes) + seen.each[i][0] * grain,  # type: ignore[index,misc]
                    sum(s.world_landmarks[i].y * v for s, v in shapes) + seen.each[i][1] * grain,  # type: ignore[index,misc]
                    sum(s.world_landmarks[i].z * v for s, v in shapes) + pick.gauss(0.0, 0.002 * c.hard),  # type: ignore[index,misc]
                ) for i in range(21)
            )
        return Hand(tuple(points), name, 0.95, world)


def _record(seq: int, t: float, dt: float, hands: list[Hand]) -> dict[str, Any]:
    """The part of a trace that a replay reads."""
    return {
        "type": "frame", "seq": seq, "t": t, "dt": dt,
        "hands": [{
            "handedness": h.handedness, "score": h.score, "points": [[p.x, p.y, p.z] for p in h.points],
            "world": [[p.x, p.y, p.z] for p in h.world_landmarks] if h.world_landmarks else None,
        } for h in hands],
    }


# -- what the owner does, and whether it came out right ------------------------------


def _buttons(frames: list[SessionFrame]) -> list[str]:
    return [f"{f.button_event[5:]}{f.click_state}" for f in frames if f.button_event != "NONE"] + [
        f"!{f.emergency}" for f in frames if f.emergency
    ]


def _throws(frames: list[SessionFrame]) -> list[str]:
    return [f.grip.thrown for f in frames if f.grip.ended]


def _pinch(owner: Owner, contact: float) -> None:
    quick = owner.pick.uniform(0.06, 0.11)
    owner.act(quick, right=PINCH)
    owner.act(contact)
    owner.act(quick, right=OPEN)


def click(owner: Owner) -> bool:
    _pinch(owner, owner.pick.uniform(0.08, 0.25))
    owner.wait(1.0)
    return _buttons(owner.frames) == ["DOWN1", "UP1"]


def double_click(owner: Owner) -> bool:
    for _ in range(2):
        _pinch(owner, owner.pick.uniform(0.08, 0.16))
        owner.wait(owner.pick.uniform(0.08, 0.2))
    owner.wait(0.6)
    return _buttons(owner.frames) == ["DOWN1", "UP1", "DOWN2", "UP2"]


def drag(owner: Owner) -> bool:
    a, far, p = owner.pick.uniform(0, 2 * math.pi), owner.pick.uniform(0.1, 0.22), owner.pick
    owner.act(0.09, right=PINCH)
    owner.wait(p.uniform(0.1, 0.3))
    owner.act(p.uniform(0.4, 1.2), move_right=(far * math.cos(a), far * math.sin(a)))
    owner.wait(p.uniform(0.05, 0.3))
    before = _buttons(owner.frames)
    owner.act(0.09, right=OPEN)
    owner.wait(0.6)
    return before == ["DOWN1"] and _buttons(owner.frames) == ["DOWN1", "UP1"]


def look_around(owner: Owner) -> bool:
    """Moves about for ten seconds and closes the hand to put it back. Nothing is pressed."""
    p = owner.pick
    for _ in range(6):
        to = (p.uniform(0.2, 0.6), p.uniform(0.35, 0.7))
        fist = p.random() < 0.4
        if fist:
            owner.act(0.15, right=FIST)
        owner.act(p.uniform(0.3, 1.2), move_right=(to[0] - owner.right.x, to[1] - owner.right.y))
        if fist:
            owner.act(0.15, right=OPEN)
        owner.wait(p.uniform(0.1, 0.5))
    return _buttons(owner.frames) == []


def _take(owner: Owner) -> None:
    owner.left = _HandNow(0.78, 0.6, {OPEN: 1.0})
    owner.wait(0.4)
    owner.act(0.09, left=PINCH)
    owner.wait(owner.pick.uniform(0.15, 0.4))


def carry(owner: Owner) -> bool:
    """Taken, carried somewhere at one's ease, put down."""
    p = owner.pick
    _take(owner)
    a, far = p.uniform(0, 2 * math.pi), p.uniform(0.08, 0.2)
    owner.act(p.uniform(0.7, 1.4), move_right=(far * math.cos(a), far * math.sin(a)))
    owner.wait(p.uniform(0.1, 0.3))
    owner.act(0.09, left=OPEN)
    owner.wait(0.6)
    return _throws(owner.frames) == [""] and _buttons(owner.frames) == []


def stop_dead(owner: Owner) -> bool:
    """Carried in haste, stopped dead and put down in the same moment: no throw."""
    p = owner.pick
    _take(owner)
    owner.act(0.2, move_right=(p.choice((-1, 1)) * p.uniform(1.0, 1.5) * 0.2, 0.0), even=True)
    owner.act(0.09, left=OPEN)
    owner.wait(0.6)
    return _throws(owner.frames) == [""] and _buttons(owner.frames) == []


def throw(owner: Owner) -> bool:
    """A swing of about 1 to 1.6 m/s; the other hand opens in the middle of it."""
    p = owner.pick
    where = p.choice(("LEFT", "RIGHT", "UP", "DOWN"))
    owner.right.x = {"LEFT": 0.45, "RIGHT": 0.12}.get(where, 0.3)
    owner.right.y = {"UP": 0.75, "DOWN": 0.35}.get(where, 0.55)
    _take(owner)
    speed = p.uniform(1.0, 1.6)  # picture widths a second
    dx, dy = {"LEFT": (-1, 0.0), "RIGHT": (1, 0.0), "UP": (0.0, -1.6), "DOWN": (0.0, 1.6)}[where]
    slant = p.uniform(-0.25, 0.25)
    dx, dy = dx + slant * (dx == 0.0), dy + 1.6 * slant * (dy == 0.0)
    for seconds, shape in ((0.12, ""), (0.10, OPEN), (0.08, "")):
        owner.act(seconds, left=shape, move_right=(dx * speed * seconds, dy * speed * seconds), even=True)
    owner.wait(0.6)
    return _throws(owner.frames) == [where] and _buttons(owner.frames) == []


def stretch(owner: Owner) -> bool:
    """Both hands pull apart: the window grows by about as much, and nothing is pressed."""
    p = owner.pick
    _take(owner)
    owner.act(0.09, right=PINCH)
    owner.wait(0.2)
    far = p.uniform(0.05, 0.1)
    owner.act(p.uniform(0.5, 1.0), move_right=(-far, 0.0), move_left=(far, 0.0))
    owner.wait(0.15)
    grown = math.prod(f.grip.scale for f in owner.frames)
    owner.act(0.09, right=OPEN)
    owner.wait(0.15)
    owner.act(0.09, left=OPEN)
    owner.wait(0.6)
    apart = 0.78 - 0.35
    return (
        _throws(owner.frames) == [""] and _buttons(owner.frames) == []
        # What the hands do while one of them is missed is not made up for.
        and 0.7 < grown / ((apart + 2.0 * far) / apart) < 1.15
    )


def click_beside_the_other_hand(owner: Owner) -> bool:
    owner.left = _HandNow(0.78, 0.6, {OPEN: 1.0})
    owner.wait(0.4)
    return click(owner) and _throws(owner.frames) == []


GESTURES: dict[str, tuple[Callable[[Owner], bool], bool]] = {
    "click": (click, False),
    "double_click": (double_click, False),
    "drag": (drag, False),
    "look_around": (look_around, False),
    "click_beside": (click_beside_the_other_hand, True),
    "carry": (carry, True),
    "stop_dead": (stop_dead, True),
    "throw": (throw, True),
    "stretch": (stretch, True),
}
"""Name -> what to do, and whether it takes ``--two-hands``."""


def perform(name: str, seed: int, camera: Camera) -> tuple[bool, Owner]:
    act, two_hands = GESTURES[name]
    owner = Owner(seed, camera, two_hands=two_hands)
    owner.right.x += owner.pick.uniform(-0.05, 0.05)
    owner.wait(0.5)
    return act(owner), owner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="holocontrol-virtual-owner",
        description="Performs every gesture many times in front of a made-up camera that errs, "
        "and counts how often it comes out right. Compare versions, not with real life.",
    )
    parser.add_argument("--times", type=int, default=100)
    parser.add_argument("--hard", type=float, nargs="+", default=[0.0, 1.0, 2.0], help="how much the camera errs")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--gesture", choices=tuple(GESTURES), nargs="+", default=list(GESTURES))
    parser.add_argument("--wrong", action="store_true", help="list what came out wrong")
    parser.add_argument(
        "--write", metavar="FILE", default=None,
        help="also write the last of them as a recording, for holocontrol-replay and "
        "holocontrol-hands-eval",
    )
    args = parser.parse_args(argv)
    print(f"{'':16s}" + "".join(f"  camera x{h:<4g}" for h in args.hard) + "   share that came out right")
    for name in args.gesture:
        cells, wrong = [], []
        for hard in args.hard:
            camera = Camera(fps=args.fps, hard=hard)
            good = 0
            for seed in range(args.times):
                right, owner = perform(name, seed, camera)
                good += right
                if not right and args.wrong:
                    wrong.append(f"    x{hard:g} seed {seed}: {_buttons(owner.frames)} {_throws(owner.frames)}")
            cells.append(f"{100.0 * good / args.times:8.0f} %  ")
        print(f"{name:16s}" + "".join(cells), flush=True)
        for line in wrong:
            print(line)
    if args.write is not None:
        header = {
            "type": "header", "mirror": False, "two_hands": GESTURES[args.gesture[-1]][1],
            "profile": dataclasses.asdict(PROFILE), "made_up": True,
        }
        with open(args.write, "w", encoding="utf-8") as file:
            for record in (header, *owner.records):
                file.write(json.dumps(record) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
