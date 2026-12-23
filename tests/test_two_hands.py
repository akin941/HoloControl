"""Two hands: taking, carrying and stretching, and clicks that must not suffer."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from holocontrol import config
from holocontrol.app.session import Session
from holocontrol.app.virtual_windows import VirtualDesk
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.gestures.two_hands import (
    DOWN,
    IDLE,
    LEFT,
    MOVE,
    RIGHT,
    STRETCH,
    UP,
    GripFrame,
    HandNames,
)
from holocontrol.vision.debug_view import DebugView
from holocontrol.vision.landmarks import Point3D
from tests.hand_factory import FingerStates, make_hand

DT = 1.0 / 30.0
OPEN, SHUT = "open", "shut"
FIST = "fist"


def _hand(name, shape, x, y=0.5, size=0.5, score=0.95):
    """A hand of a given size with its middle at (x, y) in the raw picture."""
    if shape == FIST:
        hand = make_hand(FingerStates(False, False, False, False), handedness=name, score=score)
    elif shape == SHUT:
        hand = make_hand(FingerStates(True, False, False, False), thumb_gap=0.04, handedness=name, score=score)
    else:
        hand = make_hand(thumb_gap=0.7, handedness=name, score=score)
    points = tuple(Point3D(x + (p.x - 0.5) * size, y + (p.y - 0.6) * size, p.z) for p in hand.points)
    return dataclasses.replace(hand, points=points)


class Stage:
    """Drives a session frame by frame. The raw picture is not mirrored: the right
    hand is on its left side."""

    def __init__(self, **options):
        options.setdefault("two_hands", True)
        self.session = Session(button_enabled=True, right_button_enabled=False, **options)
        self.t, self.dt, self.frames = 0.0, DT, []
        self.at = (500.0, 500.0)

    def run(self, frames, right=None, left=None, *, move_right=(0.0, 0.0), move_left=(0.0, 0.0), size=0.5):
        """``right`` / ``left``: (shape, x) or None; moves are per frame."""
        out = []
        for i in range(frames):
            hands = []
            for name, about, move in (("RIGHT", right, move_right), ("LEFT", left, move_left)):
                if about is not None:
                    shape, x = about
                    hands.append(_hand(name, shape, x + move[0] * i, 0.5 + move[1] * i, size))
            out.append(self.step(hands))
        return out

    def step(self, hands):
        self.t += self.dt
        frame = self.session.step(hands, self.t, self.dt, len(self.frames), cursor_position=self.at)
        self.frames.append(frame)
        return frame

    @property
    def events(self):
        return [f.button_event for f in self.frames if f.button_event != "NONE"]


R, L = 0.3, 0.7


def _taken(stage):
    """Both hands in view, then the helper takes hold."""
    stage.run(8, (OPEN, R), (OPEN, L))
    return stage.run(8, (OPEN, R), (SHUT, L))


# -- one hand is as it was --------------------------------------------------------


def test_with_one_hand_nothing_is_different():
    pick = np.random.default_rng(0)
    script = []
    for _ in range(40):
        shape = [OPEN, SHUT, OPEN, FIST][pick.integers(4)]
        script += [(shape, pick.uniform(-0.004, 0.004))] * int(pick.integers(1, 12))
    frames = {}
    for two_hands in (False, True):
        stage, x = Stage(two_hands=two_hands), 0.4
        for shape, move in script:
            x += move
            stage.step([_hand("RIGHT", shape, x)] if x > 0 else [])
        frames[two_hands] = stage.frames
        assert "LEFT_DOWN" in stage.events
    assert [dataclasses.replace(f, grip=GripFrame()) for f in frames[True]] == frames[False]


def test_one_hand_with_all_its_troubles_is_no_different():
    """Wrong names, leaps and missed frames of a single hand, with either mode."""
    for seed in range(25):
        runs = []
        for two_hands in (False, True):
            pick, stage = np.random.default_rng(seed), Stage(two_hands=two_hands)
            x, name = 0.4, "RIGHT"
            for _ in range(30):
                shape, move = [OPEN, SHUT, SHUT, FIST][pick.integers(4)], pick.uniform(-0.01, 0.01)
                for _ in range(int(pick.integers(1, 12))):
                    x = min(0.8, max(0.2, x + move)) if pick.random() > 0.03 else pick.uniform(0.2, 0.8)
                    if pick.random() < 0.05:
                        name = "LEFT" if name == "RIGHT" else "RIGHT"
                    stage.step([_hand(name, shape, x)] if pick.random() > 0.06 else [])
            runs.append([dataclasses.replace(f, grip=GripFrame()) for f in stage.frames])
        assert runs[0] == runs[1], seed


def test_an_open_helper_in_view_changes_only_when_a_click_comes():
    alone, watched = Stage(), Stage()
    for stage, helper in ((alone, None), (watched, (OPEN, L))):
        stage.run(8, (OPEN, R), helper)
        stage.run(12, (SHUT, R), helper)
        stage.run(8, (OPEN, R), helper)
        assert stage.events == ["LEFT_DOWN", "LEFT_UP"]
    late = [
        next(i for i, f in enumerate(s.frames) if f.button_event == "LEFT_DOWN") for s in (alone, watched)
    ]
    assert 0 < late[1] - late[0] <= math.ceil(config.TWO_HANDS_WAIT_SECONDS / DT) + 1


@pytest.mark.parametrize("contact", [2, 3, 4])
def test_a_quick_click_while_the_helper_is_in_view_arrives_whole(contact):
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    for _ in range(2):
        stage.run(contact, (SHUT, R), (OPEN, L))
        stage.run(4, (OPEN, R), (OPEN, L))
    stage.run(6, (OPEN, R), (OPEN, L))
    assert stage.events == ["LEFT_DOWN", "LEFT_UP"] * 2
    assert [f.click_state for f in stage.frames if f.button_event == "LEFT_DOWN"] == [1, 2]
    assert stage.frames[-1].button_state == "UP"


# -- taking and carrying ----------------------------------------------------------


def test_the_helper_takes_and_the_cursor_carries():
    stage = Stage()
    frames = _taken(stage)
    assert frames[-1].grip.state == MOVE and frames[-1].interaction == "GRIP"
    assert frames[-1].grip.number == 1
    moved = stage.run(20, (OPEN, R), (SHUT, L), move_right=(-0.005, 0.0))
    # The picture is mirrored: a hand going left in it goes right.
    assert sum(f.grip.dx for f in moved) == pytest.approx(sum(f.cursor.cursor_dx for f in moved))
    assert sum(f.grip.dx for f in moved) > 0.05
    assert all(f.grip.scale == 1.0 for f in moved)
    let_go = stage.run(6, (OPEN, R), (OPEN, L))
    assert let_go[-1].grip.state == IDLE
    assert stage.events == []


def test_the_helpers_own_motion_carries_nothing_while_it_alone_holds():
    stage = Stage()
    _taken(stage)
    moved = stage.run(15, (OPEN, R), (SHUT, L), move_left=(0.004, 0.003))
    assert all((f.grip.dx, f.grip.dy) == (0.0, 0.0) for f in moved)


def test_a_fist_of_the_lead_lets_the_window_wait():
    stage = Stage()
    _taken(stage)
    stage.run(6, (FIST, R), (SHUT, L))
    back = stage.run(12, (FIST, R), (SHUT, L), move_right=(0.006, 0.0))
    assert all((f.grip.state, f.grip.dx) == (MOVE, 0.0) for f in back)
    again = stage.run(12, (OPEN, R + 0.066), (SHUT, L), move_right=(-0.005, 0.0))
    assert again[0].grip.dx == 0.0 and sum(f.grip.dx for f in again) > 0.01


# -- both hands -----------------------------------------------------------------------


@pytest.mark.parametrize("late", [-3, -2, -1, 0, 1, 2])
def test_pinching_both_at_about_the_same_time_never_clicks(late):
    """``late``: frames by which the helper is behind the lead."""
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    for i in range(12):
        stage.run(1, (SHUT if i >= max(0, -late) else OPEN, R), (SHUT if i >= max(0, late) else OPEN, L))
    assert stage.frames[-1].grip.state == STRETCH
    stage.run(8, (OPEN, R), (OPEN, L))
    assert stage.events == []


def _stretch(per_frame, frames=20, start=(R, L)):
    stage = Stage()
    stage.run(8, (OPEN, start[0]), (OPEN, start[1]))
    stage.run(10, (SHUT, start[0]), (SHUT, start[1]))
    return stage, stage.run(
        frames, (SHUT, start[0]), (SHUT, start[1]),
        move_right=(-per_frame, 0.0), move_left=(per_frame, 0.0),
    )


def _growth(frames):
    return math.prod(f.grip.scale for f in frames)


def test_pulling_apart_enlarges_and_pushing_together_shrinks():
    _, wider = _stretch(0.005)
    _, narrower = _stretch(-0.004)
    assert wider[-1].grip.state == STRETCH
    # From 0.4 to 0.6 of the picture's width apart is half as much again; the smoothing
    # and the start take a part of it.
    assert 1.2 < _growth(wider) < 1.5
    assert 0.5 < _growth(narrower) < 0.8
    assert abs(sum(f.grip.dx for f in wider)) < 0.02  # about its middle


def test_moving_both_the_same_way_carries_without_stretching():
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.run(10, (SHUT, R), (SHUT, L))
    moved = stage.run(20, (SHUT, R), (SHUT, L), move_right=(-0.005, 0.0), move_left=(-0.005, 0.0))
    assert _growth(moved) == 1.0
    assert sum(f.grip.dx for f in moved) > 0.05


def test_leaning_forward_enlarges_nothing():
    """Everything in the picture grows, the distance between the hands too."""
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.run(10, (SHUT, R), (SHUT, L))
    frames = []
    for i in range(20):
        near = 1.0 + 0.015 * i
        frames.append(stage.step([
            _hand("RIGHT", SHUT, 0.5 - 0.2 * near, size=0.5 * near),
            _hand("LEFT", SHUT, 0.5 + 0.2 * near, size=0.5 * near),
        ]))
    assert _growth(frames) == pytest.approx(1.0, abs=0.02)


def test_letting_go_with_the_lead_goes_on_carrying():
    stage, _ = _stretch(0.003, 8)
    after = stage.run(8, (OPEN, R), (SHUT, L))
    assert after[-1].grip.state == MOVE and after[-1].grip.number == 1
    # And a new pinch of the lead holds it again, without a click.
    again = stage.run(8, (SHUT, R), (SHUT, L))
    assert again[-1].grip.state == STRETCH and stage.events == []


def test_a_pinch_that_took_part_never_becomes_a_click():
    stage, _ = _stretch(0.0, 5)
    stage.run(10, (SHUT, R), (OPEN, L))  # the helper lets go first
    assert stage.frames[-1].grip.state == IDLE and stage.events == []
    stage.run(6, (OPEN, R), (OPEN, L))
    stage.run(8, (SHUT, R), (OPEN, L))
    assert stage.events == ["LEFT_DOWN"]  # the next one does


# -- what must not happen ----------------------------------------------------------------


def test_nothing_is_taken_while_a_button_is_down():
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.run(10, (SHUT, R), (OPEN, L))
    assert stage.events == ["LEFT_DOWN"]
    frames = stage.run(6, (SHUT, R), (SHUT, L))
    assert all(f.grip.state == IDLE for f in frames)
    assert any("button" in f.grip.note for f in frames)
    stage.run(6, (OPEN, R), (SHUT, L))
    assert stage.events == ["LEFT_DOWN", "LEFT_UP"] and stage.frames[-1].grip.state == IDLE


@pytest.mark.parametrize("lost", ["lead", "helper", "both"])
def test_losing_a_hand_lets_go_and_until_then_nothing_moves(lost):
    stage = Stage()
    _taken(stage)
    stage.run(6, (SHUT, R), (SHUT, L), move_right=(-0.004, 0.0))
    right = None if lost in ("lead", "both") else (SHUT, R - 0.02)
    left = None if lost in ("helper", "both") else (SHUT, L)
    gone = stage.run(10, right, left)
    held = [f for f in gone if f.grip.holding]
    assert len(held) <= math.ceil(config.HAND_DROPOUT_GRACE_SECONDS / DT) + 1
    assert all((f.grip.dx, f.grip.dy, f.grip.scale) == (0.0, 0.0, 1.0) for f in held)
    assert gone[-1].grip.state == IDLE and stage.events == []


def test_a_short_gap_neither_drops_nor_jumps():
    stage = Stage()
    _taken(stage)
    stage.run(8, (SHUT, R), (SHUT, L))
    stage.run(3, (SHUT, R), None)
    back = stage.run(6, (SHUT, R), (SHUT, L + 0.08))  # it went on meanwhile
    assert back[-1].grip.state == STRETCH and back[-1].grip.number == 1
    assert _growth(back) == 1.0
    assert abs(sum(f.grip.dx for f in back)) < 0.01


def test_a_helper_that_comes_in_pinched_takes_nothing():
    stage = Stage()
    stage.run(8, (OPEN, R), None)
    frames = stage.run(12, (OPEN, R), (SHUT, L))
    assert all(f.grip.state == IDLE for f in frames)


def test_switching_it_off_lets_go_at_once():
    capabilities = CapabilitySet(window_control=True)
    stage = Stage(capabilities=capabilities)
    _taken(stage)
    assert stage.frames[-1].grip.holding
    capabilities.request({Capability.WINDOW_CONTROL: False})
    assert not stage.run(1, (OPEN, R), (SHUT, L))[0].grip.holding
    capabilities.request({Capability.WINDOW_CONTROL: True}, confirmed=True)
    stage.run(3, (OPEN, R), (OPEN, L))
    capabilities.request({Capability.HAND_TRACKING: False})
    assert not stage.run(1, (OPEN, R), (SHUT, L))[0].grip.holding


def test_random_hands_never_leave_a_button_down_or_press_while_gripping():
    pick = np.random.default_rng(7)
    for seed in range(12):
        stage, down = Stage(), False
        shapes = [OPEN, SHUT, FIST, None]
        for _ in range(60):
            right, left = (shapes[pick.choice(4, p=(0.4, 0.4, 0.1, 0.1))] for _ in range(2))
            for f in stage.run(
                int(pick.integers(1, 9)), right and (right, R), left and (left, L),
                move_right=tuple(pick.uniform(-0.006, 0.006, 2)), move_left=tuple(pick.uniform(-0.006, 0.006, 2)),
            ):
                if f.button_event == "LEFT_DOWN":
                    assert not down and not f.grip.holding, seed
                    down = True
                if f.button_event == "LEFT_UP" or f.emergency:
                    down = False
                assert down == (f.button_state == "DOWN")
                assert not (f.grip.holding and f.button_state == "DOWN")
                assert all(math.isfinite(v) for v in (f.grip.dx, f.grip.dy, f.grip.scale))
        stage.run(12)
        assert stage.frames[-1].button_state == "UP" and not stage.frames[-1].grip.holding


# -- which hand is which -------------------------------------------------------------------


def test_hands_keep_their_names():
    right, left = _hand("RIGHT", OPEN, R), _hand("LEFT", OPEN, L)

    def named(*hands, before=((right, left),)):
        names = HandNames()
        for i, seen in enumerate(before):
            names.update(list(seen), 0.1 * i, True)
        return [h.handedness for h in names.update(list(hands), 0.1 * len(before), True)[0]]

    swapped = (_hand("LEFT", OPEN, R), _hand("RIGHT", OPEN, L))
    assert named(*swapped) == ["RIGHT", "LEFT"]
    assert named(_hand("RIGHT", OPEN, R), _hand("RIGHT", OPEN, L)) == ["RIGHT", "LEFT"]
    assert named(_hand("LEFT", OPEN, R), _hand("LEFT", OPEN, L)) == ["RIGHT", "LEFT"]
    assert named(*swapped, before=((right,),)) == ["RIGHT", "LEFT"]
    assert named(_hand("RIGHT", OPEN, L), _hand("RIGHT", OPEN, R), before=((right,),)) == ["LEFT", "RIGHT"]
    # One of two is left: still the one it was.
    assert named(_hand("RIGHT", OPEN, L)) == ["LEFT"]
    # Out of nowhere the surer one keeps its name.
    unsure = (_hand("RIGHT", OPEN, R, score=0.6), _hand("RIGHT", OPEN, L, score=0.9))
    assert named(*unsure, before=()) == ["LEFT", "RIGHT"]
    assert named(right, left, before=()) == ["RIGHT", "LEFT"]
    assert named(left, before=()) == ["LEFT"] and named(before=()) == []


@pytest.mark.parametrize("wrong", [1, 2, 3])
def test_a_lost_hand_and_a_wrong_name_do_not_turn_a_grip_into_a_click(wrong):
    """Found by review: for a frame only the helper is seen, and under the other name."""
    stage = Stage()
    _taken(stage)
    for _ in range(wrong):
        stage.step([_hand("RIGHT", SHUT, L)])
    stage.run(25, (OPEN, R), (SHUT, L))
    assert stage.events == []
    assert stage.frames[-1].grip.state == MOVE and stage.frames[-1].grip.number == 1


def test_a_wrong_first_name_is_corrected_and_nothing_is_clicked_meanwhile():
    stage = Stage()
    stage.step([_hand("RIGHT", OPEN, L)])  # the left hand, seen first and taken for the right
    for _ in range(4):
        stage.run(10, (OPEN, R), (SHUT, L))
        stage.run(8, (OPEN, R), (OPEN, L))
    assert stage.events == []
    assert stage.frames[-1].grip.number >= 3  # at most the first pinch came too early


def test_a_detector_that_calls_both_hands_the_same_does_not_block_clicks():
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.step([_hand("LEFT", OPEN, R), _hand("RIGHT", OPEN, L)])  # contradicted once
    for _ in range(3):
        for shape, frames in ((SHUT, 10), (OPEN, 8)):
            for _ in range(frames):
                stage.step([_hand("RIGHT", shape, R), _hand("RIGHT", OPEN, L)])
    assert stage.events == ["LEFT_DOWN", "LEFT_UP"] * 3


@pytest.mark.parametrize("missed", [1, 2, 4, 6])
@pytest.mark.parametrize("after", [0, 1, 2])
def test_losing_the_lead_before_a_grip_does_not_make_it_a_click(missed, after):
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.run(missed, None, (OPEN, L))
    stage.run(after, (OPEN, R), (OPEN, L))
    stage.run(15, (OPEN, R), (SHUT, L))
    stage.run(8, (OPEN, R), (OPEN, L))
    assert stage.events == []


def test_missed_frames_do_not_make_clicks_and_hardly_let_go():
    pick, held, wanted = np.random.default_rng(3), 0, 0
    for _ in range(6):
        stage = Stage()
        for _ in range(8):
            for shape, frames in ((OPEN, 12), (SHUT, 30)):
                for _ in range(frames):
                    hands = [_hand("RIGHT", OPEN, R), _hand("LEFT", shape, L)]
                    frame = stage.step([h for h in hands if pick.random() > 0.02])
                    wanted += shape == SHUT
                    held += frame.grip.holding
        assert stage.events == []
    assert held / wanted > 0.85


def test_the_left_hand_alone_can_still_do_everything():
    stage = Stage()
    stage.run(8, None, (OPEN, L))
    stage.run(12, None, (SHUT, L))
    stage.run(8, None, (OPEN, L))
    assert stage.events == ["LEFT_DOWN", "LEFT_UP"]


def test_a_press_that_waits_is_not_let_through_by_a_hand_that_is_gone():
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.run(3, (SHUT, R), (OPEN, L))
    stage.run(10, None, (OPEN, L))
    assert stage.events == []


def test_a_leap_of_a_hand_changes_no_size():
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.run(10, (SHUT, R), (SHUT, L))
    frames = stage.run(2, (SHUT, R - 0.25), (SHUT, L)) + stage.run(15, (SHUT, R), (SHUT, L))
    assert _growth(frames) == pytest.approx(1.0, abs=0.01)


def test_grips_are_counted_on_when_tracking_was_off():
    stage = Stage(capabilities=(capabilities := CapabilitySet(window_control=True)))
    _taken(stage)
    capabilities.request({Capability.HAND_TRACKING: False})
    stage.run(2, (OPEN, R), (OPEN, L))
    capabilities.request({Capability.HAND_TRACKING: True, Capability.WINDOW_CONTROL: True}, confirmed=True)
    assert _taken(stage)[-1].grip.number == 2


def test_the_state_says_pressed_only_when_the_button_is():
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    for f in stage.run(12, (SHUT, R), (OPEN, L)):
        assert (f.interaction == "PRESSED") == (f.button_state == "DOWN")
    stage, _ = _stretch(0.0, 5)
    after = stage.run(8, (SHUT, R), (OPEN, L))
    assert after[-1].interaction != "PRESSED"


def test_one_hand_seen_twice_is_one_and_still_clicks():
    stage = Stage()
    for shape, frames in ((OPEN, 8), (SHUT, 12), (OPEN, 8)):
        for i in range(frames):
            twice = [_hand("RIGHT", shape, R), _hand("LEFT", shape, R + 0.02, score=0.96)]
            frame = stage.step(twice if i % 4 else twice[::-1])
            assert not frame.grip.holding
    assert stage.events == ["LEFT_DOWN", "LEFT_UP"]


def test_a_detector_that_swaps_the_names_does_not_disturb_a_grip():
    stage = Stage()
    _taken(stage)
    for i in range(12):
        a, b = ("LEFT", "RIGHT") if i % 3 == 0 else ("RIGHT", "RIGHT") if i % 3 == 1 else ("RIGHT", "LEFT")
        frame = stage.step([_hand(a, OPEN, R), _hand(b, SHUT, L)])
        assert frame.grip.state == MOVE and frame.grip.number == 1
        assert abs(frame.grip.dx) < 0.01


# -- the virtual windows ----------------------------------------------------------------------


def test_the_window_under_the_cursor_is_taken_carried_and_stretched():
    desk = VirtualDesk()
    under = next(w for w in desk.windows if w.name == "Notes")
    desk.update(GripFrame(MOVE, 1), (0.2, 0.3))
    assert desk.held is under and desk.windows[-1] is under
    x, w, middle = under.x, under.w, under.x + under.w / 2.0
    desk.update(GripFrame(MOVE, 1, dx=0.1), (0.3, 0.3))
    assert under.x == pytest.approx(x + 0.1)
    desk.update(GripFrame(STRETCH, 1, scale=1.1), (0.3, 0.3))
    assert under.w == pytest.approx(w * 1.1) and under.x + under.w / 2.0 == pytest.approx(middle + 0.1)
    desk.update(GripFrame(IDLE, 1), (0.3, 0.3))
    assert desk.held is None
    desk.update(GripFrame(MOVE, 2, dx=0.1), (0.02, 0.98))  # no window there
    assert desk.held is None


def test_a_virtual_window_stays_within_reach():
    desk, pick = VirtualDesk(), np.random.default_rng(1)
    desk.update(GripFrame(MOVE, 1), (0.2, 0.3))
    one = desk.held
    for _ in range(500):
        desk.update(GripFrame(STRETCH, 1, *pick.uniform(-0.2, 0.2, 2), pick.uniform(0.8, 1.25)), None)
        assert one.x < 0.95 and one.x + one.w > 0.05 and 0.0 <= one.y < 0.95
        assert min(one.w, one.h) > 0.119 and max(one.w, one.h) < 0.951


def test_the_preview_shows_windows_and_state():
    desk = VirtualDesk()
    stage = Stage()
    frames = _taken(stage)

    def draw(**about):
        return DebugView().draw(np.zeros((720, 1280, 3), dtype=np.uint8), [], {}, 30.0, 1.0, 1.0, **about)

    plain = draw()
    idle = draw(two_hands=True, grip=GripFrame(), virtual_windows=tuple(desk.windows))
    held = draw(
        two_hands=True, grip=frames[-1].grip, virtual_windows=tuple(desk.windows), virtual_held=desk.windows[0]
    )
    assert (plain != idle).any() and (idle != held).any()
    off = desk.windows[0]
    off.x, off.y = -0.3, 0.99  # partly or wholly outside
    draw(two_hands=True, virtual_windows=tuple(desk.windows))


# -- throwing --------------------------------------------------------------------------


def _swung(move, *, frames=5, after=8, still=0, lead=OPEN, helper=(OPEN,), size=0.5, mirror=False):
    """Take hold, swing the lead by ``move`` per frame, let go meanwhile."""
    stage = Stage(mirror=mirror)
    x, y = (0.15 if move[0] > 0.0 else 0.4), 0.5
    stage.run(8, (OPEN, x), (OPEN, L), size=size)
    stage.run(8, (OPEN, x), (SHUT, L), size=size)

    def step(moving, left):
        nonlocal x, y
        if moving:
            x, y = x + move[0], y + move[1]
        hands = [_hand("RIGHT", lead, x, y, size)]
        if left is not None:
            hands.append(_hand("LEFT", left, L, size=size))
        stage.step(hands)

    for _ in range(frames):
        step(True, SHUT)
    for _ in range(still):
        step(False, SHUT)
    for i in range(after):
        step(not still, helper[min(i, len(helper) - 1)])
    return stage


def _thrown(stage):
    return [f.grip.thrown for f in stage.frames if f.grip.thrown]


FAST = 0.036  # per frame: 1.1 picture widths, or 5.4 hand sizes, a second


@pytest.mark.parametrize("move, where", [((FAST, 0), RIGHT), ((-FAST, 0), LEFT), ((0, -2 * FAST), UP), ((0, 2 * FAST), DOWN)])
def test_letting_go_in_a_swing_throws_it_that_way(move, where):
    stage = _swung(move)
    assert _thrown(stage) == [where]
    assert stage.frames[-1].grip.state == IDLE and stage.events == []


def test_in_a_mirrored_picture_it_flies_where_the_cursor_goes():
    stage = _swung((FAST, 0.0), mirror=True)
    assert _thrown(stage) == [LEFT] and sum(f.cursor.cursor_dx for f in stage.frames) < 0


@pytest.mark.parametrize("why, options", [
    ("carried with care", {"move": (0.008, 0.0)}),
    ("stopped before letting go", {"move": (FAST, 0.0), "still": 6}),
    ("slanting", {"move": (FAST, 1.8 * FAST)}),
    ("the helper is lost, not opened", {"move": (FAST, 0.0), "helper": (None,)}),
    ("a fist takes the hand back", {"move": (FAST, 0.0), "lead": FIST}),
    ("both hold it", {"move": (FAST, 0.0), "lead": SHUT}),
])
def test_what_is_no_throw(why, options):
    stage = _swung(**options)
    assert any(f.grip.holding for f in stage.frames), why
    assert _thrown(stage) == [] and stage.frames[-1].grip.state == IDLE


def test_far_away_the_same_swing_is_enough():
    """Half as large in the picture, half as fast in the picture."""
    assert _thrown(_swung((FAST / 2.0, 0.0), size=0.25)) == [RIGHT]
    assert _thrown(_swung((FAST / 2.0, 0.0))) == []


def test_a_missed_frame_of_the_helper_does_not_spoil_a_throw():
    assert _thrown(_swung((FAST, 0.0), helper=(None, OPEN))) == [RIGHT]


@pytest.mark.parametrize("fps", [15, 24, 30, 60])
@pytest.mark.parametrize("carry", [0.0, 0.25])
def test_one_frame_in_the_wrong_place_throws_nothing(fps, carry):
    """Wherever that frame is, before or while the helper lets go."""
    for far in (0.06, 0.12, -0.06, -0.12):
        for bad in range(9):
            stage = Stage()
            stage.dt = 1.0 / fps
            _taken(stage)
            for i in range(14):
                x = R + carry / fps * i + (far if i == bad else 0.0)
                stage.step([_hand("RIGHT", OPEN, x), _hand("LEFT", SHUT if i < 5 else OPEN, L)])
            assert _thrown(stage) == [], (far, bad)


@pytest.mark.parametrize("fps", [15, 24, 30, 60])
def test_a_swing_is_one_at_every_frame_rate(fps):
    stage = Stage(mirror=False)
    stage.dt, x = 1.0 / fps, 0.1
    stage.run(8, (OPEN, x), (OPEN, L))
    stage.run(8, (OPEN, x), (SHUT, L))
    for i in range(round(0.4 * fps)):
        x += 1.2 / fps
        stage.step([_hand("RIGHT", OPEN, x), _hand("LEFT", SHUT if i < 0.2 * fps else OPEN, L)])
    assert _thrown(stage) == [RIGHT]


def test_a_helper_that_makes_a_fist_throws_nothing():
    assert _thrown(_swung((FAST, 0.0), helper=(FIST,))) == []


@pytest.mark.parametrize("off", [Capability.WINDOW_CONTROL, Capability.HAND_TRACKING])
def test_switching_off_is_told_to_whoever_moves_windows(off):
    switches = CapabilitySet()
    switches.request({Capability.WINDOW_CONTROL: True}, confirmed=True)
    stage = Stage(capabilities=switches)
    _taken(stage)
    assert stage.frames[-1].grip.holding and stage.frames[-1].grip.allowed
    switches.request({off: False})
    stage.run(1, (OPEN, R), (SHUT, L))
    assert not stage.frames[-1].grip.allowed and not stage.frames[-1].grip.holding


def test_a_throw_needs_a_grip_and_happens_once():
    pick = np.random.default_rng(3)
    thrown = 0
    for _ in range(40):
        stage, x, y = Stage(), 0.3, 0.5
        for _ in range(12):
            left = [OPEN, OPEN, SHUT, SHUT, SHUT, None][pick.integers(6)]
            right = [OPEN, OPEN, OPEN, OPEN, FIST, SHUT, None][pick.integers(7)]
            move = pick.uniform(-0.07, 0.07, 2)
            for _ in range(int(pick.integers(2, 9))):
                x, y = float(np.clip(x + move[0], 0.05, 0.55)), float(np.clip(y + move[1], 0.2, 0.8))
                hands = [_hand("RIGHT", right, x, y)] if right else []
                stage.step(hands + ([_hand("LEFT", left, 0.8)] if left else []))
        for before, frame in zip(stage.frames, stage.frames[1:], strict=False):
            if frame.grip.thrown:
                thrown += 1
                assert before.grip.state == MOVE and frame.grip.state == IDLE
                assert before.grip.number == frame.grip.number
                assert frame.button_state == "UP"
    assert thrown > 2


def test_virtual_windows_fly_to_the_side_fill_the_picture_and_come_back():
    desk, notes = VirtualDesk(), (0.10, 0.16, 0.26, 0.30)

    def throw(where, number, at):
        desk.update(GripFrame(IDLE, number - 1), at)
        desk.update(GripFrame(MOVE, number), at)
        assert desk.held is not None
        desk.update(GripFrame(IDLE, number, thrown=where), at)
        for _ in range(40):
            desk.update(GripFrame(IDLE, number), at)
        one = desk.windows[-1]
        assert one.name == "Notes" and one.target is None
        return one.x, one.y, one.w, one.h

    x, _, w, h = throw(RIGHT, 1, (0.2, 0.2))
    assert x > 0.5 and w < 0.5 and h > 0.9
    x, _, w, _ = throw(LEFT, 2, (0.95, 0.9))
    assert x < 0.05 and w < 0.5
    assert throw(UP, 3, (0.2, 0.9))[2] > 0.9
    assert throw(DOWN, 4, (0.5, 0.5)) == pytest.approx(notes)
    assert throw(DOWN, 5, (0.2, 0.2)) == pytest.approx(notes)  # nothing to go back to


# -- turning ------------------------------------------------------------------------------


def _wheel(per_frame, frames=20, *, mirror=False, grow=0.0):
    stage = Stage(mirror=mirror)
    _taken(stage)
    stage.run(8, (SHUT, R), (SHUT, L))
    for i in range(1, frames + 1):
        a, r = per_frame * i, 0.2 + grow * i
        dx, dy = r * math.cos(a), r * math.sin(a) / config.TWO_HANDS_UPRIGHT_SHARE
        stage.step([_hand("RIGHT", SHUT, 0.5 - dx, 0.5 - dy), _hand("LEFT", SHUT, 0.5 + dx, 0.5 + dy)])
    return sum(f.grip.turn for f in stage.frames), stage


@pytest.mark.parametrize("way", [1.0, -1.0])
def test_both_hands_turn_it_like_a_wheel(way):
    turned, _ = _wheel(0.03 * way)
    # All but the start, which could be a tremble, and what the smoothing is behind.
    assert 0.25 < turned * way < 0.6 - config.TWO_HANDS_TURN_START
    assert _wheel(0.03 * way, mirror=True)[0] == pytest.approx(-turned, abs=1e-6)


def test_carrying_and_stretching_a_little_askew_turns_nothing():
    assert _wheel(0.005)[0] == 0.0
    assert _wheel(0.0, grow=0.005)[0] == 0.0
    turned, stage = _wheel(0.03)
    assert all(f.grip.turn == 0.0 for f in stage.frames if f.grip.state != STRETCH) and turned


def test_how_a_grip_ended_is_told():
    assert _swung((FAST, 0.0)).frames[-1].grip.outcome == ""
    for options, words in (
        ({"move": (FAST, 0.0)}, "THROWN RIGHT, speed"), ({"move": (0.008, 0.0)}, "LET GO, speed 1."),
        ({"move": (FAST, 1.8 * FAST)}, "slanting"), ({"move": (0.0, 0.0), "helper": (None,)}, "ENDED: helper lost"),
    ):
        told = [f.grip.outcome for f in _swung(**options).frames if f.grip.outcome]
        assert len(told) == 1 and words in told[0], told


# -- no pictures for a while ----------------------------------------------------------------


@pytest.mark.parametrize("before", range(1, 7))
@pytest.mark.parametrize("told", [False, True])
def test_a_click_that_was_held_back_is_not_made_up_for_after_a_gap(before, told):
    stage = Stage()
    stage.run(8, (OPEN, R), (OPEN, L))
    stage.run(before, (SHUT, R), (OPEN, L))
    pressed = stage.events.count("LEFT_DOWN")
    stage.t += 5.0
    if told:
        stage.session.camera_silent()
    stage.run(12, (OPEN, R), (OPEN, L))
    assert stage.events.count("LEFT_DOWN") == pressed
    stage.run(10, (SHUT, R), (OPEN, L))  # and then clicks work again
    assert stage.events.count("LEFT_DOWN") == pressed + 1


@pytest.mark.parametrize("two_hands", [False, True])
@pytest.mark.parametrize("x", [R, R + 0.1, R + 0.3])
def test_a_hand_that_comes_back_closed_presses_nothing(two_hands, x):
    for name in ("RIGHT", "LEFT"):
        for closed_before in (0, 1, 2, 14):
            stage = Stage(two_hands=two_hands)
            stage.run(8, (OPEN, R), (OPEN, L) if two_hands else None)
            stage.run(closed_before, (SHUT, R), (OPEN, L) if two_hands else None)
            downs = stage.events.count("LEFT_DOWN")
            stage.t += 5.0
            for _ in range(30):
                stage.step([_hand(name, SHUT, x)])
            assert stage.events.count("LEFT_DOWN") == downs, (name, closed_before)
            assert stage.frames[-1].button_state == "UP"


@pytest.mark.parametrize("share, thrown", [(None, 0), (0.0, 1)])
def test_stopping_dead_and_letting_go_puts_it_down(monkeypatch, share, thrown):
    """And without that rule it would fly off: the test sees what it is for."""
    from holocontrol.virtual_owner import Camera, perform

    if share is not None:
        monkeypatch.setattr(config, "TWO_HANDS_THROW_GOING_SHARE", share)
    flew = sum(
        any(f.grip.thrown for f in perform("stop_dead", seed, Camera(hard=0.0))[1].frames)
        for seed in range(6)
    )
    assert (flew > 0) == bool(thrown)
