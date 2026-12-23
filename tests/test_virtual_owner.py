"""Every gesture, many times, by a made-up owner in front of a camera that errs."""

from __future__ import annotations

import pytest

from holocontrol import config
from holocontrol.replay import load_trace, replay
from holocontrol.synthetic import make_hand_3d
from holocontrol.two_hands_eval import evaluate
from holocontrol.virtual_owner import (
    FIST,
    GESTURES,
    PINCH,
    PROFILE,
    Camera,
    Owner,
    _shapes,
    carry,
    main,
    perform,
)


@pytest.mark.parametrize("name", list(GESTURES))
def test_with_a_perfect_camera_every_gesture_comes_out_right(name):
    assert all(perform(name, seed, Camera(hard=0.0, late=0.0))[0] for seed in range(4))


@pytest.mark.parametrize("name, at_least", [
    ("click", 9), ("double_click", 9), ("drag", 9), ("click_beside", 9), ("carry", 9), ("stretch", 9), ("throw", 8),
])
def test_with_an_ordinary_one_nearly_every_one_does(name, at_least):
    assert sum(perform(name, seed, Camera())[0] for seed in range(100, 110)) >= at_least


def test_moving_about_and_closing_the_hand_presses_nothing():
    for seed in range(8):
        right, owner = perform("look_around", seed, Camera())
        assert right, [f.button_event for f in owner.frames if f.button_event != "NONE"]


def test_no_careful_carry_ends_in_a_throw_even_with_a_bad_camera():
    for seed in range(25):
        owner = Owner(seed, Camera(hard=2.0), two_hands=True)
        owner.wait(0.5)
        carry(owner)
        assert not any(f.grip.thrown for f in owner.frames), seed


def test_the_hand_measures_like_the_real_owners():
    """docs/analysis/REAL_SESSION_2026_10.md: fists 1.56 and 0.33, pinches 0.12 to 0.30."""
    import random

    from holocontrol.gestures.state_machine import HandGestureTracker

    def measured(hand):
        return HandGestureTracker(profile=PROFILE).update(hand)

    gaps, reaches, contacts = [], [], []
    for seed in range(60):
        shapes = _shapes(random.Random(seed))
        fist = measured(shapes[FIST])
        gaps.append(fist.thumb_index_local_gap)
        reaches.append(fist.index_reach_3d)
        contacts.append(measured(shapes[PINCH]).pinch_contact_2d)
    assert sorted(gaps)[30] == pytest.approx(1.56, abs=0.15)
    assert sorted(reaches)[30] == pytest.approx(0.33, abs=0.03) and sorted(reaches)[54] < 0.45
    assert min(contacts) > 0.12 and max(contacts) < 0.30 < PROFILE.contact_enter_2d + 0.01
    assert make_hand_3d("pinch").world_landmarks is not None


def test_the_command_and_a_recording_that_the_other_tools_read(tmp_path, capsys):
    file = tmp_path / "made_up.jsonl"
    assert main(["--times", "1", "--hard", "0", "--gesture", "throw", "--write", str(file)]) == 0
    assert "throw" in capsys.readouterr().out
    header, frames = load_trace(file)
    assert [g.ended for g in evaluate(header, frames).grips] == ["let go"]
    assert replay(header, frames)[0].frames == len(frames)
    assert config.TWO_HANDS_THROW_SPEED > 0.0
