"""Tests for the scripted scenario harness (T24)."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from holocontrol.gestures.geometry import compute_features
from holocontrol.scenario import (
    Scenario,
    ScenarioError,
    generate_frames,
    run_scenario,
)
from holocontrol.scenario_cli import main as scenario_main

_CORPUS_DIR = Path(__file__).parent / "scenarios"


def _corpus_files() -> list[Path]:
    return sorted(_CORPUS_DIR.glob("*.json"))


def test_generator_produces_the_declared_frame_count():
    s = Scenario.from_dict({
        "name": "t",
        "fps": 30,
        "steps": [{"op": "hold", "pose": "open_palm", "frames": 5}],
        "expect": [],
    })
    frames = list(generate_frames(s))
    assert len(frames) == 5
    for hands, _t, dt, _seq in frames:
        assert len(hands) == 1
        assert dt == pytest.approx(1.0 / 30.0)


def test_pinch_step_produces_a_decreasing_contact_trajectory():
    s = Scenario.from_dict({
        "name": "t",
        "fps": 30,
        "steps": [
            {"op": "pinch", "close_frames": 6, "hold_frames": 1, "open_frames": 0},
        ],
        "expect": [],
    })
    contacts = []
    for hands, _t, _dt, _seq in generate_frames(s):
        features = compute_features(hands[0].points, hands[0].world_landmarks)
        contacts.append(features.pinch_contact_2d)
    closing = contacts[:6]
    assert all(b <= a for a, b in pairwise(closing)), closing


def test_jitter_is_deterministic_for_a_given_scenario_name():
    s = Scenario.from_dict({
        "name": "jitter_test",
        "fps": 30,
        "steps": [{"op": "hold", "pose": "open_palm", "frames": 20, "jitter": 0.01}],
        "expect": [],
    })
    a = [h[0].points for h, t, dt, seq in generate_frames(s)]
    b = [h[0].points for h, t, dt, seq in generate_frames(s)]
    assert a == b


def test_different_scenario_names_produce_different_jitter():
    def points_for(name):
        s = Scenario.from_dict({
            "name": name,
            "fps": 30,
            "steps": [{"op": "hold", "pose": "open_palm", "frames": 5, "jitter": 0.01}],
            "expect": [],
        })
        return [h[0].points for h, t, dt, seq in generate_frames(s)]

    assert points_for("scenario_a") != points_for("scenario_b")


def test_lose_hand_yields_frames_with_no_hands():
    s = Scenario.from_dict({
        "name": "t",
        "fps": 30,
        "steps": [{"op": "lose_hand", "frames": 3}],
        "expect": [],
    })
    frames = list(generate_frames(s))
    assert len(frames) == 3
    assert all(hands == [] for hands, t, dt, seq in frames)


def test_unknown_op_raises_scenario_error():
    s = Scenario.from_dict({
        "name": "t",
        "fps": 30,
        "steps": [{"op": "levitate", "frames": 3}],
        "expect": [],
    })
    with pytest.raises(ScenarioError):
        list(generate_frames(s))


def test_from_dict_requires_name_and_steps():
    with pytest.raises(ScenarioError):
        Scenario.from_dict({"fps": 30})


def test_from_json_rejects_invalid_json():
    with pytest.raises(ScenarioError):
        Scenario.from_json("{not json")


def test_matching_ignores_fields_absent_from_the_expectation():
    s = Scenario.from_dict({
        "name": "single_click_loose",
        "fps": 30,
        "steps": [
            {"op": "hold", "pose": "open_palm", "frames": 8},
            {"op": "pinch", "close_frames": 4, "hold_frames": 6, "open_frames": 8},
        ],
        # No click_state/reason constraint on the DOWN -- only that a
        # LEFT_DOWN happened at all.
        "expect": [
            {"event": "LEFT_DOWN"},
            {"event": "PINCH_START"},
            {"event": "LEFT_UP"},
            {"event": "PINCH_RELEASE"},
        ],
    })
    result = run_scenario(s)
    assert result.passed, result.diff


def test_matching_is_order_sensitive():
    s = Scenario.from_dict({
        "name": "wrong_order",
        "fps": 30,
        "steps": [
            {"op": "hold", "pose": "open_palm", "frames": 8},
            {"op": "pinch", "close_frames": 4, "hold_frames": 6, "open_frames": 8},
        ],
        "expect": [
            {"event": "PINCH_START"},
            {"event": "LEFT_DOWN"},
            {"event": "LEFT_UP"},
            {"event": "PINCH_RELEASE"},
        ],
    })
    result = run_scenario(s)
    assert not result.passed


def test_extra_events_fail_unless_allow_extra():
    base = {
        "name": "extra",
        "fps": 30,
        "steps": [
            {"op": "hold", "pose": "open_palm", "frames": 8},
            {"op": "pinch", "close_frames": 4, "hold_frames": 6, "open_frames": 8},
        ],
        "expect": [{"event": "LEFT_DOWN"}],
    }
    strict = Scenario.from_dict(dict(base))
    assert not run_scenario(strict).passed

    lenient = Scenario.from_dict({**base, "allow_extra": True})
    assert run_scenario(lenient).passed


def test_failure_output_names_the_step_and_shows_the_timeline():
    s = Scenario.from_dict({
        "name": "wrong_click_state",
        "fps": 30,
        "steps": [
            {"op": "hold", "pose": "open_palm", "frames": 8},
            {"op": "pinch", "close_frames": 4, "hold_frames": 6, "open_frames": 8},
        ],
        "expect": [{"event": "LEFT_DOWN", "click_state": 99}],
    })
    result = run_scenario(s)
    assert not result.passed
    joined = "\n".join(result.diff)
    assert "step 0" in joined
    assert "click_state" in joined
    assert "timeline:" in joined


@pytest.mark.parametrize("path", _corpus_files(), ids=lambda p: p.stem)
def test_every_scenario_in_the_corpus_passes(path: Path):
    scenario = Scenario.from_file(path)
    result = run_scenario(scenario)
    assert result.passed, "\n".join(result.diff)


def test_runner_exits_zero_when_every_scenario_passes():
    assert scenario_main([str(_CORPUS_DIR)]) == 0


def test_runner_exits_non_zero_on_a_failing_scenario(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text(
        '{"name": "bad", "fps": 30, '
        '"steps": [{"op": "hold", "pose": "open_palm", "frames": 3}], '
        '"expect": [{"event": "LEFT_DOWN"}]}'
    )
    assert scenario_main([str(bad)]) == 1


def test_runner_reports_a_missing_scenario_file():
    assert scenario_main(["/no/such/scenario.json"]) == 1
