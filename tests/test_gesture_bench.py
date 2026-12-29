"""Gesture bench: the guided script and its scorecard (holocontrol.bench, bench_eval)."""

from __future__ import annotations

import pytest

from holocontrol import bench
from holocontrol.app.session import Session
from holocontrol.bench_eval import evaluate, format_scorecard
from holocontrol.synthetic import make_hand_3d
from holocontrol.trace import build_frame_record
from holocontrol.vision.landmarks import Hand, Point3D

OPEN = make_hand_3d("open_pinch")
PINCH = make_hand_3d("pinch")
FIST = make_hand_3d("fist")
FPS = 30.0
HEADER = {"mirror": True, "gesture_bench": True,
          "profile": {"contact_enter_2d": 0.2974, "contact_exit_2d": 0.3699,
                      "local_gap_enter": 1.0, "min_pose_score": 0.771, "pose_min_margin": 0.15}}


def shifted(h: Hand, dx: float) -> Hand:
    return Hand(tuple(Point3D(p.x + dx, p.y, p.z) for p in h.points), h.handedness, h.score,
                h.world_landmarks)


def test_position_walks_prep_then_stage_then_done():
    first = bench.STAGES[0]
    assert bench.position(0.0).stage == "prep"
    assert bench.position(bench.PREP_SECONDS + 0.1).stage == first.name
    assert bench.position(bench.total_seconds() + 1).stage == "done"
    pos = bench.position(bench.PREP_SECONDS + first.seconds + 0.5)
    assert pos.stage == "prep" and pos.upcoming == bench.STAGES[1] and pos.index == 2


def test_overlay_names_the_task_and_time_left():
    lines = bench.overlay_lines(bench.position(bench.PREP_SECONDS + 1.0))
    assert lines[0].startswith("BENCH 1/") and "left" in lines[0]
    assert lines[1] == bench.STAGES[0].instruction
    assert "DONE" in bench.overlay_lines(bench.position(1e6))[0]


def _stage_hands(name: str, n: int) -> list[Hand]:
    """What a cooperative user does in each stage, as synthetic hands."""
    if name in ("rest", "rest_end"):
        return [OPEN] * n
    if name == "move":
        return [shifted(OPEN, 0.1 * ((i % 60) / 60 - 0.5)) for i in range(n)]
    stage = next(s for s in bench.STAGES if s.name == name)
    if name == "click":
        gesture = [PINCH] * 4
    elif name == "double":
        gesture = [PINCH] * 3 + [OPEN] * 4 + [PINCH] * 3
    elif name == "drag":
        gesture = [PINCH] * 6 + [shifted(PINCH, 0.006 * k) for k in range(1, 30)]
    elif name == "clutch":
        gesture = [FIST] * 30
    elif name == "hold":
        gesture = [PINCH] * 66
    elif name == "drag_fist":
        moved = [shifted(PINCH, 0.006 * k) for k in range(1, 30)]
        gesture = [PINCH] * 6 + moved + [shifted(FIST, 0.17)] * 20
    else:
        return [OPEN] * n
    # Exactly `target` gestures, evenly spaced, open hand in between.
    slot = n // stage.target
    out: list[Hand] = []
    for _ in range(stage.target):
        out += gesture + [OPEN] * (slot - len(gesture))
    return (out + [OPEN] * n)[:n]


def _record_bench(stage_hands=_stage_hands) -> list[dict]:
    """A labelled trace of a whole bench, recorded the way the live loop does."""
    session = Session(button_enabled=True)
    frames, seq, t = [], 0, 0.0
    for stage in bench.STAGES:
        plan = [("prep", OPEN)] * int(bench.PREP_SECONDS * FPS)
        plan += [(stage.name, h) for h in stage_hands(stage.name, int(stage.seconds * FPS))]
        for label, hand in plan:
            t += 1 / FPS
            sf = session.step([hand], t, 1 / FPS, seq, cursor_position=(500.0, 500.0))
            rec = build_frame_record(seq=seq, t=t, dt=1 / FPS, fps=FPS, hands=[hand],
                                     readings=sf.readings, cursor=sf.cursor)
            rec["bench_stage"] = label
            frames.append(rec)
            seq += 1
    return frames


def test_a_cooperative_session_passes_every_stage():
    scores = evaluate(HEADER, _record_bench())
    card = format_scorecard(scores)
    assert all(s.verdict()[0] for s in scores), "\n".join(card)
    by = {s.name: s for s in scores}
    assert by["double"].doubles >= bench.STAGES[3].target - 1
    assert by["clutch"].clutches >= 4 and by["clutch"].downs == 0


def test_a_stage_with_unwanted_clicks_fails_and_says_why():
    def noisy(name: str, n: int) -> list[Hand]:
        if name == "rest":
            return ([PINCH] * 4 + [OPEN] * 26) * (n // 30)
        return _stage_hands(name, n)

    scores = {s.name: s for s in evaluate(HEADER, _record_bench(noisy))}
    ok, why = scores["rest"].verdict()
    assert not ok and "unwanted clicks" in why


def test_prep_frames_are_never_scored():
    def pinch_in_prep(name: str, n: int) -> list[Hand]:
        return _stage_hands(name, n)

    frames = _record_bench(pinch_in_prep)
    for f in frames:
        if f["bench_stage"] == "prep":
            f["hands"] = [build_frame_record(seq=0, t=0, dt=0, fps=0, hands=[PINCH],
                                             readings={}, cursor=Session().step([], 0, 0).cursor)
                          ["hands"][0]]
    total = sum(s.frames for s in evaluate(HEADER, frames))
    assert total == sum(int(s.seconds * FPS) for s in bench.STAGES)


def test_bench_eval_cli_scores_sets_and_sweeps(tmp_path, capsys):
    import json

    from holocontrol import config
    from holocontrol.bench_eval import main

    path = tmp_path / "bench.jsonl"
    with path.open("w") as fh:
        fh.write(json.dumps({"v": 1, "type": "header", **HEADER}) + "\n")
        for rec in _record_bench():
            fh.write(json.dumps({**rec, "v": 1, "type": "frame"}) + "\n")
    before = config.CURSOR_PRESS_LOCK_SLOP
    assert main([str(path)]) == 0
    assert f"{len(bench.STAGES)}/{len(bench.STAGES)} stages passed" in capsys.readouterr().out
    assert main([str(path), "--sweep", "CURSOR_PRESS_LOCK_SLOP=0.0,0.3"]) == 0
    out = capsys.readouterr().out
    assert "CURSOR_PRESS_LOCK_SLOP=0.0" in out and "CURSOR_PRESS_LOCK_SLOP=0.3" in out
    assert before == config.CURSOR_PRESS_LOCK_SLOP  # a sweep restores the constant


# -- in the owner's language --------------------------------------------------------------


def test_every_task_has_its_turkish_words_with_the_same_number():
    from holocontrol.bench_words import TURKISH

    tasks = (*bench.STAGES, *bench.TWO_HANDS_STAGES)
    assert {s.name for s in tasks} == set(TURKISH)
    for stage in tasks:
        if stage.target:
            assert str(stage.target) in TURKISH[stage.name], stage.name


def test_the_overlay_speaks_it_and_the_trace_does_not():
    pos = bench.position(bench.PREP_SECONDS + 1.0)
    english, turkish = bench.overlay_lines(pos), bench.overlay_lines(pos, language="tr")
    assert english[1] == bench.STAGES[0].instruction and "NOW" in english[0]
    assert "kaldı" in turkish[0] and turkish[1] != english[1]  # noqa: RUF001
    assert pos.stage == "rest"  # what the recording is labelled with


@pytest.mark.parametrize("told, language", [
    ("tr_TR.UTF-8", "tr"), ("en_US.UTF-8", "en"), ("de_DE", "en"), ("", None),
])
def test_the_language_of_the_computer(monkeypatch, told, language):
    from holocontrol.bench_words import language_of_the_system

    for name in ("LC_ALL", "LC_MESSAGES", "LANG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANG", told)
    assert language_of_the_system() in ((language,) if language else ("en", "tr"))
