"""Pose-classifier evaluation on recorded landmarks (numbers only).

``--pose-calibrate --trace FILE`` records every pose-calibration frame's
landmarks together with the pose the user was holding. This module replays
such a recording through the pose classifier and prints the same confusion
matrix and verdicts the live calibration prints. Because the live calibration
and the replay share ``observe_pose_frame``, the same classifier code gives
the same report on the same frames. That is what makes a before/after
comparison on the user's own real hand possible: record once, then evaluate
any version of the classifier against that recording.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from holocontrol import config
from holocontrol.gestures.calibration import (
    POSE_NAMES,
    PoseStageCollector,
    calibrate_poses,
    render_pose_calibration_report,
    validate_sample,
)
from holocontrol.gestures.geometry import hand_scale
from holocontrol.gestures.state_machine import HandGestureTracker
from holocontrol.vision.landmarks import Hand, Point3D


def observe_pose_frame(
    pose_tracker: HandGestureTracker,
    collector: PoseStageCollector,
    hand: Hand | None,
    prev_point: Point3D | None,
) -> tuple[Point3D | None, str, float, float]:
    """One pose-calibration frame: classify, validate, record.

    Returns (prev_point, classified, winner_score, margin). The scores are
    the tracker's decision scores -- exactly what the runtime compares
    against min_pose_score / pose_min_margin -- so the thresholds derived
    from them are in the runtime's own units.
    """
    if hand is None:
        collector.observe_frame(False, "no_hand", None, None, None)
        pose_tracker.reset()
        return prev_point, "NONE", 0.0, 0.0

    jump = 0.0
    if prev_point is not None:
        jump = math.hypot(hand.points[0].x - prev_point.x, hand.points[0].y - prev_point.y)

    reading = pose_tracker.update(hand)
    classified = reading.pose.value
    scores = pose_tracker.decision_scores
    ranked = sorted(scores.values(), reverse=True)
    winner = ranked[0] if ranked else 0.0
    margin = winner - (ranked[1] if len(ranked) > 1 else 0.0)

    ok, reason = validate_sample(
        has_hand=True,
        tracking_confidence=hand.score,
        hand_scale_value=hand_scale(hand.points),
        ratio_finite=True,
        local_finite=True,
        point_jump=jump,
    )
    collector.observe_frame(ok, reason, scores, classified, margin)
    return hand.points[0], classified, winner, margin


def hand_record(hand: Hand) -> dict[str, Any]:
    return {
        "handedness": hand.handedness,
        "score": float(hand.score),
        "points": [[p.x, p.y, p.z] for p in hand.points],
        "world": [[p.x, p.y, p.z] for p in hand.world_landmarks] if hand.world_landmarks else None,
    }


def _hand_from_record(entry: dict[str, Any]) -> Hand:
    world = entry.get("world")
    return Hand(
        points=tuple(Point3D(*p) for p in entry["points"]),
        handedness=entry["handedness"],
        score=float(entry["score"]),
        world_landmarks=tuple(Point3D(*p) for p in world) if world else None,
    )


def evaluate_recording(frames: list[dict[str, Any]]) -> dict[str, PoseStageCollector]:
    """Replay recorded pose-calibration frames through the current classifier.

    Mirrors the live calibration: one tracker for the whole session, a fresh
    collector per stage with the same warm-up and sample count.
    """
    pose_tracker = HandGestureTracker()
    stages: dict[str, PoseStageCollector] = {}
    prev_point: Point3D | None = None
    for record in frames:
        stage = record.get("pose_stage")
        if stage not in POSE_NAMES:
            continue
        collector = stages.get(stage)
        if collector is None:
            collector = PoseStageCollector(
                stage, config.PINCH_CALIB_SAMPLE_FRAMES, config.PINCH_CALIB_WARMUP_FRAMES
            )
            stages[stage] = collector
            prev_point = None
        if collector.is_done:
            continue
        hands = record.get("hands") or []
        hand = _hand_from_record(hands[0]) if hands else None
        prev_point, _, _, _ = observe_pose_frame(pose_tracker, collector, hand, prev_point)
    return stages


def main(argv: list[str] | None = None) -> int:
    from holocontrol.replay import load_trace

    parser = argparse.ArgumentParser(
        prog="holocontrol-pose-eval",
        description="Evaluate the pose classifier on a recorded pose calibration "
        "(uv run holocontrol --pose-calibrate --trace FILE.jsonl ...).",
    )
    parser.add_argument("trace", help="pose-calibration recording (JSONL)")
    args = parser.parse_args(argv)

    path = Path(args.trace).expanduser()
    try:
        _header, frames = load_trace(path)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read {path}: {exc}", file=sys.stderr)
        return 1
    stages = evaluate_recording(frames)
    if not stages:
        print(
            "error: no pose-calibration frames in this file (record one with "
            "--pose-calibrate --trace FILE.jsonl).",
            file=sys.stderr,
        )
        return 1
    print(render_pose_calibration_report(calibrate_poses(stages)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
