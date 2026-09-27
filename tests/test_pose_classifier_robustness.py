"""Pose-classifier robustness (docs/analysis/POSE_CLASSIFIER.md).

The user's real pose calibration (2026-09-27): OPEN_PALM 57% (confused with
POINT), POINT 76% (confused with FIST), FIST 98%, TWO_FINGER 96%. No raw
landmarks were recorded, so these tests reproduce the two mechanisms found
on a kinematic hand model (holocontrol.synthetic.make_posed_hand):

1. Definition cliff: a finger was either "extended" (PIP >= 145 deg) or not.
   An anatomically ordinary open hand with ring/pinky a little more flexed
   scored OPEN_PALM = 0 and fell to POINT/TWO_FINGER; a pointing index bent
   ~45-50 deg made the hand a FIST.
2. Noise: the PIP angle came from one ~2 cm segment pair, so millimetres of
   landmark noise swung it 8-14 deg (and biased it down) across that line,
   and the score EMA could only average 0/1 gate outcomes.

Each test here fails on the pre-fix classifier (verified against 1b13500).
"""

from __future__ import annotations

import math
import random
from collections import Counter

from holocontrol.gestures.geometry import (
    _equivalent_pip_angle,
    _pip_angle,
    compute_features,
)
from holocontrol.gestures.state_machine import HandGestureTracker
from holocontrol.synthetic import (
    _ANAT_FINGERS,
    FLEX_CURLED,
    _finger_chain_3d,
    make_posed_hand,
)
from holocontrol.vision.landmarks import Hand, Point3D

S = (0.0, 0.0, 0.0)
C = FLEX_CURLED


def fl(pip: float) -> tuple[float, float, float]:
    """Natural finger flexion: MCP 0.4x, DIP 0.6x the PIP bend."""
    return (pip * 0.4, pip, pip * 0.6)


OPEN = dict(index=fl(0), middle=fl(0), ring=fl(0), pinky=fl(0))
RELAXED_OPEN = dict(index=fl(10), middle=fl(15), ring=fl(35), pinky=fl(40))
FIST = dict(index=C, middle=C, ring=C, pinky=C)
LOOSE_FIST = dict(index=fl(70), middle=fl(75), ring=fl(80), pinky=fl(80))
POINT = dict(index=fl(15), middle=C, ring=C, pinky=C)
BENT_POINT = dict(index=fl(50), middle=C, ring=C, pinky=C)
TWO = dict(index=fl(15), middle=fl(15), ring=C, pinky=C)

ORIENTATIONS = [(p, y, r) for p in (-60, -30, 0, 30, 60) for y in (-45, 0, 45) for r in (0, 45)]


def _settle(flex, *, thumb="folded", pitch=0.0, yaw=0.0, roll=0.0, frames=10) -> str:
    tracker = HandGestureTracker()
    hand = make_posed_hand(flex, pitch=pitch, yaw=yaw, roll=roll, thumb=thumb)
    for _ in range(frames):
        reading = tracker.update(hand)
    return reading.pose.value


class _CorrelatedNoise:
    """Per-landmark AR(1) noise on the world landmarks (sd sigma metres)."""

    def __init__(self, sigma: float, rho: float, rng: random.Random) -> None:
        self.sigma, self.rho, self.rng = sigma, rho, rng
        self.state: list[list[float]] | None = None

    def apply(self, hand: Hand) -> Hand:
        k = math.sqrt(1 - self.rho**2)
        if self.state is None:
            self.state = [[self.rng.gauss(0, self.sigma) for _ in range(3)] for _ in range(21)]
        else:
            self.state = [[self.rho * v + k * self.rng.gauss(0, self.sigma) for v in p] for p in self.state]
        assert hand.world_landmarks is not None
        world = tuple(
            Point3D(p.x + n[0], p.y + n[1], p.z + n[2])
            for p, n in zip(hand.world_landmarks, self.state, strict=True)
        )
        return Hand(hand.points, hand.handedness, hand.score, world)


def _noisy_counts(flex, *, thumb="folded", sigma=0.003, rho=0.7, seed=3) -> Counter:
    rng = random.Random(seed)
    counts: Counter = Counter()
    for pitch, yaw, roll in ORIENTATIONS:
        clean = make_posed_hand(flex, pitch=pitch, yaw=yaw, roll=roll, thumb=thumb)
        noise, tracker = _CorrelatedNoise(sigma, rho, rng), HandGestureTracker()
        for i in range(25):
            reading = tracker.update(noise.apply(clean))
            if i >= 5:
                counts[reading.pose.value] += 1
    return counts


# --------------------------------------------------------------------- #
# Mechanism 1: definition cliffs
# --------------------------------------------------------------------- #


def test_a_relaxed_open_hand_is_never_read_as_point_or_fist():
    """The user's OPEN_PALM -> POINT confusion. OPEN_PALM itself stays strict
    (all four fingers extended) because it is the engage gesture, so a
    relaxed hand may read UNKNOWN -- the safe failure -- but never a
    confidently wrong POINT, and never the disengage FIST."""
    for pitch, yaw, roll in ORIENTATIONS:
        pose = _settle(RELAXED_OPEN, thumb="out", pitch=pitch, yaw=yaw, roll=roll)
        assert pose not in ("POINT", "FIST"), f"relaxed open hand read as {pose} at {(pitch, yaw, roll)}"


def test_a_lazy_v_is_never_an_open_palm():
    """Safety (input-safety review): ring and pinky half folded is a
    two-finger pose, not the engage gesture, in every orientation."""
    for bend in (40, 45, 50, 55):
        lazy_v = dict(index=fl(5), middle=fl(5), ring=(bend * 1.1, bend, bend * 0.6),
                      pinky=(bend * 1.1, bend, bend * 0.6))
        for thumb in ("out", "folded"):
            for pitch, yaw, roll in ORIENTATIONS:
                pose = _settle(lazy_v, thumb=thumb, pitch=pitch, yaw=yaw, roll=roll)
                assert pose != "OPEN_PALM", f"lazy V (ring/pinky {bend} deg) read as OPEN_PALM"


def test_an_under_read_fist_is_still_a_fist():
    """Safety: the disengage escape. A landmark model that under-reads a
    fist's flexion (all fingers only ~55-80 deg bent) must still give FIST
    as often as the pre-fix classifier did (28 of 30 orientations)."""
    for k in (0.8, 0.7, 0.6, 0.55):
        under = tuple(a * k for a in FIST["index"])
        hand = dict(index=under, middle=under, ring=under, pinky=under)
        hits = sum(_settle(hand, pitch=p, yaw=y, roll=r) == "FIST" for p, y, r in ORIENTATIONS)
        assert hits >= 28, f"under-read fist x{k}: FIST in only {hits}/30"


def test_a_pointing_index_bent_50_degrees_is_never_a_fist():
    """A FIST reading counts toward the disengage gesture."""
    for pitch, yaw, roll in ORIENTATIONS:
        pose = _settle(BENT_POINT, pitch=pitch, yaw=yaw, roll=roll)
        assert pose != "FIST", f"bent pointing index read as FIST at {(pitch, yaw, roll)}"


# --------------------------------------------------------------------- #
# Mechanism 2: landmark noise
# --------------------------------------------------------------------- #


def test_whole_finger_angle_matches_pip_angle_on_a_clean_finger():
    mcp, lengths = _ANAT_FINGERS["index"]
    for pip in (0, 20, 35, 60, 90):
        chain = _finger_chain_3d(mcp, lengths, (0.0, pip, pip * 0.6), 0.0)
        pts = [Point3D(0, 0, 0)] * 21
        pts[5:9] = chain
        estimate = _equivalent_pip_angle(tuple(pts), 5, 6, 7, 8)
        assert abs(estimate - (180 - pip)) < 1.0


def test_whole_finger_angle_is_far_less_noise_sensitive_than_the_pip_angle():
    rng = random.Random(1)
    clean = make_posed_hand(RELAXED_OPEN, thumb="out")
    pip_angles, equivalent = [], []
    for _ in range(400):
        hand = _CorrelatedNoise(0.003, 0.0, rng).apply(clean)
        w = hand.world_landmarks
        assert w is not None
        pip_angles.append(_pip_angle(w, 13, 14, 15))
        equivalent.append(_equivalent_pip_angle(w, 13, 14, 15, 16))

    def sd(xs):
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))

    assert sd(equivalent) < 0.6 * sd(pip_angles)


def test_noisy_landmarks_keep_every_pose_recognisable():
    """3 mm noise. Pre-fix, same seeds: correlated OPEN 53% / POINT 92% /
    TWO 86%; independent OPEN 52%. FIST was and must stay 100%."""
    floors = {"OPEN_PALM": 0.80, "FIST": 1.0, "POINT": 0.95, "TWO_FINGER": 0.95}
    cases = {"OPEN_PALM": (OPEN, "out"), "FIST": (FIST, "folded"),
             "POINT": (POINT, "folded"), "TWO_FINGER": (TWO, "folded")}
    for name, (flex, thumb) in cases.items():
        counts = _noisy_counts(flex, thumb=thumb)
        accuracy = counts[name] / sum(counts.values())
        assert accuracy >= floors[name], f"{name}: {accuracy:.0%} {dict(counts)}"
    independent = _noisy_counts(OPEN, thumb="out", rho=0.0)
    assert independent["OPEN_PALM"] / sum(independent.values()) >= 0.95


def test_noise_never_produces_a_false_engage_or_disengage_pose():
    """Safety: OPEN_PALM engages real output, FIST disengages it. Clear,
    non-ambiguous poses must never read as either under 4 mm noise."""
    for name, (flex, thumb) in {"FIST": (FIST, "folded"), "POINT": (POINT, "folded"),
                                "TWO_FINGER": (TWO, "folded"), "OPEN": (OPEN, "out")}.items():
        counts = _noisy_counts(flex, thumb=thumb, sigma=0.004)
        if name != "OPEN":
            assert counts["OPEN_PALM"] == 0, f"{name} read as OPEN_PALM {counts['OPEN_PALM']}x"
        if name != "FIST":
            assert counts["FIST"] == 0, f"{name} read as FIST {counts['FIST']}x"


def _longest_fist_run(flex, sigma: float, seed: int = 3) -> int:
    rng = random.Random(seed)
    longest = 0
    for pitch, yaw, roll in ORIENTATIONS:
        clean = make_posed_hand(flex, pitch=pitch, yaw=yaw, roll=roll)
        noise, tracker, run = _CorrelatedNoise(sigma, 0.7, rng), HandGestureTracker(), 0
        for i in range(60):
            pose = tracker.update(noise.apply(clean)).pose.value
            if i < 5:
                continue
            run = run + 1 if pose == "FIST" else 0
            longest = max(longest, run)
    return longest


def test_a_bent_pointing_index_can_never_hold_fist_long_enough_to_disengage():
    """An index bent 50 degrees sits near the curled line, so noise can flip
    single frames. What must never happen is a continuous FIST run as long as
    the disengage hold: the pre-fix classifier produced a 53-frame run at
    3 mm -- longer than the 45 frames (1.5 s) that turn control off."""
    from holocontrol import config

    disengage_frames = int(config.CONTROL_DISENGAGE_HOLD_SECONDS * 30)
    for sigma in (0.003, 0.004):
        assert _longest_fist_run(BENT_POINT, sigma) < disengage_frames // 2


# --------------------------------------------------------------------- #
# Non-regression: FIST and TWO_FINGER were already good
# --------------------------------------------------------------------- #


def test_a_tight_fist_is_still_a_fist_from_every_angle():
    for pitch, yaw, roll in ORIENTATIONS:
        assert _settle(FIST, pitch=pitch, yaw=yaw, roll=roll) == "FIST"


def test_a_loose_fist_is_recognised_at_least_as_often_as_before():
    """26 of these 30 orientations before the fix (the 4 misses, palm pitched
    60 degrees toward the camera, are a pre-existing limitation)."""
    hits = sum(_settle(LOOSE_FIST, pitch=p, yaw=y, roll=r) == "FIST" for p, y, r in ORIENTATIONS)
    assert hits >= 26


def test_two_finger_is_still_two_finger_from_every_angle():
    for pitch, yaw, roll in ORIENTATIONS:
        assert _settle(TWO, pitch=pitch, yaw=yaw, roll=roll) == "TWO_FINGER"


def test_pose_changes_are_reported_within_four_frames():
    tracker = HandGestureTracker()
    for _ in range(15):
        tracker.update(make_posed_hand(OPEN, thumb="out"))
    fist = make_posed_hand(FIST)
    frames = next(k for k in range(1, 30) if tracker.update(fist).pose.value == "FIST")
    assert frames <= 4


# --------------------------------------------------------------------- #
# The smoothing is for poses only
# --------------------------------------------------------------------- #


def test_pinch_channels_still_see_raw_landmarks():
    tracker = HandGestureTracker()
    for _ in range(5):
        tracker.update(make_posed_hand(OPEN, thumb="out"))
    moved = make_posed_hand(POINT)
    reading = tracker.update(moved)
    raw = compute_features(moved.points, moved.world_landmarks)
    assert reading.pinch_contact_2d == raw.pinch_contact_2d


def test_a_new_hand_after_a_loss_does_not_inherit_smoothed_landmarks():
    """The pose-landmark EMA is cleared on hand loss: an open palm, a lost
    hand, then a fist must report FIST as fast as a fresh tracker does."""
    fresh = HandGestureTracker()
    fist = make_posed_hand(FIST)
    fresh_frames = next(k for k in range(1, 20) if fresh.update(fist).pose.value == "FIST")
    tracker = HandGestureTracker()
    for _ in range(15):
        tracker.update(make_posed_hand(OPEN, thumb="out"))
    tracker.update(None)
    frames = next(k for k in range(1, 20) if tracker.update(fist).pose.value == "FIST")
    assert frames == fresh_frames


def test_averaging_a_rotating_straight_finger_keeps_it_straight():
    a = make_posed_hand(OPEN, thumb="out", pitch=0).world_landmarks
    b = make_posed_hand(OPEN, thumb="out", pitch=40).world_landmarks
    assert a is not None and b is not None
    avg = tuple(Point3D((p.x + q.x) / 2, (p.y + q.y) / 2, (p.z + q.z) / 2) for p, q in zip(a, b, strict=True))
    for mcp in (5, 9, 13, 17):
        assert _equivalent_pip_angle(avg, mcp, mcp + 1, mcp + 2, mcp + 3) > 175.0


# --------------------------------------------------------------------- #
# Recording and offline evaluation
# --------------------------------------------------------------------- #


def test_a_recording_evaluates_to_the_poses_that_were_held():
    from holocontrol.pose_eval import evaluate_recording, hand_record

    frames = []
    for name, (flex, thumb) in {"OPEN_PALM": (OPEN, "out"), "FIST": (FIST, "folded"),
                                "POINT": (POINT, "folded"), "TWO_FINGER": (TWO, "folded")}.items():
        hand = make_posed_hand(flex, thumb=thumb, yaw=20)
        frames += [{"pose_stage": name, "hands": [hand_record(hand)]}] * 120
    stages = evaluate_recording(frames)
    for name, collector in stages.items():
        classified = Counter(s.classified for s in collector.samples)
        assert classified[name] == len(collector.samples), (name, classified)


def test_live_calibration_and_replay_share_one_frame_step():
    import inspect

    from holocontrol.app import calibration_cli

    assert "observe_pose_frame" in inspect.getsource(calibration_cli._run_pose_stages)


def test_an_unwritable_pose_recording_fails_before_the_camera_opens(monkeypatch, tmp_path):
    """Input-safety review: an unwritable --trace path must not leave the
    camera or the hand model open."""
    from holocontrol.app import calibration_cli

    opened: list[int] = []

    def fake_camera(**_kwargs):
        opened.append(1)
        raise AssertionError("camera must not be opened")

    monkeypatch.setattr(calibration_cli, "Camera", fake_camera)
    bad = str(tmp_path / "no_such_dir" / "pose.jsonl")
    assert calibration_cli.run_pose_calibrate(0, record_path=bad) == 1
    assert calibration_cli.run_pinch_calibrate(0, calibrate_all=True, record_path=bad) == 1
    assert opened == []
