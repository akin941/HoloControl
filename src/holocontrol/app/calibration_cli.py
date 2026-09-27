"""Pinch / cursor calibration CLIs (Phase 2/3 calibration flows).

Extracted from main.py (Phase 4.2.3 / T12).  Pure Python: no camera capture
inside the functions (the camera is opened here), no UI, no OS input.
"""

from __future__ import annotations

import dataclasses
import logging
import sys

import numpy as np

from holocontrol import config
from holocontrol.cursor import CursorController, MotionStageCollector
from holocontrol.cursor.calibration import (
    CURSOR_CALIB_STAGES,
    calibrate_cursor_motion,
)
from holocontrol.gestures.calibration import (
    PoseStageCollector,
    StageCollector,
    calibrate,
    calibrate_poses,
    profile_to_json,
    render_pose_calibration_report,
    validate_sample,
)
from holocontrol.gestures.geometry import compute_features, hand_scale
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.vision.camera import Camera, CameraError
from holocontrol.vision.hand_tracker import HandTracker
from holocontrol.vision.landmarks import THUMB_TIP, Hand, Point3D, mirror_x

logger = logging.getLogger(__name__)

def _wait_for_new_frame(camera, last_sequence):
    """Block until the camera produces a fresh frame; returns (frame, t, seq)."""
    import time

    import cv2

    while True:
        frame, t, sequence = camera.latest()
        if frame is None or sequence == last_sequence:
            time.sleep(0.002)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return None, None, last_sequence
            continue
        return frame, t, sequence



POSE_STAGES = [
    ("OPEN_PALM", "Open hand, fingers spread, facing the camera"),
    ("FIST", "Closed fist, thumb outside"),
    ("POINT", "Index finger extended, other fingers folded"),
    ("TWO_FINGER", "Index and middle extended, like a peace sign"),
]

_MOVE_INSTRUCTION = (
    "Rotate the wrist, change distance, drift across the frame while holding"
)


def _run_pose_stages(
    camera, tracker, show_message, _wait_for_new_frame_fn, last_sequence: int, recorder=None
):
    """Collect PoseStageCollector samples for the four static poses.

    Reuses the running camera/hand-tracker: the caller decides whether this
    follows a pinch calibration session (``--calibrate-all``) or runs alone
    (``--pose-calibrate``). Returns (stages, last_sequence) or (None, seq) on
    quit.

    Each frame goes through ``pose_eval.observe_pose_frame`` -- the same
    function ``holocontrol-pose-eval`` replays a recording with -- so a
    recording (``recorder``, a TraceWriter, numbers only) evaluates to the
    same report as the live session did.
    """
    import cv2

    from holocontrol.gestures.state_machine import HandGestureTracker
    from holocontrol.pose_eval import hand_record, observe_pose_frame

    warmup = config.PINCH_CALIB_WARMUP_FRAMES
    sample_frames = config.PINCH_CALIB_SAMPLE_FRAMES
    pose_tracker = HandGestureTracker()
    stages: dict[str, PoseStageCollector] = {}

    for stage_name, instruction in POSE_STAGES:
        print(f"--- {stage_name} ---")
        print(f"  {instruction}")
        print(f"  {_MOVE_INSTRUCTION} {stage_name.replace('_', ' ').lower()}.")
        print("  Position your hand, then press SPACE/ENTER to start sampling.")

        ready = False
        while not ready:
            frame, _t, sequence = _wait_for_new_frame_fn(camera, last_sequence)
            if frame is None:
                return None, last_sequence
            last_sequence = sequence
            show_message(
                frame, f"GET READY: {stage_name}",
                f"{_MOVE_INSTRUCTION} {stage_name}. Press SPACE/ENTER to begin.",
            )
            key = cv2.waitKey(1) & 0xFF
            if key in (ord(" "), 13):
                ready = True

        print(f"  Sampling {sample_frames} validated frames (after {warmup} warm-up frames)...")
        collector = PoseStageCollector(stage_name, sample_frames, warmup)
        prev_point = None

        while not collector.is_done:
            frame, _t, sequence = _wait_for_new_frame_fn(camera, last_sequence)
            if frame is None:
                return None, last_sequence
            last_sequence = sequence

            hands = tracker.detect(frame, t_ms=int(_t * 1000))
            hand = hands[0] if hands else None
            if recorder is not None:
                recorder.write_frame({
                    "pose_stage": stage_name,
                    "t": _t,
                    "hands": [hand_record(hand)] if hand is not None else [],
                })
            prev_point, classified, winner_score, margin = observe_pose_frame(
                pose_tracker, collector, hand, prev_point
            )
            if hand is None:
                status_text = f"waiting for hand ({len(collector.samples)}/{sample_frames})"
            else:
                status = (
                    "warming up" if collector.in_warmup
                    else f"{len(collector.samples)}/{sample_frames}"
                )
                status_text = (
                    f"classified={classified} winner={winner_score:.2f} margin={margin:.2f} "
                    f"({status}, rejected={sum(collector.rejected.values())})"
                )
            show_message(frame, f"SAMPLING: {stage_name}", status_text)
            cv2.waitKey(1)

        stages[stage_name] = collector
        print(f"  accepted={len(collector.samples)}\trejected={dict(collector.rejected)}")

    return stages, last_sequence


def _print_pose_report(pose_result) -> None:
    print()
    print(render_pose_calibration_report(pose_result))


def run_pose_calibrate(
    camera_device: int,
    save_profile: str | None = None,
    base_profile: CalibrationProfile | None = None,
    record_path: str | None = None,
) -> int:
    """Pose calibration mode: collect a confusion matrix and derive
    ``min_pose_score`` / ``pose_min_margin`` from real held-pose samples.

    ``base_profile`` lets an existing pinch-calibrated profile be extended
    with pose thresholds rather than replaced (used by ``--pose-calibrate
    --pinch-profile EXISTING.json``); when absent a fresh profile with only
    the pose fields set is produced.
    """
    try:
        import cv2
    except ImportError:
        print("opencv-python is not installed. Run: uv sync", file=sys.stderr)
        return 1

    # Opened first, so an unwritable path fails before any camera or model
    # resource exists that would then need releasing.
    try:
        recorder = _open_pose_recorder(record_path)
    except OSError as exc:
        print(f"error: cannot write {record_path}: {exc}", file=sys.stderr)
        return 1

    try:
        camera = Camera(device=camera_device)
    except CameraError as exc:
        _close_pose_recorder(recorder, record_path)
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tracker: HandTracker | None = None
    try:
        tracker = HandTracker()
    except Exception as exc:
        camera.close()
        _close_pose_recorder(recorder, record_path)
        print(f"error: hand tracker initialization failed: {exc}", file=sys.stderr)
        return 1

    def show_message(frame, message, sub=None):
        import numpy as np

        display = np.ascontiguousarray(frame[:, ::-1, :])
        cv2.putText(display, message, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if sub:
            cv2.putText(display, sub, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow(config.WINDOW_NAME, display)
        return display

    print("\n=== POSE CALIBRATION MODE ===")
    print("No images are saved to disk. Only numeric values are used.")
    print("Press SPACE/ENTER when you are in position for each stage.\n")

    try:
        stages, _last_sequence = _run_pose_stages(
            camera, tracker, show_message, _wait_for_new_frame, -1, recorder=recorder
        )
        if stages is None:
            return 1

        pose_result = calibrate_poses(stages)
        _print_pose_report(pose_result)

        base = base_profile or CalibrationProfile()
        merged = dataclasses.replace(
            base,
            min_pose_score=round(pose_result.min_pose_score, 4),
            pose_min_margin=round(pose_result.pose_min_margin, 4),
            pose_confusion=pose_result.confusion,
        )
        if save_profile:
            with open(save_profile, "w") as fh:
                fh.write(profile_to_json(merged) + "\n")
            print(f"\n  Profile saved to {save_profile}")

        print("\nCalibration complete. Press any key to exit.")
        cv2.waitKey(0)
    except KeyboardInterrupt:
        print("\nCalibration interrupted.")
    finally:
        camera.close()
        tracker.close()
        cv2.destroyAllWindows()
        _close_pose_recorder(recorder, record_path)

    return 0


def _open_pose_recorder(record_path: str | None):
    """TraceWriter for pose-calibration landmarks, or None. Numbers only."""
    if not record_path:
        return None
    from holocontrol.trace import TraceWriter

    print(f"Recording numeric hand landmarks (no images) to {record_path}")
    return TraceWriter(record_path, header={"kind": "pose_calibration"})


def _close_pose_recorder(recorder, record_path: str | None) -> None:
    if recorder is None:
        return
    recorder.close()
    print(
        f"\n  {recorder.frames_written} frames recorded to {record_path}; evaluate with:\n"
        f"    uv run holocontrol-pose-eval {record_path}"
    )


def run_pinch_calibrate(
    camera_device: int,
    save_profile: str | None = None,
    calibrate_all: bool = False,
    record_path: str | None = None,
) -> int:
    """Pinch calibration mode: collect clean FAR/NEAR/TOUCH samples.

    Stage flow per pose:
      1. Prompt the user to get ready.
      2. Wait for an explicit SPACE/ENTER confirmation ("hazirim").
      3. Discard PINCH_CALIB_WARMUP_FRAMES transition frames.
      4. Collect PINCH_CALIB_SAMPLE_FRAMES validated samples.

    Each frame is validated (hand present, confidence, finite scale,
    finite ratio, no large landmark jump).  No camera images are stored.
    """
    try:
        import cv2
    except ImportError:
        print("opencv-python is not installed. Run: uv sync", file=sys.stderr)
        return 1

    # Only the pose stages (--calibrate-all) are recorded. Opened before any
    # camera or model resource, so an unwritable path fails cleanly.
    try:
        recorder = _open_pose_recorder(record_path if calibrate_all else None)
    except OSError as exc:
        print(f"error: cannot write {record_path}: {exc}", file=sys.stderr)
        return 1

    try:
        camera = Camera(device=camera_device)
    except CameraError as exc:
        _close_pose_recorder(recorder, record_path)
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tracker: HandTracker | None = None
    try:
        tracker = HandTracker()
    except Exception as exc:
        camera.close()
        _close_pose_recorder(recorder, record_path)
        print(f"error: hand tracker initialization failed: {exc}", file=sys.stderr)
        return 1

    warmup = config.PINCH_CALIB_WARMUP_FRAMES
    sample_frames = config.PINCH_CALIB_SAMPLE_FRAMES

    # T19/T20: more stages after the index ones, reusing FAR as the far
    # distribution for every finger (the user should not hold their hand
    # open three times). Each stage name maps to which HandFeatures fields
    # it samples, so one loop below serves the index, middle, and ring
    # channels.
    stages = [
        ("FAR", "Thumb and index clearly APART (open hand)"),
        ("NEAR", "Fingers CLOSE but NOT touching"),
        ("TOUCH", "Thumb and index tips TOUCHING"),
        ("MIDDLE_NEAR", "Thumb CLOSE to the middle fingertip but NOT touching"),
        ("MIDDLE_TOUCH", "Thumb and MIDDLE fingertips TOUCHING"),
        ("RING_NEAR", "Thumb CLOSE to the ring fingertip but NOT touching"),
        ("RING_TOUCH", "Thumb and RING fingertips TOUCHING"),
    ]
    _STAGE_FEATURE = {
        "FAR": ("pinch_contact_2d", "thumb_index_local_gap"),
        "NEAR": ("pinch_contact_2d", "thumb_index_local_gap"),
        "TOUCH": ("pinch_contact_2d", "thumb_index_local_gap"),
        "MIDDLE_NEAR": ("middle_pinch_contact_2d", "thumb_middle_local_gap"),
        "MIDDLE_TOUCH": ("middle_pinch_contact_2d", "thumb_middle_local_gap"),
        "RING_NEAR": ("ring_pinch_contact_2d", "thumb_ring_local_gap"),
        "RING_TOUCH": ("ring_pinch_contact_2d", "thumb_ring_local_gap"),
    }

    global_samples: dict[str, list[float]] = {}
    local_samples: dict[str, list[float]] = {}
    rejected: dict[str, dict[str, int]] = {}

    def show_message(frame, message, sub=None):
        display = np.ascontiguousarray(frame[:, ::-1, :])
        cv2.putText(display, message, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)
        if sub:
            cv2.putText(display, sub, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1)
        cv2.imshow(config.WINDOW_NAME, display)
        return display

    print("\n=== PINCH CALIBRATION MODE ===")
    print("No frames are saved to disk. Only numeric landmark values are used.")
    print("Press SPACE/ENTER when you are in position for each stage.\n")

    last_sequence = -1

    def quit_now():
        camera.close()
        tracker.close()
        cv2.destroyAllWindows()
        return 1

    try:
        for stage_name, instruction in stages:
            print(f"--- {stage_name} ---")
            print(f"  {instruction}")
            print("  Position your hand, then press SPACE/ENTER to start sampling.")

            # -- Stage readiness gate: wait for the user to get ready. --
            ready = False
            while not ready:
                frame, _t, sequence = _wait_for_new_frame(camera, last_sequence)
                if frame is None:
                    return quit_now()
                last_sequence = sequence
                show_message(frame, f"GET READY: {stage_name}",
                             "Press SPACE/ENTER to begin sampling")
                key = cv2.waitKey(1) & 0xFF
                if key in (ord(" "), 13):  # SPACE or ENTER
                    ready = True

            # -- Collect validated samples (warm-up + sampling window). --
            print(f"  Sampling {sample_frames} validated frames "
                  f"(after {warmup} warm-up frames)...")

            collector = StageCollector(stage_name, sample_frames, warmup)
            prev_thumb: Point3D | None = None

            while not collector.is_done:
                frame, _t, sequence = _wait_for_new_frame(camera, last_sequence)
                if frame is None:
                    show_message(frame, "QUIT", "")
                    return quit_now()
                last_sequence = sequence

                hands = tracker.detect(frame, t_ms=int(_t * 1000))
                if not hands:
                    collector.observe_frame(False, "no_hand", None, None)
                    show_message(frame, f"SAMPLING: {stage_name}",
                                 f"waiting for hand ({len(collector.samples)}/{sample_frames})")
                    cv2.waitKey(1)
                    continue

                hand = hands[0]
                features = compute_features(hand.points, hand.world_landmarks)
                scale = hand_scale(hand.points)
                value_attr, local_attr = _STAGE_FEATURE[stage_name]
                value = getattr(features, value_attr)
                local = getattr(features, local_attr)

                jump = 0.0
                if prev_thumb is not None:
                    jump = float(np.hypot(
                        hand.points[THUMB_TIP].x - prev_thumb.x,
                        hand.points[THUMB_TIP].y - prev_thumb.y,
                    ))
                prev_thumb = hand.points[THUMB_TIP]

                ok, reason = validate_sample(
                    has_hand=True,
                    tracking_confidence=hand.score,
                    hand_scale_value=scale,
                    ratio_finite=(value is not None and bool(np.isfinite(value))),
                    local_finite=bool(np.isfinite(local)),
                    point_jump=jump,
                )
                collector.observe_frame(ok, reason, value, local)

                status = ("warming up"
                          if collector.in_warmup
                          else f"{len(collector.samples)}/{sample_frames}")
                show_message(frame, f"SAMPLING: {stage_name}",
                             f"CONTACT2D={value:.3f} LOCAL={local:.3f} "
                             f"({status}, rejected={sum(collector.rejected.values())})")
                cv2.waitKey(1)

            global_samples[stage_name] = collector.samples
            local_samples[stage_name] = collector.local_samples
            rejected[stage_name] = collector.rejected
            print(f"  accepted={len(collector.samples)}\trejected={dict(collector.rejected)}")

        # -- Run the calibration pipeline (pure Python, testable). calibrate()
        # only reads the FAR/NEAR/TOUCH keys, so passing the full 5-stage
        # dict is harmless for the index result.
        result = calibrate(global_samples, local_samples)

        # T19/T20: middle-finger (right click) and ring-finger (scroll)
        # calibration, remapping each finger's NEAR/TOUCH stages onto the
        # NEAR/TOUCH keys `calibrate()` expects and reusing the same FAR
        # distribution.
        def _finger_result(near_key: str, touch_key: str):
            if near_key not in global_samples or touch_key not in global_samples:
                return None
            g = {
                "FAR": global_samples["FAR"],
                "NEAR": global_samples[near_key],
                "TOUCH": global_samples[touch_key],
            }
            local = {
                "FAR": local_samples["FAR"],
                "NEAR": local_samples[near_key],
                "TOUCH": local_samples[touch_key],
            }
            return calibrate(g, local)

        middle_result = _finger_result("MIDDLE_NEAR", "MIDDLE_TOUCH")
        ring_result = _finger_result("RING_NEAR", "RING_TOUCH")

        print("\n=== CALIBRATION RESULT (INDEX / LEFT CLICK) ===\n")
        for stage in ("FAR", "NEAR", "TOUCH"):
            g = result.global_gap.get(stage)
            local = result.local_gap.get(stage)
            if g is None or not g.has_data():
                print(f"  {stage}: no valid data")
                continue
            print(f"  {stage}:")
            print(f"    accepted        = {g.n_raw}")
            print(f"    global median   = {g.raw_median:.4f} "
                  f"(p10={g.raw_p10:.4f} p90={g.raw_p90:.4f})")
            if g.n_outliers_removed:
                print(f"    global FILTERED = {g.filtered_median:.4f} "
                      f"(p10={g.filtered_p10:.4f} p90={g.filtered_p90:.4f}) "
                      f"[{g.n_outliers_removed} outliers removed]")
            else:
                print(f"    global (no outliers) = {g.filtered_median:.4f}")
            if local is not None and local.has_data():
                print(f"    local  median   = {local.filtered_median:.4f} "
                      f"(p10={local.filtered_p10:.4f} p90={local.filtered_p90:.4f})")
            print()

        print("--- SEPARABILITY ---")
        sep = result.separation
        print(f"  TOUCH p90 = {sep.touch_p90:.4f}\tNEAR p10 = {sep.near_p10:.4f}")
        print(f"  Gap (NEAR p10 - TOUCH p90) = {sep.gap:.4f}")
        print(f"  Rank: {sep.rank}")
        if sep.overlap_detected:
            print("  OVERLAP DETECTED: TOUCH and NEAR distributions overlap;")
            print("  raw thresholds would classify non-touching hands as PINCH.")

        if result.profile is not None:
            print("\n--- SUGGESTED THRESHOLDS (safe) ---")
            print(f"  ENTER  = {result.profile.contact_enter_2d:.4f}")
            exit_label = f"{result.profile.contact_exit_2d:.4f}"
            if result.exit_widened:
                exit_label += (
                    f"   (widened from {result.exit_widened_from:.4f})"
                )
            print(f"  EXIT   = {exit_label}")
            print(f"  LOCAL  = {result.profile.local_gap_enter:.4f}")
            print(f"  ENTER estimated NEAR false-positive rate = {sep.enter_fp_rate:.1%}")
            print(f"  ENTER estimated TOUCH recall            = {sep.enter_recall:.1%}")
            if result.noise_p90 > 0.0:
                print(f"  TOUCH frame-to-frame noise (p90) = {result.noise_p90:.4f}")
                print(
                    f"  required hysteresis gap          = "
                    f"{result.noise_required_gap:.4f}"
                )
            if result.degraded:
                print("  CALIBRATION DEGRADED: widened EXIT crosses NEAR median.")
            print("\n  Reason:")
            for line in result.reason.split(". "):
                if line.strip():
                    print(f"    - {line.strip()}.")
        else:
            print("\n--- NO SAFE THRESHOLD RECOMMENDED ---")
            print(f"  Reason: {result.reason}")

        if middle_result is not None:
            print("\n=== CALIBRATION RESULT (MIDDLE / RIGHT CLICK) ===\n")
            if middle_result.profile is not None:
                print("--- SUGGESTED THRESHOLDS (safe) ---")
                print(f"  ENTER  = {middle_result.profile.contact_enter_2d:.4f}")
                print(f"  EXIT   = {middle_result.profile.contact_exit_2d:.4f}")
                print(f"  LOCAL  = {middle_result.profile.local_gap_enter:.4f}")
                print("\n  Reason:")
                for line in middle_result.reason.split(". "):
                    if line.strip():
                        print(f"    - {line.strip()}.")
            else:
                print("--- NO SAFE THRESHOLD RECOMMENDED: right click stays DISABLED ---")
                print(f"  Reason: {middle_result.reason}")
                print(
                    "  A wrongly tuned right click opens context menus at random; "
                    "refusing to run is the safer default. Re-run calibration with "
                    "cleaner MIDDLE_NEAR/MIDDLE_TOUCH samples to enable it."
                )

        if ring_result is not None:
            print("\n=== CALIBRATION RESULT (RING / SCROLL) ===\n")
            if ring_result.profile is not None:
                print("--- SUGGESTED THRESHOLDS (safe) ---")
                print(f"  ENTER  = {ring_result.profile.contact_enter_2d:.4f}")
                print(f"  EXIT   = {ring_result.profile.contact_exit_2d:.4f}")
                print(f"  LOCAL  = {ring_result.profile.local_gap_enter:.4f}")
                print("\n  Reason:")
                for line in ring_result.reason.split(". "):
                    if line.strip():
                        print(f"    - {line.strip()}.")
            else:
                print("--- NO SAFE THRESHOLD RECOMMENDED: scroll stays DISABLED ---")
                print(f"  Reason: {ring_result.reason}")
                print(
                    "  A wrongly tuned scroll trigger would fire at random while the "
                    "hand is idle; refusing to run is the safer default. Re-run "
                    "calibration with cleaner RING_NEAR/RING_TOUCH samples to enable it."
                )

        profile_with_extras = None
        if result.profile is not None:
            profile_with_extras = dataclasses.replace(
                result.profile,
                middle_contact_enter_2d=(
                    round(middle_result.profile.contact_enter_2d, 4)
                    if middle_result is not None and middle_result.profile is not None
                    else None
                ),
                middle_contact_exit_2d=(
                    round(middle_result.profile.contact_exit_2d, 4)
                    if middle_result is not None and middle_result.profile is not None
                    else None
                ),
                middle_local_gap_enter=(
                    round(middle_result.profile.local_gap_enter, 4)
                    if middle_result is not None and middle_result.profile is not None
                    else None
                ),
                ring_contact_enter_2d=(
                    round(ring_result.profile.contact_enter_2d, 4)
                    if ring_result is not None and ring_result.profile is not None
                    else None
                ),
                ring_contact_exit_2d=(
                    round(ring_result.profile.contact_exit_2d, 4)
                    if ring_result is not None and ring_result.profile is not None
                    else None
                ),
                ring_local_gap_enter=(
                    round(ring_result.profile.local_gap_enter, 4)
                    if ring_result is not None and ring_result.profile is not None
                    else None
                ),
            )
            if save_profile and not calibrate_all:
                with open(save_profile, "w") as fh:
                    fh.write(profile_to_json(profile_with_extras) + "\n")
                print(f"\n  Profile saved to {save_profile}")

        if calibrate_all:
            if profile_with_extras is None:
                print(
                    "\n--calibrate-all requested pose stages too, but the pinch "
                    "calibration above was not separable, so no profile exists "
                    "to attach pose thresholds to. Skipping pose stages."
                )
            else:
                print("\nContinuing with pose stages for --calibrate-all...\n")
                pose_stages, last_sequence = _run_pose_stages(
                    camera, tracker, show_message, _wait_for_new_frame, last_sequence,
                    recorder=recorder,
                )
                if pose_stages is None:
                    print("\nCalibration interrupted during pose stages.")
                    return 1
                pose_result = calibrate_poses(pose_stages)
                _print_pose_report(pose_result)
                merged = dataclasses.replace(
                    profile_with_extras,
                    min_pose_score=round(pose_result.min_pose_score, 4),
                    pose_min_margin=round(pose_result.pose_min_margin, 4),
                    pose_confusion=pose_result.confusion,
                )
                if save_profile:
                    with open(save_profile, "w") as fh:
                        fh.write(profile_to_json(merged) + "\n")
                    print(f"\n  Combined pinch+pose profile saved to {save_profile}")

        print("\nCalibration complete. Press any key to exit.")
        cv2.waitKey(0)

    except KeyboardInterrupt:
        print("\nCalibration interrupted.")
    finally:
        camera.close()
        tracker.close()
        cv2.destroyAllWindows()
        _close_pose_recorder(recorder, record_path)

    return 0


def run_cursor_calibrate(camera_device: int) -> int:
    """Cursor motion calibration mode (Phase 3.2).

    Three numeric stages are collected on the One Euro filtered hand signal
    that the RELATIVE cursor actually consumes:

      STILL     -- hand held perfectly still  -> jitter  -> dead zone (p98)
      PRECISION -- slow, deliberate small moves -> slow speeds -> ACCEL_START
      FAST      -- quick side-to-side flicks    -> fast speeds -> ACCEL_FULL

    The flow mirrors the pinch calibrator: get ready, SPACE/ENTER to start,
    warm-up frames discarded, validated samples recorded.  Only numeric
    landmark-derived deltas are used; no camera images are stored.
    """
    try:
        import cv2
    except ImportError:
        print("opencv-python is not installed. Run: uv sync", file=sys.stderr)
        return 1

    try:
        camera = Camera(device=camera_device)
    except CameraError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tracker: HandTracker | None = None
    try:
        tracker = HandTracker()
    except Exception as exc:
        camera.close()
        print(f"error: hand tracker initialization failed: {exc}", file=sys.stderr)
        return 1

    warmup = config.CURSOR_CALIB_WARMUP_FRAMES
    sample_frames = config.CURSOR_CALIB_SAMPLE_FRAMES
    min_samples = config.CURSOR_CALIB_MIN_SAMPLES

    stages = [
        ("STILL", "Keep your hand PERFECTLY STILL (no movement)"),
        ("PRECISION", "Move SLOWLY in tiny, precise steps (as if aiming)"),
        ("FAST", "Make QUICK sweeping flicks side to side"),
    ]

    # Calibration controller: dead zone off so the snapshot exposes the raw
    # filtered hand deltas the pipeline would otherwise zero out.
    cal_controller = CursorController(
        tracking_mode="RELATIVE",
        anchor_mode="PALM_CENTER",
        dead_zone=0.0,
    )
    collectors: dict[str, MotionStageCollector] = {}

    def show_message(frame, message, sub=None):
        display = np.ascontiguousarray(frame[:, ::-1, :])
        cv2.putText(display, message, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)
        if sub:
            cv2.putText(display, sub, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1)
        cv2.imshow(config.WINDOW_NAME, display)
        return display

    def quit_now():
        camera.close()
        tracker.close()
        cv2.destroyAllWindows()
        return 1

    print("\n=== CURSOR MOTION CALIBRATION MODE ===")
    print("No frames are saved to disk. Only numeric landmark deltas are used.")
    print("Press SPACE/ENTER when you are in position for each stage.\n")

    last_sequence = -1
    prev_frame_t: float | None = None

    try:
        for stage_name, instruction in stages:
            print(f"--- {stage_name} ---")
            print(f"  {instruction}")
            print("  Position your hand, then press SPACE/ENTER to start sampling.")
            cal_controller.reset()

            # -- Stage readiness gate: wait for the user to get ready. --
            ready = False
            while not ready:
                frame, _t, sequence = _wait_for_new_frame(camera, last_sequence)
                if frame is None:
                    return quit_now()
                last_sequence = sequence
                show_message(frame, f"GET READY: {stage_name}",
                             "Press SPACE/ENTER to begin sampling")
                key = cv2.waitKey(1) & 0xFF
                if key in (ord(" "), 13):  # SPACE or ENTER
                    ready = True

            # -- Collect validated samples (warm-up + sampling window). --
            print(f"  Sampling {sample_frames} validated frames "
                  f"(after {warmup} warm-up frames)...")

            collector = MotionStageCollector(stage_name, sample_frames, warmup)
            prev_frame_t = None

            while not collector.is_done:
                frame, t, sequence = _wait_for_new_frame(camera, last_sequence)
                if frame is None:
                    show_message(frame, "QUIT", "")
                    return quit_now()
                last_sequence = sequence

                dt = (
                    min(max(t - prev_frame_t, 0.0), 0.25)
                    if prev_frame_t is not None
                    else 1.0 / 30.0
                )
                prev_frame_t = t

                hands = tracker.detect(frame, t_ms=int(t * 1000))
                # No gesture arbitration during motion calibration: the
                # controller runs in pure tracking so hand_dx/hand_dy are the
                # unfiltered-by-dead-zone filtered deltas we measure.
                snap = cal_controller.update(
                    [Hand(mirror_x(h.points), h.handedness, h.score, h.world_landmarks)
                     for h in hands],
                    {},
                    dt,
                )

                ok, reason = True, "ok"
                if not snap.active:
                    ok, reason = False, "no_hand"
                elif snap.outlier_rejected or snap.movement_state == "OUTLIER_REJECTED":
                    ok, reason = False, "outlier"
                elif snap.movement_state in ("FIST_CLUTCH", "HAND_SWITCH", "ANCHOR_UNAVAILABLE"):
                    ok, reason = False, "clutch_or_switch"
                elif not (np.isfinite(snap.hand_dx) and np.isfinite(snap.hand_dy)):
                    ok, reason = False, "nonfinite"

                collector.observe_frame(
                    ok, reason, snap.hand_dx, snap.hand_dy, dt
                )
                if ok and dt > 0:
                    live_speed = np.hypot(snap.hand_dx, snap.hand_dy) / dt
                else:
                    live_speed = 0.0

                status = ("warming up"
                          if collector.in_warmup
                          else f"{len(collector.displacements)}/{sample_frames}")
                show_message(frame, f"SAMPLING: {stage_name}",
                             f"SPEED={live_speed:2.3f}/s DISP={np.hypot(snap.hand_dx, snap.hand_dy):.4f} "
                             f"({status}, rejected={sum(collector.rejected.values())})")
                cv2.waitKey(1)

            collectors[stage_name] = collector
            print(f"  accepted={len(collector.displacements)}\t"
                  f"rejected={dict(collector.rejected)}")
            if len(collector.displacements) < min_samples:
                print(f"  WARNING: stage produced only "
                      f"{len(collector.displacements)}/{min_samples} required samples.")

        # -- Run the motion-calibration pipeline (pure Python). --
        result = calibrate_cursor_motion(collectors)

        print("\n=== CURSOR MOTION CALIBRATION RESULT ===\n")
        if not result.has_data():
            print("  No valid samples collected for any stage.")
        else:
            for stage in CURSOR_CALIB_STAGES:
                s = result.stages.get(stage)
                if s is None or not s.has_data():
                    print(f"  {stage}: no valid data")
                    continue
                print(f"  {stage} (accepted={s.n_accepted}, "
                      f"rejected={dict(s.rejected) or '{}'}):")
                print(f"    displacement  p50={s.displacement_p50:.5f} "
                      f"p90={s.displacement_p90:.5f} p98={s.displacement_p98:.5f}")
                print(f"    speed         p10={s.speed_p10:.4f} "
                      f"p50={s.speed_p50:.4f} p90={s.speed_p90:.4f} "
                      f"max={s.speed_max:.4f} /s")
                if stage == "FAST" and s.active_fraction == s.active_fraction:
                    print(f"    active speed  {s.active_fraction:.0%} of frames above "
                          f"ACCEL_START; p50={s.active_p50:.4f} "
                          f"p75={s.active_p75:.4f} p90={s.active_p90:.4f} /s "
                          f"(turnaround low-tail excluded)")
                print()

            print("  Selection notes:")
            print("    - Side-to-side FAST flicks inherently contain direction-reversal")
            print("      frames (decelerate -> ~zero -> accelerate the other way); that")
            print("      low-speed tail never rejects the calibration.")
            print(f"    - ACCEL_START stays at the top of the PRECISION band; ACCEL_FULL "
                  f"= p{config.CURSOR_CALIB_ACCEL_FULL_PCT * 100:.0f} of the FULL FAST "
                  f"distribution (robust, no cherry-picking).")
            print()

            if result.dead_zone is not None:
                print(f"  DEAD ZONE       = {result.dead_zone:.5f} "
                      f"[config CURSOR_DEAD_ZONE]")
                if result.dead_zone_source:
                    print(f"    derivation: {result.dead_zone_source}")
            else:
                print("  DEAD ZONE: not recommended")
            if result.dead_zone_warning:
                print(f"    warning: {result.dead_zone_warning}")

            if result.accel_start is not None:
                print(f"  ACCEL_START     = {result.accel_start:.4f} /s "
                      f"[config CURSOR_ACCEL_START_SPEED]")
                if result.accel_start_source:
                    print(f"    derivation: {result.accel_start_source}")
                print(f"  ACCEL_FULL      = {result.accel_full:.4f} /s "
                      f"[config CURSOR_ACCEL_FULL_SPEED]")
                if result.accel_full_source:
                    print(f"    derivation: {result.accel_full_source}")
                if not result.accel_valid:
                    print(f"  ACCELERATION NOT RECOMMENDED: {result.accel_reason}")
            else:
                print("  ACCELERATION: not recommended")

            print(f"\n  Verdict: {result.reason}")

        print("\nCalibration complete. Press any key to exit.")
        cv2.waitKey(0)

    except KeyboardInterrupt:
        print("\nCursor calibration interrupted.")
    finally:
        camera.close()
        tracker.close()
        cv2.destroyAllWindows()

    return 0
