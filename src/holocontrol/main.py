"""HoloControl entry point: vision + gesture debug prototype.

Pipeline:
    Camera -> HandLandmarker -> Hands -> GestureEngine -> debug render

Security posture (Phase 2/2.6):
* Frames are processed strictly in memory; nothing is written to disk.
* First-party code performs no runtime network access (the only fetch
  ever performed is the integrity-checked model download in
  vision.model_store).
* Third-party dependency: mediapipe is pinned to 0.10.21 (telemetry-free,
  verified by static symbol/string analysis and runtime observation).
  0.10.35+ wheels embed Google Clearcut/playlog telemetry; see
  docs/reports/PHASE_2_6_REPORT.md.
* No input injection: no Quartz/CGEvent/Accessibility anywhere.
* Calibration collects only numeric landmark-derived values; camera
  images are never stored.

Quit with 'q' or Ctrl-C while the debug window has focus.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import math
import sys
import time

import numpy as np

from holocontrol import config
from holocontrol.cursor import (
    CURSOR_CALIB_STAGES,
    CursorController,
    MotionStageCollector,
    TargetPanel,
    VirtualDragDemo,
    calibrate_cursor_motion,
)
from holocontrol.gestures.calibration import (
    StageCollector,
    calibrate,
    profile_from_json,
    profile_to_json,
    validate_sample,
)
from holocontrol.gestures.geometry import compute_features, hand_scale
from holocontrol.gestures.state_machine import GestureEngine
from holocontrol.gestures.types import Action
from holocontrol.platform import (
    ButtonController,
    ButtonDebugLatch,
    ButtonEvent,
    ClickSequenceTracker,
    DoubleClickReason,
    DragGate,
    OutputFailure,
    RealCursorDriver,
    ScreenMapper,
)
from holocontrol.stats import LatencyMeter, RateTracker
from holocontrol.vision.camera import Camera, CameraError
from holocontrol.vision.debug_view import DebugView
from holocontrol.vision.hand_tracker import HandTracker
from holocontrol.vision.landmarks import THUMB_TIP, Hand, Point3D, mirror_x

logger = logging.getLogger(__name__)


def _wait_for_new_frame(camera, last_sequence):
    """Block until the camera produces a fresh frame; returns (frame, t, seq)."""
    import cv2

    while True:
        frame, t, sequence = camera.latest()
        if frame is None or sequence == last_sequence:
            time.sleep(0.002)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return None, None, last_sequence
            continue
        return frame, t, sequence


class _DryRunOutput:
    """In-memory cursor backend for --real-cursor-dry-run.

    Never touches the OS: it just advances an internal position by the posted
    deltas (and clamps to geometry), so the mapping/arming path is exercised
    identically without a single CGEvent.  Used by tests as Opt.(fake).
    """

    def __init__(self, geometry) -> None:
        from holocontrol.platform.base import ScreenGeometry

        self.geometry: ScreenGeometry = geometry
        self._pos = (
            geometry.origin_x + geometry.width / 2.0,
            geometry.origin_y + geometry.height / 2.0,
        )
        self.moves: list[tuple[float, float]] = []
        self.drag_events: list[tuple[float, float]] = []
        self.warps: list[tuple[float, float]] = []

    def current_position_points(self):
        return self._pos

    def move_by(self, dx_points, dy_points, *, dragged=False):
        if not (math.isfinite(dx_points) and math.isfinite(dy_points)):
            return
        x, y = self._pos
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x + dx_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y + dy_points))
        if nx == x and ny == y:
            return  # already at the bound; no event (mirrors real backend)
        self._pos = (nx, ny)
        if dragged:
            self.drag_events.append((nx, ny))
        else:
            self.moves.append((dx_points, dy_points))

    def warp_to(self, x_points, y_points):
        if not (math.isfinite(x_points) and math.isfinite(y_points)):
            return
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y_points))
        self._pos = (nx, ny)
        self.warps.append((nx, ny))

    def close(self):
        pass


class _DryRunButtonOutput:
    """In-memory button backend for --real-cursor-dry-run.

    Records left_down()/left_up() calls (so the button pipeline runs
    identically) but posts NO CGEvent.  Also implements
    current_position_points() so drag distance can be measured.
    """

    def __init__(self) -> None:
        self.events: list[str] = []
        self._disabled = False
        self._pos = (500.0, 500.0)

    @property
    def disabled(self) -> bool:
        return self._disabled

    def current_position_points(self):
        return self._pos

    def left_down(self, click_state: int = 1) -> None:
        self.events.append(f"LEFT_DOWN({click_state})")

    def left_up(self, click_state: int = 1) -> None:
        self.events.append(f"LEFT_UP({click_state})")

    def disable(self) -> None:
        self._disabled = True

    def close(self) -> None:
        self._disabled = True


def run_loop(
    camera_device: int,
    mirror_preview: bool,
    gesture_debug: bool,
    profile=None,
    cursor_debug: bool = False,
    real_cursor: bool = False,
    real_cursor_dry_run: bool = False,
    real_left_click: bool = False,
    trace_path: str | None = None,
) -> int:
    """Blocking main loop. Returns a process exit code."""
    try:
        import cv2
    except ImportError as exc:
        print("opencv-python is not installed. Run: uv sync", file=sys.stderr)
        logger.error("cv2 import failed: %s", exc)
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

    fps_tracker = RateTracker(window_seconds=1.0)
    latency_meter = LatencyMeter(alpha=0.1)
    gesture_latency_meter = LatencyMeter(alpha=0.2)
    cursor_latency_meter = LatencyMeter(alpha=0.2)
    output_latency_meter = LatencyMeter(alpha=0.2)
    gesture_engine = GestureEngine(profile=profile)
    debug_view = DebugView(profile=profile)
    cursor_controller = CursorController()
    cursor_targets = TargetPanel()
    cursor_drag = VirtualDragDemo()
    last_sequence = -1
    prev_frame_t: float | None = None
    button_state_label = "UP"
    button_last_event = "NONE"
    button_down_age_ms = 0.0
    button_drag_dist = 0.0
    button_down_count = 0
    button_up_count = 0
    button_emergency_count = 0
    drag_event_count = 0
    current_click_state = 1
    click_seq_label = "NONE"
    click_last_clean_age_ms = 0.0
    dbl_reason = "FIRST_CLICK"
    dbl_age_ms = 0.0
    dbl_distance = 0.0
    drag_gate_engaged = False
    drag_suppressed = 0
    snap_count = 0
    primed = False

    # -- Phase 4.0 real cursor output (movement only) ----------------------
    real_driver = None
    real_backend = None
    real_mode_active = real_cursor or real_cursor_dry_run
    if real_mode_active:
        try:
            from holocontrol.platform.macos_cursor import create_output

            if real_cursor_dry_run:
                # Dry run: never constructs the real backend; only the mapping
                # + arming decision run, so no CGEvent is ever posted.  The
                # screen geometry is still read (read-only, no cursor motion)
                # so diagnostics reflect the real desktop bounds.
                from holocontrol.platform.macos_cursor import read_screen_geometry

                backend = None
                geometry = read_screen_geometry()
            else:
                backend = create_output()
                geometry = backend.geometry
            mapper = ScreenMapper(
                geometry, config.CURSOR_REAL_POINTS_PER_UNIT
            )
            real_driver = RealCursorDriver(
                mapper,
                backend if backend is not None else _DryRunOutput(geometry),
                stable_frames=config.CURSOR_REAL_ARM_STABLE_FRAMES,
                max_delta_points=config.CURSOR_REAL_MAX_DELTA_POINTS,
            )
            real_backend = backend
            mode_label = "DRY RUN" if real_cursor_dry_run else "REAL"
            print(f"REAL CURSOR MODE [{mode_label}]: "
                  f"screen {geometry.width:.0f}x{geometry.height:.0f} logical pts")
        except Exception as exc:
            print(f"real cursor unavailable, continuing VIRTUAL-only: {exc}",
                  file=sys.stderr)
            logger.error("real cursor initialization failed: %s", exc)
            real_driver = None
            real_backend = None

    # -- Phase 4.2 real LEFT MOUSE BUTTON (native click/hold/drag) ----------
    # A separate explicit opt-in; --real-cursor alone stays movement-only.
    button_controller: ButtonController | None = None
    button_backend: _DryRunButtonOutput | MacOSLeftButtonOutput | None = None
    button_latch: ButtonDebugLatch | None = None
    click_seq: ClickSequenceTracker | None = None
    button_enabled = real_left_click and real_mode_active
    if button_enabled:
        try:
            from holocontrol.platform.macos_cursor import MacOSLeftButtonOutput

            button_backend = (
                _DryRunButtonOutput() if real_cursor_dry_run else MacOSLeftButtonOutput()
            )
            button_controller = ButtonController()
            button_latch = ButtonDebugLatch(
                display_seconds=config.CURSOR_BUTTON_LAST_EVENT_DISPLAY_SECONDS
            )
            click_seq = ClickSequenceTracker(
                window_seconds=config.CURSOR_DOUBLE_CLICK_WINDOW_SECONDS,
                max_distance_points=config.CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS,
            )
            print(f"REAL LEFT BUTTON ENABLED"
                  f"{' [DRY RUN]' if real_cursor_dry_run else ''}")
        except Exception as exc:
            print(f"real button unavailable, button output DISABLED: {exc}",
                  file=sys.stderr)
            logger.error("real button init failed: %s", exc)
            button_controller = None
            button_backend = None

    drag_gate: DragGate | None = None
    if button_enabled:
        drag_gate = DragGate(config.CURSOR_DRAG_SLOP_POINTS)

    # -- T05: optional numeric session trace (one JSON line per frame) -----
    trace_writer = None
    if trace_path:
        from holocontrol.trace import TraceWriter

        trace_writer = TraceWriter(
            trace_path,
            header={
                "mirror": mirror_preview,
                "profile": (
                    {
                        "contact_enter_2d": profile.contact_enter_2d,
                        "contact_exit_2d": profile.contact_exit_2d,
                        "local_gap_enter": profile.local_gap_enter,
                    }
                    if profile is not None
                    else None
                ),
                "config": {
                    name: getattr(config, name)
                    for name in (
                        "CURSOR_BASE_GAIN",
                        "CURSOR_MIN_GAIN",
                        "CURSOR_MAX_GAIN",
                        "CURSOR_RELATIVE_SCALE",
                        "CURSOR_DEAD_ZONE",
                        "CURSOR_REAL_POINTS_PER_UNIT",
                        "CURSOR_ANCHOR_MODE",
                        "PINCH_ACTION_CONFIRM_FRAMES",
                        "PINCH_HOLD_EXIT_CONFIRM_FRAMES",
                        "CURSOR_DOUBLE_CLICK_WINDOW_SECONDS",
                        "CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS",
                        "CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS",
                    )
                },
                "real_cursor": bool(real_cursor),
                "real_left_button": bool(real_left_click),
            },
        )
        print(f"TRACE RECORDING -> {trace_path} (numbers only, no images)")

    logger.info("vision + gesture debug loop started")
    exit_code = 0
    try:
        while True:
            frame, t, sequence = camera.latest()
            if frame is None or sequence == last_sequence:
                time.sleep(0.002)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue
            last_sequence = sequence

            start = time.perf_counter()
            hands = tracker.detect(frame, t_ms=int(t * 1000))
            duration_ms = (time.perf_counter() - start) * 1000.0

            gesture_start = time.perf_counter()
            if click_seq is not None:
                _primed = click_seq.pending_within_window(time.monotonic())
                gesture_engine.set_primed(_primed)
                primed = _primed
            readings = gesture_engine.update(hands)
            gesture_duration_ms = (time.perf_counter() - gesture_start) * 1000.0

            display_hands = [
                Hand(mirror_x(h.points), h.handedness, h.score, h.world_landmarks)
                if mirror_preview else h
                for h in hands
            ]
            display_frame = (
                np.ascontiguousarray(frame[:, ::-1, :]) if mirror_preview else frame
            )

            if prev_frame_t is not None:
                dt = min(max(t - prev_frame_t, 0.0), 0.25)
            else:
                dt = 1.0 / 30.0
            prev_frame_t = t

            cursor_start = time.perf_counter()
            cursor_snapshot = cursor_controller.update(display_hands, readings, dt)
            cursor_duration_ms = (time.perf_counter() - cursor_start) * 1000.0
            # The drag/target actions follow the CONTROL hand (Phase 3.2),
            # not a hard-coded RIGHT, and hand loss fails the drag open.
            control = cursor_snapshot.control_hand or "RIGHT"
            primary = readings.get(control) or next(iter(readings.values()), None)
            cursor_action = (
                primary.action if primary is not None else None
            )
            if not cursor_snapshot.active:
                cursor_drag.force_release()
            elif cursor_action is not None:
                cursor_targets.update(cursor_snapshot.position, cursor_action)
            if cursor_action is not None and cursor_snapshot.active:
                cursor_drag.update(cursor_snapshot.position, cursor_action)

            # -- Phase 4.0 / 4.2.1: emit real movement (warp if button UP,
            # dragged event if button DOWN) ----
            real_frame = None
            dragged = button_controller is not None and button_controller.is_down
            if real_driver is not None:
                real_frame = real_driver.apply(
                    cursor_snapshot.movement_state,
                    cursor_snapshot.cursor_dx,
                    cursor_snapshot.cursor_dy,
                )
                if real_frame.emit and real_backend is not None:
                    send = True
                    if dragged and drag_gate is not None:
                        send = drag_gate.allow(*real_frame.delta_points)
                        if not send:
                            drag_suppressed += 1
                            drag_gate_engaged = drag_gate.engaged
                    if send:
                        output_start = time.perf_counter()
                        try:
                            real_backend.move_by(*real_frame.delta_points, dragged=dragged)
                            if dragged and real_cursor_dry_run:
                                drag_event_count += 1
                        except Exception as exc:
                            logger.error("real cursor post failed: %s", exc)
                            real_driver.disable(OutputFailure.POST_FAILED)
                        output_latency_meter.update(
                            (time.perf_counter() - output_start) * 1000.0
                        )
                if real_cursor_dry_run and real_frame.emit:
                    # Compact diagnostics: real current / norm delta /
                    # point delta / absolute target / bounds (no CGEvent).
                    print(
                        f"[dry-run] CURRENT=({real_frame.position_points[0]:.1f},"
                        f"{real_frame.position_points[1]:.1f}) "
                        f"NORM=({real_frame.delta_norm[0]:+.4f},"
                        f"{real_frame.delta_norm[1]:+.4f}) "
                        f"POINT=({real_frame.delta_points[0]:+.1f},"
                        f"{real_frame.delta_points[1]:+.1f}) "
                        f"TARGET=({real_frame.target_points[0]:.1f},"
                        f"{real_frame.target_points[1]:.1f}) "
                        f"BOUNDS={real_frame.bounds_points}"
                        f" DRAG={'YES' if dragged else 'no'}"
                    )

            # -- Phase 4.2: real LEFT MOUSE BUTTON (native click/hold/drag) ----
            button_frame = None
            if button_controller is not None and button_backend is not None:
                try:
                    button_pos = button_backend.current_position_points()
                except Exception:
                    button_pos = None
                now_mono = time.monotonic()
                button_frame = button_controller.on_action(
                    action=cursor_action or Action.NONE,
                    now=now_mono,
                    position=button_pos,
                )
                event = button_frame.event

                # Emergency-UP precedence: safety must never leave the button
                # stuck. Hand-loss / genuine ownership switch / mapping or
                # output disable all release immediately.
                emergency = button_controller.is_down and (
                    not cursor_snapshot.active
                    or (cursor_snapshot.movement_state == "HAND_SWITCH"
                        and cursor_snapshot.last_switch_reason == "OWNERSHIP_SWITCH")
                    or cursor_snapshot.movement_state == "MAPPING_GUARD"
                    or (real_driver is not None and real_driver.disabled)
                )

                if emergency:
                    # Best-effort UP exactly once, then force the controller UP.
                    if not real_cursor_dry_run:
                        try:
                            button_backend.left_up(click_state=current_click_state)
                        except Exception as exc:
                            logger.error("emergency button-up failed: %s", exc)
                    button_controller.force_up()
                    if click_seq is not None:
                        click_seq.invalidate(DoubleClickReason.CLEARED_ABORT)
                    if button_latch is not None:
                        button_latch.record("EMERGENCY_UP", button_frame.down_age_ms,
                                            button_frame.drag_dist_points, now_mono)
                    if drag_gate is not None:
                        drag_gate.on_button_up()
                    event = ButtonEvent.NONE
                else:
                    clean = button_frame.drag_dist_points <= config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS
                    if event is ButtonEvent.LEFT_DOWN:
                        # Determine clickState for this down/up pair now.
                        if click_seq is not None:
                            decision = click_seq.begin_down(now_mono, button_pos)
                            cs = decision.click_state
                            dbl_reason = decision.reason.value
                            dbl_age_ms = decision.age_ms
                            dbl_distance = decision.distance_points
                        else:
                            cs = 1
                            dbl_reason = "FIRST_CLICK"
                            dbl_age_ms = 0.0
                            dbl_distance = 0.0
                        current_click_state = cs
                        # Snap the promoted second click back to the first
                        # click's exact position so macOS sees two clicks at one
                        # point. Order matters: the warp happens BEFORE left_down,
                        # which reads the current position at emission time.
                        if (
                            config.CURSOR_DOUBLE_CLICK_SNAP_ENABLED
                            and cs == 2
                            and decision.first_position is not None
                            and real_backend is not None
                        ):
                            try:
                                real_backend.warp_to(*decision.first_position)
                                snap_count += 1
                            except Exception as exc:
                                logger.error("double-click snap failed: %s", exc)
                        if not real_cursor_dry_run:
                            try:
                                button_backend.left_down(click_state=cs)
                            except Exception as exc:
                                logger.error("left_down failed: %s", exc)
                                button_controller.disable()
                                button_backend.disable()
                                event = ButtonEvent.NONE
                            else:
                                if drag_gate is not None:
                                    drag_gate.on_button_down()
                    elif event is ButtonEvent.LEFT_UP:
                        # Complete the interaction: clean click seeds future
                        # double-click; a drag or failed interaction clears it.
                        if current_click_state == 2:
                            if click_seq is not None:
                                click_seq.invalidate(
                                    DoubleClickReason.CLEARED_AFTER_DOUBLE
                                )
                        elif clean:
                            if click_seq is not None:
                                click_seq.complete_clean_click(now_mono, button_pos)
                        else:
                            if click_seq is not None:
                                click_seq.invalidate(DoubleClickReason.CLEARED_DRAG)
                        if not real_cursor_dry_run:
                            try:
                                button_backend.left_up(click_state=current_click_state)
                            except Exception as exc:
                                logger.error("left_up failed: %s", exc)
                                # best-effort retry then disable
                                with contextlib.suppress(Exception):
                                    button_backend.left_up(click_state=current_click_state)
                                button_controller.disable()
                                button_backend.disable()
                            else:
                                if drag_gate is not None:
                                    drag_gate.on_button_up()
                    # Record to debug latch (dry-run uses WOULD_*).
                    if button_latch is not None and event is not ButtonEvent.NONE:
                        label = (
                            "WOULD_DOWN" if event is ButtonEvent.LEFT_DOWN and real_cursor_dry_run
                            else "WOULD_UP" if event is ButtonEvent.LEFT_UP and real_cursor_dry_run
                            else event.value
                        )
                        button_latch.record(label, button_frame.down_age_ms,
                                            button_frame.drag_dist_points, now_mono)

                # Refresh display state each frame.
                button_state_label = button_controller.state.value
                button_down_age_ms = button_frame.down_age_ms
                button_drag_dist = button_frame.drag_dist_points
                if click_seq is not None:
                    click_seq_label = ("SECOND" if current_click_state == 2 else
                                       ("FIRST" if click_seq.has_pending else "NONE"))
                    click_last_clean_age_ms = click_seq.age_since_last_ms(now_mono)
                if button_latch is not None:
                    view = button_latch.view(now_mono)
                    if view is not None:
                        button_last_event = view.event
                    else:
                        button_last_event = "NONE"
                    button_down_count = button_latch.down_count
                    button_up_count = button_latch.up_count
                    button_emergency_count = button_latch.emergency_count

            fps_tracker.update(t)
            latency_meter.update(duration_ms)
            gesture_latency_meter.update(gesture_duration_ms)
            cursor_latency_meter.update(cursor_duration_ms)

            if trace_writer is not None:
                from holocontrol.trace import build_frame_record

                trace_writer.write_frame(
                    build_frame_record(
                        seq=sequence,
                        t=t,
                        dt=dt,
                        fps=fps_tracker.fps,
                        hands=hands,
                        readings=readings,
                        cursor=cursor_snapshot,
                        real_frame=real_frame,
                        button=(
                            {
                                "state": button_state_label,
                                "event": button_frame.event.value if button_frame else "NONE",
                                "click_state": current_click_state,
                                "down_age_ms": button_down_age_ms,
                                "drag_dist": button_drag_dist,
                                "emergency_count": button_emergency_count,
                                "drag_gate_engaged": drag_gate_engaged,
                                "drag_suppressed": drag_suppressed,
                                "snap": snap_count,
                                "primed": primed,
                                "dbl_reason": dbl_reason,
                                "dbl_age_ms": dbl_age_ms,
                                "dbl_distance": dbl_distance,
                            }
                            if button_controller is not None
                            else None
                        ),
                    )
                )

            annotated = debug_view.draw(
                display_frame,
                display_hands,
                readings,
                fps_tracker.fps,
                latency_meter.avg_ms,
                gesture_latency_meter.avg_ms,
                gesture_debug=gesture_debug,
                cursor=cursor_snapshot,
                cursor_debug=cursor_debug,
                cursor_latency_ms=cursor_latency_meter.avg_ms,
                cursor_targets=cursor_targets,
                cursor_drag=cursor_drag,
                real_frame=real_frame,
                real_mode=real_mode_active,
                real_failure=real_driver.failure if real_driver is not None else None,
                output_latency_ms=output_latency_meter.avg_ms,
                button_enabled=button_enabled,
                button_state=button_state_label,
                button_last_event=button_last_event,
                button_down_age_ms=button_down_age_ms,
                button_drag_dist=button_drag_dist,
                button_down_count=button_down_count,
                button_up_count=button_up_count,
                button_emergency_count=button_emergency_count,
                drag_event_count=drag_event_count,
                drag_gate_engaged=drag_gate_engaged,
                drag_suppressed=drag_suppressed,
                snap_count=snap_count,
                primed=primed,
                click_seq_label=click_seq_label,
                click_state=current_click_state,
                click_last_clean_age_ms=click_last_clean_age_ms,
                dbl_reason=dbl_reason,
                dbl_age_ms=dbl_age_ms,
                dbl_distance=dbl_distance,
            )
            cv2.imshow(config.WINDOW_NAME, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("1"):
                cursor_controller.set_anchor_mode("PALM_CENTER")
                logger.info("anchor mode -> PALM_CENTER")
            elif key == ord("2"):
                cursor_controller.set_anchor_mode("INDEX_MCP")
                logger.info("anchor mode -> INDEX_MCP")
            elif key == ord("3"):
                cursor_controller.set_anchor_mode("INDEX_MCP_HYBRID")
                logger.info("anchor mode -> HYBRID")
    except KeyboardInterrupt:
        logger.info("interrupted by user")
    except Exception:
        logger.exception("unexpected error in vision loop")
        exit_code = 1
    finally:
        # Safety: never leave the OS mouse button held on exit (any reason).
        if button_controller is not None and button_backend is not None \
                and button_controller.is_down:
            with contextlib.suppress(Exception):
                button_backend.left_up()
            button_controller.force_up()
        try:
            if button_backend is not None:
                button_backend.close()
        except Exception:
            pass
        if real_backend is not None:
            with contextlib.suppress(Exception):
                real_backend.close()
        if trace_writer is not None:
            trace_writer.close()
            print(
                f"trace: {trace_writer.frames_written} frames -> {trace_path}"
                + (
                    f" (stopped: {trace_writer.stopped_reason})"
                    if trace_writer.stopped_reason
                    else ""
                )
            )
        camera.close()
        tracker.close()
        cv2.destroyAllWindows()

    logger.info(
        "session summary fps=%.1f avg_latency_ms=%.1f avg_gesture_latency_ms=%.3f "
        "avg_cursor_latency_ms=%.4f",
        fps_tracker.fps,
        latency_meter.avg_ms,
        gesture_latency_meter.avg_ms,
        cursor_latency_meter.avg_ms,
    )
    return exit_code


def run_pinch_calibrate(camera_device: int, save_profile: str | None = None) -> int:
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

    warmup = config.PINCH_CALIB_WARMUP_FRAMES
    sample_frames = config.PINCH_CALIB_SAMPLE_FRAMES

    stages = [
        ("FAR", "Thumb and index clearly APART (open hand)"),
        ("NEAR", "Fingers CLOSE but NOT touching"),
        ("TOUCH", "Thumb and index tips TOUCHING"),
    ]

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
                    ratio_finite=(features.pinch_contact_2d is not None
                                and bool(np.isfinite(features.pinch_contact_2d))),
                    local_finite=bool(np.isfinite(features.thumb_index_local_gap)),
                    point_jump=jump,
                )
                collector.observe_frame(
                    ok, reason, features.pinch_contact_2d,
                    features.thumb_index_local_gap,
                )

                status = ("warming up"
                          if collector.in_warmup
                          else f"{len(collector.samples)}/{sample_frames}")
                show_message(frame, f"SAMPLING: {stage_name}",
                             f"PINCH2D={features.pinch_contact_2d:.3f} "
                             f"LOCAL={features.thumb_index_local_gap:.3f} "
                             f"({status}, rejected={sum(collector.rejected.values())})")
                cv2.waitKey(1)

            global_samples[stage_name] = collector.samples
            local_samples[stage_name] = collector.local_samples
            rejected[stage_name] = collector.rejected
            print(f"  accepted={len(collector.samples)}\trejected={dict(collector.rejected)}")

        # -- Run the calibration pipeline (pure Python, testable). --
        result = calibrate(global_samples, local_samples)

        print("\n=== CALIBRATION RESULT ===\n")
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
            if save_profile:
                with open(save_profile, "w") as fh:
                    fh.write(profile_to_json(result.profile) + "\n")
                print(f"\n  Profile saved to {save_profile}")
        else:
            print("\n--- NO SAFE THRESHOLD RECOMMENDED ---")
            print(f"  Reason: {result.reason}")

        print("\nCalibration complete. Press any key to exit.")
        cv2.waitKey(0)

    except KeyboardInterrupt:
        print("\nCalibration interrupted.")
    finally:
        camera.close()
        tracker.close()
        cv2.destroyAllWindows()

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


def main() -> None:
    parser = argparse.ArgumentParser(description="HoloControl vision debug prototype")
    parser.add_argument("--device", type=int, default=config.CAMERA_DEVICE, help="camera index")
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="disable mirrored (selfie-view) preview",
    )
    parser.add_argument(
        "--gesture-debug",
        action="store_true",
        help="show detailed gesture scores, curl values, and contact distances",
    )
    parser.add_argument(
        "--cursor-debug",
        action="store_true",
        help="show virtual-cursor metrics, raw marker, active-region info, and trail",
    )
    parser.add_argument(
        "--real-cursor",
        action="store_true",
        help="REAL macOS cursor MOVEMENT ONLY (requires Accessibility permission). "
        "Never injects clicks/keys/drag/scroll.",
    )
    parser.add_argument(
        "--real-cursor-dry-run",
        action="store_true",
        help="exercise the real-cursor mapping/arming pipeline WITHOUT posting any "
        "CGEvent (no real cursor movement; for tests and validation).",
    )
    parser.add_argument(
        "--real-left-button",
        dest="real_left_click",
        action="store_true",
        help="REAL macOS LEFT MOUSE BUTTON via PINCH (down/hold/up => click, "
        "double-click, drag natively). Requires --real-cursor (or dry-run).",
    )
    parser.add_argument(
        "--real-left-click",
        dest="real_left_click",
        action="store_true",
        help="alias for --real-left-button (kept for compatibility).",
    )
    parser.add_argument(
        "--pinch-calibrate",
        action="store_true",
        help="run pinch threshold calibration mode",
    )
    parser.add_argument(
        "--cursor-calibrate",
        action="store_true",
        help="run cursor motion calibration mode (dead zone / acceleration)",
    )
    parser.add_argument(
        "--trace",
        type=str,
        default=None,
        metavar="PATH.jsonl",
        help="record a numeric session trace (landmarks and pipeline decisions, "
        "never images) for offline analysis and replay",
    )
    parser.add_argument(
        "--save-profile",
        type=str,
        default=None,
        metavar="PROFILE.json",
        help="with --pinch-calibrate, save the calibrated profile to PROFILE.json",
    )
    parser.add_argument(
        "--pinch-profile",
        type=str,
        default=None,
        metavar="PROFILE.json",
        help="load calibrated pinch thresholds (ENTER/EXIT/local gap) from PROFILE.json",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.pinch_calibrate:
        sys.exit(run_pinch_calibrate(args.device, save_profile=args.save_profile))

    if args.cursor_calibrate:
        sys.exit(run_cursor_calibrate(args.device))

    # --real-left-button (or its alias --real-left-click) requires a real-cursor
    # (movement) mode to drive it.
    if args.real_left_click and not (args.real_cursor or args.real_cursor_dry_run):
        print(
            "error: --real-left-button requires --real-cursor (or "
            "--real-cursor-dry-run).",
            file=sys.stderr,
        )
        sys.exit(2)

    profile = None
    if args.pinch_profile:
        try:
            with open(args.pinch_profile) as fh:
                profile = profile_from_json(fh.read())
            logger.info(
                "Using calibrated profile: enter=%s exit=%s local=%s",
                profile.contact_enter_2d,
                profile.contact_exit_2d,
                profile.local_gap_enter,
            )
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: could not load profile {args.pinch_profile}: {exc}", file=sys.stderr)
            sys.exit(1)

    sys.exit(
        run_loop(
            args.device,
            mirror_preview=not args.no_mirror,
            gesture_debug=args.gesture_debug,
            profile=profile,
            cursor_debug=args.cursor_debug,
            real_cursor=args.real_cursor,
            real_cursor_dry_run=args.real_cursor_dry_run,
            real_left_click=args.real_left_click,
            trace_path=args.trace,
        )
    )


if __name__ == "__main__":
    main()
