"""Live loop: camera, window, keyboard, trace -- driven by a Session.

Extracted from main.py's 400-line run_loop (Phase 4.2.3 / T12).  The loop owns
the camera window, the keyboard, the trace file, the FPS and latency
meters, and the mirror flag; the per-frame pipeline lives in
holocontrol.app.session.Session.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import time

import numpy as np

from holocontrol import config
from holocontrol.app.outputs import DryRunButtonOutput, DryRunCursorOutput, RealOutput
from holocontrol.app.session import Session
from holocontrol.cursor import TargetPanel, VirtualDragDemo
from holocontrol.gestures.types import Action
from holocontrol.platform import (
    ButtonDebugLatch,
    ButtonEvent,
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
from holocontrol.vision.landmarks import Hand, mirror_x

logger = logging.getLogger(__name__)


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
    debug_view = DebugView(profile=profile)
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
    session = Session(profile=profile, mirror=mirror_preview, button_enabled=real_left_click)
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
                backend if backend is not None else DryRunCursorOutput(geometry),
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
    button_backend: DryRunButtonOutput | MacOSLeftButtonOutput | None = None
    button_latch: ButtonDebugLatch | None = None
    button_enabled = real_left_click and real_mode_active
    if button_enabled:
        try:
            from holocontrol.platform.macos_cursor import MacOSLeftButtonOutput

            button_backend = (
                DryRunButtonOutput() if real_cursor_dry_run else MacOSLeftButtonOutput()
            )
            button_latch = ButtonDebugLatch(
                display_seconds=config.CURSOR_BUTTON_LAST_EVENT_DISPLAY_SECONDS
            )
            print(f"REAL LEFT BUTTON ENABLED"
                  f"{' [DRY RUN]' if real_cursor_dry_run else ''}")
        except Exception as exc:
            print(f"real button unavailable, button output DISABLED: {exc}",
                  file=sys.stderr)
            logger.error("real button init failed: %s", exc)
            button_backend = None

    drag_gate: DragGate | None = None
    if button_enabled:
        drag_gate = DragGate(config.CURSOR_DRAG_SLOP_POINTS)

    real_output = RealOutput(
        enabled=real_mode_active,
        dry_run=real_cursor_dry_run,
        button_enabled=button_enabled,
    )
    real_output.install(
        real_cursor=real_backend,
        real_button=button_backend,
        drag_gate=drag_gate,
    )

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
            if prev_frame_t is not None:
                dt = min(max(t - prev_frame_t, 0.0), 0.25)
            else:
                dt = 1.0 / 30.0
            prev_frame_t = t
            if session.clicks is not None:
                _primed = session.clicks.pending_within_window(time.monotonic())
                session.engine.set_primed(_primed)
                primed = _primed
            sf = session.step(hands, t, dt, sequence)
            readings = sf.readings
            gesture_duration_ms = (time.perf_counter() - gesture_start) * 1000.0

            display_hands = [
                Hand(mirror_x(h.points), h.handedness, h.score, h.world_landmarks)
                if mirror_preview else h
                for h in hands
            ]
            display_frame = (
                np.ascontiguousarray(frame[:, ::-1, :]) if mirror_preview else frame
            )

            cursor_start = time.perf_counter()
            cursor_snapshot = session.controller.update(display_hands, sf.readings, dt)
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
            dragged = session.button is not None and session.button.is_down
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
            if session.button is not None and button_backend is not None:
                try:
                    button_pos = button_backend.current_position_points()
                except Exception:
                    button_pos = None
                now_mono = time.monotonic()
                button_frame = session.button.on_action(
                    action=cursor_action or Action.NONE,
                    now=now_mono,
                    position=button_pos,
                )
                event = button_frame.event

                # Emergency-UP precedence: safety must never leave the button
                # stuck. Hand-loss / genuine ownership switch / mapping or
                # output disable all release immediately.  The pure decision
                # lives in RealOutput so it is unit-testable.
                driver_disabled = real_driver is not None and real_driver.disabled
                emergency_info = real_output.emergency_reason(
                    cursor_snapshot, driver_disabled
                )
                emergency = (
                    session.button.is_down and emergency_info.triggered
                )

                if emergency:
                    # Best-effort UP exactly once, then force the controller UP.
                    real_output.force_release(current_click_state)
                    session.button.force_up()
                    if session.clicks is not None:
                        session.clicks.invalidate(DoubleClickReason.CLEARED_ABORT)
                    if button_latch is not None:
                        button_latch.record("EMERGENCY_UP", button_frame.down_age_ms,
                                            button_frame.drag_dist_points, now_mono)
                    event = ButtonEvent.NONE
                else:
                    clean = button_frame.drag_dist_points <= config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS
                    if event is ButtonEvent.LEFT_DOWN:
                        # Determine clickState for this down/up pair now.
                        if session.clicks is not None:
                            decision = session.clicks.begin_down(now_mono, button_pos)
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
                                session.button.disable()
                                button_backend.disable()
                                event = ButtonEvent.NONE
                            else:
                                if drag_gate is not None:
                                    drag_gate.on_button_down()
                    elif event is ButtonEvent.LEFT_UP:
                        # Complete the interaction: clean click seeds future
                        # double-click; a drag or failed interaction clears it.
                        if current_click_state == 2:
                            if session.clicks is not None:
                                session.clicks.invalidate(
                                    DoubleClickReason.CLEARED_AFTER_DOUBLE
                                )
                        elif clean:
                            if session.clicks is not None:
                                session.clicks.complete_clean_click(now_mono, button_pos)
                        else:
                            if session.clicks is not None:
                                session.clicks.invalidate(DoubleClickReason.CLEARED_DRAG)
                        if not real_cursor_dry_run:
                            try:
                                button_backend.left_up(click_state=current_click_state)
                            except Exception as exc:
                                logger.error("left_up failed: %s", exc)
                                # best-effort retry then disable
                                with contextlib.suppress(Exception):
                                    button_backend.left_up(click_state=current_click_state)
                                session.button.disable()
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
                button_state_label = session.button.state.value
                button_down_age_ms = button_frame.down_age_ms
                button_drag_dist = button_frame.drag_dist_points
                if session.clicks is not None:
                    click_seq_label = ("SECOND" if current_click_state == 2 else
                                       ("FIRST" if session.clicks.has_pending else "NONE"))
                    click_last_clean_age_ms = session.clicks.age_since_last_ms(now_mono)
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
                            if session.button is not None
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
                session.controller.set_anchor_mode("PALM_CENTER")
                logger.info("anchor mode -> PALM_CENTER")
            elif key == ord("2"):
                session.controller.set_anchor_mode("INDEX_MCP")
                logger.info("anchor mode -> INDEX_MCP")
            elif key == ord("3"):
                session.controller.set_anchor_mode("INDEX_MCP_HYBRID")
                logger.info("anchor mode -> HYBRID")
    except KeyboardInterrupt:
        logger.info("interrupted by user")
    except Exception:
        logger.exception("unexpected error in vision loop")
        exit_code = 1
    finally:
        # Safety: never leave the OS mouse button held on exit (any reason).
        if session.button is not None and session.button.is_down:
            real_output.force_release(current_click_state)
            session.button.force_up()
        real_output.close()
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


