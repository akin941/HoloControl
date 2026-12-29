"""Live loop: camera, window, keyboard, trace -- driven by a Session.

Extracted from main.py's 400-line run_loop (Phase 4.2.3 / T12).  The loop owns
the camera window, the keyboard, the trace file, the FPS and latency
meters, and the mirror flag; the per-frame pipeline lives in
holocontrol.app.session.Session.
"""

from __future__ import annotations

import contextlib
import logging
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from holocontrol import config
from holocontrol.app.button_panel import ButtonPanel
from holocontrol.app.control_link import open_control_link
from holocontrol.app.desk_files import DeskFiles
from holocontrol.app.desk_layout import bring_back, keep
from holocontrol.app.face_switch import FaceSwitch
from holocontrol.app.headless import (
    format_interaction_diag,
    format_pinch_diag,
    format_status_line,
    interaction_hint,
    make_stop_signal_handler,
    print_status_line,
)
from holocontrol.app.holo_desk import HoloDesk
from holocontrol.app.intent_socket import IntentSocket, IntentSocketError
from holocontrol.app.metrics import SessionMetrics
from holocontrol.app.output_setup import OutputWishes, build_outputs, build_window_mover
from holocontrol.app.paths import default_desk_folder, desk_layout_path
from holocontrol.app.session import Session
from holocontrol.app.surroundings import Surroundings
from holocontrol.app.virtual_windows import VirtualDesk
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.cursor import TargetPanel, VirtualDragDemo
from holocontrol.logging_setup import log_event
from holocontrol.platform import (
    OutputFailure,
)
from holocontrol.platform.window_mover import WindowMover
from holocontrol.protocol.intents import IntentStream
from holocontrol.spatial.rig import Rig
from holocontrol.stats import LatencyMeter, RateTracker
from holocontrol.trace import TraceWriter, build_frame_record, trace_header
from holocontrol.vision.camera import Camera, CameraError
from holocontrol.vision.hand_tracker import HandTracker
from holocontrol.vision.renderer import select_renderer
from holocontrol.zones import Zone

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
    real_right_click: bool = False,
    real_scroll: bool = False,
    trace_path: str | None = None,
    source_kind: str = "camera",
    source_path: str | None = None,
    source_fps: float = 30.0,
    source_loop: bool = False,
    pace: str | None = None,
    fake_output: bool = False,
    control_server: bool = False,
    control_port: int = 8765,
    headless: bool = False,
    hud: bool | None = None,
    hud_corner: str = "top-right",
    face_tracking: bool = False,
    trace_face: bool = False,
    gesture_bench: bool = False,
    language: str = "en",
    environment: bool = False,
    zones: tuple[Zone, ...] = (),
    spatial: bool = False,
    fire_watch: bool = False,
    two_hands: bool = False,
    real_windows: bool = False,
    holo: bool = False,
    desk_folder: Path | None = None,
    tidy_desk: bool = False,
    intents: Path | None = None,
    rig: Rig | None = None,
) -> int:
    """Blocking main loop. Returns a process exit code.

    ``source_kind`` selects a ``FrameSource`` (T23): "camera" (default,
    unchanged live capture), "video" (a recorded clip via ``source_path``),
    or "frames" (a directory of images via ``source_path``).  A file source
    lets the entire pipeline, MediaPipe included, run deterministically with
    no camera attached; ``--fake-output`` (``fake_output``) additionally
    forces the dry-run backends even when ``--real-cursor`` /
    ``--real-left-button`` are given, so a file-source run can never post a
    real OS event.
    """
    # fake_output behaves exactly like --real-cursor-dry-run for every
    # backend-construction decision below; this is the one place that
    # decides it, so nothing downstream needs to know the two flags exist.
    real_cursor_dry_run = real_cursor_dry_run or fake_output

    try:
        import cv2  # noqa: F401  (a clear message now is better than an error later)
    except ImportError as exc:
        print("opencv-python is not installed. Run: uv sync", file=sys.stderr)
        logger.error("cv2 import failed: %s", exc)
        return 1

    from holocontrol.vision.sources import (
        CameraSource,
        FrameSource,
        FrameSourceError,
        ImageDirSource,
        VideoFileSource,
    )

    effective_pace = pace or ("realtime" if source_kind == "camera" else "fast")
    source: FrameSource
    try:
        if source_kind == "camera":
            camera = Camera(device=camera_device)
            source = CameraSource(camera)
        elif source_kind == "video":
            if not source_path:
                print("error: --source video requires --source-path", file=sys.stderr)
                return 2
            source = VideoFileSource(
                source_path, fps=source_fps, loop=source_loop, pace=effective_pace
            )
        elif source_kind == "frames":
            if not source_path:
                print("error: --source frames requires --source-path", file=sys.stderr)
                return 2
            source = ImageDirSource(
                source_path, fps=source_fps, loop=source_loop, pace=effective_pace
            )
        else:
            print(f"error: unknown --source {source_kind!r}", file=sys.stderr)
            return 2
    except (CameraError, FrameSourceError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tracker: HandTracker | None = None
    try:
        tracker = HandTracker()
    except Exception as exc:
        source.close()
        print(f"error: hand tracker initialization failed: {exc}", file=sys.stderr)
        return 1

    # T30: one tracker for the whole session's advisory context signals;
    # cheap and pure, so it runs unconditionally (it reports UNKNOWN/neutral
    # on its own when face tracking is off, no branch needed here for that).
    from holocontrol.context import ContextTracker

    context_tracker = ContextTracker()

    fps_tracker = RateTracker(window_seconds=1.0)
    latency_meter = LatencyMeter(alpha=0.1)
    gesture_latency_meter = LatencyMeter(alpha=0.2)
    cursor_latency_meter = LatencyMeter(alpha=0.2)
    output_latency_meter = LatencyMeter(alpha=0.2)
    holo_desk = HoloDesk() if holo else None
    desk_files = None
    if holo:
        folder = desk_folder if desk_folder is not None else default_desk_folder()
        desk_files = DeskFiles(folder, on_thread=True)
        print(f"HOLOGRAPHIC DESKTOP: notes and pictures from {folder} (only read)")
        if holo_desk is not None and not tidy_desk:
            bring_back(holo_desk, desk_layout_path())
    renderer = select_renderer(
        headless=headless, profile=profile, holo_desk=holo_desk, desk_files=desk_files
    )
    cursor_targets = TargetPanel()
    cursor_drag = VirtualDragDemo()
    metrics = SessionMetrics()
    last_sequence = -1
    prev_frame_t: float | None = None
    last_silent_update = 0.0

    # -- T21: graceful shutdown on SIGINT/SIGTERM ---------------------------
    # SIGINT already raises KeyboardInterrupt, which the try/finally below
    # already handles; SIGTERM's default action terminates the process
    # immediately with NO Python-level cleanup, which would leave a held
    # button stuck. Both are unified onto one flag here so a supervisor
    # sending SIGTERM (the common case for a headless/background process)
    # gets the same safe teardown as Ctrl-C. The handler never touches the
    # OS output itself -- it only sets a flag; the main thread's own loop
    # (and its existing `finally` block) does the actual release.
    stop_requested = threading.Event()
    _stop_handler = make_stop_signal_handler(stop_requested)
    prev_sigint = signal.signal(signal.SIGINT, _stop_handler)
    prev_sigterm = signal.signal(signal.SIGTERM, _stop_handler)

    if headless:
        print(
            "HEADLESS MODE: no preview window. Move an open hand to move the cursor, "
            "pinch to click or drag, make a fist to clutch. To stop, take your "
            "hand out of view (a held button is released within 0.15 s); "
            "Ctrl-C to quit."
        )

    last_status_print_t = 0.0

    wishes = OutputWishes(
        cursor=real_cursor, dry_run=real_cursor_dry_run, left_button=real_left_click,
        right_button=real_right_click, scroll=real_scroll,
    )

    # -- T21: always-on-top status HUD --------------------------------------
    # Default: on in headless mode with real output (that combination is
    # exactly the case with no other visible indicator of control state),
    # off otherwise. An explicit --hud/--no-hud always wins.
    hud_wanted = hud if hud is not None else (headless and wishes.active)
    status_hud = None
    if hud_wanted:
        try:
            from holocontrol.platform.macos_hud import MacOSHud

            status_hud = MacOSHud(corner=hud_corner)
        except Exception as exc:
            print(f"HUD unavailable, continuing without it: {exc}", file=sys.stderr)
            log_event("output", f"HUD init failed: {exc}", level=logging.ERROR)
            status_hud = None

    # T26: the capability set is always constructed (cheap, pure) and seeded
    # from the same flags that used to be the only source of truth, so a run
    # with no --control-server behaves identically to before this existed.
    capabilities = CapabilitySet()
    if wishes.active:
        capabilities.request({Capability.CURSOR_MOVE: True})
        if real_left_click or real_right_click:
            capabilities.request({Capability.MOUSE_BUTTONS: True}, confirmed=True)
        if real_scroll:
            capabilities.request({Capability.SCROLL: True}, confirmed=True)
    if face_tracking:
        # T29: the CLI flag itself is the user's confirmation, exactly like
        # --real-left-button confirms MOUSE_BUTTONS above. Independent of
        # real_mode_active: face perception has nothing to do with real
        # cursor/button output and does not require it.
        capabilities.request({Capability.FACE_TRACKING: True}, confirmed=True)
    if environment:
        # The CLI flag is the confirmation, as above.
        capabilities.request({Capability.ENVIRONMENT: True}, confirmed=True)
    if spatial:
        capabilities.request({Capability.SPATIAL: True}, confirmed=True)
    if fire_watch:
        capabilities.request({Capability.FIRE_WATCH: True}, confirmed=True)
    if two_hands:
        # Without --real-windows it moves only the virtual ones in the preview.
        capabilities.request({Capability.WINDOW_CONTROL: True}, confirmed=True)
    else:
        capabilities.set_available(
            Capability.WINDOW_CONTROL, False, "start with --two-hands"
        )

    session = Session(
        profile=profile,
        mirror=mirror_preview,
        button_enabled=real_left_click,
        right_button_enabled=real_right_click,
        scroll_enabled=real_scroll,
        capabilities=capabilities,
        two_hands=two_hands,
    )
    surroundings = Surroundings(
        capabilities, rig=rig, zones=zones, mirror=mirror_preview, source_kind=source_kind,
        real_output=real_cursor and not real_cursor_dry_run,
    )
    face = FaceSwitch(capabilities, often=holo)
    outputs = build_outputs(wishes, capabilities)
    real_output, real_driver, real_backend = outputs.real, outputs.driver, outputs.cursor
    panel = ButtonPanel(
        left=outputs.left_button_works, right=wishes.active and real_right_click,
        dry_run=real_cursor_dry_run,
    )

    # -- Other programs may listen to what the hands do ----------------------
    intent_stream, intent_socket = IntentStream(), None
    if intents is not None:
        try:
            intent_socket = IntentSocket(intents, intent_stream.hello())
            print(f"INTENTS: other programs can listen at {intents}")
            log_event("output", "intent socket open")
        except IntentSocketError as exc:
            print(f"intents unavailable: {exc}", file=sys.stderr)
            log_event("output", "intent socket failed", level=logging.ERROR)

    # -- Two hands: virtual windows in the preview, or the real ones ---------
    window_mover: WindowMover | None = None
    if real_windows and real_backend is not None and outputs.geometry is not None:
        window_mover = build_window_mover(outputs.geometry)
    desk: VirtualDesk | None = None
    if two_hands and window_mover is None:
        desk = holo_desk if holo_desk is not None else VirtualDesk()

    # -- T05: optional numeric session trace (one JSON line per frame) -----
    trace_writer = None
    if trace_path:
        trace_writer = TraceWriter(
            trace_path,
            header=trace_header(
                profile, mirror=mirror_preview, gesture_bench=gesture_bench, two_hands=two_hands,
                real_cursor=real_cursor, real_left_button=real_left_click,
                real_right_button=real_right_click, real_scroll=real_scroll,
            ),
        )
        print(f"TRACE RECORDING -> {trace_path} (numbers only, no images)")
        log_event("session", "trace recording started", path=str(trace_path))

    control = open_control_link(control_port, profile) if control_server else None

    def buttons_switched_off() -> None:
        real_output.on_capability_revoked(Capability.MOUSE_BUTTONS)
        session.let_go_of_buttons("mouse_buttons disabled")

    logger.info("vision + gesture debug loop started")
    exit_code = 0
    current_click_state = 1  # needed for letting go, whenever that happens
    # Gesture bench: elapsed time is measured from the first processed frame.
    bench_start: float | None = None
    bench_done_at: float | None = None
    if gesture_bench:
        from holocontrol import bench as bench_script

        bench_stages = bench_script.stages_for(two_hands)
        print(f"GESTURE BENCH: about {bench_script.total_seconds(bench_stages) / 60:.0f} minutes; "
              "follow the instructions in the preview window.")
    try:
        while True:
            if stop_requested.is_set():
                print("\nstop requested, shutting down")
                break
            # Before asking: a picture that comes meanwhile must not look late.
            now = time.monotonic()
            frame, t, sequence = source.latest()
            if frame is None or sequence == last_sequence:
                if source.exhausted:
                    # A finite source (video/frames, not looping) ran out.
                    # The camera source is never exhausted, so this cannot
                    # fire for a live session; it exists so a scripted
                    # --source video/frames run terminates on its own
                    # instead of spinning forever waiting for a frame that
                    # will never arrive.
                    print(f"source exhausted after {sequence + 1} frames")
                    break
                if effective_pace == "fast":
                    # A file source paced "fast" never needs a real sleep
                    # between frames; a short one still lets 'q' register.
                    pass
                else:
                    time.sleep(0.002)
                if (
                    source_kind == "camera"
                    and prev_frame_t is not None
                    and now - prev_frame_t > config.CAMERA_SILENT_SECONDS
                ):
                    if intent_socket is not None:
                        intent_socket.publish(intent_stream.silence(now))
                    if session.camera_silent():
                        real_output.force_release_all()
                        log_event("output", "no picture from the camera: letting go of the button", level=logging.WARNING)
                        print("No picture comes from the camera: letting go of the button.", file=sys.stderr)
                if (
                    source_kind == "camera"
                    and prev_frame_t is not None
                    and now - max(prev_frame_t, last_silent_update) > 0.5
                ):
                    # The main camera stopped delivering. Hands cannot be seen,
                    # but the switches must work and old distances must expire.
                    last_silent_update = now
                    renderer.notice("MAIN CAMERA SILENT - this picture is old")
                    if control is not None:
                        control.carry_out_requests(capabilities, buttons_switched_off)
                    if window_mover is not None:
                        window_mover.let_go()
                    news = surroundings.look_without_camera(now)
                    if control is not None:
                        control.correct(news)
                key = renderer.poll_key()
                if key in (ord("q"), 27):
                    break
                continue
            last_sequence = sequence

            face.follow()
            start = time.perf_counter()
            hands = tracker.detect(frame, t_ms=int(t * 1000))
            face_reading = face.look(frame, int(t * 1000))
            duration_ms = (time.perf_counter() - start) * 1000.0

            gesture_start = time.perf_counter()
            if prev_frame_t is not None:
                dt = min(max(t - prev_frame_t, 0.0), 0.25)
            else:
                dt = 1.0 / 30.0
            prev_frame_t = t

            # Get real cursor position before step for button decisions
            real_cursor_pos = None
            if real_backend is not None:
                with contextlib.suppress(Exception):
                    real_cursor_pos = real_backend.current_position_points()

            sf = session.step(
                hands, t, dt, sequence,
                cursor_position=real_cursor_pos,
                output_disabled=real_driver is not None and real_driver.disabled,
                face=face_reading,
            )
            metrics.observe(sf)
            readings = sf.readings

            # T30: advisory-only context signals. Runs every frame
            # regardless of whether face tracking is on -- with
            # face_reading=None it simply reports UNKNOWN/neutral, which is
            # the correct "no data" answer, not a special case to branch on.
            context_snapshot, context_events = context_tracker.update(face_reading, t, dt)
            for ev in context_events:
                log_event("context", f"{ev.kind}: {ev.detail}", level=logging.INFO)

            if control is not None:
                control.carry_out_requests(capabilities, buttons_switched_off)
            # session.step() runs the gesture engine, the cursor controller,
            # and the button/click decisions in one call, so this timing
            # covers all three -- there is no separate "cursor" phase to
            # measure any more (see cursor_duration_ms below).
            gesture_duration_ms = (time.perf_counter() - gesture_start) * 1000.0

            surroundings.look(frame, t)

            # display_hands / cursor_snapshot are exactly what session.step()
            # already computed internally.  A previous version of this loop
            # recomputed the mirrored hands and called
            # CursorController.update() a second time with them -- the same
            # stateful controller, same dt, same camera frame -- which
            # silently double-advanced its One Euro filters, dead zone and
            # outlier/hand-switch counters every single frame.  Reuse the
            # values Session already produced instead.
            display_hands = session.last_display_hands
            display_frame = (
                np.ascontiguousarray(frame[:, ::-1, :]) if mirror_preview else frame
            )

            cursor_duration_ms = 0.0
            cursor_snapshot = sf.cursor
            # The drag/target actions follow the CONTROL hand (Phase 3.2),
            # not a hard-coded RIGHT, and hand loss fails the drag open.
            primary = readings.get(cursor_snapshot.control_hand or "RIGHT") or next(iter(readings.values()), None)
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
            if real_driver is not None:
                real_frame = real_driver.apply(
                    cursor_snapshot.movement_state,
                    cursor_snapshot.cursor_dx,
                    cursor_snapshot.cursor_dy,
                )
                if real_frame.emit and real_backend is not None:
                    # The drag gate is handled inside RealOutput.apply
                    output_start = time.perf_counter()
                    try:
                        # Note: actual emission is now in RealOutput.apply
                        # but we need to call move for dry-run printing
                        pass
                    except Exception as exc:
                        logger.error("real cursor post failed: %s", exc)
                        real_driver.disable(OutputFailure.POST_FAILED)
                    output_latency_meter.update(
                        (time.perf_counter() - output_start) * 1000.0
                    )

            # Apply the decided frame via RealOutput
            real_output.apply(sf, real_frame)
            if intent_socket is not None:
                intent_socket.publish(intent_stream.messages(sf))
            if window_mover is not None:
                window_mover.update(sf.grip, real_cursor_pos)
            if desk is not None:
                at = cursor_snapshot.position
                place = (at.x, at.y) if at is not None else None
                if holo_desk is not None:
                    head = face_reading.head_at if face_reading is not None and face_reading.present else None
                    if head is not None and mirror_preview:
                        head = (-head[0], head[1], head[2])
                    holo_desk.step(sf.grip, place, sf.action, t, head)
                else:
                    desk.update(sf.grip, place)

            # Dry-run printing
            if real_cursor_dry_run and real_frame is not None and real_frame.emit:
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
                    f" DRAG={'YES' if sf.button_state == 'DOWN' else 'no'}"
                )

            current_click_state = sf.click_state
            panel.update(
                sf, session, t, time.monotonic(),
                gate_engaged=outputs.drag_gate.engaged if outputs.drag_gate else False,
                suppressed=real_output.drag_suppressed,
            )

            fps_tracker.update(t)
            latency_meter.update(duration_ms)
            gesture_latency_meter.update(gesture_duration_ms)
            cursor_latency_meter.update(cursor_duration_ms)

            if control is not None:
                control.tell({
                    "fps": round(fps_tracker.fps, 1),
                    "control_hand": cursor_snapshot.control_hand,
                    "pose": primary.pose.value if primary is not None else "NONE",
                    "action": primary.action.value if primary is not None else "NONE",
                    "pinch_state": primary.pinch_state if primary is not None else "",
                    "pinch_hold_3d": sf.pinch_hold_rescued_3d,
                    "pinch_end_reason": sf.pinch_end_reason,
                    "pinch_ends": dict(metrics.pinch_ends),
                    "dropout_bridging": bool(sf.dropout_bridged),
                    "dropouts_bridged": metrics.dropout_bridges,
                    "label_flips": metrics.label_flips,
                    "cursor_active": cursor_snapshot.active,
                    "movement_state": cursor_snapshot.movement_state,
                    "interaction": sf.interaction,
                    "fist_now": sf.fist_now,
                    "index_dragging": sf.index_dragging,
                    "button_state": sf.button_state,
                    "click_state": sf.click_state,
                    "double_click_reason": sf.double_click_reason,
                    "right_button_state": sf.right_button_state,
                    "middle_pinch_state": primary.middle_pinch_state if primary is not None else "",
                    "scroll_state": sf.scroll_state,
                    "scroll_lines_y": round(sf.scroll_lines_y, 2),
                    "scroll_lines_x": round(sf.scroll_lines_x, 2),
                    "face_tracking_active": face.active,
                    **surroundings.telemetry(t),
                    "context": {
                        "attention": context_snapshot.attention,
                        "attention_seconds": round(context_snapshot.attention_seconds, 1),
                        "fatigue": context_snapshot.fatigue,
                        "blink_rate_per_minute": round(context_snapshot.blink_rate_per_minute, 1),
                        "eye_openness_trend": round(context_snapshot.eye_openness_trend, 4),
                        "expression": context_snapshot.expression,
                        "expression_score": round(context_snapshot.expression_score, 2),
                        "confidence": round(context_snapshot.confidence, 2),
                    },
                })
                control.show(display_frame, t)

            bench_lines: tuple[str, ...] = ()
            bench_stage = ""
            if gesture_bench:
                if bench_start is None:
                    bench_start = t
                bench_pos = bench_script.position(t - bench_start, bench_stages)
                bench_stage = bench_pos.stage
                bench_lines = bench_script.overlay_lines(bench_pos, bench_stages, language)
                if bench_stage == "done" and bench_done_at is None:
                    bench_done_at = t

            if trace_writer is not None:
                record = build_frame_record(
                    seq=sequence,
                    t=t,
                    dt=dt,
                    fps=fps_tracker.fps,
                    hands=hands,
                    readings=readings,
                    cursor=cursor_snapshot,
                    real_frame=real_frame,
                    button=panel.for_trace() if session.button is not None else None,
                    interaction={
                        "state": sf.interaction,
                        "fist_now": sf.fist_now,
                        "index_dragging": sf.index_dragging,
                        "pinch_travel": sf.pinch_travel_points,
                    },
                    face=(face_reading if trace_face else None),
                )
                if gesture_bench:
                    record["bench_stage"] = bench_stage
                trace_writer.write_frame(record)

            annotated = renderer.draw(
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
                # The virtual windows take the place of the one-handed demo.
                cursor_targets=cursor_targets if desk is None else None,
                cursor_drag=cursor_drag if desk is None else None,
                real_frame=real_frame,
                real_mode=wishes.active,
                real_failure=real_driver.failure if real_driver is not None else None,
                output_latency_ms=output_latency_meter.avg_ms,
                button_enabled=wishes.active and real_left_click,
                real_banner=wishes.active,
                interaction=sf.interaction,
                right_button_enabled=wishes.active and real_right_click,
                **panel.overlay(),
                scroll_enabled=wishes.active and real_scroll,
                scroll_state=sf.scroll_state,
                scroll_pending_y=session.scroll.pending_y if session.scroll is not None else 0.0,
                scroll_capped=sf.scroll_capped,
                face_active=face.active,
                two_hands=two_hands and capabilities.is_enabled(Capability.WINDOW_CONTROL),
                grip=sf.grip,
                grip_note=sf.grip.note or (window_mover.note if window_mover is not None else ""),
                virtual_windows=tuple(desk.windows) if desk is not None else (),
                virtual_held=desk.held if desk is not None else None,
                pinch_diag=format_pinch_diag(sf, metrics) + format_interaction_diag(sf, metrics),
                bench_lines=bench_lines,
                **surroundings.overlay(),
            )
            renderer.show(annotated)
            key = renderer.poll_key()

            if status_hud is not None:
                with contextlib.suppress(Exception):
                    status_hud.update(
                        state=sf.interaction,
                        hint=interaction_hint(sf.interaction),
                        fps=fps_tracker.fps,
                        control_hand=cursor_snapshot.control_hand,
                        face_active=face.active,
                        **surroundings.for_hud(),
                    )

            # T21 A4: a rewriting terminal status line for headless users.
            # print_status_line suppresses itself when stdout is not a TTY
            # (a log file redirect must not fill with control characters);
            # rate-limited here to at most twice a second.
            if headless:
                now_wall = time.monotonic()
                if now_wall - last_status_print_t >= 0.5:
                    last_status_print_t = now_wall
                    line = format_status_line(
                        state=sf.interaction,
                        fps=fps_tracker.fps,
                        hand=cursor_snapshot.control_hand,
                        clicks=panel.presses,
                        scroll_state=sf.scroll_state if session.scroll is not None else "off",
                        face_active=face.active,
                        **surroundings.for_status_line(),
                    )
                    print_status_line(line, sys.stdout)

            if key in (ord("q"), 27):
                break
            if bench_done_at is not None and t - bench_done_at > 3.0:
                tool = "holocontrol-hands-eval" if two_hands else "holocontrol-bench-eval"
                print(f"gesture bench finished; now: uv run {tool} {trace_path}")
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
        # First of all, and while Ctrl-C still only asks to stop: never leave the OS mouse
        # button held on exit, for any reason. A second Ctrl-C during the rest, which can
        # take seconds, would skip whatever comes after it. Requests of the control server
        # are carried out by the loop alone, so none can act any more.
        if session.button is not None and session.button.is_down:
            real_output.force_release(current_click_state)
            session.button.force_up()
        real_output.close()

        if headless and sys.stdout.isatty():
            sys.stdout.write("\n")
            sys.stdout.flush()
        with contextlib.suppress(Exception):
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)

        if control is not None:
            control.close()
        if window_mover is not None:
            window_mover.close()
        if intent_socket is not None:
            intent_socket.publish(intent_stream.silence(time.monotonic()))
            intent_socket.close()
        if holo_desk is not None:
            keep(holo_desk, desk_layout_path())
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
            log_event(
                "session", "trace recording stopped",
                path=str(trace_path), frames=trace_writer.frames_written,
                stopped_reason=trace_writer.stopped_reason or "",
            )
        source.close()
        tracker.close()
        face.close()
        surroundings.close()
        renderer.close()
        if status_hud is not None:
            with contextlib.suppress(Exception):
                status_hud.close()

        # Print session metrics summary
        for line in metrics.summary_lines():
            print(line)

    logger.info(
        "session summary fps=%.1f avg_latency_ms=%.1f avg_gesture_latency_ms=%.3f "
        "avg_cursor_latency_ms=%.4f",
        fps_tracker.fps,
        latency_meter.avg_ms,
        gesture_latency_meter.avg_ms,
        cursor_latency_meter.avg_ms,
    )
    return exit_code
