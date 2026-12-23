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
from collections import deque
from pathlib import Path
from typing import NoReturn

import numpy as np

from holocontrol import config
from holocontrol.app.desk_files import DeskFiles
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
from holocontrol.app.outputs import (
    DryRunButtonOutput,
    DryRunCursorOutput,
    DryRunRightButtonOutput,
    DryRunScrollOutput,
    RealOutput,
)
from holocontrol.app.paths import default_desk_folder, distance_calibration_path
from holocontrol.app.session import Session
from holocontrol.app.virtual_windows import VirtualDesk
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.cursor import TargetPanel, VirtualDragDemo
from holocontrol.environment import EnvironmentEvent
from holocontrol.fire import FireEvent
from holocontrol.logging_setup import RingBufferHandler, log_event
from holocontrol.platform import (
    ButtonDebugLatch,
    OutputFailure,
    RealCursorDriver,
    ScreenMapper,
)
from holocontrol.platform.window_mover import WindowMover
from holocontrol.protocol.intents import IntentStream
from holocontrol.spatial.calibration import (
    CalibrationError,
    CameraCalibration,
    load_calibrations,
    usable_scales,
)
from holocontrol.spatial.obstacles import ObstacleEvent
from holocontrol.spatial.rig import Rig, default_rig
from holocontrol.stats import LatencyMeter, RateTracker
from holocontrol.trace import TraceWriter, build_frame_record
from holocontrol.vision.camera import Camera, CameraError
from holocontrol.vision.hand_tracker import HandTracker
from holocontrol.vision.renderer import select_renderer
from holocontrol.zones import Zone, ZoneEvent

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
    environment: bool = False,
    zones: tuple[Zone, ...] = (),
    spatial: bool = False,
    fire_watch: bool = False,
    two_hands: bool = False,
    real_windows: bool = False,
    holo: bool = False,
    desk_folder: Path | None = None,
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
        import cv2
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

    face_tracker = None  # T29: constructed on demand, see the per-frame loop below

    # T30: one tracker for the whole session's advisory context signals;
    # cheap and pure, so it runs unconditionally (it reports UNKNOWN/neutral
    # on its own when face tracking is off, no branch needed here for that).
    from holocontrol.context import ContextTracker

    context_tracker = ContextTracker()

    # Environment perception (people, animals, vehicles). Off until its
    # capability is on. Runs on its own thread for the live camera, inline for
    # a file source; its results never reach Session or RealOutput.
    from holocontrol.app.background import FAILED, OFF, RUNNING, run_inline
    from holocontrol.app.environment_runtime import (
        EnvironmentRuntime,
        EnvironmentView,
        describe_event,
        environment_telemetry,
    )

    env_runtime = EnvironmentRuntime(
        synchronous=run_inline(
            source_kind, real_output=real_cursor and not real_cursor_dry_run
        ),
        # Drawn by the owner on the preview, found in the camera's own picture.
        zones=tuple(z.mirrored() for z in zones) if mirror_preview else zones,
    )
    env_error = ""  # why it last switched itself off; shown until switched on
    env_recent: deque[EnvironmentEvent | ZoneEvent] = deque(maxlen=config.ENVIRONMENT_RECENT_EVENTS)

    # Distance and obstacles, from every sensor in the rig. Same rules as
    # environment perception: beside the loop, never into Session.
    from holocontrol.app.fire_runtime import (
        FireRuntime,
        FireView,
        describe_fire_event,
        describe_fire_state,
        fire_telemetry,
    )
    from holocontrol.app.spatial_runtime import (
        SpatialRuntime,
        SpatialView,
        describe_obstacle_event,
        describe_sector,
        spatial_telemetry,
    )

    fire_runtime = FireRuntime(
        synchronous=run_inline(
            source_kind, real_output=real_cursor and not real_cursor_dry_run
        )
    )
    fire_recent: deque[FireEvent] = deque(maxlen=config.ENVIRONMENT_RECENT_EVENTS)
    fire_error = ""

    active_rig = rig or default_rig()
    saved_calibrations: dict[str, CameraCalibration] = {}
    try:
        saved_calibrations = load_calibrations(distance_calibration_path())
    except CalibrationError as exc:
        print(f"warning: {exc}", file=sys.stderr)
    spatial_scales, uncalibrated = usable_scales(active_rig.cameras, saved_calibrations)

    def _no_live_camera(device: int) -> NoReturn:
        raise RuntimeError("a live camera cannot join a recorded --source")

    spatial_runtime = SpatialRuntime(
        active_rig,
        spatial_scales,
        uncalibrated=uncalibrated,
        open_camera=None if source_kind == "camera" else _no_live_camera,
        synchronous=run_inline(
            source_kind, real_output=real_cursor and not real_cursor_dry_run
        ),
    )
    spatial_recent: deque[ObstacleEvent] = deque(maxlen=config.ENVIRONMENT_RECENT_EVENTS)
    spatial_error = ""
    spatial_health: dict[str, str] = {}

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
    renderer = select_renderer(
        headless=headless, profile=profile, holo_desk=holo_desk, desk_files=desk_files
    )
    cursor_targets = TargetPanel()
    cursor_drag = VirtualDragDemo()
    metrics = SessionMetrics()
    last_sequence = -1
    prev_frame_t: float | None = None
    last_silent_update = 0.0
    last_preview_encode_t = 0.0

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

    # -- Phase 4.0 real cursor output (movement only) ----------------------
    real_driver = None
    real_backend = None
    real_mode_active = real_cursor or real_cursor_dry_run

    # -- T21: always-on-top status HUD --------------------------------------
    # Default: on in headless mode with real output (that combination is
    # exactly the case with no other visible indicator of control state),
    # off otherwise. An explicit --hud/--no-hud always wins.
    hud_wanted = hud if hud is not None else (headless and real_mode_active)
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
    if real_mode_active:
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
            log_event(
                "output", "real cursor initialized",
                mode=mode_label, screen_w=geometry.width, screen_h=geometry.height,
            )
        except Exception as exc:
            print(f"real cursor unavailable, continuing VIRTUAL-only: {exc}",
                  file=sys.stderr)
            log_event(
                "output", f"real cursor initialization failed: {exc}",
                level=logging.ERROR,
            )
            real_driver = None
            real_backend = None

    # -- Phase 4.2 real LEFT MOUSE BUTTON (native click/hold/drag) ----------
    # A separate explicit opt-in; --real-cursor alone stays movement-only.
    button_backend = None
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
            log_event("output", "real left button initialized", dry_run=real_cursor_dry_run)
        except Exception as exc:
            print(f"real button unavailable, button output DISABLED: {exc}",
                  file=sys.stderr)
            log_event("output", f"real button init failed: {exc}", level=logging.ERROR)
            button_backend = None

    # -- T19 real RIGHT MOUSE BUTTON (thumb-to-middle pinch) ----------------
    # A separate explicit opt-in on top of --real-cursor; independent of the
    # left button so either can run alone.
    right_button_backend = None
    right_button_enabled = real_right_click and real_mode_active
    if right_button_enabled:
        try:
            from holocontrol.platform.macos_cursor import MacOSRightButtonOutput

            right_button_backend = (
                DryRunRightButtonOutput() if real_cursor_dry_run else MacOSRightButtonOutput()
            )
            print(f"REAL RIGHT BUTTON ENABLED"
                  f"{' [DRY RUN]' if real_cursor_dry_run else ''}")
            log_event("output", "real right button initialized", dry_run=real_cursor_dry_run)
        except Exception as exc:
            print(f"real right button unavailable, right button output DISABLED: {exc}",
                  file=sys.stderr)
            log_event("output", f"real right button init failed: {exc}", level=logging.ERROR)
            right_button_backend = None

    right_button_latch: ButtonDebugLatch | None = (
        ButtonDebugLatch(display_seconds=config.CURSOR_BUTTON_LAST_EVENT_DISPLAY_SECONDS)
        if right_button_enabled
        else None
    )

    # -- T20 real SCROLL (thumb-to-ring pinch drives hand-movement scroll) --
    scroll_backend = None
    scroll_enabled_real = real_scroll and real_mode_active
    if scroll_enabled_real:
        try:
            from holocontrol.platform.macos_cursor import MacOSScrollOutput

            scroll_backend = (
                DryRunScrollOutput(max_lines_per_frame=config.SCROLL_MAX_LINES_PER_FRAME)
                if real_cursor_dry_run
                else MacOSScrollOutput(max_lines_per_frame=config.SCROLL_MAX_LINES_PER_FRAME)
            )
            print(f"REAL SCROLL ENABLED{' [DRY RUN]' if real_cursor_dry_run else ''}")
            log_event("output", "real scroll initialized", dry_run=real_cursor_dry_run)
        except Exception as exc:
            print(f"real scroll unavailable, scroll output DISABLED: {exc}", file=sys.stderr)
            log_event("output", f"real scroll init failed: {exc}", level=logging.ERROR)
            scroll_backend = None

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
    if real_windows and real_backend is not None:
        try:
            from holocontrol.platform.macos_windows import MacOSWindows, memory_pool

            window_mover = WindowMover(
                MacOSWindows(), geometry, config.CURSOR_REAL_POINTS_PER_UNIT, wrap=memory_pool
            )
            print("REAL WINDOWS ENABLED: the other hand's pinch takes the window under the cursor")
            log_event("output", "real windows initialized")
        except Exception as exc:
            print(f"real windows unavailable, using virtual ones: {exc}", file=sys.stderr)
            log_event("output", f"real windows init failed: {exc}", level=logging.ERROR)
    desk: VirtualDesk | None = None
    if two_hands and window_mover is None:
        desk = holo_desk if holo_desk is not None else VirtualDesk()

    drag_gate: DragGate | None = None
    if button_enabled:
        from holocontrol.platform import DragGate
        drag_gate = DragGate(config.CURSOR_DRAG_SLOP_POINTS)

    real_output = RealOutput(
        enabled=real_mode_active,
        dry_run=real_cursor_dry_run,
        button_enabled=button_enabled,
    )
    real_output.install(
        real_cursor=real_backend,
        real_button=button_backend,
        real_right_button=right_button_backend,
        real_scroll=scroll_backend,
        drag_gate=drag_gate,
    )
    real_output.set_capabilities(capabilities)
    if real_driver is not None:
        # real_driver only exists once the try block above succeeded, so
        # `geometry` is guaranteed to have been assigned (dry-run reads it
        # from read_screen_geometry(), real mode from the backend).  This
        # used to be a five-way hasattr()/locals() chain that reduced to
        # exactly this condition; simplified for the same behavior.
        real_output.set_cursor_geometry(geometry)

    # -- T05: optional numeric session trace (one JSON line per frame) -----
    trace_writer = None
    if trace_path:
        trace_writer = TraceWriter(
            trace_path,
            header={
                "mirror": mirror_preview,
                "gesture_bench": bool(gesture_bench),
                "profile": (
                    {
                        "contact_enter_2d": profile.contact_enter_2d,
                        "contact_exit_2d": profile.contact_exit_2d,
                        "local_gap_enter": profile.local_gap_enter,
                        # The pose thresholds decide FIST (the clutch) and
                        # pinch blocking, so replay needs them to match.
                        "min_pose_score": profile.min_pose_score,
                        "pose_min_margin": profile.pose_min_margin,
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
                        "PINCH_INDEX_ARM_FRAMES",
                        "PINCH_INDEX_CONFIRM_FRAMES",
                        "PINCH_INDEX_CLICK_EXIT_FRAMES",
                        "PINCH_INDEX_CLICK_RELEASE_FRAMES",
                        "CURSOR_FIST_CLUTCH_CONFIRM_FRAMES",
                        "CURSOR_FIST_FAST_CONFIRM_FRAMES",
                        "CURSOR_FIST_CLOSING_WINDOW_FRAMES",
                        "CURSOR_DOUBLE_CLICK_WINDOW_SECONDS",
                        "CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS",
                        "CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS",
                    )
                },
                "real_cursor": bool(real_cursor),
                "real_left_button": bool(real_left_click),
                "real_right_button": bool(real_right_click),
                "real_scroll": bool(real_scroll),
                "two_hands": bool(two_hands),
            },
        )
        print(f"TRACE RECORDING -> {trace_path} (numbers only, no images)")
        log_event("session", "trace recording started", path=str(trace_path))

    # -- T27: optional localhost control server -----------------------------
    control_httpd = None
    control_bridge = None
    control_ring: RingBufferHandler | None = None
    control_thread: threading.Thread | None = None
    if control_server:
        try:
            from holocontrol.app.paths import control_token_path, support_dir
            from holocontrol.server import (
                ControlBridge,
                ServerConfig,
                create_server,
                write_token_file,
            )

            control_bridge = ControlBridge()
            control_ring = RingBufferHandler()
            logging.getLogger().addHandler(control_ring)
            cfg = ServerConfig(port=control_port)
            try:
                control_httpd, cfg = create_server(
                    bridge=control_bridge, ring=control_ring, config=cfg
                )
            except Exception:
                # Preferred port unavailable: fall back to any free one.
                cfg = ServerConfig(port=0)
                control_httpd, cfg = create_server(
                    bridge=control_bridge, ring=control_ring, config=cfg
                )
            support_dir().mkdir(parents=True, exist_ok=True)
            token_path = control_token_path()
            write_token_file(token_path, cfg.token)
            control_thread = threading.Thread(
                target=control_httpd.serve_forever, daemon=True, name="holocontrol-control"
            )
            control_thread.start()
            url = f"http://{cfg.host}:{cfg.port}/?token={cfg.token}"
            print(f"CONTROL SERVER -> {url}")
            print(f"  token also written to {token_path} (mode 600)")
            log_event("server", "control server started", host=cfg.host, port=cfg.port)

            # T18: calibration is a startup-time property of the loaded
            # profile (there is no in-loop recalibration flow), so this is
            # published once rather than every frame like telemetry.
            control_bridge.publish_calibration(
                {
                    "pinch_calibrated": profile is not None,
                    "pose_calibrated": profile is not None and profile.min_pose_score is not None,
                    "right_click_calibrated": (
                        profile is not None and profile.middle_contact_enter_2d is not None
                    ),
                    "scroll_calibrated": (
                        profile is not None and profile.ring_contact_enter_2d is not None
                    ),
                    "min_pose_score": profile.min_pose_score if profile is not None else None,
                    "pose_min_margin": profile.pose_min_margin if profile is not None else None,
                }
            )
        except Exception as exc:
            print(f"control server unavailable: {exc}", file=sys.stderr)
            log_event("server", f"control server failed to start: {exc}", level=logging.ERROR)
            control_httpd = None

    def apply_capability_requests() -> None:
        """Apply what the control page asked for, on this thread."""
        if control_bridge is None:
            return
        from holocontrol.server import capability_report_to_dict

        for req in control_bridge.drain_requests():
            changes = {Capability(k): v for k, v in req.changes.items()}
            report = capabilities.request(
                changes, by=req.by, confirmed=req.confirmed
            )
            if any(
                c.capability is Capability.MOUSE_BUTTONS and not c.enabled
                for c in report.applied
            ):
                real_output.on_capability_revoked(Capability.MOUSE_BUTTONS)
                session.let_go_of_buttons("mouse_buttons disabled")
            control_bridge.complete(req.id, capability_report_to_dict(report))
            log_event(
                "capability", "capability change applied",
                by=req.by, changes=req.changes,
                applied=[c.capability.value for c in report.applied],
                rejected=[c[0].value for c in report.rejected],
            )
        control_bridge.publish_state(capabilities.as_dict())

    def update_spatial(now: float) -> SpatialView:
        """Read every sensor and report what changed. Also called while the main
        camera is silent, so that old distances expire and lidar is still read."""
        nonlocal spatial_error
        spatial_view = spatial_runtime.poll(now)
        if spatial_view.status == FAILED:
            spatial_error = spatial_view.error
            print(spatial_error, file=sys.stderr)
            log_event("spatial", spatial_error, level=logging.ERROR)
            capabilities.request({Capability.SPATIAL: False})
        if spatial_view.active:
            spatial_error = ""
        else:
            spatial_recent.clear()
            spatial_health.clear()
        for health in spatial_view.sensors:
            # Once per change, so a dead sensor does not fill the log.
            if spatial_health.get(health.name) != health.status:
                spatial_health[health.name] = health.status
                if health.status != "waiting":
                    log_event(
                        "spatial",
                        f"sensor {health.name}: {health.status}"
                        + (f" ({health.detail})" if health.detail else ""),
                        level=logging.INFO if health.status == "ok" else logging.WARNING,
                    )
        for obstacle_event in spatial_view.snapshot.events:
            spatial_recent.append(obstacle_event)
            log_event("spatial", describe_obstacle_event(obstacle_event))
        return spatial_view

    def update_fire(now: float) -> FireView:
        """Collect finished looks and report what changed. Also called while the
        main camera is silent, so that an old "clear" does not stay up."""
        nonlocal fire_error
        fire_view = fire_runtime.poll(now)
        if fire_view.status == FAILED:
            fire_error = fire_view.error
            print(fire_error, file=sys.stderr)
            log_event("fire", fire_error, level=logging.ERROR)
            capabilities.request({Capability.FIRE_WATCH: False})
        if fire_view.active:
            fire_error = ""
        else:
            fire_recent.clear()
        for fire_event in fire_view.events:
            fire_recent.append(fire_event)
            log_event(
                "fire", describe_fire_event(fire_event),
                level=logging.WARNING if fire_event.warning else logging.INFO,
            )
        return fire_view

    logger.info("vision + gesture debug loop started")
    exit_code = 0
    # Gesture bench: elapsed time is measured from the first processed frame.
    bench_start: float | None = None
    bench_done_at: float | None = None
    if gesture_bench:
        from holocontrol import bench as bench_script

        print(f"GESTURE BENCH: about {bench_script.total_seconds() / 60:.0f} minutes; "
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
                    apply_capability_requests()
                    if window_mover is not None:
                        window_mover.let_go()
                    env_runtime.set_enabled(capabilities.is_enabled(Capability.ENVIRONMENT))
                    fire_runtime.set_enabled(capabilities.is_enabled(Capability.FIRE_WATCH))
                    spatial_runtime.set_enabled(capabilities.is_enabled(Capability.SPATIAL))
                    spatial_runtime.submit(None, now)
                    silent_view = update_spatial(now)
                    silent_fire = update_fire(now)
                    if control_bridge is not None:
                        control_bridge.publish_telemetry({
                            **control_bridge.telemetry(),
                            # Nobody was seen leaving; nobody is seen at all.
                            "environment": environment_telemetry(
                                EnvironmentView(
                                    RUNNING if capabilities.is_enabled(Capability.ENVIRONMENT)
                                    else OFF,
                                    error="main camera silent",
                                ),
                                env_recent, now,
                            ),
                            "fire": fire_telemetry(
                                silent_fire, fire_recent, now, error=fire_error
                            ),
                            "spatial": spatial_telemetry(
                                silent_view, spatial_recent, now, error=spatial_error
                            ),
                        })
                key = renderer.poll_key()
                if key in (ord("q"), 27):
                    break
                continue
            last_sequence = sequence

            # T29: the face tracker is constructed/closed on demand as the
            # face_tracking capability turns on/off (including mid-session,
            # via the control server) rather than once at startup, so a
            # session that never enables it never loads the model at all.
            face_wanted = capabilities.is_enabled(Capability.FACE_TRACKING)
            if face_wanted and face_tracker is None:
                print("Loading face model (face_tracking enabled)...")
                log_event("output", "face tracker loading")
                try:
                    from holocontrol.vision.face_tracker import FaceTracker

                    face_tracker = (
                        FaceTracker(detect_every_n_frames=config.HOLO_FACE_EVERY_N_FRAMES) if holo
                        else FaceTracker()
                    )
                    print("Face model loaded.")
                    log_event("output", "face tracker ready")
                except Exception as exc:
                    print(f"face tracking unavailable: {exc}", file=sys.stderr)
                    log_event("output", f"face tracker init failed: {exc}", level=logging.ERROR)
                    # Reflect reality in the capability state rather than
                    # silently claiming face tracking is on when it is not.
                    capabilities.request({Capability.FACE_TRACKING: False})
            elif not face_wanted and face_tracker is not None:
                face_tracker.close()
                face_tracker = None
                log_event("output", "face tracker closed")

            start = time.perf_counter()
            hands = tracker.detect(frame, t_ms=int(t * 1000))
            face_reading = face_tracker.process(frame, int(t * 1000)) if face_tracker is not None else None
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

            # T27: apply any queued capability changes on this thread (never
            # the HTTP thread), then publish the resulting state.  Draining
            # runs every frame, so a request completes within one frame under
            # normal load -- comfortably inside the HTTP handler's poll
            # window -- without the server ever mutating CapabilitySet itself.
            apply_capability_requests()
            # session.step() runs the gesture engine, the cursor controller,
            # and the button/click decisions in one call, so this timing
            # covers all three -- there is no separate "cursor" phase to
            # measure any more (see cursor_duration_ms below).
            gesture_duration_ms = (time.perf_counter() - gesture_start) * 1000.0

            env_runtime.set_enabled(capabilities.is_enabled(Capability.ENVIRONMENT))
            env_runtime.submit(frame, t)
            env_view = env_runtime.poll()
            if env_view.status == FAILED:
                # Show the switch as it really is; the next frame then stops
                # the runtime, so a failure is not retried on every frame.
                env_error = env_view.error
                print(env_error, file=sys.stderr)
                log_event("environment", env_error, level=logging.ERROR)
                capabilities.request({Capability.ENVIRONMENT: False})
            if env_view.active:
                env_error = ""
            else:
                env_recent.clear()
            for env_event in env_view.events:
                env_recent.append(env_event)
                log_event("environment", describe_event(env_event))

            fire_runtime.set_enabled(capabilities.is_enabled(Capability.FIRE_WATCH))
            fire_runtime.submit(frame, t)
            fire_view = update_fire(t)

            spatial_runtime.set_enabled(capabilities.is_enabled(Capability.SPATIAL))
            spatial_runtime.submit(frame, t)
            spatial_view = update_spatial(t)
            object_distances = {
                obj.id: metres
                for obj in env_view.snapshot.objects
                if (metres := spatial_runtime.distance_of(obj.box, t)) is not None
            }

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

            # Refresh display state each frame from SessionFrame
            button_state_label = sf.button_state
            right_button_state_label = sf.right_button_state
            right_button_down_age_ms = sf.right_down_age_ms
            button_down_age_ms = sf.down_age_ms
            button_drag_dist = sf.drag_distance_points
            current_click_state = sf.click_state
            dbl_reason = sf.double_click_reason
            dbl_age_ms = sf.double_click_age_ms
            dbl_distance = sf.double_click_distance
            drag_gate_engaged = drag_gate.engaged if drag_gate else False
            drag_suppressed = real_output.drag_suppressed
            snap_count = int(sf.snapped)  # Only 0 or 1 per frame
            dbl_window_open = (
                session.clicks.pending_within_window(t)
                if session.clicks is not None
                else False
            )
            click_seq_label = "NONE"
            click_last_clean_age_ms = 0.0
            button_down_count = 0
            button_up_count = 0
            button_emergency_count = 0
            drag_event_count = 0
            right_button_last_event = "NONE"
            right_button_down_count = 0
            right_button_up_count = 0
            right_button_emergency_count = 0

            if session.right_button is not None and right_button_latch is not None:
                # Mirrors the left-button latch update just below, for the
                # thumb-to-middle (T19) channel.
                if sf.right_button_event in ("LEFT_DOWN", "LEFT_UP"):
                    # ButtonEvent has no RIGHT_DOWN/RIGHT_UP members -- the
                    # right ButtonController reuses the same generic enum,
                    # see SessionFrame.right_button_event.
                    label = (
                        "WOULD_DOWN" if sf.right_button_event == "LEFT_DOWN" and real_cursor_dry_run
                        else "WOULD_UP" if sf.right_button_event == "LEFT_UP" and real_cursor_dry_run
                        else sf.right_button_event
                    )
                    right_button_latch.record(label, 0.0, 0.0, time.monotonic())
                elif sf.emergency:
                    right_button_latch.record("EMERGENCY_UP", 0.0, 0.0, time.monotonic())

                view = right_button_latch.view(time.monotonic())
                right_button_last_event = view.event if view is not None else "NONE"
                right_button_down_count = right_button_latch.down_count
                right_button_up_count = right_button_latch.up_count
                right_button_emergency_count = right_button_latch.emergency_count

            if session.button is not None and button_latch is not None:
                # Update button_latch from SessionFrame events
                if sf.button_event in ("LEFT_DOWN", "LEFT_UP"):
                    label = (
                        "WOULD_DOWN" if sf.button_event == "LEFT_DOWN" and real_cursor_dry_run
                        else "WOULD_UP" if sf.button_event == "LEFT_UP" and real_cursor_dry_run
                        else sf.button_event
                    )
                    button_latch.record(label, 0.0, 0.0, time.monotonic())
                elif sf.emergency:
                    button_latch.record("EMERGENCY_UP", 0.0, 0.0, time.monotonic())

                if button_latch is not None:
                    view = button_latch.view(time.monotonic())
                    if view is not None:
                        button_last_event = view.event
                    else:
                        button_last_event = "NONE"
                    button_down_count = button_latch.down_count
                    button_up_count = button_latch.up_count
                    button_emergency_count = button_latch.emergency_count

                if session.clicks is not None:
                    click_seq_label = ("SECOND" if sf.click_state == 2 else
                                       ("FIRST" if session.clicks.has_pending else "NONE"))
                    click_last_clean_age_ms = session.clicks.age_since_last_ms(time.monotonic())

            fps_tracker.update(t)
            latency_meter.update(duration_ms)
            gesture_latency_meter.update(gesture_duration_ms)
            cursor_latency_meter.update(cursor_duration_ms)

            if control_bridge is not None:
                # Polling, not a push stream (SSE is deferred to T28): a page
                # asking for this every 200-300ms is simple, needs no extra
                # infrastructure, and is plenty for a debug view. Numbers
                # only -- no landmark coordinates, matching the log's own
                # privacy rule even though this channel is not the logger.
                control_bridge.publish_telemetry({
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
                    "button_state": button_state_label,
                    "click_state": current_click_state,
                    "double_click_reason": dbl_reason,
                    "right_button_state": right_button_state_label,
                    "middle_pinch_state": primary.middle_pinch_state if primary is not None else "",
                    "scroll_state": sf.scroll_state,
                    "scroll_lines_y": round(sf.scroll_lines_y, 2),
                    "scroll_lines_x": round(sf.scroll_lines_x, 2),
                    "face_tracking_active": face_tracker is not None,
                    "environment": environment_telemetry(
                        env_view, env_recent, t, error=env_error, distances=object_distances
                    ),
                    "spatial": spatial_telemetry(
                        spatial_view, spatial_recent, t, error=spatial_error
                    ),
                    "fire": fire_telemetry(fire_view, fire_recent, t, error=fire_error),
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

                # Camera preview: off unless toggled via the control API,
                # throttled to PREVIEW_FPS regardless of the camera's own
                # rate, downscaled, and never written to disk or the trace --
                # it exists only in this in-memory hand-off for the page to
                # poll while explicitly enabled.
                if control_bridge.preview_enabled():
                    if t - last_preview_encode_t >= 1.0 / config.PREVIEW_FPS:
                        last_preview_encode_t = t
                        h, w = display_frame.shape[:2]
                        scale = config.PREVIEW_WIDTH / w
                        small = cv2.resize(
                            display_frame, (config.PREVIEW_WIDTH, max(1, int(h * scale)))
                        )
                        ok, buf = cv2.imencode(
                            ".jpg", small,
                            [cv2.IMWRITE_JPEG_QUALITY, config.PREVIEW_JPEG_QUALITY],
                        )
                        if ok:
                            control_bridge.publish_preview(buf.tobytes())
                else:
                    last_preview_encode_t = 0.0

            bench_lines: tuple[str, ...] = ()
            bench_stage = ""
            if gesture_bench:
                if bench_start is None:
                    bench_start = t
                bench_pos = bench_script.position(t - bench_start)
                bench_stage = bench_pos.stage
                bench_lines = bench_script.overlay_lines(bench_pos)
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
                    button=(
                        {
                            "state": button_state_label,
                            "event": sf.button_event,
                            "click_state": current_click_state,
                            "down_age_ms": button_down_age_ms,
                            "drag_dist": button_drag_dist,
                            "emergency_count": button_emergency_count,
                            "drag_gate_engaged": drag_gate_engaged,
                            "drag_suppressed": drag_suppressed,
                            "snap": snap_count,
                            "dbl_window": dbl_window_open,
                            "dbl_reason": dbl_reason,
                            "dbl_age_ms": dbl_age_ms,
                            "dbl_distance": dbl_distance,
                        }
                        if session.button is not None
                        else None
                    ),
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
                real_mode=real_mode_active,
                real_failure=real_driver.failure if real_driver is not None else None,
                output_latency_ms=output_latency_meter.avg_ms,
                button_enabled=button_enabled,
                button_state=button_state_label,
                button_last_event=button_last_event if button_latch else "NONE",
                button_down_age_ms=button_down_age_ms,
                button_drag_dist=button_drag_dist,
                button_down_count=button_down_count,
                button_up_count=button_up_count,
                button_emergency_count=button_emergency_count,
                drag_event_count=drag_event_count,
                drag_gate_engaged=drag_gate_engaged,
                drag_suppressed=drag_suppressed,
                snap_count=snap_count,
                dbl_window_open=dbl_window_open,
                click_seq_label=click_seq_label,
                click_state=current_click_state,
                click_last_clean_age_ms=click_last_clean_age_ms,
                dbl_reason=dbl_reason,
                dbl_age_ms=dbl_age_ms,
                dbl_distance=dbl_distance,
                real_banner=real_mode_active,
                interaction=sf.interaction,
                right_button_enabled=right_button_enabled,
                right_button_state=right_button_state_label,
                right_button_last_event=right_button_last_event,
                right_button_down_age_ms=right_button_down_age_ms,
                right_button_down_count=right_button_down_count,
                right_button_up_count=right_button_up_count,
                right_button_emergency_count=right_button_emergency_count,
                scroll_enabled=scroll_enabled_real,
                scroll_state=sf.scroll_state,
                scroll_pending_y=session.scroll.pending_y if session.scroll is not None else 0.0,
                scroll_capped=sf.scroll_capped,
                face_active=face_tracker is not None,
                two_hands=two_hands and capabilities.is_enabled(Capability.WINDOW_CONTROL),
                grip=sf.grip,
                grip_note=sf.grip.note or (window_mover.note if window_mover is not None else ""),
                virtual_windows=tuple(desk.windows) if desk is not None else (),
                virtual_held=desk.held if desk is not None else None,
                pinch_diag=format_pinch_diag(sf, metrics) + format_interaction_diag(sf, metrics),
                bench_lines=bench_lines,
                environment_active=env_view.active,
                environment_error=env_error,
                environment_objects=(
                    env_view.snapshot.mirrored() if mirror_preview else env_view.snapshot
                ).objects,
                environment_events=tuple(describe_event(e) for e in env_recent),
                environment_distances=object_distances,
                environment_zones=tuple((z, env_view.zones.get(z.name, 0)) for z in zones),
                fire_active=fire_view.active,
                fire_error=fire_error,
                fire_lines=tuple(
                    (describe_fire_state(s), s.state == "warning") for s in fire_view.states
                ),
                fire_boxes=tuple(
                    (s.kind, s.where.mirrored() if mirror_preview else s.where)
                    for s in fire_view.states
                    if s.where is not None and s.state in ("suspected", "warning")
                ),
                spatial_active=spatial_view.active,
                spatial_error=spatial_error,
                spatial_lines=tuple(
                    (describe_sector(s), s.state == "near")
                    for s in spatial_view.snapshot.sectors
                    if s.state != "unknown"
                ),
                spatial_problems=tuple(
                    f"{h.name}: {h.status}"
                    for h in spatial_view.sensors
                    if h.status not in ("ok", "waiting")
                ),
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
                        face_active=face_tracker is not None,
                        environment_active=env_view.active,
                        spatial_active=spatial_view.active,
                        fire_note=(
                            " ".join(f"POSSIBLE {k.upper()}" for k in fire_view.warnings)
                            or ("FIRE WATCH: ON" if fire_view.looking else "FIRE WATCH: WAITING")
                        ) if fire_view.active else "",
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
                        clicks=button_down_count,
                        scroll_state=sf.scroll_state if session.scroll is not None else "off",
                        face_active=face_tracker is not None,
                        environment_active=env_view.active,
                        environment_count=len(env_view.snapshot.objects),
                        spatial_active=spatial_view.active,
                        spatial_near=sum(
                            s.state == "near" for s in spatial_view.snapshot.sectors
                        ),
                        fire_label=(
                            ("WARNING" if fire_view.warnings else "on" if fire_view.looking else "waiting")
                            if fire_view.active else "off"
                        ),
                    )
                    print_status_line(line, sys.stdout)

            if key in (ord("q"), 27):
                break
            if bench_done_at is not None and t - bench_done_at > 3.0:
                print("gesture bench finished")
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

        if control_httpd is not None:
            with contextlib.suppress(Exception):
                control_httpd.shutdown()
                control_httpd.server_close()
            if control_thread is not None:
                control_thread.join(timeout=2.0)
            if control_ring is not None:
                with contextlib.suppress(Exception):
                    logging.getLogger().removeHandler(control_ring)

        if window_mover is not None:
            window_mover.close()
        if intent_socket is not None:
            intent_socket.publish(intent_stream.silence(time.monotonic()))
            intent_socket.close()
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
        if face_tracker is not None:
            with contextlib.suppress(Exception):
                face_tracker.close()
        env_runtime.close()
        spatial_runtime.close()
        fire_runtime.close()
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
