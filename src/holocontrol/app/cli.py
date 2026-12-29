"""Command line interface and mode dispatch.

Extracted from main.py (Phase 4.2.3 / T12).  argparse + the three mode
branches: pinch-calibrate, cursor-calibrate, the live loop.  The
calibration CLIs themselves live in ``holocontrol.app.calibration_cli``; the
live loop lives in ``holocontrol.app.loop``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from holocontrol import config
from holocontrol.app.calibration_cli import (
    run_cursor_calibrate,
    run_pinch_calibrate,
    run_pose_calibrate,
)
from holocontrol.app.loop import run_loop
from holocontrol.app.paths import intent_socket_path
from holocontrol.app.settings import (
    Settings,
    list_profiles,
    load,
    load_profile,
    save_profile,
    settings_path,
    write_default,
)
from holocontrol.bench_words import LANGUAGES, language_of_the_system

logger = logging.getLogger(__name__)


def _resolve_profile(args, settings: Settings):
    """Resolve the calibration profile from command line, settings, or default.

    Resolution order: command line > settings.toml > config.py default.
    Returns (profile, source_string) or (None, "none") if no profile.
    """
    if args.pinch_profile:
        try:
            from holocontrol.gestures.calibration import profile_from_json

            with open(args.pinch_profile) as fh:
                profile = profile_from_json(fh.read())
            return profile, "command line (--pinch-profile)"
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: could not load profile {args.pinch_profile}: {exc}", file=sys.stderr)
            sys.exit(1)

    if args.profile:
        try:
            profile = load_profile(args.profile)
            return profile, f"command line (--profile {args.profile})"
        except (OSError, ValueError, FileNotFoundError) as exc:
            print(f"error: could not load profile {args.profile}: {exc}", file=sys.stderr)
            sys.exit(1)

    if settings.active_profile:
        try:
            profile = load_profile(settings.active_profile)
            return profile, f"settings.toml (active_profile={settings.active_profile})"
        except (OSError, ValueError, FileNotFoundError) as exc:
            print(f"error: could not load active_profile {settings.active_profile}: {exc}", file=sys.stderr)
            sys.exit(1)

    return None, "none"


def main(argv: list[str] | None = None) -> int:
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
        "--real-right-button",
        dest="real_right_click",
        action="store_true",
        help="REAL macOS RIGHT mouse button via a thumb-to-middle pinch (T19). "
        "Requires --real-cursor (or dry-run) and a profile containing "
        "middle-pinch calibration (--pinch-calibrate with the MIDDLE stages, "
        "or --calibrate-all); refuses to run without either.",
    )
    parser.add_argument(
        "--real-scroll",
        action="store_true",
        help="REAL macOS scroll wheel via a thumb-to-ring pinch, hand movement "
        "drives the amount (T20). Requires --real-cursor (or dry-run) and a "
        "profile containing ring-pinch calibration; refuses to run without "
        "either.",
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
        "--pose-calibrate",
        action="store_true",
        help="run pose calibration mode: collect a confusion matrix for "
        "OPEN_PALM/FIST/POINT/TWO_FINGER and derive min_pose_score / "
        "pose_min_margin from it. Combine with --pinch-profile to extend an "
        "existing profile instead of starting a fresh one.",
    )
    parser.add_argument(
        "--calibrate-all",
        action="store_true",
        help="with --pinch-calibrate, also run the pose stages in the same "
        "session and save one combined profile",
    )
    parser.add_argument(
        "--gesture-bench",
        action="store_true",
        help="guided, labelled recording (about 4 minutes): the preview shows "
        "one task at a time (click, double click, drag, clutch, rest...) and "
        "the trace labels every frame with it. Needs --trace and the preview "
        "window; score it with holocontrol-bench-eval TRACE. With --two-hands: taking, "
        "carrying, throwing and stretching windows, scored by "
        "holocontrol-hands-eval TRACE.",
    )
    parser.add_argument(
        "--language",
        choices=LANGUAGES,
        default=None,
        help="of the instructions of --gesture-bench (default: the computer's)",
    )
    parser.add_argument(
        "--trace",
        type=str,
        default=None,
        metavar="PATH.jsonl",
        help="record a numeric session trace (landmarks and pipeline decisions, "
        "never images) for offline analysis and replay. With --pose-calibrate "
        "(or --pinch-calibrate --calibrate-all) it records the pose stages' "
        "landmarks instead, for holocontrol-pose-eval",
    )
    parser.add_argument(
        "--trace-face",
        action="store_true",
        help="also write face perception values into the trace (T29). Requires "
        "--trace; the default trace never includes face data, even while face "
        "tracking is running, regardless of this flag.",
    )
    parser.add_argument(
        "--face-tracking",
        action="store_true",
        help="start with face perception on (T29): 478-landmark face model, "
        "off by default, needs confirmation to enable -- this flag IS that "
        "confirmation, same as --real-left-button confirms mouse_buttons. "
        "Numbers only; never an image, never drives input.",
    )
    parser.add_argument(
        "--environment",
        action="store_true",
        help="start with environment perception on: finds and tracks people, "
        "animals and vehicles and reports when they enter or leave. Off by "
        "default; this flag IS the confirmation it needs. It never says who a "
        "person is, never stores an image, never drives input. The first use "
        "downloads a 7 MB model.",
    )
    parser.add_argument(
        "--zones",
        metavar="FILE",
        default=None,
        help="with --environment: places in the picture to watch, and to say who (a person, "
        "an animal, a vehicle; never which person) comes in, goes out or stays long. See "
        "examples/zones.toml. It tells you here; it calls nobody.",
    )
    parser.add_argument(
        "--spatial",
        action="store_true",
        help="start with distance and obstacles on: metres to what is around, "
        "from every sensor in the rig (without --rig, the main camera). Off by "
        "default; this flag IS the confirmation it needs. Each camera must be "
        "calibrated once (--distance-calibrate). Approximate, and never enough "
        "on its own to stop a vehicle. The first use downloads a 99 MB model.",
    )
    parser.add_argument(
        "--check",
        nargs="?",
        choices=("look", "fetch"),
        const="look",
        default=None,
        help="see whether everything is there: permissions, models, camera, light, "
        "displays, folders. Says what to do about what is missing. Makes only "
        "HoloControl's own folder, if it is not there yet; "
        "'--check fetch' also downloads the models now, about 130 MB.",
    )
    parser.add_argument(
        "--intents",
        nargs="?",
        const="",
        default=None,
        metavar="SOCKET",
        help="tell other programs on this computer what your hands do (pointer, press, "
        "grip, throw), through a local socket only you can open. They can listen, not "
        "steer; nothing goes over a network. See docs/PROTOCOL.md.",
    )
    parser.add_argument(
        "--two-hands",
        action="store_true",
        help="use both hands: a pinch of the hand that does not move the cursor takes "
        "the window under it, the other hand carries it, and with both pinched you "
        "stretch it. Moves virtual windows in the preview; nothing else is touched.",
    )
    parser.add_argument(
        "--holo",
        action="store_true",
        help="the holographic desktop: panels that float in a dark room and are taken, "
        "carried, stretched, turned and thrown with two hands (implies --two-hands). "
        "Drawn by this program; your mouse and your windows are not touched. Keys: "
        "c shows the camera's picture behind it, f fills the screen, q quits.",
    )
    parser.add_argument(
        "--desk",
        type=str,
        default=None,
        metavar="FOLDER",
        help="with --holo: the folder with your notes (.txt, .md) and pictures (.jpg, "
        ".png) for the NOTES and PICTURE panels. Only read, never changed. Default: "
        "the folder 'desk' in ~/Library/Application Support/HoloControl.",
    )
    parser.add_argument(
        "--tidy-desk",
        action="store_true",
        help="with --holo: everything in its usual place again, instead of where you left it",
    )
    parser.add_argument(
        "--real-windows",
        action="store_true",
        help="with --two-hands: move REAL windows of other apps. Needs --real-cursor "
        "and the Accessibility permission; reads only their place and size.",
    )
    parser.add_argument(
        "--fire-watch",
        action="store_true",
        help="start with the fire watch on: says 'possible fire' or 'possible "
        "smoke' when the camera has seen it for a few seconds. A hint, NEVER a "
        "replacement for a smoke detector. Off by default; this flag IS the "
        "confirmation it needs. The first use downloads a small model.",
    )
    parser.add_argument(
        "--rig",
        type=str,
        default=None,
        metavar="FILE.toml",
        help="the sensors --spatial uses: more cameras, lidar, distance "
        "sensors, and where each is mounted. See examples/.",
    )
    parser.add_argument(
        "--distance-calibrate",
        nargs="?",
        const="",
        default=None,
        metavar="CAMERA",
        help="calibrate one camera's distances: stand 1 m and then 2 m away "
        "when asked (about a minute). CAMERA is a name from the --rig file; "
        "without it, the main camera.",
    )
    parser.add_argument(
        "--save-profile",
        type=str,
        default=None,
        metavar="PROFILE.json|NAME",
        help="with --pinch-calibrate, save the calibrated profile. If the value "
        "contains a separator or ends in .json, it is treated as a path; "
        "otherwise as a bare name saved into the profiles directory.",
    )
    parser.add_argument(
        "--pinch-profile",
        type=str,
        default=None,
        metavar="PROFILE.json",
        help="load calibrated pinch thresholds (ENTER/EXIT/local gap) from PROFILE.json",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        metavar="NAME",
        help="use a named profile from the profiles directory",
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="print the available profiles and exit",
    )
    parser.add_argument(
        "--capabilities",
        action="store_true",
        help="print the effective capability set (as seeded by the other flags) "
        "and exit, without opening the camera",
    )
    parser.add_argument(
        "--init-config",
        action="store_true",
        help="write a default settings.toml and exit",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="print the effective settings and where each came from, then exit",
    )
    parser.add_argument(
        "--import-profile",
        nargs=2,
        metavar=("PATH", "NAME"),
        help="import an existing JSON profile into the profiles directory under NAME",
    )
    parser.add_argument(
        "--source",
        choices=("camera", "video", "frames"),
        default="camera",
        help="frame source: the live camera (default), a recorded video file, "
        "or a directory of images. A file source lets the whole pipeline, "
        "MediaPipe included, run with no camera attached.",
    )
    parser.add_argument(
        "--source-path",
        type=str,
        default=None,
        metavar="PATH",
        help="the video file or image directory for --source video|frames",
    )
    parser.add_argument(
        "--source-fps",
        type=float,
        default=30.0,
        help="declared frame rate for a file source (default 30)",
    )
    parser.add_argument(
        "--source-loop",
        action="store_true",
        help="loop a finite --source video|frames forever instead of exiting "
        "when it runs out",
    )
    parser.add_argument(
        "--pace",
        choices=("realtime", "fast"),
        default=None,
        help="camera: always realtime. File sources: 'fast' (default) returns "
        "frames as quickly as the pipeline can consume them; 'realtime' "
        "paces them at --source-fps.",
    )
    parser.add_argument(
        "--fake-output",
        action="store_true",
        help="force the dry-run cursor/button backends even if --real-cursor / "
        "--real-left-button are given, so a run can never post a real OS "
        "event. Combine with --source video|frames for a camera-free, "
        "OS-input-free end-to-end run.",
    )
    parser.add_argument(
        "--control-server",
        action="store_true",
        help="start the localhost control server (off by default; no flag, "
        "no open port). Loopback only, token-gated; the URL and token print "
        "once at startup.",
    )
    parser.add_argument(
        "--control-port",
        type=int,
        default=8765,
        help="preferred port for --control-server (default 8765; a free port "
        "is chosen automatically if it is taken)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run without the preview window (no OpenCV UI, T21). Requires an "
        "activation gesture to take control; quit with Ctrl-C (SIGTERM also exits "
        "cleanly). Incompatible with --cursor-debug / --gesture-debug, which "
        "exist only to draw in the window.",
    )
    parser.add_argument(
        "--hud",
        dest="hud",
        action="store_true",
        default=None,
        help="show the always-on-top status HUD (T21). Default: on in "
        "--headless with real output, off otherwise.",
    )
    parser.add_argument(
        "--no-hud",
        dest="hud",
        action="store_false",
        help="disable the always-on-top status HUD even if it would default on.",
    )
    parser.add_argument(
        "--hud-corner",
        choices=("top-right", "top-left", "bottom-right", "bottom-left"),
        default="top-right",
        help="screen corner for the HUD (default top-right)",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="console and structured-log level (default INFO). DEBUG allows "
        "bulk landmark data into structured log fields; INFO and above never do.",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        metavar="PATH.jsonl",
        help="also write structured JSONL log records to PATH (rotated at 5 MB, "
        "5 backups). The console output is unaffected either way.",
    )

    args = parser.parse_args(argv)

    if args.trace_face and not args.trace:
        print(
            "error: --trace-face requires --trace (it adds a field to that "
            "trace; it does not record on its own).",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.gesture_bench and (not args.trace or args.headless):
        print(
            "error: --gesture-bench needs --trace (it is a recording) and the "
            "preview window (it shows the instructions), so not --headless.",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.headless and (args.cursor_debug or args.gesture_debug):
        print(
            "error: --headless is incompatible with --cursor-debug / "
            "--gesture-debug: those flags exist only to draw in the preview "
            "window, which --headless does not open.",
            file=sys.stderr,
        )
        sys.exit(2)

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from holocontrol.logging_setup import setup as setup_structured_logging

    setup_structured_logging(level=args.log_level, log_file=args.log_file)
    if args.log_file:
        print(f"structured log -> {args.log_file}")

    # Load settings early so all sub-commands can use them
    settings, warnings = load()
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)

    if args.init_config:
        write_default(settings_path())
        print(f"Created default settings at {settings_path()}")
        return 0

    if args.show_config:
        # Show effective settings with sources
        print(f"Settings file: {settings_path()}")
        for w in warnings:
            print(f"  warning: {w}")
        print()
        defaults = {
            "camera_device": config.CAMERA_DEVICE,
            "mirror_preview": True,
            "preferred_hand": config.CURSOR_PREFERRED_HAND,
            "anchor_mode": config.CURSOR_ANCHOR_MODE,
            "base_gain": config.CURSOR_BASE_GAIN,
            "points_per_unit": config.CURSOR_REAL_POINTS_PER_UNIT,
            "double_click_window_seconds": config.CURSOR_DOUBLE_CLICK_WINDOW_SECONDS,
            "pinch_lock_ms": config.CURSOR_PINCH_LOCK_MS,
            "drag_slop_points": config.CURSOR_DRAG_SLOP_POINTS,
            "active_profile": None,
        }
        # Find which values came from settings.toml
        path = settings_path()
        file_values = {}
        if path.exists():
            try:
                import tomllib
                with path.open("rb") as f:
                    file_values = tomllib.load(f)
            except Exception:
                pass
        for key, default_val in defaults.items():
            val = getattr(settings, key)
            if key in file_values:
                source = "settings.toml"
            elif val != default_val:
                source = "command line (not yet implemented for all)"
            else:
                source = "config.py default"
            print(f"  {key} = {val}  [{source}]")
        return 0

    if args.check is not None:
        from holocontrol.app.check import run_check

        return run_check(args.device, fetch=args.check == "fetch")

    if args.list_profiles:
        profiles = list_profiles()
        if profiles:
            for p in profiles:
                print(p)
        else:
            print("(no profiles)")
        return 0

    if args.capabilities:
        from holocontrol.capabilities import Capability, CapabilitySet

        caps = CapabilitySet()
        real_mode = args.real_cursor or args.real_cursor_dry_run
        if real_mode:
            caps.request({Capability.CURSOR_MOVE: True})
            if args.real_left_click or args.real_right_click:
                caps.request({Capability.MOUSE_BUTTONS: True}, confirmed=True)
            if args.real_scroll:
                caps.request({Capability.SCROLL: True}, confirmed=True)
        if args.face_tracking:
            caps.request({Capability.FACE_TRACKING: True}, confirmed=True)
        if args.environment:
            caps.request({Capability.ENVIRONMENT: True}, confirmed=True)
        if args.spatial:
            caps.request({Capability.SPATIAL: True}, confirmed=True)
        if args.fire_watch:
            caps.request({Capability.FIRE_WATCH: True}, confirmed=True)
        if args.two_hands or args.holo:
            caps.request({Capability.WINDOW_CONTROL: True}, confirmed=True)
        print("Effective capabilities (as seeded by the other flags):")
        for cap, enabled in caps.as_dict().items():
            note = ""
            if cap == "mouse_buttons" and not enabled:
                note = "  (needs confirmation to enable; --real-left-button/--real-right-button confirms it)"
            elif cap == "scroll" and not enabled:
                note = "  (needs confirmation to enable; --real-scroll confirms it)"
            elif cap == "face_tracking" and not enabled:
                note = "  (needs confirmation to enable; --face-tracking confirms it, T29)"
            elif cap == "environment" and not enabled:
                note = "  (needs confirmation to enable; --environment confirms it)"
            elif cap == "spatial" and not enabled:
                note = "  (needs confirmation to enable; --spatial confirms it)"
            elif cap == "fire_watch" and not enabled:
                note = "  (needs confirmation to enable; --fire-watch confirms it)"
            elif cap == "window_control" and not enabled:
                note = "  (needs --two-hands, which confirms it)"
            print(f"  {cap:<15} {'on' if enabled else 'off'}{note}")
        print(
            "\nThis snapshot is what the process would start with; the control "
            "server (--control-server, T27) can change any of these at runtime "
            "-- MOUSE_BUTTONS, SCROLL, FACE_TRACKING, ENVIRONMENT, SPATIAL and FIRE_WATCH still need confirmation "
            "there too."
        )
        return 0

    if args.import_profile:
        path_str, name = args.import_profile
        try:
            from holocontrol.gestures.calibration import profile_from_json
            with open(path_str) as fh:
                profile = profile_from_json(fh.read())
            save_profile(name, profile)
            print(f"Imported {path_str} as profile {name!r}")
        except (OSError, ValueError, FileNotFoundError) as exc:
            print(f"error: could not import profile: {exc}", file=sys.stderr)
            sys.exit(1)
        return 0

    from holocontrol.spatial.rig import RigError, default_rig, load_rig

    try:
        rig = load_rig(Path(args.rig)) if args.rig else default_rig()
        if args.source == "camera":
            rig = rig.with_main_device(args.device)
    except RigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    from holocontrol.toml_checks import TomlError
    from holocontrol.zones import load_zones

    if args.zones and not args.environment:
        parser.error("--zones watches what --environment finds: give both")
    try:
        zones = load_zones(Path(args.zones)) if args.zones else ()
    except TomlError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    device = args.device
    if rig.cameras and rig.cameras[0].device is not None:
        device = rig.cameras[0].device

    if args.distance_calibrate is not None:
        from holocontrol.app.distance_calibration_cli import run_distance_calibrate

        sys.exit(run_distance_calibrate(rig, args.distance_calibrate, main_device=device))

    if args.pinch_calibrate:
        # Handle --save-profile with path or bare name
        if args.save_profile:
            save_to = args.save_profile
            if "/" in save_to or "\\" in save_to or save_to.endswith(".json"):
                # It's a path
                pass  # calibration_cli will handle it
            else:
                # It's a bare name, save to profiles dir
                from holocontrol.app.paths import profiles_dir
                save_to = str(profiles_dir() / f"{save_to}.json")
            sys.exit(run_pinch_calibrate(
                args.device, save_profile=save_to, calibrate_all=args.calibrate_all,
                record_path=args.trace,
            ))
        sys.exit(run_pinch_calibrate(
            args.device, calibrate_all=args.calibrate_all, record_path=args.trace
        ))

    if args.cursor_calibrate:
        sys.exit(run_cursor_calibrate(args.device))

    if args.pose_calibrate:
        base_profile, _source = _resolve_profile(args, settings)
        save_to = None
        if args.save_profile:
            save_to = args.save_profile
            if not ("/" in save_to or "\\" in save_to or save_to.endswith(".json")):
                from holocontrol.app.paths import profiles_dir

                save_to = str(profiles_dir() / f"{save_to}.json")
        sys.exit(run_pose_calibrate(
            args.device, save_profile=save_to, base_profile=base_profile, record_path=args.trace
        ))

    # Resolve calibration profile
    profile, profile_source = _resolve_profile(args, settings)
    if profile:
        logger.info(
            "Using calibrated profile from %s: enter=%s exit=%s local=%s",
            profile_source,
            profile.contact_enter_2d,
            profile.contact_exit_2d,
            profile.local_gap_enter,
        )
        if (
            profile.pose_min_margin is not None
            and profile.pose_min_margin > config.POSE_MIN_MARGIN_MAX
        ):
            logger.warning(
                "profile pose_min_margin=%.3f is above the usable maximum %.2f "
                "(it would make every pose UNKNOWN); using %.2f. Re-run "
                "--pose-calibrate with --pinch-profile and --save-profile to "
                "replace it.",
                profile.pose_min_margin,
                config.POSE_MIN_MARGIN_MAX,
                config.POSE_MIN_MARGIN_MAX,
            )

    if args.real_left_click and not (args.real_cursor or args.real_cursor_dry_run):
        print(
            "error: --real-left-button requires --real-cursor (or "
            "--real-cursor-dry-run).",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.real_right_click:
        if not (args.real_cursor or args.real_cursor_dry_run):
            print(
                "error: --real-right-button requires --real-cursor (or "
                "--real-cursor-dry-run).",
                file=sys.stderr,
            )
            sys.exit(2)
        if profile is None or profile.middle_contact_enter_2d is None:
            print(
                "error: --real-right-button requires a profile with middle-pinch "
                "calibration (run --pinch-calibrate --save-profile NAME, which now "
                "collects the middle stages too, or --calibrate-all). Refusing to "
                "guess the right-click thresholds.",
                file=sys.stderr,
            )
            sys.exit(2)

    if args.desk is not None and not args.holo:
        print("error: --desk needs --holo.", file=sys.stderr)
        sys.exit(2)
    if args.desk is not None and not Path(args.desk).expanduser().is_dir():
        print(f"error: --desk: there is no folder {args.desk}", file=sys.stderr)
        sys.exit(2)
    if args.holo:
        if args.real_cursor or args.headless or args.gesture_bench:
            print(
                "error: --holo draws a desktop of its own: it does not go with "
                "--real-cursor, --headless or --gesture-bench.",
                file=sys.stderr,
            )
            sys.exit(2)
        args.two_hands = True
    if args.real_windows and not (args.two_hands and args.real_cursor):
        print("error: --real-windows needs --two-hands and --real-cursor.", file=sys.stderr)
        sys.exit(2)
    if args.real_scroll:
        if not config.SCROLL_ENABLED:
            print(
                "error: --real-scroll is requested but config.SCROLL_ENABLED is "
                "False (a repo-wide kill switch, independent of calibration).",
                file=sys.stderr,
            )
            sys.exit(2)
        if not (args.real_cursor or args.real_cursor_dry_run):
            print(
                "error: --real-scroll requires --real-cursor (or "
                "--real-cursor-dry-run).",
                file=sys.stderr,
            )
            sys.exit(2)
        if profile is None or profile.ring_contact_enter_2d is None:
            print(
                "error: --real-scroll requires a profile with ring-pinch "
                "calibration (run --pinch-calibrate --save-profile NAME, which now "
                "collects the ring stages too, or --calibrate-all). Refusing to "
                "guess the scroll thresholds.",
                file=sys.stderr,
            )
            sys.exit(2)

    sys.exit(
        run_loop(
            device,
            mirror_preview=not args.no_mirror,
            gesture_debug=args.gesture_debug,
            profile=profile,
            cursor_debug=args.cursor_debug,
            real_cursor=args.real_cursor,
            real_cursor_dry_run=args.real_cursor_dry_run,
            real_left_click=args.real_left_click,
            real_right_click=args.real_right_click,
            real_scroll=args.real_scroll,
            trace_path=args.trace,
            source_kind=args.source,
            source_path=args.source_path,
            source_fps=args.source_fps,
            source_loop=args.source_loop,
            pace=args.pace,
            fake_output=args.fake_output,
            control_server=args.control_server,
            control_port=args.control_port,
            headless=args.headless,
            hud=args.hud,
            hud_corner=args.hud_corner,
            face_tracking=args.face_tracking,
            trace_face=args.trace_face,
            environment=args.environment,
            zones=zones,
            spatial=args.spatial,
            fire_watch=args.fire_watch,
            two_hands=args.two_hands,
            real_windows=args.real_windows,
            holo=args.holo,
            intents=(
                None if args.intents is None
                else Path(args.intents).expanduser() if args.intents else intent_socket_path()
            ),
            desk_folder=Path(args.desk).expanduser() if args.desk is not None else None,
            tidy_desk=args.tidy_desk,
            rig=rig,
            gesture_bench=args.gesture_bench,
            language=args.language or language_of_the_system(),
        )
    )


if __name__ == "__main__":
    main()
