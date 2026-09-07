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

from holocontrol import config
from holocontrol.app.calibration_cli import (
    run_cursor_calibrate,
    run_pinch_calibrate,
)
from holocontrol.app.loop import run_loop

logger = logging.getLogger(__name__)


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
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.pinch_calibrate:
        sys.exit(run_pinch_calibrate(args.device, save_profile=args.save_profile))

    if args.cursor_calibrate:
        sys.exit(run_cursor_calibrate(args.device))

    profile = None
    if args.pinch_profile:
        try:
            from holocontrol.gestures.calibration import profile_from_json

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

    if args.real_left_button and not (args.real_cursor or args.real_cursor_dry_run):
        print(
            "error: --real-left-button requires --real-cursor (or "
            "--real-cursor-dry-run).",
            file=sys.stderr,
        )
        sys.exit(2)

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
