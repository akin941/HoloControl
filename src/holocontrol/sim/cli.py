"""``holocontrol-sim``: run a scenario, with a window or without."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from holocontrol.app.paths import intent_socket_path
from holocontrol.sim.hand_link import HandLink
from holocontrol.sim.run import COLLISION, CONTROL_SECONDS, MET_MOVING, Simulation
from holocontrol.sim.scenario import load_scenario
from holocontrol.sim.world import Drift
from holocontrol.toml_checks import TomlError
from holocontrol.vehicle.commands import PROFILES

_WINDOW = "HoloControl simulator"
_HAND_SECONDS = 600.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="holocontrol-sim",
        description="Drive a simulated vehicle through the real sensing and safety code. "
        "Keys: space = emergency stop and release, q = quit.",
    )
    parser.add_argument("scenario", type=Path, help="a TOML file; see examples/sim/")
    parser.add_argument("--vehicle", choices=tuple(PROFILES), help="use this one instead")
    parser.add_argument("--headless", action="store_true", help="no window, only the report")
    parser.add_argument("--speed", type=float, default=1.0, help="2 is twice as fast (window only)")
    parser.add_argument("--seed", type=int, default=0, help="other sensor noise")
    parser.add_argument(
        "--drift", type=float, metavar="SHARE",
        help="how wrongly the vehicle counts its own motion: 0.05 is 5 %% in distance "
        "and turning, and 1.5 degrees of unnoticed turning per metre",
    )
    parser.add_argument(
        "--no-localize", action="store_true",
        help="do not correct the position by what the lidar recognizes",
    )
    parser.add_argument(
        "--hand", nargs="?", const="", default=None, metavar="SOCKET",
        help="steer it with your hand: needs 'holocontrol --cursor-debug --intents' running. "
        "Pinch and hold: up is forwards, down backwards, left and right turn. Open the "
        "hand and it stops. The safety code still decides.",
    )
    args = parser.parse_args(argv)
    if args.hand is not None and (args.headless or args.speed != 1.0):
        parser.error("--hand needs the window and the usual speed")
    if not 0.1 <= args.speed <= 20:
        parser.error("--speed must be between 0.1 and 20")
    if args.drift is not None and not -0.5 <= args.drift <= 0.5:
        parser.error("--drift must be between -0.5 and 0.5")
    try:
        scenario = load_scenario(args.scenario, vehicle=args.vehicle, seed=args.seed)
        if args.drift is not None:
            scenario = replace(scenario, drift=Drift(args.drift, args.drift, args.drift / 2.0))
        scenario = replace(scenario, localize=not args.no_localize)
        link = None
        if args.hand is not None:
            scenario = replace(scenario, seconds=max(scenario.seconds, _HAND_SECONDS))
            link = HandLink(
                Path(args.hand).expanduser() if args.hand else intent_socket_path(), scenario.profile
            )
        sim = Simulation(scenario, link.wish if link is not None else None)
    except TomlError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(
            f"error: no hand to listen to ({exc}). Start this first, in another window:\n"
            "  uv run holocontrol --cursor-debug --intents", file=sys.stderr,
        )
        return 2
    if args.headless:
        sim.run()
    elif not _show(sim, args.speed):
        print("stopped by the user")
        return 0
    print("\n".join(sim.report.lines()))
    return 1 if sim.report.outcome in (COLLISION, MET_MOVING) else 0


def _show(sim: Simulation, speed: float) -> bool:
    """Run in a window; False if the user quit."""
    import cv2

    from holocontrol.sim.view import draw

    governor, halted, last = sim.controller.governor, False, ""
    picture = None
    try:
        for decision in sim:
            started = time.perf_counter()
            what = f"{decision.limit} {decision.reason}".strip()
            if what != last:
                last = what
                print(f"{sim.vehicle.t:6.1f} s  {what}")
            picture = draw(sim, decision)
            cv2.imshow(_WINDOW, picture)
            spare = CONTROL_SECONDS / speed - (time.perf_counter() - started)
            key = cv2.waitKey(max(1, round(spare * 1000))) & 0xFF
            if key in (ord("q"), 27):
                return False
            if key == ord(" "):
                halted = not halted
                if halted:
                    governor.emergency_stop("emergency stop: press space to release")
                else:
                    governor.release()
        if picture is not None:
            cv2.waitKey(1500)
    finally:
        cv2.destroyAllWindows()
    return True


if __name__ == "__main__":
    sys.exit(main())
