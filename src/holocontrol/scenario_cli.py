"""CLI runner for scripted scenarios (T24): holocontrol-scenario.

    holocontrol-scenario tests/scenarios/*.json
    holocontrol-scenario tests/scenarios/double_click_at_rest.json --verbose
    holocontrol-scenario tests/scenarios/            # a directory: every .json in it
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from holocontrol.scenario import Scenario, ScenarioError, run_scenario


def _collect_paths(args: list[str]) -> list[Path]:
    paths: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.json")))
        else:
            paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run scripted HoloControl gesture scenarios (no camera needed)"
    )
    parser.add_argument("paths", nargs="+", help="scenario .json files or a directory")
    parser.add_argument("--verbose", action="store_true", help="print every scenario's event timeline")
    args = parser.parse_args(argv)

    files = _collect_paths(args.paths)
    if not files:
        print("error: no scenario files found", file=sys.stderr)
        return 2

    failed = 0
    for path in files:
        try:
            scenario = Scenario.from_file(path)
        except (ScenarioError, OSError) as exc:
            print(f"{path}: ERROR loading scenario: {exc}")
            failed += 1
            continue

        result = run_scenario(scenario)
        status = "PASS" if result.passed else "FAIL"
        print(f"{scenario.name} ... {status}")
        if args.verbose or not result.passed:
            for line in result.diff:
                print(f"  {line}")
        if not result.passed:
            failed += 1

    total = len(files)
    print(f"\n{total - failed}/{total} scenarios passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
