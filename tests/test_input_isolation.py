"""What drives the mouse knows nothing of what the camera sees around the owner.

By what is really loaded, not by names in the source: a new module in between cannot hide it.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

FORBIDDEN = (
    "holocontrol.environment", "holocontrol.zones", "holocontrol.spatial", "holocontrol.fire",
    "holocontrol.context", "holocontrol.app.surroundings", "holocontrol.app.environment_runtime",
    "holocontrol.app.spatial_runtime", "holocontrol.app.fire_runtime", "holocontrol.vehicle",
    "holocontrol.vision.object_detector", "holocontrol.vision.depth_estimator", "Quartz",
)


@pytest.mark.parametrize("module", [
    "holocontrol.app.session", "holocontrol.app.outputs", "holocontrol.app.output_setup",
    "holocontrol.gestures.two_hands", "holocontrol.gestures.state_machine", "holocontrol.cursor",
    "holocontrol.platform.macos_cursor", "holocontrol.platform.macos_windows",
])
def test_nothing_that_drives_input_loads_perception_of_the_surroundings(module):
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}, json, sys; print(json.dumps(sorted(sys.modules)))"],
        capture_output=True, text=True, check=True, timeout=60,
    )
    loaded = json.loads(done.stdout.splitlines()[-1])
    assert module in loaded
    assert [m for m in loaded if any(m == f or m.startswith(f + ".") for f in FORBIDDEN)] == []
