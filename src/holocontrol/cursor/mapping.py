"""Active camera region -> virtual screen coordinate mapping.

The full camera frame is deliberately not used 1:1.  A configurable inner
ACTIVE REGION is mapped onto the entire virtual screen so small hand
movements inside the region drive the cursor across the whole screen, and
values outside the region clamp to the screen edges (which keeps all four
corners reachable).

Phase 3 uses a unit virtual screen [0, 1]^2; the mapping layer is the only
place that knows about it, so a later phase can retarget a real display.
"""

from __future__ import annotations

import math

from holocontrol import config
from holocontrol.cursor.types import NormalizedPoint, VirtualScreenPoint, clamp01


class ActiveRegionMapping:
    """Affine map from an inner camera region to the virtual screen."""

    def __init__(
        self,
        x_min: float = config.CURSOR_ACTIVE_X_MIN,
        x_max: float = config.CURSOR_ACTIVE_X_MAX,
        y_min: float = config.CURSOR_ACTIVE_Y_MIN,
        y_max: float = config.CURSOR_ACTIVE_Y_MAX,
        mirror_x: bool = False,
    ) -> None:
        self._validate(x_min, x_max, y_min, y_max)
        self._x_min = x_min
        self._x_max = x_max
        self._y_min = y_min
        self._y_max = y_max
        self._mirror_x = mirror_x

    @staticmethod
    def _validate(x_min: float, x_max: float, y_min: float, y_max: float) -> None:
        vals = (x_min, x_max, y_min, y_max)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
            raise ValueError("active region bounds must be finite numbers")
        if not (0.0 <= x_min < x_max <= 1.0):
            raise ValueError(f"invalid horizontal region: {x_min}..{x_max}")
        if not (0.0 <= y_min < y_max <= 1.0):
            raise ValueError(f"invalid vertical region: {y_min}..{y_max}")

    @property
    def region(self) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) in normalized camera coordinates."""
        return (self._x_min, self._x_max, self._y_min, self._y_max)

    def map(self, p: NormalizedPoint) -> VirtualScreenPoint:
        """Map a normalized camera point onto the unit virtual screen.

        Values outside the active region clamp to the nearest edge, which
        guarantees full edge/corner reachability of the virtual screen.
        """
        nx = (p.x - self._x_min) / (self._x_max - self._x_min)
        ny = (p.y - self._y_min) / (self._y_max - self._y_min)
        if self._mirror_x:
            nx = 1.0 - nx
        return VirtualScreenPoint(clamp01(nx), clamp01(ny))
