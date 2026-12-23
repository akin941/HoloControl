"""Builds what the live loop drives: cursor, buttons and wheel, real or dry-run.

Each is a separate opt-in, and each that cannot be had is left out with a word about why;
the rest goes on. ``RealOutput`` alone decides when anything is posted.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from holocontrol import config
from holocontrol.app.outputs import (
    DryRunButtonOutput,
    DryRunCursorOutput,
    DryRunRightButtonOutput,
    DryRunScrollOutput,
    RealOutput,
)
from holocontrol.capabilities import CapabilitySet
from holocontrol.logging_setup import log_event
from holocontrol.platform import DragGate, RealCursorDriver, ScreenGeometry, ScreenMapper
from holocontrol.platform.window_mover import WindowMover

if TYPE_CHECKING:
    from holocontrol.platform.macos_cursor import MacOSCursorOutput


@dataclass(frozen=True)
class OutputWishes:
    """What the command line asked for."""

    cursor: bool = False
    dry_run: bool = False
    """Everything but the events themselves. Also without ``cursor``."""
    left_button: bool = False
    right_button: bool = False
    scroll: bool = False

    @property
    def active(self) -> bool:
        return self.cursor or self.dry_run


@dataclass(frozen=True)
class Outputs:
    real: RealOutput
    wishes: OutputWishes
    driver: RealCursorDriver | None
    """Decides where the cursor goes; ``None`` if there is no real cursor."""
    cursor: MacOSCursorOutput | None
    """The backend itself; ``None`` in a dry run, too."""
    geometry: ScreenGeometry | None
    drag_gate: DragGate | None
    left_button_works: bool
    """Wanted, and it could be had."""


def build_outputs(wishes: OutputWishes, capabilities: CapabilitySet) -> Outputs:
    driver, cursor, geometry = _cursor(wishes) if wishes.active else (None, None, None)
    button = right = wheel = None
    if wishes.active and wishes.left_button:
        button = _opened(_left_button, wishes, "left button", "button")
    if wishes.active and wishes.right_button:
        right = _opened(_right_button, wishes, "right button", "right button")
    if wishes.active and wishes.scroll:
        wheel = _opened(_wheel, wishes, "scroll", "scroll")
    gate = DragGate(config.CURSOR_DRAG_SLOP_POINTS) if wishes.active and wishes.left_button else None
    real = RealOutput(
        enabled=wishes.active, dry_run=wishes.dry_run,
        button_enabled=wishes.active and wishes.left_button,
    )
    real.install(
        real_cursor=cursor, real_button=button, real_right_button=right, real_scroll=wheel,
        drag_gate=gate,
    )
    real.set_capabilities(capabilities)
    if driver is not None and geometry is not None:
        real.set_cursor_geometry(geometry)
    return Outputs(real, wishes, driver, cursor, geometry, gate, button is not None)


def _cursor(
    wishes: OutputWishes,
) -> tuple[RealCursorDriver | None, MacOSCursorOutput | None, ScreenGeometry | None]:
    try:
        from holocontrol.platform.macos_cursor import create_output, read_screen_geometry

        # A dry run never builds the backend, so no event can be posted. Where the screen
        # is gets read all the same, so that the numbers are those of the real desktop.
        backend = None if wishes.dry_run else create_output()
        geometry = read_screen_geometry() if backend is None else backend.geometry
        driver = RealCursorDriver(
            ScreenMapper(geometry, config.CURSOR_REAL_POINTS_PER_UNIT),
            backend if backend is not None else DryRunCursorOutput(geometry),
            stable_frames=config.CURSOR_REAL_ARM_STABLE_FRAMES,
            max_delta_points=config.CURSOR_REAL_MAX_DELTA_POINTS,
        )
    except Exception as exc:
        print(f"real cursor unavailable, continuing VIRTUAL-only: {exc}", file=sys.stderr)
        log_event("output", f"real cursor initialization failed: {exc}", level=logging.ERROR)
        return None, None, None
    label = "DRY RUN" if wishes.dry_run else "REAL"
    print(f"REAL CURSOR MODE [{label}]: screen {geometry.width:.0f}x{geometry.height:.0f} logical pts")
    log_event(
        "output", "real cursor initialized",
        mode=label, screen_w=geometry.width, screen_h=geometry.height,
    )
    return driver, backend, geometry


def _opened[T](build: Callable[[bool], T], wishes: OutputWishes, name: str, short: str) -> T | None:
    try:
        output = build(wishes.dry_run)
    except Exception as exc:
        print(f"real {short} unavailable, {short} output DISABLED: {exc}", file=sys.stderr)
        log_event("output", f"real {short} init failed: {exc}", level=logging.ERROR)
        return None
    print(f"REAL {name.upper()} ENABLED{' [DRY RUN]' if wishes.dry_run else ''}")
    log_event("output", f"real {name} initialized", dry_run=wishes.dry_run)
    return output


def _left_button(dry_run: bool) -> Any:
    from holocontrol.platform.macos_cursor import MacOSLeftButtonOutput

    return DryRunButtonOutput() if dry_run else MacOSLeftButtonOutput()


def _right_button(dry_run: bool) -> Any:
    from holocontrol.platform.macos_cursor import MacOSRightButtonOutput

    return DryRunRightButtonOutput() if dry_run else MacOSRightButtonOutput()


def _wheel(dry_run: bool) -> Any:
    from holocontrol.platform.macos_cursor import MacOSScrollOutput

    most = config.SCROLL_MAX_LINES_PER_FRAME
    return DryRunScrollOutput(max_lines_per_frame=most) if dry_run else MacOSScrollOutput(max_lines_per_frame=most)


def build_window_mover(geometry: ScreenGeometry) -> WindowMover | None:
    """For other programs' windows (--real-windows); ``None`` where they cannot be moved."""
    try:
        from holocontrol.platform.macos_windows import MacOSWindows, memory_pool

        mover = WindowMover(
            MacOSWindows(), geometry, config.CURSOR_REAL_POINTS_PER_UNIT, wrap=memory_pool
        )
    except Exception as exc:
        print(f"real windows unavailable, using virtual ones: {exc}", file=sys.stderr)
        log_event("output", f"real windows init failed: {exc}", level=logging.ERROR)
        return None
    print("REAL WINDOWS ENABLED: the other hand's pinch takes the window under the cursor")
    log_event("output", "real windows initialized")
    return mover
