"""Application layer: real cursor and button wiring.

This module owns the per-frame output of the Session pipeline:
the backends (real macOS or dry-run fakes), the drag gate, the emergency
release policy and the snap window.  Everything here used to live inline in
``main.py``'s 400-line ``run_loop``; the refactor moves it out so the same
class can be driven by the live loop and by the replay harness.
"""

from __future__ import annotations

import contextlib
import logging
import math
from typing import TYPE_CHECKING

from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.logging_setup import log_event
from holocontrol.platform.base import ScreenGeometry
from holocontrol.platform.button import ButtonEmergency, compute_emergency

if TYPE_CHECKING:
    from holocontrol.app.session import SessionFrame

# ------------------------------------------------------------------ #
# Dry-run fakes (unchanged from the previous main.py implementation)
# ------------------------------------------------------------------ #


class DryRunCursorOutput:
    """In-memory cursor backend for --real-cursor-dry-run.

    Never touches the OS: it just advances an internal position by the posted
    deltas (and clamps to geometry), so the mapping/arming path is exercised
    identically without a single CGEvent.  Used by tests as Opt.(fake).
    """

    def __init__(self, geometry: ScreenGeometry) -> None:
        self.geometry: ScreenGeometry = geometry
        self._pos = (
            geometry.origin_x + geometry.width / 2.0,
            geometry.origin_y + geometry.height / 2.0,
        )
        self.moves: list[tuple[float, float]] = []
        self.drag_events: list[tuple[float, float]] = []
        self.warps: list[tuple[float, float]] = []

    def current_position_points(self) -> tuple[float, float]:
        return self._pos

    def move_by(self, dx_points: float, dy_points: float, *, dragged: bool = False) -> None:
        if not (math.isfinite(dx_points) and math.isfinite(dy_points)):
            return
        x, y = self._pos
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x + dx_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y + dy_points))
        if nx == x and ny == y:
            return  # already at the bound; no event (mirrors real backend)
        self._pos = (nx, ny)
        if dragged:
            self.drag_events.append((nx, ny))
        else:
            self.moves.append((dx_points, dy_points))

    def warp_to(self, x_points: float, y_points: float) -> None:
        if not (math.isfinite(x_points) and math.isfinite(y_points)):
            return
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y_points))
        self._pos = (nx, ny)
        self.warps.append((nx, ny))

    def close(self) -> None:
        pass


class DryRunButtonOutput:
    """In-memory button backend for --real-cursor-dry-run.

    Records left_down()/left_up() calls (so the button pipeline runs
    identically) but posts NO CGEvent.  Also implements
    current_position_points() so drag distance can be measured.
    """

    def __init__(self) -> None:
        self.events: list[str] = []
        self._disabled = False
        self._pos = (500.0, 500.0)

    @property
    def disabled(self) -> bool:
        return self._disabled

    def current_position_points(self) -> tuple[float, float]:
        return self._pos

    def left_down(self, click_state: int = 1) -> None:
        self.events.append(f"LEFT_DOWN({click_state})")

    def left_up(self, click_state: int = 1) -> None:
        self.events.append(f"LEFT_UP({click_state})")

    def disable(self) -> None:
        self._disabled = True

    def close(self) -> None:
        self._disabled = True


# ------------------------------------------------------------------ #
# Emergency policy (pure)
# ------------------------------------------------------------------ #


# ------------------------------------------------------------------ #
# Real output owner
# ------------------------------------------------------------------ #


class RealOutput:
    """Owns the real cursor and button backends and the safety policy.

    Construction is the only place that may fail; every per-frame method is
    safe to call whether or not the backends exist.  The emergency policy
    lives here rather than in the loop so it is unit-testable: hand loss, a
    genuine ownership switch, a mapping guard or a disabled driver must each
    release the button exactly once.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        dry_run: bool,
        button_enabled: bool,
        capabilities: CapabilitySet | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._dry_run = bool(dry_run)
        self._button_enabled = bool(button_enabled)
        self._real_cursor = None
        self._real_button = None
        self._drag_gate = None
        self._capabilities = capabilities
        # Counts visible to the rest of the app; updated when each event is
        # applied.
        self.drag_suppressed: int = 0
        # Snap window: a counter that resets to False on the second DOWN's
        # own UP; the snap fires only for the promoted (clickState=2) one.

    def set_capabilities(self, capabilities: CapabilitySet | None) -> None:
        """Attach (or detach) the capability set consulted by move/press/release."""
        self._capabilities = capabilities

    def on_capability_revoked(self, capability: Capability) -> None:
        """React to a capability turning off while the session runs (T26).

        Only MOUSE_BUTTONS needs a reaction: a held button must be released
        immediately, exactly like any other emergency, so revoking the
        capability can never leave a click or a drag stuck.  This call is
        unconditional -- it does not itself check whether the capability is
        currently enabled -- because it exists to run precisely at the
        moment it just became disabled.
        """
        if capability is Capability.MOUSE_BUTTONS:
            self.force_release(1)

    # ------------------------------------------------------------------
    # Backend injection (called by the loop's setup phase)
    # ------------------------------------------------------------------

    def install(
        self,
        *,
        real_cursor,
        real_button,
        drag_gate,
    ) -> None:
        """Inject the backends and drag gate built by the loop.

        The loop keeps ownership of the import dance (factory calls,
        Quartz availability, dry-run vs real).  RealOutput only owns the
        per-frame policy (move with gate, press/release, snap, emergency
        close), so injecting already-constructed backends is enough.
        """
        self._real_cursor = real_cursor
        self._real_button = real_button
        self._drag_gate = drag_gate

    def set_cursor_geometry(self, geometry) -> None:
        """Inject the desktop geometry used by the dry-run cursor.

        The macOS backend reads its own geometry on construction; the
        dry-run fake needs the caller's geometry to clamp its internal
        position.
        """
        self._cursor_geometry = geometry
        if self._real_cursor is not None and isinstance(self._real_cursor, DryRunCursorOutput):
            self._real_cursor.geometry = geometry

    # -- pure decision ------------------------------------------------

    def emergency_reason(
        self, snapshot, driver_disabled: bool
    ) -> ButtonEmergency:
        """Pure decision: should the button be force-released this frame?

        Delegates to ``platform.button.compute_emergency``, the single copy
        of this policy.  Kept as a method for API stability; do not re-paste
        the logic here.
        """
        return compute_emergency(snapshot, driver_disabled)

    # -- applied output ------------------------------------------------

    def move(self, delta_points, *, dragged: bool) -> bool:
        """Apply a movement delta.  Returns True if the backend was called."""
        if self._real_cursor is None:
            return False
        if self._capabilities is not None and not self._capabilities.is_enabled(
            Capability.CURSOR_MOVE
        ):
            return False
        send = True
        if dragged and self._drag_gate is not None:
            send = self._drag_gate.allow(*delta_points)
            if not send:
                self.drag_suppressed += 1
        if send:
            self._real_cursor.move_by(*delta_points, dragged=dragged)
        return send

    def press(self, click_state: int) -> None:
        if self._real_button is None:
            return
        if self._capabilities is not None and not self._capabilities.is_enabled(
            Capability.MOUSE_BUTTONS
        ):
            return
        try:
            self._real_button.left_down(click_state=click_state)
        except Exception:
            self._real_button.disable()
            raise

    def release(self, click_state: int) -> None:
        if self._real_button is None:
            return
        if self._capabilities is not None and not self._capabilities.is_enabled(
            Capability.MOUSE_BUTTONS
        ):
            return
        try:
            self._real_button.left_up(click_state=click_state)
        except Exception:
            self._real_button.disable()
            raise

    def snap(self, position: tuple[float, float]) -> None:
        """Snap the second click onto ``position``.  No-op if no backend."""
        if self._real_cursor is None:
            return
        with contextlib.suppress(Exception):
            # A failed snap must not cancel the click: the second click
            # still lands where the cursor is.
            self._real_cursor.warp_to(*position)

    # -- emergency release and shutdown --------------------------------

    def force_release(self, click_state: int) -> None:
        """Single best-effort release for the safety path.  Never raises."""
        if self._real_button is None:
            return
        with contextlib.suppress(Exception):
            # The dry-run fake's ``left_up`` does not raise; a real backend
            # is best-effort here.
            self._real_button.left_up(click_state=click_state)
        self._real_button.disable()

    def apply(self, frame: SessionFrame, real_frame) -> None:
        """Perform the decisions in ``frame`` in the required order.

        Movement first (through the drag gate when the button is held), then
        an emergency release if one was decided, then the snap, then the
        button edge.  The order is load-bearing: the button backend reads the
        cursor position at emission time, so the snap must happen before the
        press.

        ``frame.output_allowed`` (the control gate, T17) gates movement here:
        the virtual cursor in ``frame.cursor`` keeps updating regardless, but
        no delta reaches the real backend while the gate is closed.  Button
        events and the snap are already suppressed at the source -- Session
        never emits them while the gate is closed -- so only movement needs
        the check here.
        """
        # 1. Movement (through drag gate when button is down)
        if frame.output_allowed and frame.cursor.movement_state == "MOVING":
            dragged = frame.button_state == "DOWN"
            if real_frame is not None and real_frame.emit:
                self.move(real_frame.delta_points, dragged=dragged)

        # 2. Emergency release
        if frame.emergency:
            log_event(
                "safety",
                f"button force-released: {frame.emergency}",
                level=logging.WARNING,
                click_state=frame.click_state,
                seq=frame.seq,
            )
            self.force_release(frame.click_state)

        # 3. Snap (for promoted double-click) - must happen before press
        if frame.snapped and frame.snap_to is not None:
            self.snap(frame.snap_to)

        # 4. Button edge events
        if frame.button_event == "LEFT_DOWN":
            self.press(frame.click_state)
        elif frame.button_event == "LEFT_UP":
            self.release(frame.click_state)

    def close(self) -> None:
        """Release a held button, then close both backends.  Never raises."""
        if self._real_button is not None and not self._real_button.disabled:
            self.force_release(1)
        if self._real_button is not None:
            with contextlib.suppress(Exception):
                self._real_button.close()
        if self._real_cursor is not None:
            with contextlib.suppress(Exception):
                self._real_cursor.close()

    # -- accessors for the loop / overlay / tests -------------------

    @property
    def real_cursor(self):
        return self._real_cursor

    @property
    def real_button(self):
        return self._real_button

    @property
    def dry_run(self) -> bool:
        return self._dry_run

    @property
    def button_enabled(self) -> bool:
        return self._button_enabled
