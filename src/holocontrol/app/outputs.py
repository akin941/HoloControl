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
from typing import TYPE_CHECKING, Protocol

from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.logging_setup import log_event
from holocontrol.platform.base import ScreenGeometry
from holocontrol.platform.button import ButtonEmergency, compute_emergency

if TYPE_CHECKING:
    from holocontrol.app.session import SessionFrame


class _ButtonBackend(Protocol):
    """Structural shape shared by the left and right button backends (T19):
    real or dry-run, whichever physical button it drives. Down/up methods
    are named differently per channel (left_down/left_up vs
    right_down/right_up) and dispatched with getattr, so they are not part
    of this protocol."""

    @property
    def disabled(self) -> bool: ...
    def disable(self) -> None: ...
    def close(self) -> None: ...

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


class DryRunScrollOutput:
    """In-memory scroll backend for --real-cursor-dry-run (T20).

    Records scroll() calls (so the scroll pipeline runs identically) but
    posts NO CGEvent. Enforces the same per-call cap the real backend does,
    so a dry-run smoke test exercises the exact same defence-in-depth path.
    """

    def __init__(self, *, max_lines_per_frame: float) -> None:
        self._max_lines = max(0.0, float(max_lines_per_frame))
        self.calls: list[tuple[float, float]] = []
        self._disabled = False

    @property
    def disabled(self) -> bool:
        return self._disabled

    def scroll(self, lines_y: float, lines_x: float = 0.0) -> None:
        if self._disabled:
            return
        lines_y = max(-self._max_lines, min(self._max_lines, lines_y))
        lines_x = max(-self._max_lines, min(self._max_lines, lines_x))
        if lines_y == 0.0 and lines_x == 0.0:
            return
        self.calls.append((lines_y, lines_x))

    def disable(self) -> None:
        self._disabled = True

    def close(self) -> None:
        self._disabled = True


class DryRunRightButtonOutput:
    """In-memory RIGHT button backend for --real-cursor-dry-run (T19).

    Mirrors ``DryRunButtonOutput`` but records right_down()/right_up().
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

    def right_down(self, click_state: int = 1) -> None:
        self.events.append(f"RIGHT_DOWN({click_state})")

    def right_up(self, click_state: int = 1) -> None:
        self.events.append(f"RIGHT_UP({click_state})")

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
        self._real_right_button = None
        self._real_scroll = None
        self._drag_gate = None
        self._capabilities = capabilities
        self._down: set[str] = set()
        """Channels whose DOWN went out and whose UP has not. Only those are ever released:
        an UP too many could end what the owner is dragging with the trackpad."""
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
            self.force_release_all()

    # ------------------------------------------------------------------
    # Backend injection (called by the loop's setup phase)
    # ------------------------------------------------------------------

    def install(
        self,
        *,
        real_cursor,
        real_button,
        drag_gate,
        real_right_button=None,
        real_scroll=None,
    ) -> None:
        """Inject the backends and drag gate built by the loop.

        The loop keeps ownership of the import dance (factory calls,
        Quartz availability, dry-run vs real).  RealOutput only owns the
        per-frame policy (move with gate, press/release, snap, emergency
        close), so injecting already-constructed backends is enough.
        ``real_right_button`` (T19) and ``real_scroll`` (T20) are optional:
        absent unless ``--real-right-button`` / ``--real-scroll`` is active.
        """
        self._real_cursor = real_cursor
        self._real_button = real_button
        self._real_right_button = real_right_button
        self._real_scroll = real_scroll
        self._drag_gate = drag_gate

    # -- button channel iteration (T19) ---------------------------------
    # Every emergency/teardown path iterates this list instead of naming
    # the left button, so adding the right button did not require copying
    # the release/close block a second time.

    def _button_channels(self) -> list[tuple[str, _ButtonBackend, str, str]]:
        """(name, backend, down_method_name, up_method_name) for every
        configured button backend that exists right now."""
        channels: list[tuple[str, _ButtonBackend, str, str]] = []
        if self._real_button is not None:
            channels.append(("left", self._real_button, "left_down", "left_up"))
        if self._real_right_button is not None:
            channels.append(("right", self._real_right_button, "right_down", "right_up"))
        return channels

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
        if self._real_button.disabled:
            return  # and an UP it still owes stays owed
        self._down.add("left")  # before the call: it may fail after the event went out
        try:
            self._real_button.left_down(click_state=click_state)
        except Exception:
            self._real_button.disable()
            raise
        if self._real_button.disabled:
            self._down.discard("left")  # nothing went out

    def release(self, click_state: int) -> None:
        if self._real_button is None:
            return
        if self._capabilities is not None and not self._capabilities.is_enabled(
            Capability.MOUSE_BUTTONS
        ):
            return
        if "left" not in self._down:
            return
        try:
            self._real_button.left_up(click_state=click_state)
        except Exception:
            self._real_button.disable()
            raise
        self._down.discard("left")

    def press_right(self, click_state: int = 1) -> None:
        """T19: right-button DOWN. Always clickState=1 -- there is no
        double right-click."""
        if self._real_right_button is None:
            return
        if self._capabilities is not None and not self._capabilities.is_enabled(
            Capability.MOUSE_BUTTONS
        ):
            return
        if self._real_right_button.disabled:
            return
        self._down.add("right")
        try:
            self._real_right_button.right_down(click_state=click_state)
        except Exception:
            self._real_right_button.disable()
            raise
        if self._real_right_button.disabled:
            self._down.discard("right")  # nothing went out

    def release_right(self, click_state: int = 1) -> None:
        if self._real_right_button is None:
            return
        if self._capabilities is not None and not self._capabilities.is_enabled(
            Capability.MOUSE_BUTTONS
        ):
            return
        if "right" not in self._down:
            return
        try:
            self._real_right_button.right_up(click_state=click_state)
        except Exception:
            self._real_right_button.disable()
            raise
        self._down.discard("right")

    def scroll(self, lines_y: float, lines_x: float = 0.0) -> None:
        """T20: post one scroll event. No-op without a backend or capability."""
        if self._real_scroll is None:
            return
        if self._capabilities is not None and not self._capabilities.is_enabled(
            Capability.SCROLL
        ):
            return
        try:
            self._real_scroll.scroll(lines_y, lines_x)
        except Exception:
            self._real_scroll.disable()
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
        """Single best-effort LEFT release for the safety path.  Never raises.

        Kept as the single-channel entry point for API stability (existing
        callers pass the left channel's clickState); ``force_release_all``
        is the T19 multi-channel version used by capability revocation and
        teardown, where every button gets released regardless of clickState.
        """
        if self._real_button is None:
            return
        if "left" in self._down:
            with contextlib.suppress(Exception):
                # The dry-run fake's ``left_up`` does not raise; a real backend
                # is best-effort here.
                self._real_button.left_up(click_state=click_state)
                self._down.discard("left")
        self._real_button.disable()

    def force_release_all(self, click_states: dict[str, int] | None = None) -> None:
        """Best-effort release of every button channel that is down (T19).

        Releases only; it does not disable a healthy backend (see below).
        Iterates ``_button_channels()`` instead of naming the left button,
        so this list grows (or the right button disappears) without any
        emergency/teardown path needing a second copy of the release logic.
        ``click_states`` overrides the default clickState=1 per channel name
        (only the left channel ever carries double-click semantics; the
        right channel is always 1).
        """
        click_states = click_states or {}
        for name, backend, _down_name, up_name in self._button_channels():
            if name not in self._down:
                continue
            try:
                getattr(backend, up_name)(click_states.get(name, 1))
                self._down.discard(name)
            except Exception:
                # Only a backend that actually failed is switched off. A
                # healthy one stays usable: an emergency release (hand lost,
                # disarm, capability revoked) used to disable it too, so
                # every later click was silently dropped until restart --
                # including after re-activating or re-enabling mouse_buttons.
                backend.disable()

    def apply(self, frame: SessionFrame, real_frame) -> None:
        """Perform the decisions in ``frame`` in the required order.

        Movement first (through the drag gate when the button is held), then
        an emergency release if one was decided, then scroll (T20), then the
        snap, then the button edge.  The order is load-bearing: the button
        backend reads the cursor position at emission time, so the snap must
        happen before the press; the emergency release runs before scroll so
        a button release is never delayed behind a scroll post.

        There is no activation gate (docs/analysis/INTERACTION_MODEL.md):
        movement is governed by the cursor_move capability inside ``move``,
        and buttons by mouse_buttons at the source (Session) and in
        ``press``/``release``.
        """
        # 1. Movement (through drag gate when button is down). T19: there is
        # no right-drag event, so movement is fully suppressed -- not just
        # drag-gated -- while the right button is down, so a context menu
        # opens exactly where the user aimed instead of sliding away.
        if (
            frame.cursor.movement_state == "MOVING"
            and frame.right_button_state != "DOWN"
        ):
            dragged = frame.button_state == "DOWN"
            if real_frame is not None and real_frame.emit:
                self.move(real_frame.delta_points, dragged=dragged)

        # 2. Emergency release, of the channels that are down. Only the left channel's
        # clickState matters (it can be mid-double-click); the right
        # channel never carries double-click state. Runs BEFORE scroll (T20
        # safety review): Session already guarantees scroll_lines are zero
        # whenever a button is held, but releasing first is a cheap, load-
        # bearing-free defence in depth against that guarantee ever having a
        # gap on some future emergency path.
        if frame.emergency:
            log_event(
                "safety",
                f"button force-released: {frame.emergency}",
                level=logging.WARNING,
                click_state=frame.click_state,
                seq=frame.seq,
            )
            self.force_release_all({"left": frame.click_state})

        # 3. Scroll (T20). A backend failure here must not take down the
        # whole session the way an unhandled exception would: scroll fires
        # every frame the gesture is held (far more often than a click), so
        # this is deliberately swallowed after scroll() has already
        # disabled the backend, instead of propagating like press/release do.
        if frame.scroll_lines_y != 0.0 or frame.scroll_lines_x != 0.0:
            with contextlib.suppress(Exception):
                self.scroll(frame.scroll_lines_y, frame.scroll_lines_x)

        # 4. Snap (for promoted double-click) - must happen before press
        if frame.snapped and frame.snap_to is not None:
            self.snap(frame.snap_to)

        # 5. Button edge events. Never a press on a frame that released in
        # an emergency (Session already guarantees this; defence in depth,
        # since UP-then-DOWN here would leave the OS button held).
        if frame.button_event == "LEFT_DOWN" and not frame.emergency:
            self.press(frame.click_state)
        elif frame.button_event == "LEFT_UP":
            self.release(frame.click_state)

        if frame.right_button_event == "LEFT_DOWN" and not frame.emergency:
            # ButtonEvent has no separate RIGHT_DOWN/UP member: T19 reuses
            # the same enum for the right ButtonController, so its event
            # strings are still "LEFT_DOWN"/"LEFT_UP" even though this is
            # the right-button decision. See SessionFrame.right_button_event.
            self.press_right()
        elif frame.right_button_event == "LEFT_UP":
            self.release_right()

    def close(self) -> None:
        """Release every held button, then close both backends. Never raises.

        Iterates ``_button_channels()`` (T19) instead of naming the left
        button, so the right button gets the identical release-then-close
        sequence without a second copy of this method.
        """
        for name, backend, _down_name, up_name in self._button_channels():
            if name in self._down:
                # Also if it was switched off after a failure: this is the last chance.
                with contextlib.suppress(Exception):
                    getattr(backend, up_name)(1)
                    self._down.discard(name)
            backend.disable()
            with contextlib.suppress(Exception):
                backend.close()
        if self._real_cursor is not None:
            with contextlib.suppress(Exception):
                self._real_cursor.close()
        # T20: scroll has no "held" state to release (fire-and-forget
        # events, nothing stays down), so it is not in _button_channels();
        # just close it.
        if self._real_scroll is not None:
            with contextlib.suppress(Exception):
                self._real_scroll.close()

    # -- accessors for the loop / overlay / tests -------------------

    @property
    def real_cursor(self):
        return self._real_cursor

    @property
    def real_button(self):
        return self._real_button

    @property
    def real_scroll(self):
        return self._real_scroll

    @property
    def dry_run(self) -> bool:
        return self._dry_run

    @property
    def button_enabled(self) -> bool:
        return self._button_enabled
