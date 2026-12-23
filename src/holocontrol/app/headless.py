"""Pure helpers for headless mode (T21): the terminal status line and the
stop-signal handler. Split out of app/loop.py so each piece is directly
testable without running the whole camera loop.
"""

from __future__ import annotations

import threading
from typing import IO, Any


def format_status_line(
    *,
    state: str,
    fps: float,
    hand: str | None,
    clicks: int,
    scroll_state: str,
    face_active: bool = False,
    environment_active: bool = False,
    environment_count: int = 0,
    spatial_active: bool = False,
    spatial_near: int = 0,
    fire_label: str = "off",
) -> str:
    """Render the one-line headless status text (no leading \\r; the caller
    decides how/whether to write it)."""
    hand_label = hand or "-"
    face_label = "ON" if face_active else "off"
    env_label = str(environment_count) if environment_active else "off"
    near_label = str(spatial_near) if spatial_active else "off"
    return (
        f"[{state:<11}]  fps {fps:4.1f}  hand {hand_label:<5}  "
        f"clicks {clicks:<4}  scroll {scroll_state.lower():<8}  "
        f"face {face_label:<3}  env {env_label:<3}  near {near_label:<3}  fire {fire_label:<7}  ^C to quit"
    )


def print_status_line(line: str, stream: IO[str]) -> None:
    """Rewrite the status line in place via a carriage return.

    Suppressed entirely when ``stream`` is not a TTY, so a redirected log
    file never fills with control characters.
    """
    if not stream.isatty():
        return
    stream.write("\r" + line)
    stream.flush()


def make_stop_signal_handler(stop_event: threading.Event) -> Any:
    """Build a signal handler that only sets ``stop_event``.

    Never touches OS output: the caller's own loop (on the main thread)
    checks the event and runs its normal teardown. Used for both SIGINT and
    SIGTERM so a supervisor's SIGTERM gets the same safe shutdown Ctrl-C
    already gets via KeyboardInterrupt.
    """

    def _handler(signum: int, frame: object) -> None:
        stop_event.set()

    return _handler


def format_pinch_diag(frame: Any, metrics: Any) -> tuple[str, ...]:
    """Overlay lines explaining the control hand's pinch (drag reliability).

    ``frame`` is a SessionFrame, ``metrics`` a SessionMetrics. Pure, so the
    exact text a user reads while diagnosing a dropped drag is testable.
    """
    control = frame.cursor.control_hand
    reading = frame.readings.get(control) if control is not None else None
    state = reading.pinch_state if reading is not None else "-"
    if frame.pinch_hold_rescued_3d:
        state += " (3D)"
    if frame.dropout_bridged:
        state += " BRIDGING " + ",".join(frame.dropout_bridged)
    ends = metrics.pinch_ends
    return (
        f"PINCH ST    {state}",
        f"PINCH END   last {frame.pinch_end_reason or '-'}  "
        f"opened {ends.get('opened', 0)}  fist {ends.get('fist', 0)}  "
        f"interrupted {ends.get('interrupted', 0)}",
        f"TRACK KEEP  bridges {metrics.dropout_bridges}  flips {metrics.label_flips}  "
        f"3D frames {metrics.hold_rescue_frames}",
    )


_INTERACTION_HINTS = {
    "NO_HAND": "no hand: nothing is controlled",
    "TRACKING": "open hand moves the cursor",
    "CLUTCH": "fist: cursor frozen, reposition freely",
    "PRESSED": "pinch held: button down",
    "GRIP": "two hands hold a window",
    "TRACKING_OFF": "hand tracking is off",
}


def interaction_hint(state: str) -> str:
    """One short line for the HUD describing the current interaction."""
    return _INTERACTION_HINTS.get(state, "")


def format_interaction_diag(frame: Any, metrics: Any) -> tuple[str, ...]:
    """Overlay lines for the interaction model: clutch and click timing.

    Numbers are measured by SessionMetrics from the frames themselves, so
    they mean the same in virtual mode, dry run and real output.
    """
    state = frame.interaction
    if frame.index_dragging:
        state += " (drag)"
    fist = "  fist" if frame.fist_now else ""
    if frame.must_open:
        fist += "  OPEN YOUR HAND ONCE (no pictures came)"
    return (
        f"HAND        {state}{fist}",
        f"CLUTCH      n {metrics.clutches}  freeze {_p50(metrics.clutch_latency_ms)}",
        f"PINCH TIME  down {_p50(metrics.press_confirm_ms)}  "
        f"up {_p50(metrics.release_confirm_ms)}",
    )


def _p50(values: list[float]) -> str:
    if not values:
        return "-"
    ordered = sorted(values)
    return f"{ordered[len(ordered) // 2]:.0f} ms"
