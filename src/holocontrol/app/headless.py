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
) -> str:
    """Render the one-line headless status text (no leading \\r; the caller
    decides how/whether to write it)."""
    hand_label = hand or "-"
    face_label = "ON" if face_active else "off"
    return (
        f"[{state:<11}]  fps {fps:4.1f}  hand {hand_label:<5}  "
        f"clicks {clicks:<4}  scroll {scroll_state.lower():<8}  "
        f"face {face_label:<3}          ^C to quit"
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
