"""Turns the frames of a session into messages for other programs. Pure.

One ``state`` message for every frame, and one more for everything that begins or ends.
Only what the hands do: nothing about faces, people or surroundings, and no landmarks.
"""

from __future__ import annotations

from typing import Any

from holocontrol.app.session import SessionFrame
from holocontrol.gestures.types import Action
from holocontrol.platform.button import compute_emergency

VERSION = 1
_HELD = ("PINCHED", "HOLD", "RELEASING")


class IntentStream:
    def __init__(self) -> None:
        self._hand = self._pressed = self._gripping = False
        self._seq = 0

    def hello(self) -> dict[str, Any]:
        """The first message a program gets when it connects."""
        return {"type": "hello", "v": VERSION, "program": "holocontrol"}

    def messages(self, frame: SessionFrame) -> list[dict[str, Any]]:
        cursor, grip = frame.cursor, frame.grip
        reading = frame.readings.get(cursor.control_hand or "")
        hand = reading is not None and cursor.active
        # The same rule as for the mouse button, whether or not there is one: the hand is
        # lost, or another one points now. A mere change of name is neither.
        gone = compute_emergency(cursor, False)
        broken = frame.emergency or gone.reason
        out: list[dict[str, Any]] = []
        if hand != self._hand:
            out.append({"type": "hand", "seen": hand})
        # A press belongs to a pinch: whatever takes that away ends it, with or without
        # an orderly release.
        held = reading is not None and reading.pinch_state in _HELD
        if self._pressed and (frame.action is Action.PINCH_RELEASE or not held or broken):
            opened = frame.action is Action.PINCH_RELEASE and not broken
            out.append({"type": "release", "why": "opened" if opened else broken or "lost"})
            self._pressed = False
        if frame.action is Action.PINCH_START and hand and not broken:
            out.append({"type": "press"})
            self._pressed = True
        if frame.scroll_lines_y or frame.scroll_lines_x:
            out.append({"type": "scroll", "lines": round(float(frame.scroll_lines_y), 3)})
        if grip.holding and not self._gripping:
            out.append({"type": "grip"})
        if self._gripping and not grip.holding:
            out.append({"type": "grip_end", "why": grip.ended or "lost", "thrown": grip.thrown})
        self._hand, self._gripping = hand, grip.holding
        out.append(self._state(frame))
        return self._numbered(out, frame.t)

    def silence(self, t: float) -> list[dict[str, Any]]:
        """No pictures come. Ends whatever was going on, once."""
        out: list[dict[str, Any]] = []
        if self._pressed:
            out.append({"type": "release", "why": "camera silent"})
        if self._gripping:
            out.append({"type": "grip_end", "why": "camera silent", "thrown": ""})
        if self._hand:
            out.append({"type": "hand", "seen": False})
        self._hand = self._pressed = self._gripping = False
        return self._numbered(out, t)

    def _state(self, frame: SessionFrame) -> dict[str, Any]:
        cursor, grip = frame.cursor, frame.grip
        out: dict[str, Any] = {
            "type": "state",
            "doing": frame.interaction,
            "hand": self._hand,
            "pressed": self._pressed,
            "dx": round(float(cursor.cursor_dx), 5),
            "dy": round(float(cursor.cursor_dy), 5),
        }
        if cursor.position is not None:
            out["x"], out["y"] = round(float(cursor.position.x), 5), round(float(cursor.position.y), 5)
        if grip.holding:
            out["grip"] = {
                "both": grip.state == "STRETCH", "dx": round(grip.dx, 5), "dy": round(grip.dy, 5),
                "scale": round(grip.scale, 5), "turn": round(grip.turn, 5),
            }
        return out

    def _numbered(self, messages: list[dict[str, Any]], t: float) -> list[dict[str, Any]]:
        """Numbers without gaps: a program that finds one has missed something."""
        out = []
        for message in messages:
            self._seq += 1
            out.append({**message, "n": self._seq, "t": round(t, 4)})
        return out
