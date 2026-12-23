"""Draws the holographic desktop: glass panels in a dark room, and the hands as light.

The camera's picture is not shown unless asked for (key ``c``), and never kept. Whatever
is watching (face, surroundings, fire) is named at the top, as on every other surface.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from holocontrol import config
from holocontrol.app.desk_files import DeskFiles
from holocontrol.app.holo_desk import CLOCK, HANDS, NOTES, PICTURE, RADAR, SHAPES, SOLID, HoloDesk
from holocontrol.app.virtual_windows import VirtualWindow
from holocontrol.gestures.two_hands import STRETCH, GripFrame
from holocontrol.vision.landmarks import HAND_CONNECTIONS, INDEX_FINGER_TIP, THUMB_TIP, Hand
from holocontrol.vision.letters import Color, width, wrapped, write

# BGR
_ICE: Color = (255, 214, 120)
_BRIGHT: Color = (255, 245, 215)
_DIM: Color = (150, 118, 62)
_WARM: Color = (90, 180, 255)
_ALARM: Color = (70, 70, 255)
_GLASS: Color = (46, 32, 14)
_LINE: Color = (70, 48, 20)
_SMALL_BLUR = 4
"""The glow is worked out in a picture this many times smaller."""
_TITLE = 30
_OUTCOME_SHOWN_FRAMES = 25


class HoloView:
    def __init__(self, desk: HoloDesk, files: DeskFiles | None = None) -> None:
        self._desk, self._files = desk, files
        self.width, self.height = config.HOLO_SIZE
        self._room = _room(self.width, self.height)
        self.show_camera = False
        self._small: tuple[np.ndarray, tuple[int, int], np.ndarray] | None = None
        """The picture as it was last drawn."""
        self._outcome, self._outcome_frames = "", 0

    def draw(
        self,
        frame: np.ndarray,
        hands: list[Hand],
        readings: Mapping[str, Any],
        fps: float,
        latency_ms: float = 0.0,
        gesture_latency_ms: float = 0.0,
        *,
        now: datetime | None = None,
        **more: Any,
    ) -> np.ndarray:
        """Takes what the debug view takes and draws what of it belongs here."""
        out = self._room.copy()
        _floor(out, *self._desk.eye.shift(config.HOLO_ROOM_CM))
        if self.show_camera:
            picture = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
            cv2.addWeighted(out, 1.0, cv2.merge([grey, grey // 2, grey // 4]), 0.35, 0.0, dst=out)
        light = np.zeros_like(out)
        if self._files is not None:
            self._files.look(self._desk.time)
        desk, t = self._desk, self._desk.time
        for one in desk.windows:
            content = self._content(one, readings, fps, now or datetime.now(), t, more)
            self._pane(out, light, one, content, held=one is desk.held)
        self._shelf(out, light)
        grip: GripFrame | None = more.get("grip")
        self._hands(light, hands, grip)
        self._cursor(light, more.get("cursor"), readings)
        _glow(out, light)
        self._words(out, grip, more)
        return out

    # -- the glass ---------------------------------------------------------

    def _pane(
        self, out: np.ndarray, light: np.ndarray, one: VirtualWindow, content: np.ndarray, held: bool
    ) -> None:
        """Panels at the sides turn towards whoever sits in front of them."""
        x, y, wide, high_ = self._desk.seen_at(one)
        x0, y0 = x * self.width, y * self.height
        x1, y1 = x0 + wide * self.width, y0 + high_ * self.height
        lean = 0.10 * (x + wide / 2.0 - 0.5) * 2.0 * (y1 - y0) / 2.0
        quad = np.array(
            [[x0, y0 + lean], [x1, y0 - lean], [x1, y1 + lean], [x0, y1 - lean]], dtype=np.float32
        )
        low = np.maximum(0, np.floor(quad.min(axis=0))).astype(int)
        high = np.minimum([self.width, self.height], np.ceil(quad.max(axis=0))).astype(int)
        if (high - low < 2).any():
            return
        inside = quad - low.astype(np.float32)
        h, w = content.shape[:2]
        flat = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        size = (int(high[0] - low[0]), int(high[1] - low[1]))
        drawn = cv2.warpPerspective(
            content, cv2.getPerspectiveTransform(flat, inside), size, flags=cv2.INTER_LINEAR
        )
        mask = np.zeros((size[1], size[0]), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(inside).astype(np.int32), (255.0,))
        part = (slice(low[1], high[1]), slice(low[0], high[0]))
        # What is behind stays a little visible, its glow too.
        cv2.copyTo(cv2.addWeighted(out[part], 0.30, drawn, 1.0, 0.0), mask, out[part])
        cv2.copyTo(cv2.convertScaleAbs(light[part], alpha=0.2), mask, light[part])
        edge = _BRIGHT if held else _ICE
        corners = np.round(quad).astype(np.int32)
        cv2.polylines(light, [corners], True, edge if held else _DIM, 2 if held else 1, cv2.LINE_AA)
        for i, corner in enumerate(quad):
            for other in (quad[i - 1], quad[(i + 1) % 4]):
                way = other - corner
                end = corner + way / max(1.0, float(np.hypot(*way))) * 22.0
                cv2.line(light, _at(corner), _at(end), edge, 2, cv2.LINE_AA)

    def _content(
        self, one: VirtualWindow, readings: Mapping[str, Any], fps: float, now: datetime, t: float,
        more: Mapping[str, Any],
    ) -> np.ndarray:
        w, h = max(40, round(one.w * self.width)), max(30, round(one.h * self.height))
        pane = np.empty((h, w, 3), dtype=np.uint8)
        cv2.rectangle(pane, (0, 0), (w, h), _GLASS, -1)  # much faster than numpy.full
        cv2.rectangle(pane, (0, 0), (w, _TITLE - 1), (74, 54, 26), -1)
        write(pane, one.name, (12, 21), 15, _BRIGHT)
        if one.name == CLOCK:
            self._clock(pane, now, t)
        elif one.name == SOLID:
            self._solid(pane)
        elif one.name == RADAR:
            _radar(pane, more)
        elif one.name == NOTES:
            self._notes(pane)
        elif one.name == PICTURE:
            self._picture(pane)
        elif one.name == HANDS:
            _hand_state(pane, readings, fps, more)
        return pane

    def _clock(self, pane: np.ndarray, now: datetime, t: float) -> None:
        h, w = pane.shape[:2]
        _centred(pane, now.strftime("%H:%M"), (_TITLE + h) // 2 - 4, w * 0.72, _BRIGHT)
        _centred(pane, now.strftime("%a %d %b %Y").upper(), (_TITLE + h) // 2 + h // 9, w * 0.55, _ICE)
        seconds = self._desk.stopwatch.seconds(t)
        if seconds > 0.0:
            text = f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"
            _centred(pane, text, h - h // 12, w * 0.32, _WARM)

    def _solid(self, pane: np.ndarray) -> None:
        h, w = pane.shape[:2]
        solid = self._desk.solid
        points, lines = _SHAPES[SHAPES[solid.shape]]
        # One can look at it from the side, from above and from below.
        eye = self._desk.eye
        yaw = solid.yaw + math.atan2(eye.x, eye.away)
        c, s = math.cos(yaw), math.sin(yaw)
        turned = points @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        tip = 0.42 - math.atan2(eye.y, eye.away)  # seen a little from above
        c, s = math.cos(tip), math.sin(tip)
        turned = turned @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
        c, s = math.cos(solid.roll), math.sin(solid.roll)
        turned = turned @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        middle = np.array([w / 2.0, (_TITLE + h) / 2.0])
        reach = 0.40 * min(w, h - _TITLE)
        nearer = 3.2 / (3.2 + turned[:, 2])
        flat = middle + turned[:, :2] * nearer[:, None] * reach
        depth = turned[lines].mean(axis=1)[:, 2]
        for i in np.argsort(-depth):  # far lines first and darker
            a, b = lines[i]
            share = float(np.clip(0.62 - 0.38 * depth[i], 0.2, 1.0))
            color = tuple(int(v * share) for v in _ICE)
            cv2.line(pane, _at(flat[a]), _at(flat[b]), color, 1 if share < 0.75 else 2, cv2.LINE_AA)
        write(pane, SHAPES[solid.shape], (12, h - 12), 12, _DIM)

    def _notes(self, pane: np.ndarray) -> None:
        """Every note in pages as long as the panel; a press turns them."""
        h, w = pane.shape[:2]
        notes = self._files.notes() if self._files is not None else []
        if not notes:
            self._empty(pane, "Put .txt files here:")
            return
        size = max(12, min(22, h // 16))
        step = round(size * 1.45)
        fit, wide = max(1, (h - _TITLE - 34) // step), max(20, w - 28)
        pages = []
        for name, text in notes:
            lines = wrapped(text, size, wide)
            pages += [(name, lines[i : i + fit]) for i in range(0, max(1, len(lines)), fit)]
        at = self._desk.pages[NOTES] % len(pages)
        name, lines = pages[at]
        for i, line in enumerate(lines):
            title = line.startswith("#")
            write(pane, line.lstrip("# ") if title else line, (14, _TITLE + 12 + size + step * i), size,
                  _BRIGHT if title else _ICE)
        _foot(pane, name, at, len(pages))

    def _picture(self, pane: np.ndarray) -> None:
        h, w = pane.shape[:2]
        found = self._files.picture(self._desk.pages[PICTURE]) if self._files is not None else None
        if found is None:
            self._empty(pane, "Put .jpg or .png files here:")
            return
        name, picture, at, many, loading = found
        room = (max(1, w - 16), max(1, h - _TITLE - 34))
        if picture is None:
            _centred(pane, "..." if loading else "this one cannot be read", (_TITLE + h) // 2, w * (0.1 if loading else 0.7), _WARM)
        else:
            share = min(room[0] / picture.shape[1], room[1] / picture.shape[0])
            size = (max(1, int(picture.shape[1] * share)), max(1, int(picture.shape[0] * share)))
            x, y = (w - size[0]) // 2, _TITLE + 6 + (room[1] - size[1]) // 2
            if self._small is None or self._small[0] is not picture or self._small[1] != size:
                how = cv2.INTER_AREA if share < 1.0 else cv2.INTER_LINEAR
                self._small = (picture, size, cv2.resize(picture, size, interpolation=how))
            small = self._small[2]
            part = pane[y : y + size[1], x : x + size[0]]
            part[:] = small[: part.shape[0], : part.shape[1]]
        _foot(pane, name, at, many)

    def _empty(self, pane: np.ndarray, what: str) -> None:
        lines = [what, *(wrapped(str(self._files.folder), 11, pane.shape[1] - 28) if self._files else [])]
        if self._files is not None and self._files.unreadable:
            lines += ["", f"{self._files.unreadable} HEIC pictures cannot be read: save them as JPEG."]
        for i, line in enumerate(lines):
            write(pane, line, (14, _TITLE + 28 + 18 * i), 12 if i == 0 else 11, _ICE if i == 0 else _DIM)

    # -- what lies on top --------------------------------------------------

    def _shelf(self, out: np.ndarray, light: np.ndarray) -> None:
        for name in self._desk.names:
            x, y, w, h = self._desk.shelf(name)
            a = (round(x * self.width), round(y * self.height))
            b = (round((x + w) * self.width), round((y + h) * self.height))
            here = name not in self._desk.away
            part = out[a[1] : b[1], a[0] : b[0]]
            cv2.addWeighted(part, 0.35, np.full_like(part, _GLASS), 1.0, 0.0, dst=part)
            cv2.rectangle(light, a, b, _DIM, 1, cv2.LINE_AA)
            if here:
                cv2.line(light, (a[0] + 8, b[1]), (b[0] - 8, b[1]), _ICE, 2, cv2.LINE_AA)
            wide = width(name, 13)
            write(out, name, ((a[0] + b[0] - wide) // 2, (a[1] + b[1]) // 2 + 5), 13,
                   _BRIGHT if here else _DIM)

    def _hands(self, light: np.ndarray, hands: list[Hand], grip: GripFrame | None) -> None:
        tips = []
        for hand in hands:
            at = [(round(p.x * self.width), round(p.y * self.height)) for p in hand.points]
            for a, b in HAND_CONNECTIONS:
                cv2.line(light, at[a], at[b], _DIM, 1, cv2.LINE_AA)
            for i in (THUMB_TIP, INDEX_FINGER_TIP):
                cv2.circle(light, at[i], 4, _ICE, -1, cv2.LINE_AA)
            tips.append(at[INDEX_FINGER_TIP])
        if grip is not None and grip.state == STRETCH and len(tips) == 2:
            cv2.line(light, tips[0], tips[1], _BRIGHT, 2, cv2.LINE_AA)

    def _cursor(self, light: np.ndarray, cursor: Any, readings: Mapping[str, Any]) -> None:
        if cursor is None or cursor.position is None:
            return
        at = (round(cursor.position.x * self.width), round(cursor.position.y * self.height))
        reading = readings.get(cursor.control_hand or "RIGHT")
        pinched = reading is not None and reading.pinch_state in ("PINCHED", "HOLD", "RELEASING")
        cv2.circle(light, at, 9 if pinched else 15, _BRIGHT if cursor.active else _DIM, 2, cv2.LINE_AA)
        cv2.circle(light, at, 3, _BRIGHT, -1, cv2.LINE_AA)

    def _words(self, out: np.ndarray, grip: GripFrame | None, more: Mapping[str, Any]) -> None:
        x = 20
        for text, color in _watching(more):
            write(out, text, (x, 24), 13, color)
            x += width(text, 13) + 24
        for i, (text, warning) in enumerate(more.get("fire_lines") or ()):
            if warning:
                _centred(out, f"{text}  (a hint, not an alarm)", 60 + 34 * i, self.width * 0.6, _ALARM)
        if grip is not None and grip.outcome:
            self._outcome, self._outcome_frames = grip.outcome, _OUTCOME_SHOWN_FRAMES
        note = str(more.get("grip_note") or "")
        if self._outcome_frames > 0:
            self._outcome_frames -= 1
            note = note or self._outcome
        if not note:
            if grip is not None and grip.state == STRETCH:
                note = "both hands: pull apart, push together, turn like a wheel"
            elif grip is not None and grip.holding:
                note = "carry it; swing and let go to throw; pinch both to stretch and turn"
            else:
                note = "pinch the other hand to take a panel; pinch this one to press"
        wide = width(note, 13)
        write(out, note, ((self.width - wide) // 2, self.height - 8), 13, _ICE)


class HoloRenderer:
    """The renderer seam (``vision/renderer.py``) for the holographic desktop."""

    def __init__(self, desk: HoloDesk, files: DeskFiles | None = None) -> None:
        self._view, self._files = HoloView(desk, files), files
        self._last: np.ndarray | None = None
        self._open = self._full = False

    def draw(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return self._view.draw(*args, **kwargs)

    def show(self, frame: np.ndarray) -> None:
        if not self._open:
            cv2.namedWindow(config.HOLO_WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(config.HOLO_WINDOW_NAME, *config.HOLO_SIZE)
            self._open = True
        self._last = frame
        cv2.imshow(config.HOLO_WINDOW_NAME, frame)

    def notice(self, text: str) -> None:
        if self._last is None:
            return
        height, width = self._last.shape[:2]
        cv2.rectangle(self._last, (0, height // 2 - 30), (width, height // 2 + 30), (0, 0, 160), -1)
        _centred(self._last, text, height // 2 + 10, width * 0.7, (255, 255, 255))
        cv2.imshow(config.HOLO_WINDOW_NAME, self._last)

    def poll_key(self) -> int:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            self._view.show_camera = not self._view.show_camera
        elif key == ord("f") and self._open:
            self._full = not self._full
            cv2.setWindowProperty(
                config.HOLO_WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if self._full else cv2.WINDOW_NORMAL,
            )
        return key

    def close(self) -> None:
        if self._files is not None:
            self._files.close()
        cv2.destroyAllWindows()


# -- panels ------------------------------------------------------------------


def _radar(pane: np.ndarray, more: Mapping[str, Any]) -> None:
    """What the camera sees around it: where across the picture, and how far."""
    h, w = pane.shape[:2]
    lines = [text for text, _ in more.get("spatial_lines") or ()][:3]
    if not lines and not more.get("environment_active"):
        lines = ["off: start with --environment"]
    foot = h - 12 - 18 * max(1, len(lines))
    eye, reach = (w // 2, foot - 8), max(10, min(w * 0.62, foot - 8 - _TITLE - 10))
    half = 40
    for metres in _RINGS:
        r = round(reach * _share(metres))
        cv2.ellipse(pane, eye, (r, r), 0, -90 - half, -90 + half, _DIM, 1, cv2.LINE_AA)
        a = math.radians(half)
        write(pane, f"{metres:g}", (round(eye[0] + r * math.sin(a)) + 4, round(eye[1] - r * math.cos(a)) + 4), 10, _DIM)
    for a in (-half, half):
        end = (eye[0] + reach * math.sin(math.radians(a)), eye[1] - reach * math.cos(math.radians(a)))
        cv2.line(pane, eye, _at(end), _DIM, 1, cv2.LINE_AA)
    distances = more.get("environment_distances") or {}
    for one in more.get("environment_objects") or ():
        across = ((one.box.x0 + one.box.x1) - 1.0) * math.radians(half) * 0.9
        known = distances.get(one.id)
        out = reach * (_share(known) if known is not None else 0.97)
        at = _at((eye[0] + out * math.sin(across), eye[1] - out * math.cos(across)))
        color = _WARM if one.group in ("person", "animal") else _ICE
        cv2.circle(pane, at, 6, color, -1 if known is not None else 1, cv2.LINE_AA)
        far = f" {known:.1f} m" if known is not None else ""
        write(pane, f"{one.label}{far}", (min(at[0] + 10, w - 90), at[1] + 4), 11, color)
    for i, text in enumerate(lines):
        write(pane, text[:44], (12, foot + 14 + 18 * i), 11, _ICE)


_RINGS = (1.0, 2.0, 4.0, 8.0)


def _share(metres: float) -> float:
    """Near things matter more, so they get more room."""
    return min(1.0, math.log1p(max(0.0, metres)) / math.log1p(_RINGS[-1]))


def _foot(pane: np.ndarray, name: str, at: int, many: int) -> None:
    h, w = pane.shape[:2]
    count = f"{at + 1} / {many}"
    write(pane, name[:40], (14, h - 10), 11, _DIM)
    write(pane, count, (w - 14 - width(count, 11), h - 10), 11, _DIM)


def _hand_state(
    pane: np.ndarray, readings: Mapping[str, Any], fps: float, more: Mapping[str, Any]
) -> None:
    grip: GripFrame | None = more.get("grip")
    lines = [
        (f"{name}  {r.gesture.value if hasattr(r.gesture, 'value') else r.gesture}  {r.pinch_state}", _BRIGHT)
        for name, r in sorted(readings.items(), reverse=True)
    ] or [("no hand in view", _DIM)]
    lines.append((f"grip  {grip.state if grip is not None else 'IDLE'}", _ICE))
    lines.append((f"{fps:.0f} pictures a second", _DIM))
    for i, (text, color) in enumerate(lines):
        write(pane, text, (12, _TITLE + 26 + 24 * i), 12, color)


def _watching(more: Mapping[str, Any]) -> list[tuple[str, Color]]:
    """Whatever looks at more than hands has to be named, always."""
    out: list[tuple[str, Color]] = [("NOTHING HERE TOUCHES YOUR MAC", _DIM)]
    if more.get("face_active"):
        out.append(("FACE TRACKING ON", _WARM))
    for name, what in (("environment", "SURROUNDINGS"), ("spatial", "DISTANCE"), ("fire", "FIRE WATCH")):
        if more.get(f"{name}_active"):
            out.append((f"{what} ON", _WARM))
        elif more.get(f"{name}_error"):
            out.append((f"{what} OFF: {more[f'{name}_error']}"[:60], _ALARM))
    return out


# -- light and lines -------------------------------------------------------------


def _glow(out: np.ndarray, light: np.ndarray) -> None:
    height, width = out.shape[:2]
    small = cv2.resize(light, (width // _SMALL_BLUR, height // _SMALL_BLUR), interpolation=cv2.INTER_AREA)
    soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2.6), (width, height), interpolation=cv2.INTER_LINEAR)
    cv2.add(out, light, dst=out)
    cv2.addWeighted(out, 1.0, soft, 1.6, 0.0, dst=out)


_HORIZON = 0.62


def _room(width: int, height: int) -> np.ndarray:
    """A dark room with a shine at the horizon."""
    down = np.linspace(0.0, 1.0, height)[:, None]
    across = np.linspace(-1.0, 1.0, width)[None, :]
    shine = np.exp(-(((down - _HORIZON) / 0.35) ** 2) - (across / 0.9) ** 2)
    room = shine[:, :, None] * np.array([34.0, 22.0, 9.0]) + np.array([10.0, 6.0, 3.0])
    return np.asarray(np.clip(room, 0, 255), dtype=np.uint8)


def _floor(out: np.ndarray, dx: float, dy: float) -> None:
    """Lines that run to the horizon, which moves with the head by ``dx, dy``."""
    height, width = out.shape[:2]
    horizon, middle = round((_HORIZON + dy) * height), width * (0.5 + dx)
    if not 0 <= horizon < height - 10:
        return
    part = out[horizon:]
    high = height - horizon
    lines = np.zeros_like(part)
    for i in range(1, 14):
        y = round(high * (i / 13.0) ** 2.2)
        cv2.line(lines, (0, y), (width, y), _LINE, 1, cv2.LINE_AA)
    for i in range(-20, 21):
        cv2.line(
            lines, (round(middle + i * width * 0.012), 0), (round(width / 2 + i * width * 0.16), high),
            _LINE, 1, cv2.LINE_AA,
        )
    fade = np.linspace(0, 255, high).astype(np.uint8)[:, None]
    faded = cv2.multiply(lines, cv2.merge([np.repeat(fade, width, axis=1)] * 3), scale=1.0 / 255.0)
    cv2.add(part, faded, dst=part)


def _at(point: Any) -> tuple[int, int]:
    return round(float(point[0])), round(float(point[1]))


def _centred(image: np.ndarray, text: str, y: int, wide: float, color: Color) -> None:
    """``wide``: pixels it may take."""
    size = min(90, max(8, int(100.0 * wide / max(1, width(text, 100)))))
    write(image, text, ((image.shape[1] - width(text, size)) // 2, y), size, color)


# -- shapes: points within one unit of the middle, and which are joined ----------------


def _ring(radius: float, y: float, n: int) -> np.ndarray:
    a = np.arange(n) * 2.0 * math.pi / n
    return np.column_stack([radius * np.cos(a), np.full(n, y), radius * np.sin(a)])


def _joined(parts: list[np.ndarray], links: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate(parts), np.array(links)


def _reactor() -> tuple[np.ndarray, np.ndarray]:
    n, parts, links = 36, [], []
    for k, (radius, y) in enumerate(((1.0, 0.12), (1.0, -0.12), (0.66, 0.2), (0.66, -0.2), (0.28, 0.0))):
        parts.append(_ring(radius, y, n))
        links += [(k * n + i, k * n + (i + 1) % n) for i in range(n)]
    for i in range(0, n, 4):
        links += [(i, n + i), (i, 2 * n + i), (n + i, 3 * n + i), (2 * n + i, 4 * n + i), (3 * n + i, 4 * n + i)]
    return _joined(parts, links)


def _globe() -> tuple[np.ndarray, np.ndarray]:
    n, levels, parts, links = 24, 7, [], []
    for k in range(levels):
        up = math.pi * (k + 1) / (levels + 1)
        parts.append(_ring(math.sin(up), -math.cos(up), n))
        links += [(k * n + i, k * n + (i + 1) % n) for i in range(n)]
        if k:
            links += [((k - 1) * n + i, k * n + i) for i in range(0, n, 2)]
    parts.append(np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]))
    links += [(i, levels * n) for i in range(0, n, 2)]
    links += [((levels - 1) * n + i, levels * n + 1) for i in range(0, n, 2)]
    return _joined(parts, links)


def _cube() -> tuple[np.ndarray, np.ndarray]:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    links = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if i < i ^ bit]
    return _joined(
        [corners * 0.62, corners * 0.30],
        links + [(a + 8, b + 8) for a, b in links] + [(i, i + 8) for i in range(8)],
    )


_SHAPES = {"REACTOR": _reactor(), "GLOBE": _globe(), "CUBE": _cube()}
