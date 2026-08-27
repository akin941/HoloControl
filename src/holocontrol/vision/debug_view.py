"""OpenCV drawing for the Phase 2.4 debug window.

Pure visualization: reads frames + detected hands + gesture readings and
returns an annotated BGR image.  No capture, inference, or classification
logic lives here.

Phase 2.4: adds 2D/3D evidence display, pinch arming status, and
temporal trajectory info.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from holocontrol import config
from holocontrol.gestures.geometry import nearest_finger_name
from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
from holocontrol.vision.landmarks import HAND_CONNECTIONS, Hand

_COLOR_TEXT = (255, 255, 255)
_COLOR_DIM = (160, 160, 160)
_COLOR_PANEL = (30, 30, 30)
_COLOR_LANDMARK = (80, 220, 60)
_COLOR_CONNECTION = (240, 180, 40)
_COLOR_HIGHLIGHT = (60, 170, 255)
_COLOR_CHANGE_FLASH = (40, 200, 255)
_COLOR_SCORE = (100, 220, 180)
_COLOR_ACTION = (255, 180, 60)
_COLOR_VETO = (80, 80, 255)
_COLOR_EVIDENCE = (180, 220, 100)

_LANDMARK_RADIUS = 3
_CONNECTION_THICKNESS = 1
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_GESTURE_FLASH_SECONDS = 0.6


class DebugView:
    """Stateful renderer; one instance for the lifetime of the window."""

    def __init__(self, profile=None) -> None:
        self._last_gesture: Gesture | None = None
        self._last_change_t: float | None = None
        self._enter = (profile.contact_enter_2d
                       if profile is not None else config.PINCH_CONTACT_ENTER_2D)
        self._exit = (profile.contact_exit_2d
                      if profile is not None else config.PINCH_CONTACT_EXIT_2D)

    def draw(
        self,
        frame: np.ndarray,
        hands: list[Hand],
        readings: dict[str, GestureReading],
        fps: float,
        latency_ms: float,
        gesture_latency_ms: float,
        gesture_debug: bool = False,
    ) -> np.ndarray:
        annotated = self._draw_hands(frame, hands, readings)
        self._note_gesture_change(readings)
        return self._draw_overlay(
            annotated, readings, hands, fps, latency_ms, gesture_latency_ms,
            gesture_debug=gesture_debug,
        )

    # ------------------------------------------------------------------ #

    def _draw_hands(
        self,
        frame: np.ndarray,
        hands: list[Hand],
        readings: dict[str, GestureReading],
    ) -> np.ndarray:
        height, width = frame.shape[:2]
        annotated = frame

        for hand in hands:
            reading = readings.get(hand.handedness)
            pts_px = [(int(p.x * width), int(p.y * height)) for p in hand.points]
            for a, b in HAND_CONNECTIONS:
                cv2.line(annotated, pts_px[a], pts_px[b], _COLOR_CONNECTION, _CONNECTION_THICKNESS)
            for x, y in pts_px:
                cv2.circle(annotated, (x, y), _LANDMARK_RADIUS, _COLOR_LANDMARK, -1)
            label = f"{hand.handedness} {hand.score:.2f}"
            if reading is not None:
                label += f" | POSE={reading.pose.value}"
                if reading.action != Action.NONE:
                    label += f" | ACTION={reading.action.value}"
            wx, wy = pts_px[0]
            cv2.putText(annotated, label, (wx, wy - 10), _FONT, 0.5, _COLOR_HIGHLIGHT, 1, cv2.LINE_AA)
        return annotated

    def _note_gesture_change(self, readings: dict[str, GestureReading]) -> None:
        primary = readings.get("RIGHT") or next(iter(readings.values()), None)
        current = primary.gesture if primary is not None else Gesture.NONE
        now = time.monotonic()
        if self._last_gesture is not None and current != self._last_gesture:
            self._last_change_t = now
        if current != Gesture.NONE:
            self._last_gesture = current
        if (
            self._last_change_t is not None
            and now - self._last_change_t > _GESTURE_FLASH_SECONDS
        ):
            self._last_change_t = None

    def _draw_overlay(
        self,
        frame: np.ndarray,
        readings: dict[str, GestureReading],
        hands: list[Hand],
        fps: float,
        latency_ms: float,
        gesture_latency_ms: float,
        gesture_debug: bool = False,
    ) -> np.ndarray:
        primary = readings.get("RIGHT")
        if primary is None:
            primary = next(iter(readings.values()), None)
        present = bool(readings) and any(r.gesture != Gesture.NONE for r in readings.values())

        primary_score = None
        primary_has_world = False
        if hands:
            preferred = "RIGHT" if any(h.handedness == "RIGHT" for h in hands) else hands[0].handedness
            for h in hands:
                if h.handedness == preferred:
                    primary_score = h.score
                    primary_has_world = h.world_landmarks is not None
                    break

        def fmt(value: float | None, digits: int = 2) -> str:
            return f"{value:.{digits}f}" if value is not None else "-"

        geom_label = "3D" if primary_has_world else "2D"

        pose_label = primary.pose.value if primary else "-"
        action_label = primary.action.value if primary else "-"

        lines: list[tuple[str, tuple[int, int, int]]] = [
            ("HOLOCONTROL - VISION DEBUG", _COLOR_HIGHLIGHT),
            (f"TRACKING   {'ACTIVE' if present else 'IDLE'}", _COLOR_TEXT),
            (
                f"POSE       {pose_label}",
                _COLOR_CHANGE_FLASH if self._last_change_t is not None else _COLOR_HIGHLIGHT,
            ),
            (
                f"ACTION     {action_label}",
                _COLOR_ACTION if primary and primary.action != Action.NONE else _COLOR_DIM,
            ),
            (
                f"HANDS      {len([r for r in readings.values() if r.gesture != Gesture.NONE])}",
                _COLOR_TEXT,
            ),
            (f"CONF       {fmt(primary_score) if primary_score is not None else '-'}", _COLOR_TEXT),
        ]

        if primary is not None:
            fingers = "".join([
                "I" if primary.index_extended else ".",
                "M" if primary.middle_extended else ".",
                "R" if primary.ring_extended else ".",
                "P" if primary.pinky_extended else ".",
            ])
        else:
            fingers = "-"
        lines.append((f"FINGERS    {fingers}", _COLOR_TEXT))

        lines.append((f"PINCH2D    {fmt(primary.pinch_2d) if primary else '-'}", _COLOR_DIM))
        lines.append((f"PINCH3D    {fmt(primary.pinch_3d) if primary else '-'}", _COLOR_DIM))

        # Contact target.
        if primary is not None:
            ct = nearest_finger_name(
                primary.thumb_index_dist,
                primary.thumb_middle_dist,
                primary.thumb_ring_dist,
                primary.thumb_pinky_dist,
            )
            ct_label = ct.upper() if ct else "NONE"
        else:
            ct_label = "-"
        lines.append((f"CONTACT    {ct_label}", _COLOR_SCORE))

        lines.append((f"FPS        {fps:.1f}", _COLOR_TEXT))
        lines.append((f"LATENCY    {latency_ms:.0f} ms", _COLOR_TEXT))
        lines.append((f"G.LATENCY  {gesture_latency_ms:.1f} ms", _COLOR_TEXT))
        lines.append((f"GEOM       {geom_label}", _COLOR_DIM))

        if gesture_debug and primary is not None:
            lines.append(("", _COLOR_DIM))
            lines.append(("--- 2D/3D EVIDENCE ---", _COLOR_EVIDENCE))
            lines.append((f"  POINT_2D {primary.point_2d_evidence:.3f}", _COLOR_EVIDENCE))
            lines.append((f"  POINT_3D {primary.point_3d_evidence:.3f}", _COLOR_EVIDENCE))
            lines.append((f"  FIST_2D  {primary.fist_2d_evidence:.3f}", _COLOR_EVIDENCE))
            lines.append((f"  FIST_3D  {primary.fist_3d_evidence:.3f}", _COLOR_EVIDENCE))
            lines.append((f"  MARGIN   {primary.fist_veto_margin:+.3f}", _COLOR_EVIDENCE))
            if primary.fist_veto:
                lines.append((f"  FIST VETO ACTIVE ({primary.fist_veto_reason})", _COLOR_VETO))
            else:
                lines.append((f"  FIST VETO INACTIVE ({primary.fist_veto_reason})", _COLOR_DIM))
            lines.append(("", _COLOR_DIM))
            lines.append(("--- PINCH ACTION ---", _COLOR_ACTION))
            lines.append((f"  STATE    {primary.pinch_state}", _COLOR_ACTION))
            lines.append((f"  CONTACT  {primary.pinch_contact_2d:.3f}", _COLOR_ACTION))
            lines.append((f"  ENTER    {self._enter:.3f}", _COLOR_ACTION))
            lines.append((f"  EXIT     {self._exit:.3f}", _COLOR_ACTION))
            lines.append((f"  3D SUP   {primary.pinch_support_3d:.1f}", _COLOR_ACTION))
            lines.append(("", _COLOR_DIM))
            lines.append(("--- POSE SCORES ---", _COLOR_SCORE))
            lines.append((f"  POINT    {primary.point_score:.3f}", _COLOR_SCORE))
            lines.append((f"  FIST     {primary.fist_score:.3f}", _COLOR_SCORE))
            lines.append((f"  TWO_FNG  {primary.two_finger_score:.3f}", _COLOR_SCORE))
            lines.append((f"  PALM     {primary.open_palm_score:.3f}", _COLOR_SCORE))
            lines.append(("", _COLOR_DIM))
            lines.append(("--- CURL ---", _COLOR_SCORE))
            lines.append((f"  I={primary.index_curl:.2f}  M={primary.middle_curl:.2f}  "
                          f"R={primary.ring_curl:.2f}  P={primary.pinky_curl:.2f}", _COLOR_SCORE))
            lines.append(("", _COLOR_DIM))
            lines.append(("--- CONTACT ---", _COLOR_SCORE))
            lines.append((f"  I={primary.thumb_index_dist:.3f}  "
                          f"M={primary.thumb_middle_dist:.3f}  "
                          f"R={primary.thumb_ring_dist:.3f}  "
                          f"P={primary.thumb_pinky_dist:.3f}", _COLOR_SCORE))

        line_height = config.OVERLAY_LINE_SPACING
        padding = 8
        panel_w = 340
        panel_h = line_height * len(lines) + padding * 2
        panel = frame.copy()
        cv2.rectangle(panel, (0, 0), (panel_w, panel_h), _COLOR_PANEL, -1)
        frame = cv2.addWeighted(panel, 0.6, frame, 0.4, 0)

        for i, (text, color) in enumerate(lines):
            y = padding + line_height * (i + 1) - 6
            cv2.putText(frame, text, (padding, y), _FONT, 0.5, color, 1, cv2.LINE_AA)
        return frame


def render(
    frame: np.ndarray,
    hands: list[Hand],
    readings: dict[str, GestureReading],
    fps: float,
    latency_ms: float,
    gesture_latency_ms: float = 0.0,
    gesture_debug: bool = False,
) -> np.ndarray:
    """Convenience stateless render (creates throwaway flash state)."""
    return DebugView().draw(
        frame, hands, readings, fps, latency_ms, gesture_latency_ms,
        gesture_debug=gesture_debug,
    )
