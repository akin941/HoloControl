"""OpenCV drawing for the Phase 2.4 debug window.

Pure visualization: reads frames + detected hands + gesture readings and
returns an annotated BGR image.  No capture, inference, or classification
logic lives here.

Phase 2.4: adds 2D/3D evidence display, pinch arming status, and
temporal trajectory info.
"""

from __future__ import annotations

import textwrap
import time
from collections import Counter, deque
from collections.abc import Mapping
from typing import TYPE_CHECKING

import cv2
import numpy as np

from holocontrol import config
from holocontrol.cursor.anchor import all_anchors
from holocontrol.cursor.types import (
    CursorSnapshot,
    TargetPanel,
    VirtualDragDemo,
    pinch_marker_state,
)
from holocontrol.environment import ANIMAL, PERSON, VEHICLE, Box, EnvironmentObject
from holocontrol.gestures.geometry import nearest_finger_name
from holocontrol.gestures.types import Action, Gesture, GestureReading
from holocontrol.vision.landmarks import HAND_CONNECTIONS, INDEX_FINGER_TIP, Hand
from holocontrol.vision.letters import write
from holocontrol.zones import Zone

if TYPE_CHECKING:
    from holocontrol.app.virtual_windows import VirtualWindow
    from holocontrol.gestures.two_hands import GripFrame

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

# Phase 3 virtual cursor.
_COLOR_CURSOR = (90, 210, 255)       # filtered cursor marker (cyan)
_COLOR_CURSOR_RAW = (200, 200, 200)  # raw cursor marker '+'
_COLOR_CURSOR_PRESS = (20, 120, 255)  # pressed pinch state ball (orange)
_COLOR_ACTIVE_REGION = (40, 60, 90)   # comfort zone rect
_COLOR_ACTIVE_WARNING = (40, 40, 220)  # comfort-zone warning (red)
_COLOR_TARGET = (60, 110, 220)       # click precision targets
_COLOR_TARGET_SEL = (20, 200, 255)
_COLOR_DRAG_TARGET = (120, 190, 120)
_COLOR_DRAG_GRABBED = (40, 220, 150)
_COLOR_ANCHOR_PALM = (180, 100, 255)
_COLOR_ANCHOR_INDEX = (100, 255, 180)
_COLOR_ANCHOR_HYBRID = (255, 200, 100)

# Environment boxes (BGR), one per object group.
_ENVIRONMENT_COLORS = {
    PERSON: (90, 210, 255),
    ANIMAL: (120, 220, 120),
    VEHICLE: (255, 160, 90),
}

_LANDMARK_RADIUS = 3
_CONNECTION_THICKNESS = 1
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_GESTURE_FLASH_SECONDS = 0.6


class DebugView:
    """Stateful renderer; one instance for the lifetime of the window."""

    def __init__(self, profile=None) -> None:
        self._outcome, self._outcome_frames = "", 0
        self._last_gesture: Gesture | None = None
        self._last_change_t: float | None = None
        self._enter = (profile.contact_enter_2d
                       if profile is not None else config.PINCH_CONTACT_ENTER_2D)
        self._exit = (profile.contact_exit_2d
                      if profile is not None else config.PINCH_CONTACT_EXIT_2D)
        self._cursor_trail: deque[tuple[int, int]] = deque(
            maxlen=config.CURSOR_TRAIL_LENGTH
        )

    def draw(
        self,
        frame: np.ndarray,
        hands: list[Hand],
        readings: dict[str, GestureReading],
        fps: float,
        latency_ms: float,
        gesture_latency_ms: float,
        gesture_debug: bool = False,
        cursor: CursorSnapshot | None = None,
        cursor_debug: bool = False,
        cursor_latency_ms: float = 0.0,
        cursor_targets: TargetPanel | None = None,
        cursor_drag: VirtualDragDemo | None = None,
        real_frame=None,
        real_mode: bool = False,
        real_failure=None,
        output_latency_ms: float = 0.0,
        button_enabled: bool = False,
        button_state: str = "UP",
        button_last_event: str = "NONE",
        button_down_age_ms: float = 0.0,
        button_drag_dist: float = 0.0,
        button_down_count: int = 0,
        button_up_count: int = 0,
        button_emergency_count: int = 0,
        drag_event_count: int = 0,
        snap_count: int = 0,
        drag_gate_engaged: bool = False,
        drag_suppressed: int = 0,
        click_seq_label: str = "NONE",
        dbl_window_open: bool = False,
        click_state: int = 1,
        click_last_clean_age_ms: float = 0.0,
        dbl_reason: str = "FIRST_CLICK",
        dbl_age_ms: float = 0.0,
        dbl_distance: float = 0.0,
        real_banner: bool = False,
        interaction: str = "NO_HAND",
        right_button_enabled: bool = False,
        right_button_state: str = "UP",
        right_button_last_event: str = "NONE",
        right_button_down_age_ms: float = 0.0,
        right_button_down_count: int = 0,
        right_button_up_count: int = 0,
        right_button_emergency_count: int = 0,
        scroll_enabled: bool = False,
        scroll_state: str = "IDLE",
        scroll_pending_y: float = 0.0,
        scroll_capped: bool = False,
        face_active: bool = False,
        pinch_diag: tuple[str, ...] = (),
        bench_lines: tuple[str, ...] = (),
        environment_active: bool = False,
        environment_error: str = "",
        environment_objects: tuple[EnvironmentObject, ...] = (),
        environment_events: tuple[str, ...] = (),
        environment_distances: Mapping[int, float] | None = None,
        environment_zones: tuple[tuple[Zone, int], ...] = (),
        fire_active: bool = False,
        fire_error: str = "",
        fire_lines: tuple[tuple[str, bool], ...] = (),
        fire_boxes: tuple[tuple[str, Box], ...] = (),
        spatial_active: bool = False,
        spatial_error: str = "",
        spatial_lines: tuple[tuple[str, bool], ...] = (),
        spatial_problems: tuple[str, ...] = (),
        two_hands: bool = False,
        grip: GripFrame | None = None,
        grip_note: str = "",
        virtual_windows: tuple[VirtualWindow, ...] = (),
        virtual_held: VirtualWindow | None = None,
    ) -> np.ndarray:
        frame = _display_canvas(frame)
        # Text panels start below the banner so the one indicator that must
        # stay readable (what the hand is doing to the real mouse) is never
        # covered.
        self._panel_top = _BANNER_HEIGHT if real_banner else 0
        if environment_active:
            _draw_environment(
                frame, environment_objects, environment_events, environment_distances or {},
                environment_zones,
            )
        elif environment_error:
            height = frame.shape[0]
            _outlined_text(frame, f"ENV: OFF  {environment_error}"[:90], (20, height - 14),
                           _COLOR_ACTIVE_WARNING)
        if two_hands:
            if grip is not None and grip.outcome:
                self._outcome, self._outcome_frames = grip.outcome, _OUTCOME_SHOWN_FRAMES
            if self._outcome_frames > 0:
                self._outcome_frames -= 1
                grip_note = grip_note or self._outcome
            _draw_two_hands(frame, hands, grip, grip_note, virtual_windows, virtual_held)
        annotated = self._draw_hands(frame, hands, readings)
        if real_banner:
            annotated = self._draw_interaction_banner(annotated, interaction)
        self._note_gesture_change(readings)
        annotated = self._draw_cursor(
            annotated, hands, cursor, readings, cursor_debug, cursor_latency_ms,
            cursor_targets, cursor_drag, real_frame=real_frame, real_mode=real_mode,
            real_failure=real_failure, output_latency_ms=output_latency_ms,
            button_enabled=button_enabled, button_state=button_state,
            button_last_event=button_last_event,
            button_down_age_ms=button_down_age_ms,
            button_drag_dist=button_drag_dist,
            button_down_count=button_down_count,
            button_up_count=button_up_count,
            button_emergency_count=button_emergency_count,
            drag_event_count=drag_event_count,
            drag_gate_engaged=drag_gate_engaged,
            drag_suppressed=drag_suppressed,
            snap_count=snap_count,
            dbl_window_open=dbl_window_open,
            click_seq_label=click_seq_label,
            click_state=click_state,
            click_last_clean_age_ms=click_last_clean_age_ms,
            dbl_reason=dbl_reason,
            dbl_age_ms=dbl_age_ms,
            dbl_distance=dbl_distance,
            right_button_enabled=right_button_enabled,
            right_button_state=right_button_state,
            right_button_last_event=right_button_last_event,
            right_button_down_age_ms=right_button_down_age_ms,
            right_button_down_count=right_button_down_count,
            right_button_up_count=right_button_up_count,
            right_button_emergency_count=right_button_emergency_count,
            scroll_enabled=scroll_enabled,
            scroll_state=scroll_state,
            scroll_pending_y=scroll_pending_y,
            scroll_capped=scroll_capped,
            face_active=face_active,
            pinch_diag=pinch_diag,
        )
        annotated = self._draw_overlay(
            annotated, readings, hands, fps, latency_ms, gesture_latency_ms,
            gesture_debug=gesture_debug,
        )
        if spatial_active or spatial_error:
            _draw_spatial(
                annotated, self._panel_top, spatial_active, spatial_error, spatial_lines,
                spatial_problems,
            )
        if fire_active or fire_error:
            _draw_fire(annotated, self._panel_top, fire_error, fire_lines, fire_boxes)
        if bench_lines:
            annotated = self._draw_bench_box(annotated, bench_lines)
        return annotated

    @staticmethod
    def _draw_bench_box(frame: np.ndarray, lines: tuple[str, ...]) -> np.ndarray:
        """The gesture bench's current instruction, large, bottom centre."""
        height, width = frame.shape[:2]
        letter = cv2.getTextSize("n" * 20, _FONT, 0.7, 2)[0][0] / 20.0
        fits = max(20, int((width - 72) / letter))
        lines = tuple(part for line in lines for part in textwrap.wrap(line, fits))
        box_h = 30 + 34 * len(lines)
        top = height - box_h - 20
        cv2.rectangle(frame, (20, top), (width - 20, height - 20), (30, 30, 30), -1)
        cv2.rectangle(frame, (20, top), (width - 20, height - 20), (0, 200, 255), 2)
        for i, line in enumerate(lines):
            scale = 0.8 if i == 0 else 0.7
            cv2.putText(frame, line, (36, top + 38 + 34 * i), _FONT, scale,
                        (255, 255, 255), 2, cv2.LINE_AA)
        return frame

    # ------------------------------------------------------------------ #

    def _draw_interaction_banner(self, frame: np.ndarray, interaction: str) -> np.ndarray:
        """A full-width banner naming what the hand is doing to the real mouse.

        Drawn whenever real output (or its dry run) is on. There is no
        activation state (docs/analysis/INTERACTION_MODEL.md): a visible
        non-fist hand moves the cursor, so the banner says so plainly.
        """
        _, width = frame.shape[:2]
        color = _BANNER_COLORS.get(interaction, (90, 90, 90))
        cv2.rectangle(frame, (0, 0), (width, _BANNER_HEIGHT), color, -1)
        label = f"REAL MOUSE  {interaction}"
        hint = _BANNER_HINTS.get(interaction, "")
        if hint:
            label += f"  -  {hint}"
        cv2.putText(frame, label, (10, 24), _FONT, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        return frame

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
            hold_exit = max(self._exit, self._enter * config.PINCH_HOLD_EXIT_MIN_RATIO)
            lines.append((f"  HOLD EXIT {hold_exit:.3f}", _COLOR_ACTION))
            c3 = primary.pinch_contact_3d
            r3 = primary.index_reach_3d
            lines.append((
                f"  3D CONT  {'-' if c3 is None else f'{c3:.3f}'}  REACH "
                f"{'-' if r3 is None else f'{r3:.2f}'}"
                f"{'  (3D HOLD)' if primary.pinch_hold_rescued_3d else ''}",
                _COLOR_ACTION,
            ))
            lines.append((f"  LAST END {primary.pinch_end_reason or '-'}", _COLOR_ACTION))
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

        _draw_text_columns(frame, lines, panel_w=340, side="left", top=getattr(self, "_panel_top", 0))
        return frame

    # ------------------------------------------------------------------ #
    # Phase 3: virtual cursor rendering (pure visualization)
    # ------------------------------------------------------------------ #

    def _draw_cursor(
        self,
        frame: np.ndarray,
        hands: list[Hand],
        cursor: CursorSnapshot | None,
        readings: dict[str, GestureReading],
        cursor_debug: bool,
        cursor_latency_ms: float,
        cursor_targets: TargetPanel | None,
        cursor_drag: VirtualDragDemo | None,
        real_frame=None,
        real_mode: bool = False,
        real_failure=None,
        output_latency_ms: float = 0.0,
        button_enabled: bool = False,
        button_state: str = "UP",
        button_last_event: str = "NONE",
        button_down_age_ms: float = 0.0,
        button_drag_dist: float = 0.0,
        button_down_count: int = 0,
        button_up_count: int = 0,
        button_emergency_count: int = 0,
        drag_event_count: int = 0,
        snap_count: int = 0,
        drag_gate_engaged: bool = False,
        drag_suppressed: int = 0,
        click_seq_label: str = "NONE",
        dbl_window_open: bool = False,
        click_state: int = 1,
        click_last_clean_age_ms: float = 0.0,
        dbl_reason: str = "FIRST_CLICK",
        dbl_age_ms: float = 0.0,
        dbl_distance: float = 0.0,
        right_button_enabled: bool = False,
        right_button_state: str = "UP",
        right_button_last_event: str = "NONE",
        right_button_down_age_ms: float = 0.0,
        right_button_down_count: int = 0,
        right_button_up_count: int = 0,
        right_button_emergency_count: int = 0,
        scroll_enabled: bool = False,
        scroll_state: str = "IDLE",
        scroll_pending_y: float = 0.0,
        scroll_capped: bool = False,
        face_active: bool = False,
        pinch_diag: tuple[str, ...] = (),
    ) -> np.ndarray:
        height, width = frame.shape[:2]

        if cursor is None:
            self._cursor_trail.clear()
            return frame

        def px(v):
            if v is None:
                return None
            return (int(v.x * width), int(v.y * height))

        region = cursor.region
        # Comfort zone (former active region). In RELATIVE it only warns, not clamps.
        rx0, rx1 = int(region[0] * width), int(region[1] * width)
        ry0, ry1 = int(region[2] * height), int(region[3] * height)
        comfort_color = _COLOR_ACTIVE_WARNING if getattr(cursor, "comfort_warning", False) else _COLOR_ACTIVE_REGION
        cv2.rectangle(frame, (rx0, ry0), (rx1, ry1), comfort_color, 1)
        if getattr(cursor, "comfort_warning", False):
            cv2.putText(frame, "REPOSITION HAND", (rx0 + 4, ry0 - 6), _FONT, 0.4, _COLOR_ACTIVE_WARNING, 1)

        # Anchor visualization (cursor-debug): show PALM / INDEX / HYBRID
        if cursor_debug and cursor.active and cursor.control_hand is not None:
            ctrl_hand = next((h for h in hands if h.handedness == cursor.control_hand), None)
            if ctrl_hand is not None:
                anchors = all_anchors(ctrl_hand.points)
                palm_px = px(anchors.get("PALM_CENTER"))
                idx_px = px(anchors.get("INDEX_MCP"))
                hyb_px = px(anchors.get("HYBRID"))
                if palm_px is not None:
                    cv2.circle(frame, palm_px, 4, _COLOR_ANCHOR_PALM, 1)
                    cv2.putText(frame, "P", (palm_px[0] + 5, palm_px[1] - 5), _FONT, 0.35, _COLOR_ANCHOR_PALM, 1)
                if idx_px is not None:
                    cv2.circle(frame, idx_px, 4, _COLOR_ANCHOR_INDEX, 1)
                    cv2.putText(frame, "I", (idx_px[0] + 5, idx_px[1] - 5), _FONT, 0.35, _COLOR_ANCHOR_INDEX, 1)
                if hyb_px is not None:
                    # Active anchor gets filled marker
                    anchor_mode = getattr(cursor, "anchor_mode", "")
                    color = _COLOR_ANCHOR_HYBRID
                    is_active = anchor_mode == "INDEX_MCP_HYBRID"
                    thickness = -1 if is_active else 1
                    cv2.circle(frame, hyb_px, 5, color, thickness)
                    cv2.putText(frame, "H", (hyb_px[0] + 5, hyb_px[1] - 5), _FONT, 0.35, color, 1)

        # Click precision targets.
        if cursor_targets is not None:
            for t in cursor_targets.targets:
                c = _COLOR_TARGET_SEL if t.selected else _COLOR_TARGET
                cx, cy = int(t.cx * width), int(t.cy * height)
                half = int(t.size * min(width, height) / 2)
                cv2.rectangle(frame, (cx - half, cy - half), (cx + half, cy + half), c, -1)
                cv2.putText(frame, t.name, (cx + half + 4, cy), _FONT, 0.35, _COLOR_DIM, 1)

        # Virtual drag demo object.
        if cursor_drag is not None and cursor_drag.target is not None:
            tg = cursor_drag.target
            color = _COLOR_DRAG_GRABBED if tg.grabbed else _COLOR_DRAG_TARGET
            x0, y0 = int(tg.x * width), int(tg.y * height)
            x1, y1 = int((tg.x + tg.w) * width), int((tg.y + tg.h) * height)
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
            cv2.putText(frame, "TARGET", (x0 + 6, y0 + 16), _FONT, 0.4, color, 1)

        pos_px = px(cursor.position)
        raw_px = px(cursor.raw)

        # Trail of filtered positions (cursor-debug only, memory bounded).
        if cursor_debug:
            if cursor.active:
                if pos_px is not None:
                    self._cursor_trail.append(pos_px)
            else:
                self._cursor_trail.clear()
            if len(self._cursor_trail) >= 2:
                pts = list(self._cursor_trail)
                cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, _COLOR_DIM, 1)

        if cursor.active and pos_px is not None:
            # Marker appearance follows the pinch action (visual only).
            action = Action.NONE
            if cursor.control_hand in readings:
                action = readings[cursor.control_hand].action
            state = pinch_marker_state(action)
            if state == "PRESSED":
                cv2.circle(frame, pos_px, 9, _COLOR_CURSOR_PRESS, -1)
                cv2.circle(frame, pos_px, 13, _COLOR_CURSOR_PRESS, 2)
            else:
                cv2.circle(frame, pos_px, 6, _COLOR_CURSOR, -1)
                cv2.circle(frame, pos_px, 6, _COLOR_CURSOR, 2)
            if cursor_debug and raw_px is not None:
                cx, cy = raw_px
                cv2.line(frame, (cx - 6, cy), (cx + 6, cy), _COLOR_CURSOR_RAW, 1)
                cv2.line(frame, (cx, cy - 6), (cx, cy + 6), _COLOR_CURSOR_RAW, 1)

        if cursor_debug:
            self._draw_cursor_metrics(
                frame, cursor, cursor_latency_ms, raw_px, pos_px,
                real_frame=real_frame, real_mode=real_mode,
                real_failure=real_failure, output_latency_ms=output_latency_ms,
                button_enabled=button_enabled, button_state=button_state,
                button_down_age_ms=button_down_age_ms,
                button_drag_dist=button_drag_dist,
                button_last_event=button_last_event,
                button_down_count=button_down_count,
                button_up_count=button_up_count,
                button_emergency_count=button_emergency_count,
                drag_event_count=drag_event_count,
                drag_gate_engaged=drag_gate_engaged,
                drag_suppressed=drag_suppressed,
                snap_count=snap_count,
                dbl_window_open=dbl_window_open,
                click_seq_label=click_seq_label,
                click_state=click_state,
                click_last_clean_age_ms=click_last_clean_age_ms,
                dbl_reason=dbl_reason,
                dbl_age_ms=dbl_age_ms,
                dbl_distance=dbl_distance,
                readings=readings,
                right_button_enabled=right_button_enabled,
                right_button_state=right_button_state,
                right_button_last_event=right_button_last_event,
                right_button_down_age_ms=right_button_down_age_ms,
                right_button_down_count=right_button_down_count,
                right_button_up_count=right_button_up_count,
                right_button_emergency_count=right_button_emergency_count,
                scroll_enabled=scroll_enabled,
                scroll_state=scroll_state,
                scroll_pending_y=scroll_pending_y,
                scroll_capped=scroll_capped,
                face_active=face_active,
                pinch_diag=pinch_diag,
            )
        return frame

    def _draw_cursor_metrics(
        self,
        frame: np.ndarray,
        cursor: CursorSnapshot,
        cursor_latency_ms: float,
        raw_px: tuple[int, int] | None,
        pos_px: tuple[int, int] | None,
        real_frame=None,
        real_mode: bool = False,
        real_failure=None,
        output_latency_ms: float = 0.0,
        button_enabled: bool = False,
        button_state: str = "UP",
        button_last_event: str = "NONE",
        button_down_age_ms: float = 0.0,
        button_drag_dist: float = 0.0,
        button_down_count: int = 0,
        button_up_count: int = 0,
        button_emergency_count: int = 0,
        drag_event_count: int = 0,
        snap_count: int = 0,
        drag_gate_engaged: bool = False,
        drag_suppressed: int = 0,
        click_seq_label: str = "NONE",
        dbl_window_open: bool = False,
        click_state: int = 1,
        click_last_clean_age_ms: float = 0.0,
        dbl_reason: str = "FIRST_CLICK",
        dbl_age_ms: float = 0.0,
        dbl_distance: float = 0.0,
        readings: dict[str, GestureReading] | None = None,
        right_button_enabled: bool = False,
        right_button_state: str = "UP",
        right_button_last_event: str = "NONE",
        right_button_down_age_ms: float = 0.0,
        right_button_down_count: int = 0,
        right_button_up_count: int = 0,
        right_button_emergency_count: int = 0,
        scroll_enabled: bool = False,
        scroll_state: str = "IDLE",
        scroll_pending_y: float = 0.0,
        scroll_capped: bool = False,
        face_active: bool = False,
        pinch_diag: tuple[str, ...] = (),
    ) -> None:
        fmt_ok = "ACTIVE" if cursor.active else "IDLE"
        freeze = "FROZEN (FIST)" if cursor.frozen else "-"
        x_min, x_max, y_min, y_max = cursor.region
        mode = getattr(cursor, "tracking_mode", "ABSOLUTE")
        anchor = getattr(cursor, "anchor_mode", "-")
        hand_dx = getattr(cursor, "hand_dx", 0.0)
        hand_dy = getattr(cursor, "hand_dy", 0.0)
        gain = getattr(cursor, "gain", 1.0)
        cdx = getattr(cursor, "cursor_dx", 0.0)
        cdy = getattr(cursor, "cursor_dy", 0.0)
        mstate = getattr(cursor, "movement_state", "STATIC")
        reason = getattr(cursor, "suppress_reason", "")
        base_scale = getattr(cursor, "base_scale", 1.0)
        dz = getattr(cursor, "dead_zone_active", False)
        clutch = getattr(cursor, "clutch_state", "RELEASED")
        ocount = getattr(cursor, "outlier_count", 0)
        fcount = getattr(cursor, "flip_guard_count", 0)
        hcount = getattr(cursor, "hand_switch_count", 0)
        last_switch = getattr(cursor, "last_switch_reason", "")
        p50 = getattr(cursor, "speed_p50", 0.0)
        p90 = getattr(cursor, "speed_p90", 0.0)
        smax = getattr(cursor, "speed_max", 0.0)
        reason_s = f"{reason}" if reason else "-"
        dz_s = "ON" if dz else "off"
        lines = [
            "--- CURSOR DEBUG ---",
            f"MODE        {mode}  ANCHOR {anchor}",
            f"STATE       {fmt_ok}   CONTROL {cursor.control_hand or '-'}",
            f"MOVEMENT    {mstate}",
            f"SUPPRESS    {reason_s}",
            f"CLUTCH      {clutch}   DEADZONE {dz_s}",
            f"FROZEN      {freeze}",
            f"BASE SCALE  {base_scale:.2f}   GAIN {gain:.2f}",
            f"HAND DX/DY  {hand_dx:+.4f}/{hand_dy:+.4f}",
            f"HAND SPEED  {cursor.velocity:.3f}/s  p50 {p50:.3f} p90 {p90:.3f} max {smax:.3f}",
            f"CURSOR DX/DY {cdx:+.4f}/{cdy:+.4f}",
            f"CURSOR POS  {fmt3(cursor.position)}",
            f"RAW         {fmt3(cursor.raw)}",
            f"DELTA       {cursor.delta:.4f}",
            f"OUTLIER {ocount}  FLIP {fcount}  SWITCH {hcount} ({last_switch})",
            f"COMFORT     ({x_min:.2f}-{x_max:.2f}, {y_min:.2f}-{y_max:.2f})",
            f"C.LATENCY   {cursor_latency_ms:.3f} ms",
        ]
        if real_mode:
            lines.append("--- REAL CURSOR (MOVEMENT ONLY) ---")
            if real_frame is not None:
                out_state = getattr(real_frame, "output_state", "?")
                arm = getattr(real_frame, "arm_state", "?")
                px_, py_ = getattr(real_frame, "position_points", (0.0, 0.0))
                tx_, ty_ = getattr(real_frame, "target_points", (0.0, 0.0))
                ndx, ndy = getattr(real_frame, "delta_norm", (0.0, 0.0))
                pdx, pdy = getattr(real_frame, "delta_points", (0.0, 0.0))
                bx = getattr(real_frame, "bounds_points", (0, 0, 0, 0))
                lines.append(f"OUT STATE  {out_state}")
                lines.append(f"ARM        {arm}")
                lines.append(f"REAL CUR   {px_:.1f},{py_:.1f}")
                lines.append(f"REAL TGT   {tx_:.1f},{ty_:.1f}")
                lines.append(f"NORM DX/DY {ndx:+.4f}/{ndy:+.4f}")
                lines.append(f"POINT DX/DY {pdx:+.1f}/{pdy:+.1f}")
                lines.append(f"BOUNDS     {bx[0]:.0f},{bx[1]:.0f}-{bx[2]:.0f},{bx[3]:.0f}")
                lines.append(f"OUT LAT    {output_latency_ms:.3f} ms")
            if real_failure is not None:
                ff = getattr(real_failure, "value", str(real_failure))
                lines.append(f"OUTPUT      DISABLED ({ff})")
            else:
                lines.append("OUTPUT      ACTIVE")
        # The pinch lines are shown in every mode: virtual mode is exactly
        # where a user tries gestures first, and these lines used to sit
        # inside the real-mode block above, so they were never visible there.
        lines.append("--- PINCH ---")
        action_label = "-"
        control = cursor.control_hand
        if readings and control is not None:
            reading = readings.get(control)
            if reading is not None:
                action_label = reading.action.value
        lines.append(f"PINCH ACT   {action_label}")
        for diag_line in pinch_diag:
            lines.append(diag_line)
        lines.append("Keys: 1=PALM 2=INDEX 3=HYBRID | q/ESC=QUIT")
        if button_enabled:
            lines.append("--- BUTTON OUTPUT (LEFT) ---")
            lines.append(f"STATE       {button_state}")
            lines.append(f"LAST EVENT  {button_last_event}")
            lines.append(f"DOWN AGE    {button_down_age_ms:.0f} ms")
            lines.append(f"DRAG DIST   {button_drag_dist:.1f} pt")
            lines.append(f"DOWN/UP     {button_down_count} / {button_up_count}")
            lines.append(f"DRAG EVENTS {drag_event_count}")
            lines.append(
                f"DRAG GATE   {'OPEN' if drag_gate_engaged else 'closed'} "
                f"(suppressed {drag_suppressed})"
            )
            lines.append(f"EMERG UP    {button_emergency_count}")
            lines.append(f"SNAPS       {snap_count}")
            lines.append(f"CLICK SEQ   {click_seq_label}")
            lines.append(f"CLICK STATE {click_state}")
            lines.append(f"CLEAN CLICK {click_last_clean_age_ms:.0f} ms ago")
            lines.append(f"DBL REASON  {dbl_reason}")
            lines.append(f"DBL GAP     {dbl_age_ms:.0f} ms / {dbl_distance:.0f} pt")
            lines.append(
                f"DBL WINDOW  {config.CURSOR_DOUBLE_CLICK_WINDOW_SECONDS:.2f} s "
                f"({'open' if dbl_window_open else 'closed'})"
            )
        if right_button_enabled:
            lines.append("--- BUTTON OUTPUT (RIGHT) ---")
            lines.append(f"STATE       {right_button_state}")
            lines.append(f"LAST EVENT  {right_button_last_event}")
            lines.append(f"DOWN AGE    {right_button_down_age_ms:.0f} ms")
            lines.append(f"DOWN/UP     {right_button_down_count} / {right_button_up_count}")
            lines.append(f"EMERG UP    {right_button_emergency_count}")
        if scroll_enabled:
            lines.append("--- SCROLL ---")
            lines.append(f"STATE       {scroll_state}")
            lines.append(f"PENDING Y   {scroll_pending_y:+.2f} notch")
            if scroll_capped:
                lines.append("CAPPED      YES (per-frame limit hit)")
        if face_active:
            # T29: the one indicator that must never be silently missing --
            # a face model must never run without this showing somewhere.
            lines.append("FACE: ON")
        colored = [
            (text, _COLOR_HIGHLIGHT if text.startswith("---") else _COLOR_TEXT) for text in lines
        ]
        _draw_text_columns(frame, colored, panel_w=330, side="right", top=getattr(self, "_panel_top", 0))


def _draw_environment(
    frame: np.ndarray,
    objects: tuple[EnvironmentObject, ...],
    events: tuple[str, ...],
    distances: Mapping[int, float],
    zones: tuple[tuple[Zone, int], ...],
) -> None:
    """Boxes, plus a line that is always there while the detector runs.

    ``objects`` are already in display coordinates (mirrored if the preview is);
    ``zones``, with how many are in each, always are.
    """
    height, width = frame.shape[:2]
    for zone, inside in zones:
        color = _COLOR_ACTIVE_WARNING if inside else _COLOR_TEXT
        corners = np.array([(x * width, y * height) for x, y in zone.corners]).round().astype(np.int32)
        cv2.polylines(frame, [corners], True, color, 2, cv2.LINE_AA)
        x, y = (int(v) for v in corners[corners.sum(axis=1).argmin()])
        _written(frame, f"{zone.name}: {inside}", (x + 8, min(height - 8, y + 24)), color)
    for obj in objects:
        color = _ENVIRONMENT_COLORS[obj.group]
        x0, y0 = int(obj.box.x0 * width), int(obj.box.y0 * height)
        x1, y1 = int(obj.box.x1 * width), int(obj.box.y1 * height)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        # Inside the box, so an object touching the top edge keeps its name.
        label = f"{obj.label} #{obj.id} {obj.score:.2f}"
        if obj.id in distances:
            label += f"  ~{distances[obj.id]:.1f} m"
        _outlined_text(frame, label, (x0 + 6, y0 + 22), color)
    counts = Counter(o.group for o in objects)
    summary = "  ".join(f"{group} {n}" for group, n in sorted(counts.items())) or "nothing"
    lines = [*events[-3:], f"ENV: ON  {summary}"]
    for i, line in enumerate(reversed(lines)):
        _written(frame, line, (width // 2 - 110, height - 14 - 22 * i), _COLOR_TEXT)


def _written(frame: np.ndarray, text: str, at: tuple[int, int], color: tuple[int, int, int]) -> None:
    """Like ``_outlined_text``, in any language: the owner names the places."""
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        write(frame, text, (at[0] + dx, at[1] + dy), 17, (0, 0, 0))
    write(frame, text, at, 17, color)


def _draw_spatial(
    frame: np.ndarray,
    top: int,
    active: bool,
    error: str,
    lines: tuple[tuple[str, bool], ...],
    problems: tuple[str, ...],
) -> None:
    """One line per direction some sensor covers, right of the left panel."""
    left = 360
    if not active:
        _outlined_text(frame, f"SPATIAL: OFF  {error}"[:80], (left, top + 24), _COLOR_ACTIVE_WARNING)
        return
    note = "" if lines else "  no direction measured"
    _outlined_text(frame, f"SPATIAL: ON{note}", (left, top + 24), _COLOR_TEXT)
    rows = [*lines, *((p, True) for p in problems)]
    for i, (text, warn) in enumerate(rows, start=1):
        _outlined_text(
            frame, text, (left, top + 24 + 22 * i), _COLOR_ACTIVE_WARNING if warn else _COLOR_TEXT
        )


def _draw_fire(
    frame: np.ndarray,
    top: int,
    error: str,
    lines: tuple[tuple[str, bool], ...],
    boxes: tuple[tuple[str, Box], ...],
) -> None:
    """State at the right of the spatial lines, and where the sign was seen."""
    height, width = frame.shape[:2]
    left = min(720, width - 300)
    if error:
        _outlined_text(frame, f"FIRE WATCH: OFF  {error}"[:60], (left, top + 24), _COLOR_ACTIVE_WARNING)
        return
    for kind, box in boxes:
        corner = (int(box.x0 * width), int(box.y0 * height))
        cv2.rectangle(
            frame, corner, (int(box.x1 * width) - 1, int(box.y1 * height) - 1),
            _COLOR_ACTIVE_WARNING, 2,
        )
        _outlined_text(frame, f"{kind}?", (corner[0] + 8, corner[1] + 48), _COLOR_ACTIVE_WARNING)
    _outlined_text(frame, "FIRE WATCH: ON (a hint, no alarm)", (left, top + 24), _COLOR_TEXT)
    for i, (text, warn) in enumerate(lines, start=1):
        text = f"POSSIBLE {text.upper()}" if warn else text
        _outlined_text(
            frame, text, (left, top + 24 + 22 * i), _COLOR_ACTIVE_WARNING if warn else _COLOR_TEXT
        )


def _draw_two_hands(
    frame: np.ndarray,
    hands: list[Hand],
    grip: GripFrame | None,
    note: str,
    windows: tuple[VirtualWindow, ...],
    held: VirtualWindow | None,
) -> None:
    """The virtual windows, a line between two hands that stretch, and the state."""
    height, width = frame.shape[:2]
    for one in windows:
        x0, y0 = max(0, int(one.x * width)), max(0, int(one.y * height))
        x1, y1 = min(width, int((one.x + one.w) * width)), min(height, int((one.y + one.h) * height))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        color = _COLOR_GLASS_HELD if one is held else _COLOR_GLASS
        pane = frame[y0:y1, x0:x1]
        pane[:] = cv2.addWeighted(pane, 0.55, np.full_like(pane, color), 0.45, 0.0)
        bar = min(y1, y0 + 26)
        cv2.rectangle(frame, (x0, y0), (x1 - 1, bar), color, -1)
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), color, 3 if one is held else 1, cv2.LINE_AA)
        cv2.putText(frame, one.name, (x0 + 10, min(y1, y0 + 19)), _FONT, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    state = grip.state if grip is not None else "IDLE"
    if state == "STRETCH" and len(hands) == 2:
        ends = [
            (int(h.points[INDEX_FINGER_TIP].x * width), int(h.points[INDEX_FINGER_TIP].y * height))
            for h in hands
        ]
        cv2.line(frame, ends[0], ends[1], _COLOR_GLASS_HELD, 2, cv2.LINE_AA)
    text = {
        "MOVE": "GRIP: carry it with the other hand; swing and let go to throw; pinch both to stretch",
        "STRETCH": "GRIP: both hands hold it",
    }.get(state, "TWO HANDS: point at a window, pinch the other hand to take it")
    _outlined_text(frame, note or text, (20, height - 40), _COLOR_GLASS_HELD if state != "IDLE" else _COLOR_TEXT)


def _outlined_text(
    frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]
) -> None:
    """Text that stays readable on any background, without a panel behind it."""
    cv2.putText(frame, text, origin, _FONT, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, origin, _FONT, 0.6, color, 1, cv2.LINE_AA)


def _display_canvas(frame: np.ndarray) -> np.ndarray:
    """Upscale a small capture frame for display so the overlay text fits.

    Display only: the frame is never stored, and every overlay element is
    drawn from normalized coordinates, so scaling the canvas first changes
    nothing but legibility.
    """
    height, width = frame.shape[:2]
    target_h = config.OVERLAY_CANVAS_MIN_HEIGHT
    if height >= target_h or height == 0:
        return frame
    scale = target_h / height
    return cv2.resize(frame, (round(width * scale), target_h), interpolation=cv2.INTER_LINEAR)


_OUTCOME_SHOWN_FRAMES = 30
_COLOR_GLASS = (200, 170, 90)
_COLOR_GLASS_HELD = (255, 230, 120)

_BANNER_HEIGHT = 34
# BGR, one per SessionFrame.interaction (the HUD mirrors this palette).
_BANNER_COLORS = {
    "TRACKING": (60, 180, 60),
    "PRESSED": (230, 130, 70),
    "GRIP": (230, 200, 70),
    "CLUTCH": (30, 140, 220),
    "NO_HAND": (120, 120, 120),
    "TRACKING_OFF": (60, 60, 200),
}
_BANNER_HINTS = {
    "TRACKING": "open hand moves the cursor",
    "PRESSED": "button down",
    "GRIP": "two hands hold a window",
    "CLUTCH": "fist: cursor frozen",
    "NO_HAND": "no hand",
    "TRACKING_OFF": "hand tracking off",
}


def _draw_text_columns(
    frame: np.ndarray,
    lines: list[tuple[str, tuple[int, int, int]]],
    *,
    panel_w: int,
    side: str,
    top: int = 0,
) -> None:
    """Draw a text panel, wrapping into extra columns instead of clipping.

    ``side="left"`` anchors to the top-left and adds columns rightwards;
    ``side="right"`` anchors to the bottom-right and adds columns leftwards,
    keeping reading order left to right in both cases.
    """
    if not lines:
        return
    height, width = frame.shape[:2]
    line_height = config.OVERLAY_LINE_SPACING
    padding = 8
    per_col = max(1, (height - top - 2 * padding) // line_height)
    columns = [lines[i:i + per_col] for i in range(0, len(lines), per_col)]
    total_w = panel_w * len(columns)
    x_start = 0 if side == "left" else max(0, width - total_w)
    panel = frame.copy()
    boxes = []
    for c, col in enumerate(columns):
        x0 = x_start + c * panel_w
        panel_h = line_height * len(col) + padding * 2
        y0 = top if side == "left" else max(top, height - panel_h)
        boxes.append((x0, y0, col))
        cv2.rectangle(panel, (x0, y0), (min(width, x0 + panel_w), y0 + panel_h), _COLOR_PANEL, -1)
    cv2.addWeighted(panel, 0.6, frame, 0.4, 0, dst=frame)
    for x0, y0, col in boxes:
        for i, (text, color) in enumerate(col):
            y = y0 + padding + line_height * (i + 1) - 6
            cv2.putText(frame, text, (x0 + padding, y), _FONT, 0.5, color, 1, cv2.LINE_AA)


def fmt3(v) -> str:
    if v is None:
        return "-"
    return f"{v.x:.3f},{v.y:.3f}"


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


class CvRenderer:
    """Adapts DebugView + the OpenCV window calls to the renderer seam (T21).

    This is the non-headless half of ``vision/renderer.select_renderer``;
    it is the only place ``app/loop.py`` reaches for an actual window, so
    choosing headless never has to import this class or this module.
    """

    def __init__(self, profile=None) -> None:
        self._view = DebugView(profile=profile)
        self._last: np.ndarray | None = None

    def draw(self, *args, **kwargs) -> np.ndarray:
        return self._view.draw(*args, **kwargs)

    def show(self, frame: np.ndarray) -> None:
        self._last = frame
        cv2.imshow(config.WINDOW_NAME, frame)

    def notice(self, text: str) -> None:
        if self._last is None:
            return
        height, width = self._last.shape[:2]
        cv2.rectangle(self._last, (0, height // 2 - 30), (width, height // 2 + 30), (0, 0, 160), -1)
        cv2.putText(self._last, text, (20, height // 2 + 10), _FONT, 0.8, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.imshow(config.WINDOW_NAME, self._last)

    def poll_key(self) -> int:
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        cv2.destroyAllWindows()
