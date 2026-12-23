"""The live loop's end of the control page: its server, its requests, what it is told.

The server runs on threads of its own and never changes anything itself. It leaves requests,
which the loop carries out between two pictures.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from holocontrol import config
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.logging_setup import RingBufferHandler, log_event


class ControlLink:
    def __init__(self, port: int, profile: CalibrationProfile | None) -> None:
        """Raises if no server can be started."""
        from holocontrol.app.paths import control_token_path, support_dir
        from holocontrol.server import ControlBridge, ServerConfig, create_server, write_token_file

        self._bridge = ControlBridge()
        self._ring = RingBufferHandler()
        self._thread: threading.Thread | None = None
        self._last_preview_t = 0.0
        logging.getLogger().addHandler(self._ring)
        try:
            cfg = ServerConfig(port=port)
            try:
                self._httpd, cfg = create_server(bridge=self._bridge, ring=self._ring, config=cfg)
            except Exception:
                # Preferred port unavailable: fall back to any free one.
                cfg = ServerConfig(port=0)
                self._httpd, cfg = create_server(bridge=self._bridge, ring=self._ring, config=cfg)
            try:
                support_dir().mkdir(parents=True, exist_ok=True)
                token_path = control_token_path()
                write_token_file(token_path, cfg.token)
                self._thread = threading.Thread(
                    target=self._httpd.serve_forever, daemon=True, name="holocontrol-control"
                )
                self._thread.start()
            except Exception:
                self._httpd.server_close()
                raise
        except Exception:
            logging.getLogger().removeHandler(self._ring)
            raise
        print(f"CONTROL SERVER -> http://{cfg.host}:{cfg.port}/?token={cfg.token}")
        print(f"  token also written to {token_path} (mode 600)")
        log_event("server", "control server started", host=cfg.host, port=cfg.port)
        # The profile does not change while the loop runs, so once is enough.
        self._bridge.publish_calibration({
            "pinch_calibrated": profile is not None,
            "pose_calibrated": profile is not None and profile.min_pose_score is not None,
            "right_click_calibrated": (
                profile is not None and profile.middle_contact_enter_2d is not None
            ),
            "scroll_calibrated": profile is not None and profile.ring_contact_enter_2d is not None,
            "min_pose_score": profile.min_pose_score if profile is not None else None,
            "pose_min_margin": profile.pose_min_margin if profile is not None else None,
        })

    def carry_out_requests(
        self, capabilities: CapabilitySet, buttons_switched_off: Callable[[], None]
    ) -> None:
        """What the page asked for, on the caller's thread. Called for every picture, so a
        request is done well within the time the page waits for it."""
        from holocontrol.server import capability_report_to_dict

        for req in self._bridge.drain_requests():
            changes = {Capability(k): v for k, v in req.changes.items()}
            report = capabilities.request(changes, by=req.by, confirmed=req.confirmed)
            if any(
                c.capability is Capability.MOUSE_BUTTONS and not c.enabled for c in report.applied
            ):
                buttons_switched_off()
            self._bridge.complete(req.id, capability_report_to_dict(report))
            log_event(
                "capability", "capability change applied",
                by=req.by, changes=req.changes,
                applied=[c.capability.value for c in report.applied],
                rejected=[c[0].value for c in report.rejected],
            )
        self._bridge.publish_state(capabilities.as_dict())

    def tell(self, telemetry: dict[str, Any]) -> None:
        """Numbers only, no landmark coordinates: the log's own rule for privacy."""
        self._bridge.publish_telemetry(telemetry)

    def correct(self, changed: dict[str, Any]) -> None:
        """Replace a part of what was told last."""
        self._bridge.publish_telemetry({**self._bridge.telemetry(), **changed})

    def show(self, picture: np.ndarray, t: float) -> None:
        """The camera's picture, only while the page asks for it: small, a few times a
        second, kept in memory for the page to fetch and never written anywhere."""
        if not self._bridge.preview_enabled():
            self._last_preview_t = 0.0
            return
        if t - self._last_preview_t < 1.0 / config.PREVIEW_FPS:
            return
        import cv2

        self._last_preview_t = t
        h, w = picture.shape[:2]
        small = cv2.resize(
            picture, (config.PREVIEW_WIDTH, max(1, int(h * config.PREVIEW_WIDTH / w)))
        )
        ok, buf = cv2.imencode(
            ".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, config.PREVIEW_JPEG_QUALITY]
        )
        if ok:
            self._bridge.publish_preview(buf.tobytes())

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with contextlib.suppress(Exception):
            logging.getLogger().removeHandler(self._ring)


def open_control_link(port: int, profile: CalibrationProfile | None) -> ControlLink | None:
    """``None``, and a word about why, if it cannot be had: hand control goes on."""
    try:
        return ControlLink(port, profile)
    except Exception as exc:
        print(f"control server unavailable: {exc}", file=sys.stderr)
        log_event("server", f"control server failed to start: {exc}", level=logging.ERROR)
        return None
