"""Tests for holocontrol.server.http_server (T27).

Binds to port 0 (resolved to a real free port before the handler is built)
so tests never collide, and are torn down after every test.
"""

from __future__ import annotations

import json
import socket
import stat
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.logging_setup import RingBufferHandler, log_event
from holocontrol.server.bridge import ControlBridge
from holocontrol.server.http_server import (
    ControlServerError,
    ServerConfig,
    capability_report_to_dict,
    create_server,
    write_token_file,
)


@pytest.fixture
def server():
    bridge = ControlBridge()
    ring = RingBufferHandler()
    httpd, cfg = create_server(bridge=bridge, ring=ring, config=ServerConfig(port=0))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd, cfg, bridge, ring
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=2.0)


def _url(cfg: ServerConfig, path: str) -> str:
    return f"http://{cfg.host}:{cfg.port}{path}"


def _get(cfg, path, *, token=None, headers=None, origin=None):
    hdrs = dict(headers or {})
    if token is not None:
        hdrs["X-HoloControl-Token"] = token
    if origin is not None:
        hdrs["Origin"] = origin
    req = Request(_url(cfg, path), headers=hdrs)
    try:
        with urlopen(req, timeout=2.0) as resp:
            return resp.status, json.loads(resp.read()), dict(resp.headers)
    except HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}"), dict(exc.headers)


def _post(cfg, path, body, *, token=None, headers=None, origin=None):
    hdrs = dict(headers or {})
    if token is not None:
        hdrs["X-HoloControl-Token"] = token
    if origin is not None:
        hdrs["Origin"] = origin
    hdrs["Content-Type"] = "application/json"
    data = json.dumps(body).encode("utf-8")
    req = Request(_url(cfg, path), data=data, headers=hdrs, method="POST")
    try:
        with urlopen(req, timeout=2.0) as resp:
            return resp.status, json.loads(resp.read()), dict(resp.headers)
    except HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}"), dict(exc.headers)


# ------------------------------------------------------------------ #
# Security
# ------------------------------------------------------------------ #

def test_the_network_is_not_asked_for_a_name(monkeypatch):
    """Python's own server does, and a Mac waited 35 s for the answer."""
    def asked(*args):
        raise AssertionError("asked the network")

    for name in ("getfqdn", "gethostbyaddr"):
        monkeypatch.setattr(socket, name, asked)
    httpd, cfg = create_server(
        bridge=ControlBridge(), ring=RingBufferHandler(), config=ServerConfig(port=0)
    )
    httpd.server_close()
    assert httpd.server_port == cfg.port


def test_request_without_a_token_is_401(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _headers = _get(cfg, "/api/state")
    assert status == 401


def test_wrong_token_is_401(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _get(cfg, "/api/state", token="wrong-token")
    assert status == 401


def test_valid_token_in_header_is_accepted(server):
    _httpd, cfg, _bridge, _ring = server
    status, body, _ = _get(cfg, "/api/state", token=cfg.token)
    assert status == 200
    assert isinstance(body, dict)


def test_valid_token_in_query_is_accepted(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _get(cfg, f"/api/state?token={cfg.token}")
    assert status == 200


def test_calibration_endpoint_returns_the_published_snapshot(server):
    _httpd, cfg, bridge, _ring = server
    bridge.publish_calibration({"pose_calibrated": True, "min_pose_score": 0.22})
    status, body, _ = _get(cfg, "/api/calibration", token=cfg.token)
    assert status == 200
    assert body == {"pose_calibrated": True, "min_pose_score": 0.22}


def test_calibration_endpoint_defaults_to_empty_before_anything_is_published(server):
    _httpd, cfg, _bridge, _ring = server
    status, body, _ = _get(cfg, "/api/calibration", token=cfg.token)
    assert status == 200
    assert body == {}


def test_foreign_origin_is_rejected(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _get(
        cfg, "/api/state", token=cfg.token, origin="http://evil.example.com"
    )
    assert status == 403


def test_matching_origin_is_accepted(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _get(
        cfg, "/api/state", token=cfg.token, origin=f"http://127.0.0.1:{cfg.port}"
    )
    assert status == 200


def test_foreign_host_is_rejected(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _get(
        cfg, "/api/state", token=cfg.token, headers={"Host": "attacker.example.com"}
    )
    assert status == 400


def test_no_cors_header_is_sent(server):
    _httpd, cfg, _bridge, _ring = server
    _status, _body, headers = _get(cfg, "/api/state", token=cfg.token)
    assert "Access-Control-Allow-Origin" not in headers


def test_server_refuses_a_non_loopback_bind():
    with pytest.raises(ControlServerError):
        ServerConfig(host="0.0.0.0")


def test_token_file_is_created_with_mode_600(tmp_path: Path):
    path = tmp_path / "control-token"
    write_token_file(path, "abc123")
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == 0o600
    assert path.read_text() == "abc123"


def test_unknown_path_is_404(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _get(cfg, "/api/nonexistent", token=cfg.token)
    assert status == 404


# ------------------------------------------------------------------ #
# State, logs
# ------------------------------------------------------------------ #

def test_state_returns_what_the_loop_published(server):
    _httpd, cfg, bridge, _ring = server
    bridge.publish_state({"hand_tracking": True, "cursor_move": False})
    status, body, _ = _get(cfg, "/api/state", token=cfg.token)
    assert status == 200
    assert body == {"hand_tracking": True, "cursor_move": False}


def test_logs_endpoint_returns_only_records_after_since(server):
    _httpd, cfg, _bridge, ring = server
    # log_event("session", ...) resolves logging.getLogger("holocontrol.session");
    # route that logger into this test's ring buffer so records land here
    # rather than wherever a prior test or global setup pointed it.
    import logging as _logging

    lg = _logging.getLogger("holocontrol.session")
    lg.handlers = [ring]
    lg.propagate = False
    lg.setLevel(_logging.DEBUG)
    for i in range(5):
        log_event("session", f"event {i}")
    all_records = ring.records_since(0)
    cutoff = all_records[2]["seq"]
    status, body, _ = _get(cfg, f"/api/logs?since={cutoff}", token=cfg.token)
    assert status == 200
    assert [r["msg"] for r in body["records"]] == ["event 3", "event 4"]


# ------------------------------------------------------------------ #
# Capabilities: queueing without a drainer
# ------------------------------------------------------------------ #

def test_capabilities_post_with_no_body_changes_is_400(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _post(cfg, "/api/capabilities", {}, token=cfg.token)
    assert status == 400


def test_capabilities_post_returns_202_pending_when_nothing_drains(server):
    _httpd, cfg, _bridge, _ring = server
    cfg.capability_result_timeout_s = 0.05
    status, body, _ = _post(
        cfg, "/api/capabilities", {"cursor_move": True}, token=cfg.token
    )
    assert status == 202
    assert body["status"] == "pending"
    assert "request_id" in body


# ------------------------------------------------------------------ #
# Capabilities: full round trip with a simulated frame loop
# ------------------------------------------------------------------ #

@pytest.fixture
def server_with_drainer():
    """A server whose bridge is drained by a background thread, simulating
    the frame loop applying capability requests once per 'frame'."""
    bridge = ControlBridge()
    ring = RingBufferHandler()
    caps = CapabilitySet()
    cfg = ServerConfig(port=0, capability_result_timeout_s=1.0)
    httpd, cfg = create_server(bridge=bridge, ring=ring, config=cfg)
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    stop = threading.Event()

    def drain_loop() -> None:
        while not stop.is_set():
            for req in bridge.drain_requests():
                changes = {Capability(k): v for k, v in req.changes.items()}
                report = caps.request(changes, by=req.by, confirmed=req.confirmed)
                bridge.complete(req.id, capability_report_to_dict(report))
            time.sleep(0.01)

    drain_thread = threading.Thread(target=drain_loop, daemon=True)
    drain_thread.start()

    yield httpd, cfg, bridge, ring, caps

    stop.set()
    httpd.shutdown()
    httpd.server_close()
    server_thread.join(timeout=2.0)
    drain_thread.join(timeout=2.0)


def test_enabling_mouse_buttons_without_confirm_is_rejected(server_with_drainer):
    _httpd, cfg, _bridge, _ring, caps = server_with_drainer
    status, body, _ = _post(
        cfg, "/api/capabilities", {"mouse_buttons": True}, token=cfg.token
    )
    assert status == 200
    assert body["applied"] == []
    assert body["rejected"][0]["capability"] == "mouse_buttons"
    assert "confirmation" in body["rejected"][0]["reason"]
    assert caps.is_enabled(Capability.MOUSE_BUTTONS) is False


def test_enabling_mouse_buttons_with_confirm_succeeds(server_with_drainer):
    _httpd, cfg, _bridge, _ring, caps = server_with_drainer
    status, body, _ = _post(
        cfg,
        "/api/capabilities",
        {"mouse_buttons": True, "confirm": True},
        token=cfg.token,
    )
    assert status == 200
    assert any(c["capability"] == "mouse_buttons" for c in body["applied"])
    assert caps.is_enabled(Capability.MOUSE_BUTTONS) is True


def test_disabling_never_needs_confirm(server_with_drainer):
    _httpd, cfg, _bridge, _ring, caps = server_with_drainer
    caps.request({Capability.CURSOR_MOVE: True})
    status, body, _ = _post(
        cfg, "/api/capabilities", {"cursor_move": False}, token=cfg.token
    )
    assert status == 200
    assert any(c["capability"] == "cursor_move" for c in body["applied"])
    assert caps.is_enabled(Capability.CURSOR_MOVE) is False


# ------------------------------------------------------------------ #
# Preview
# ------------------------------------------------------------------ #

def _get_raw(cfg, path, *, token=None):
    hdrs = {}
    if token is not None:
        hdrs["X-HoloControl-Token"] = token
    req = Request(_url(cfg, path), headers=hdrs)
    try:
        with urlopen(req, timeout=2.0) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def test_preview_frame_is_404_until_enabled(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _get_raw(cfg, "/api/preview/frame", token=cfg.token)
    assert status == 404


def test_enabling_preview_via_api_updates_the_bridge(server):
    _httpd, cfg, bridge, _ring = server
    status, body, _ = _post(cfg, "/api/preview", {"enabled": True}, token=cfg.token)
    assert status == 200
    assert body == {"enabled": True}
    assert bridge.preview_enabled() is True


def test_preview_frame_returns_the_published_jpeg(server):
    _httpd, cfg, bridge, _ring = server
    bridge.set_preview_enabled(True)
    bridge.publish_preview(b"\xff\xd8fake-jpeg-bytes")
    status, body, headers = _get_raw(cfg, "/api/preview/frame", token=cfg.token)
    assert status == 200
    assert body == b"\xff\xd8fake-jpeg-bytes"
    assert headers["Content-Type"] == "image/jpeg"


def test_disabling_preview_via_api_clears_the_frame(server):
    _httpd, cfg, bridge, _ring = server
    bridge.set_preview_enabled(True)
    bridge.publish_preview(b"\xff\xd8fake-jpeg-bytes")
    status, _body, _ = _post(cfg, "/api/preview", {"enabled": False}, token=cfg.token)
    assert status == 200
    status2, _body2, _ = _get_raw(cfg, "/api/preview/frame", token=cfg.token)
    assert status2 == 404
