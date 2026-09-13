"""Contract tests for the control server's page (T28).

The page itself is not unit tested (it is markup, CSS and JS); these tests
check its contract with the server and the hard rules it must never break:
no external resource, no CDN, no localStorage for the token.
"""

from __future__ import annotations

import re
import threading

import pytest

from holocontrol.logging_setup import RingBufferHandler
from holocontrol.server.bridge import ControlBridge
from holocontrol.server.http_server import ServerConfig, create_server
from holocontrol.server.page import PAGE_HTML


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


def _get_raw(cfg, path, *, token=None):
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    hdrs = {}
    if token is not None:
        hdrs["X-HoloControl-Token"] = token
    req = Request(f"http://{cfg.host}:{cfg.port}{path}", headers=hdrs)
    try:
        with urlopen(req, timeout=2.0) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def test_index_is_served_with_the_token(server):
    _httpd, cfg, _bridge, _ring = server
    status, body, headers = _get_raw(cfg, "/", token=cfg.token)
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b"HoloControl" in body


def test_index_without_a_token_is_401(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _get_raw(cfg, "/")
    assert status == 401


def test_index_accepts_the_token_via_query_string(server):
    _httpd, cfg, _bridge, _ring = server
    status, _body, _ = _get_raw(cfg, f"/?token={cfg.token}")
    assert status == 200


def test_csp_header_restricts_every_directive_to_self(server):
    _httpd, cfg, _bridge, _ring = server
    _status, _body, headers = _get_raw(cfg, "/", token=cfg.token)
    csp = headers.get("Content-Security-Policy", "")
    assert csp, "no Content-Security-Policy header"
    # unsafe-inline is scoped to script-src/style-src only (this page has no
    # bundler to split its inline <script>/<style> out into files); every
    # directive must still say 'self' and never '*' or an external host.
    assert "default-src 'self'" in csp
    assert "img-src 'self'" in csp
    assert "connect-src 'self'" in csp
    assert "*" not in csp
    assert "http://" not in csp and "https://" not in csp


def test_no_external_url_appears_in_the_page():
    urls = re.findall(r"https?://[^\s\"'<>]+", PAGE_HTML)
    assert urls == [], f"external URLs found in the page: {urls}"


def test_no_external_script_or_link_tags():
    assert "<script src=" not in PAGE_HTML
    assert "<link " not in PAGE_HTML


def test_token_is_not_written_to_local_storage():
    assert "localStorage" not in PAGE_HTML


def test_token_is_not_written_to_a_cookie():
    assert "document.cookie" not in PAGE_HTML


def test_page_reads_the_token_from_the_query_string_only():
    assert "URLSearchParams(window.location.search)" in PAGE_HTML


def test_engage_disengage_is_not_a_control_on_the_page():
    # The banner must never carry an input/button that toggles engagement --
    # only capability switches and the preview toggle are interactive.
    banner_section = PAGE_HTML.split('id="banner"')[1].split("</section>")[0]
    assert "<input" not in banner_section
    assert "<button" not in banner_section


def test_calibration_status_is_fetched_and_rendered():
    assert "/api/calibration" in PAGE_HTML
    assert "renderCalibration" in PAGE_HTML
    assert 'id="calibrationTable"' in PAGE_HTML


def test_scroll_calibration_status_is_rendered():
    assert "scroll_calibrated" in PAGE_HTML


def test_scroll_and_right_button_telemetry_are_rendered():
    assert "t.scroll_state" in PAGE_HTML
    assert "t.right_button_state" in PAGE_HTML


def test_context_pane_is_rendered_and_greyed_when_face_tracking_is_off():
    assert 'id="contextPanel"' in PAGE_HTML
    assert "renderContext" in PAGE_HTML
    assert "t.face_tracking_active" in PAGE_HTML
    assert "confidence" in PAGE_HTML


def test_capability_poll_does_not_stomp_an_in_progress_confirm_dialog():
    """Regression: renderCapabilities() used to unconditionally rebuild the
    whole panel on every 2s state poll, silently deleting an in-progress
    confirm dialog (and shifting layout under the user's next click) if
    they took more than 2 seconds to respond -- found by driving the real
    page in a browser."""
    assert "if (pendingConfirm) return;" in PAGE_HTML
