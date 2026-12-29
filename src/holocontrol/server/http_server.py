"""Token-authenticated localhost control server (T27).

Standard library only: ``http.server.ThreadingHTTPServer``.  No web
framework -- a page that can enable mouse control should be auditable, and
a dependency-free server is easier to audit than one built on a framework.

Security, all mandatory (see ``docs/analysis/CONTROL_PLANE.md``):

* Loopback bind only.  Never configurable to anything else.
* A token generated fresh per run, required on every request (header or
  query parameter), compared with ``secrets.compare_digest``.  Stored in a
  file created with mode 600 at creation time (not chmod'd after).
* ``Host`` must be ``127.0.0.1:<port>`` or ``localhost:<port>`` (blocks DNS
  rebinding); a present ``Origin`` must match the server's own origin
  (stops a page loaded from elsewhere from driving this API through the
  browser).  No ``Access-Control-Allow-Origin`` is ever sent.
* Increasing a capability (enabling mouse_buttons, scroll, face_tracking,
  environment or spatial) needs ``"confirm": true`` in the request body;
  decreasing never does.

The server thread never touches the OS or the pipeline: it only reads
published state and queues capability-change requests onto a
``ControlBridge`` for the frame loop to apply.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import socketserver
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from holocontrol.logging_setup import RingBufferHandler, log_event
from holocontrol.server.bridge import ControlBridge

logger = logging.getLogger(__name__)

_TOKEN_HEADER = "X-HoloControl-Token"
_TOKEN_QUERY_PARAM = "token"
_CAPABILITY_RESULT_TIMEOUT_S = 0.5
_CAPABILITY_RESULT_POLL_S = 0.01


class ControlServerError(RuntimeError):
    """Raised when the server cannot be started safely."""


class _Server(ThreadingHTTPServer):
    def server_bind(self) -> None:
        """Without the usual question to the network for this computer's name: nothing here
        needs it, and on a Mac the answer took 35 s to come."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "localhost", self.server_address[1]


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def write_token_file(path: str | Path, token: str) -> None:
    """Write the token with mode 600, set at creation time.

    Uses ``os.open`` with the mode baked into the creation call rather than
    creating the file and chmod'ing it afterward, so there is no window
    where the file exists with a wider mode.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        os.write(fd, token.encode("utf-8"))
    finally:
        os.close(fd)


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    token: str = ""
    capability_result_timeout_s: float = _CAPABILITY_RESULT_TIMEOUT_S

    def __post_init__(self) -> None:
        if self.host not in ("127.0.0.1", "localhost"):
            raise ControlServerError(
                f"refusing to bind a non-loopback host: {self.host!r}"
            )


def capability_report_to_dict(report) -> dict[str, Any]:
    """Serialize a capabilities.ChangeReport for the bridge/HTTP response.

    Used by the frame loop after draining a request and calling
    ``CapabilitySet.request(...)``, to complete it back through the bridge.
    """
    return {
        "applied": [
            {"capability": c.capability.value, "enabled": c.enabled, "reason": c.reason}
            for c in report.applied
        ],
        "rejected": [
            {"capability": cap.value, "reason": reason} for cap, reason in report.rejected
        ],
    }


def make_handler(
    *,
    bridge: ControlBridge,
    ring: RingBufferHandler,
    config: ServerConfig,
) -> type[BaseHTTPRequestHandler]:
    """Build the request handler class, closing over the server's state.

    A closure (rather than instance attributes on the stdlib handler, which
    is re-instantiated per request) is the simplest way to give every
    request access to the same bridge/ring/config.
    """

    expected_host_values = {f"127.0.0.1:{config.port}", f"localhost:{config.port}"}
    expected_origins = {f"http://127.0.0.1:{config.port}", f"http://localhost:{config.port}"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Route access logs through the structured logger instead of
            # BaseHTTPRequestHandler's default stderr prints.
            log_event("server", fmt % args, level=logging.DEBUG)

        # -- security checks, run before any endpoint logic --------------

        def _authorized(self) -> bool:
            from urllib.parse import parse_qs, urlparse

            header_token = self.headers.get(_TOKEN_HEADER, "")
            query = parse_qs(urlparse(self.path).query)
            query_token = query.get(_TOKEN_QUERY_PARAM, [""])[0]
            supplied = header_token or query_token
            return bool(supplied) and secrets.compare_digest(supplied, config.token)

        def _host_ok(self) -> bool:
            host = self.headers.get("Host", "")
            return host in expected_host_values

        def _origin_ok(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True  # no Origin header: not a browser cross-origin request
            return origin in expected_origins

        def _reject(self, code: int, message: str) -> None:
            body = json.dumps({"error": message}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            # Deliberately no Access-Control-Allow-Origin: this API is for
            # this server's own page only, never for cross-origin fetches.
            self.end_headers()
            self.wfile.write(body)

        def _guard(self) -> bool:
            """Run the mandatory checks; write a rejection and return False
            if any fails.  All endpoint handlers must call this first."""
            if not self._host_ok():
                self._reject(400, "bad host")
                log_event(
                    "server", "rejected request: bad host",
                    level=logging.WARNING, host=self.headers.get("Host", ""),
                )
                return False
            if not self._origin_ok():
                self._reject(403, "bad origin")
                log_event(
                    "server", "rejected request: bad origin",
                    level=logging.WARNING, origin=self.headers.get("Origin", ""),
                )
                return False
            if not self._authorized():
                self._reject(401, "missing or invalid token")
                return False
            return True

        # -- routing -------------------------------------------------------

        def do_GET(self) -> None:
            from urllib.parse import parse_qs, urlparse

            parsed = urlparse(self.path)
            if not self._guard():
                return
            if parsed.path == "/":
                self._handle_page()
            elif parsed.path == "/api/state":
                self._json(200, bridge.state())
            elif parsed.path == "/api/calibration":
                self._json(200, bridge.calibration())
            elif parsed.path == "/api/telemetry":
                self._json(200, bridge.telemetry())
            elif parsed.path == "/api/logs":
                query = parse_qs(parsed.query)
                since = int(query.get("since", ["0"])[0])
                self._json(200, {"records": ring.records_since(since)})
            elif parsed.path == "/api/preview/frame":
                self._handle_preview_frame()
            else:
                self._reject(404, "not found")

        def _handle_page(self) -> None:
            from holocontrol.server.page import PAGE_HTML

            body = PAGE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            # No external resource is ever legitimate on this page: it can
            # enable mouse control, so script/style/image/fetch are all
            # restricted to this same origin, and nothing may be loaded from
            # elsewhere.  'unsafe-inline' is scoped to script-src/style-src
            # only, to allow this file's own inline <style>/<script>/style=
            # attributes -- there is no bundler here to split them out, and
            # this is still a real restriction: it does not permit loading
            # ANY script, style, image or fetch target from another origin.
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; "
                "script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; "
                "img-src 'self'; "
                "connect-src 'self'",
            )
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            from urllib.parse import urlparse

            parsed = urlparse(self.path)
            if not self._guard():
                return
            if parsed.path == "/api/capabilities":
                self._handle_capabilities()
            elif parsed.path == "/api/preview":
                self._handle_preview_toggle()
            else:
                self._reject(404, "not found")

        def _handle_preview_frame(self) -> None:
            """One JPEG image, not a multipart stream: a page polls this on
            an interval (e.g. every 300ms via a refreshed <img src>), which
            needs no extra infrastructure beyond what a single GET already
            has.  404 while preview is off or no frame has been encoded yet,
            so a page can treat "no image" as "nothing to show" rather than
            an error."""
            jpeg = bridge.preview()
            if jpeg is None:
                self._reject(404, "preview is off or no frame yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpeg)

        def _handle_preview_toggle(self) -> None:
            body = self._read_json_body()
            enabled = bool(body.get("enabled", False))
            bridge.set_preview_enabled(enabled)
            log_event("server", f"preview {'enabled' if enabled else 'disabled'} via API")
            self._json(200, {"enabled": enabled})

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return {}
            return data if isinstance(data, dict) else {}

        def _handle_capabilities(self) -> None:
            body = self._read_json_body()
            confirm = bool(body.pop("confirm", False))
            changes = {k: bool(v) for k, v in body.items()}
            if not changes:
                self._reject(400, "no capability changes given")
                return

            req_id = bridge.request_capabilities(changes, by="ui", confirmed=confirm)
            deadline = time.monotonic() + config.capability_result_timeout_s
            result = None
            while time.monotonic() < deadline:
                result = bridge.result(req_id)
                if result is not None:
                    break
                time.sleep(_CAPABILITY_RESULT_POLL_S)

            if result is None:
                self._json(202, {"status": "pending", "request_id": req_id})
                return
            self._json(200, result)

    return Handler


def create_server(
    *,
    bridge: ControlBridge,
    ring: RingBufferHandler,
    config: ServerConfig | None = None,
) -> tuple[ThreadingHTTPServer, ServerConfig]:
    """Build (but do not start) the server.  Binds immediately on construction.

    ``config.port == 0`` resolves to a concrete free port *before* the
    request handler is built: the handler's Host/Origin allow-list is
    baked in at construction time (``ThreadingHTTPServer`` requires the
    handler class up front), so if the real bind port were only known
    afterward -- as it would be by asking the OS for an ephemeral port --
    every request would be rejected as a bad Host.
    """
    cfg = config or ServerConfig()
    if not cfg.token:
        cfg.token = generate_token()
    if cfg.port == 0:
        cfg.port = find_free_port()
    handler = make_handler(bridge=bridge, ring=ring, config=cfg)
    try:
        httpd = _Server((cfg.host, cfg.port), handler)
    except OSError as exc:
        raise ControlServerError(f"could not bind {cfg.host}:{cfg.port}: {exc}") from exc
    return httpd, cfg


def find_free_port() -> int:
    """Ask the OS for a free TCP port on loopback.

    Binding to port 0 draws from the OS's whole ephemeral range rather than
    a small fixed window, so it does not exhaust itself the way "try ports
    8765..8774" would the moment a handful of prior servers leave those
    exact ports in TIME_WAIT.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
