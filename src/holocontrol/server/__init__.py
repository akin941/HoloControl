"""Localhost control server (T27).

Off unless explicitly asked for (``--control-server``).  See
``docs/analysis/CONTROL_PLANE.md`` for the security rationale: loopback
bind only, a per-run token, Origin/Host checks, no CORS, and capability
changes applied on the frame-loop thread rather than the HTTP thread.
"""

from __future__ import annotations

from holocontrol.server.bridge import ControlBridge, PendingRequest
from holocontrol.server.http_server import (
    ControlServerError,
    ServerConfig,
    capability_report_to_dict,
    create_server,
    generate_token,
    write_token_file,
)

__all__ = [
    "ControlBridge",
    "ControlServerError",
    "PendingRequest",
    "ServerConfig",
    "capability_report_to_dict",
    "create_server",
    "generate_token",
    "write_token_file",
]
