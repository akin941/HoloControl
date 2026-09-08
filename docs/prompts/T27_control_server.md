# TASK T27 — Localhost control server

## Goal

A small HTTP server on loopback that exposes the runtime state, accepts
capability changes, streams telemetry and logs, and can stream a camera
preview on demand. It is the backend for the debug and settings page.

Read `docs/analysis/CONTROL_PLANE.md` before starting; its security section
is not advice, it is the specification.

Depends on T25 (logging) and T26 (capabilities).

## No new dependencies

Use `http.server.ThreadingHTTPServer` from the standard library. For live
updates use **Server-Sent Events**, not WebSockets: SSE is a plain HTTP
response that stays open and writes `data: {...}\n\n`, browsers consume it
with `EventSource`, and it needs neither a dependency nor a hand-rolled
protocol. For the preview use `multipart/x-mixed-replace`, which an `<img>`
tag renders directly.

A page that can enable mouse control should be auditable, and a
dependency-free server and page are far easier to audit than a framework.

## Step 1 — The bridge

The server runs on its own thread. It must **never** call the OS output, and
never touch the pipeline objects directly. Create a thread-safe hand-off:

```python
# src/holocontrol/server/bridge.py
"""Thread-safe hand-off between the control server and the frame loop.

The server thread only ever writes *intent* and reads *published state*.
Applying a capability change, releasing a button, starting a trace: all of
that happens on the frame-loop thread, on its own schedule.  A CGEvent posted
from a random HTTP thread would race the pipeline that is holding the mouse
button, so the rule is absolute.
"""

class ControlBridge:
    def __init__(self, ring_buffer) -> None: ...

    # -- written by the frame loop, read by the server ------------------
    def publish_telemetry(self, snapshot: dict) -> None: ...
    def publish_preview(self, jpeg: bytes | None) -> None: ...
    def publish_state(self, state: dict) -> None: ...

    # -- written by the server, drained by the frame loop ---------------
    def request_capabilities(self, changes: dict, by: str, confirmed: bool) -> str:
        """Queue a change. Returns a request id the caller can poll."""
    def request_trace(self, enabled: bool, path: str | None) -> str: ...
    def request_preview(self, enabled: bool, fps: float) -> None: ...
    def drain_requests(self) -> list[Request]:
        """Called once per frame by the loop.  Returns and clears the queue."""
    def complete(self, request_id: str, result: dict) -> None: ...

    # -- read by the server --------------------------------------------
    def telemetry(self) -> dict: ...
    def state(self) -> dict: ...
    def preview(self) -> bytes | None: ...
    def result(self, request_id: str) -> dict | None: ...
```

Every method takes a lock. The preview slot holds one frame and is
overwritten, never queued, so a slow browser cannot make the loop grow
memory.

## Step 2 — Security, implement all of it

**Bind.** `127.0.0.1` only. If a bind address is ever configurable, reject
anything that is not loopback with a clear error. Never `0.0.0.0`.

**Token.** Generate 32 bytes with `secrets.token_urlsafe` at startup. Write
it to `<support dir>/control-token` with mode `0600` (create the file with
`os.open(..., os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)`, do not create
then chmod). Print the full URL with the token once, to the terminal.

Every request must carry it, in the `X-HoloControl-Token` header or a `token`
query parameter. Compare with `secrets.compare_digest`. No token means 401,
for the page as well as the API. Do not leak whether a path exists before
checking the token.

**Origin and Host.** Reject any request whose `Origin` header is present and
is not the server's own origin: that is what stops a random web page from
driving the API through the user's browser. Reject any request whose `Host`
is not `127.0.0.1:<port>` or `localhost:<port>`, which blocks DNS rebinding.
Do not send `Access-Control-Allow-Origin` at all.

**Confirmation.** `POST /api/capabilities` enabling a capability in
`NEEDS_CONFIRMATION` must carry `"confirm": true`. Without it, 400 with the
reason. Disabling never requires it.

**Logging.** Every capability request, every preview toggle and every rejected
request is logged through T25 at INFO, and rejected ones at WARNING, with the
source `server`.

## Step 3 — Endpoints

```
GET  /                      the page (T28), token required
GET  /static/<file>         page assets, token required
GET  /api/state             capabilities, engage state, availability, versions
POST /api/capabilities      {"cursor_move": true, "confirm": true}
GET  /api/logs?since=<seq>  records from the ring buffer
GET  /api/metrics           the session metrics as JSON
POST /api/preview           {"enabled": true, "fps": 5}
POST /api/trace             {"enabled": true, "path": "..."}
GET  /events                Server-Sent Events: telemetry, throttled to 10/s
GET  /preview.mjpg          multipart JPEG stream, 404 unless preview is on
```

`POST /api/capabilities` returns the `ChangeReport` from T26 as JSON:
what was applied, what was rejected and why. The page shows both, so a switch
that refuses to move explains itself.

Since the change is applied on the frame-loop thread, the POST queues it and
then waits briefly (up to 500 ms) for the result before responding. If the
loop has not drained it in that time, return `202` with the request id and
let the page poll `/api/state`. Do not block the HTTP thread indefinitely:
if the frame loop has died, the server must still answer.

## Step 4 — Preview, fenced

Preview is off until enabled. While enabled:

- The frame loop downscales to `PREVIEW_WIDTH` (default 320) and JPEG-encodes
  at `PREVIEW_FPS` (default 5), then calls `publish_preview`. When preview is
  off it publishes `None` and does no encoding at all, so there is no cost.
- An idle timeout (`PREVIEW_IDLE_SECONDS`, default 120) turns it off when no
  client has read the stream, so a forgotten tab does not stream a face
  indefinitely.
- While preview is on, the terminal status line and the overlay both say so.
- The JPEG bytes exist only in memory and are never written to disk, and never
  reach the trace or the log. Add a test asserting that enabling preview does
  not change what `build_frame_record` produces.

## Step 5 — Wiring

```
--control-server            enable it (off by default; no flag, no open port)
--control-port N            default 8765; on conflict, try the next 10 and report
```

In the frame loop: `bridge.publish_telemetry(...)` once per frame, and
`for request in bridge.drain_requests(): apply(request)` once per frame,
applying capability changes through T26's `CapabilitySet.request` and
performing the consequences (releasing a held button when the button
capability is revoked).

On shutdown, stop the server first, then the outputs, so no request can
arrive mid-teardown.

## Step 6 — Tests

Create `tests/test_control_server.py`. Bind to port 0 and use the assigned
port so tests never collide.

1. `test_request_without_a_token_is_401` — for the page and for the API.
2. `test_wrong_token_is_401`
3. `test_valid_token_in_header_is_accepted`
4. `test_valid_token_in_query_is_accepted`
5. `test_foreign_origin_is_rejected`
6. `test_foreign_host_is_rejected` — DNS rebinding.
7. `test_no_cors_header_is_sent`
8. `test_server_refuses_a_non_loopback_bind`
9. `test_token_file_is_created_with_mode_600`
10. `test_enabling_mouse_buttons_without_confirm_is_400`
11. `test_disabling_never_needs_confirm`
12. `test_capability_change_is_applied_on_the_loop_thread` — the handler
    queues; the state does not change until `drain_requests` is called.
13. `test_post_returns_202_when_the_loop_never_drains` — and does not hang.
14. `test_preview_is_404_until_enabled`
15. `test_preview_publishes_nothing_when_disabled` — the loop does no encoding.
16. `test_preview_idle_timeout_disables_it`
17. `test_enabling_preview_does_not_change_the_trace_record`
18. `test_logs_endpoint_returns_only_records_after_since`
19. `test_sse_stream_sends_telemetry_events`
20. `test_bridge_is_thread_safe` — concurrent publish and read.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol --control-server --source frames --source-path <dir> --fake-output
```

Then, in another terminal, confirm the token requirement by hand:

```bash
curl -i http://127.0.0.1:8765/api/state          # expect 401
curl -i -H "X-HoloControl-Token: <token>" http://127.0.0.1:8765/api/state
```

Paste both.

## DONE WHEN

- [ ] Loopback bind, token on every route, Origin and Host checks, no CORS
- [ ] The token file is created with mode 600 at creation time
- [ ] The server thread never touches the OS output or the pipeline directly
- [ ] Preview is off by default, times out, and never reaches disk or trace
- [ ] Twenty tests pass, full suite passes
- [ ] No new dependency

## FORBIDDEN

- Do not bind anything but loopback.
- Do not apply a capability change on the HTTP thread.
- Do not add `flask`, `fastapi`, `aiohttp`, `websockets` or any web framework.
- Do not send permissive CORS headers.

## Commit

```bash
git add -A
git commit -m "feat: token-authenticated localhost control server

A standard-library HTTP server on loopback exposes the runtime state,
accepts capability changes, and streams telemetry over Server-Sent Events
and an optional camera preview over multipart JPEG. It is off unless asked
for, every route requires a per-run token stored with mode 600, and Origin
and Host checks stop a web page or a rebinding attack from driving it.

The server thread only writes intent: capability changes are queued and
applied by the frame loop, because posting a CGEvent from an HTTP thread
would race the pipeline that is holding the mouse button."
```
