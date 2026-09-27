# Control plane: localhost UI, runtime capabilities, logs

Design note for the next phase. Implemented by prompts T25 through T28.

## What the user asked for

A browser page on localhost that is the project's debug and settings surface:
turn face analysis on and off, turn hand and finger tracking on and off, see
and toggle what the system is currently allowed to do (mouse movement, click,
scroll), turn the camera preview on and off during debugging, and read the
logs. Everything that is a startup flag today should be a switch there.

## Why this is an architectural change, not a UI

Today every capability is decided once, at launch, by an argparse flag. That
model cannot express "turn face analysis on for the next ten minutes" or
"disable clicking while I test movement". Three things have to change under
the UI before the UI is worth building:

1. **Capabilities become runtime state**, held in one object, changeable at
   any time, with a safety policy attached to each change.
2. **Perception becomes pluggable**, so a face module can be started and
   stopped without touching the hand path.
3. **Logs become structured**, so a page can display them and a test can
   assert on them.

The UI is the last of the four, not the first.

## Security: this is the risky part

A localhost HTTP server that can enable mouse control and stream the camera is
a genuine attack surface. Any web page the user visits can issue requests to
`http://127.0.0.1:<port>` from the browser, and any process on the machine can
connect to the socket. Without protection, a page could silently turn on
click control and drive the user's mouse, or read their camera.

The design must therefore have all of the following, and none of them is
optional:

- **Loopback only.** Bind `127.0.0.1`, never `0.0.0.0`. Refuse to start if a
  non-loopback bind is requested.
- **A session token.** Generated per run, printed once in the terminal and
  written to a file readable only by the user (mode `0600`) under the
  application support directory. Every request and every WebSocket upgrade
  must carry it. No token, no answer, including for the static page.
- **Origin and Host checks.** Reject any request whose `Origin` is not the
  server's own, which stops a random web page from using the browser as a
  proxy. Reject DNS-rebinding by requiring `Host` to be `127.0.0.1:<port>`.
  Set `Access-Control-Allow-Origin` to nothing at all rather than `*`.
- **No preview by default.** The camera stream endpoint is off until it is
  explicitly enabled in the UI, and it turns itself off after an idle timeout
  so a forgotten tab does not stream the user's face indefinitely.
- **Dangerous toggles are one-way locked.** Enabling real click, or enabling
  face capture, requires the request to carry a confirmation field, and the
  event is logged at warning level. Turning things **off** never requires
  confirmation: reducing capability must always be the easy direction.
- **The kill path stays physical.** The web UI is a convenience. Ctrl-C in
  the terminal and the `q` key must keep working even if the server hangs or
  the browser is gone.

The server is off unless `--control-server` is passed. A user who never asks
for it has no open port.

## Capability model

One object, five capabilities, each with a state and a reason:

| Capability | Effect when on | Default |
|---|---|---|
| `hand_tracking` | run the hand landmarker | on |
| `face_tracking` | run the face landmarker | off |
| `cursor_move` | post real cursor movement | off |
| `mouse_buttons` | post real left and right button events | off |
| `scroll` | post real scroll events | off |

Rules that the router enforces, so the UI cannot create an unsafe state:

- `cursor_move`, `mouse_buttons` and `scroll` all require `hand_tracking`.
  Turning off hand tracking turns them off too, and says so.
- `mouse_buttons` going off while a button is held releases it first.
- There is no engage gate any more (removed 2026-09-27,
  `docs/analysis/INTERACTION_MODEL.md`): these capabilities are how real
  output is stopped while the program runs, and turning one off never needs
  confirmation.
- Every change is logged with who requested it (`ui`, `cli`, `gesture`,
  `safety`) and why.

## Endpoints

```
GET  /                     the single-page UI (token in the query on first load)
GET  /api/state            capabilities, interaction state, metrics, health
POST /api/capabilities     {"cursor_move": true, "confirm": "..."}  -> new state
GET  /api/logs?since=<seq> structured log records from the ring buffer
GET  /api/metrics          the T13 session metrics as JSON
POST /api/preview          {"enabled": true, "fps": 5}
WS   /ws/telemetry         one message per frame (throttled): state, fps, gesture, cursor
WS   /ws/preview           JPEG frames, only while preview is enabled
POST /api/trace            start or stop trace recording, returns the path
```

Telemetry is throttled to about 10 messages per second regardless of the
camera rate; the browser cannot keep up with 30 and does not need to.

## Preview stream

The preview is the only place where image data leaves the process, so it is
fenced:

- Off by default, explicit toggle, idle timeout.
- Downscaled (default 320 pixels wide) and JPEG-encoded at a low rate
  (default 5 fps). It is a debug aid, not a video feed.
- Never written to disk. The trace format stays numbers-only; the privacy
  guard in `trace.py` is unchanged and still rejects arrays.
- The HUD and the terminal both show when the preview is active, so it cannot
  stream unnoticed.

## Logging

Structured records, one JSON object per line, written to a rotating file
under the application support directory and mirrored into an in-memory ring
buffer that the UI reads.

```json
{"t": "2026-09-08T14:03:11.482", "level": "INFO", "src": "capability",
 "msg": "cursor_move enabled", "by": "ui", "seq": 1421}
```

Rules: no landmark coordinates and no image data at INFO or above, because
logs are the thing users paste into issues. Per-frame numeric detail belongs
in a trace, which is explicit and separate. A `--log-level DEBUG` run may
include landmark summaries, and the log header must say so.

## What the UI shows

Four panes, in the order a person debugging actually needs them:

1. **Status** — engaged or disengaged, which hand has control, frame rate,
   detection confidence, and the current capability switches as toggles.
2. **Live signals** — the numbers that explain gesture behaviour: pinch
   contact against its thresholds, pose scores, cursor movement state and
   suppression reason, button state. This is the OpenCV overlay, in a browser,
   readable without the camera window.
3. **Camera** — the preview, off by default, with the toggle and a visible
   indicator while it runs.
4. **Logs** — the tail, filterable by level and source, with a button to start
   and stop a trace recording.

No build step. One HTML file, one CSS file, one JS file, served by the same
server. A dependency-free page is easier to audit than a bundled one, and
this page can enable mouse control, so it should be auditable.

## Order of work

T25 logging, T26 capabilities, T27 server, T28 page. Face perception (T29)
lands after the server exists so its switch has somewhere to live.
