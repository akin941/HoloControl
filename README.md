# HoloControl

Camera-based hand-gesture control for macOS (Apple Silicon) that turns a
pinch into a real macOS left click, drag, and double-click — no mouse,
no trackpad, no keyboard.  Today: virtual cursor in the debug window plus
opt-in real macOS cursor control.  Runs on macOS 13+ on Apple Silicon.

## Requirements

- Apple Silicon Mac (arm64), macOS 13+
- [uv](https://docs.astral.sh/uv/) (manages Python 3.12 and the lock file)
- A working webcam (built-in MacBook camera is fine)

Python 3.12 is pinned deliberately (`requires-python = ">=3.12,<3.13"`)
because MediaPipe does not yet publish wheels for newer CPython versions.

## Setup

```bash
uv sync --extra dev     # creates .venv from uv.lock, installs exact locked versions
uv run holocontrol --check   # permissions, models, camera, light: what is missing?
uv run pytest           # run unit tests (no camera needed)
```

Dependency integrity: all runtime dependencies are resolved once into
`uv.lock` with hashes; installs reproduce that file exactly.

## Daily use

### First time (once)

1. **Camera permission.** The first run asks for camera access for the app you
   launched from (Terminal, iTerm, VS Code, ...), not for Python. If it
   failed with `could not open camera device 0`, enable that app under
   **System Settings → Privacy & Security → Camera** and run again.
2. **Calibrate** with the camera you will actually use, in your usual light.
   One session covers the index (left click), middle (right click) and ring
   (scroll) fingers plus the four poses:
   ```bash
   uv run holocontrol --pinch-calibrate --calibrate-all --save-profile pinch_profile_v2.json
   ```
   Older profiles (e.g. `pinch_profile_mp01021.json`) only contain the index
   finger, so right click and scroll refuse to run with them.

### Every time

Start in **virtual mode** (a cursor inside the preview window only; your real
mouse is never touched), check that it feels right, then switch to real output:

```bash
uv run holocontrol --cursor-debug --pinch-profile pinch_profile_v2.json
uv run holocontrol --cursor-debug --real-cursor --real-left-button --pinch-profile pinch_profile_v2.json
```

There is no activation step: with real output on, a visible hand controls
the pointer at once (the banner reads `REAL MOUSE TRACKING`).

| Gesture | What it does |
|---|---|
| Move an open (non-fist) hand | Move the cursor |
| Thumb + index touch | Left button DOWN; open = UP. So touch-and-open is a click |
| The same twice, quickly | Double-click (two ordinary click cycles; macOS pairs them) |
| Thumb + index held, move the hand | Drag |
| Fist | **Clutch**: the cursor stops at once and stays put while you move the fist anywhere; open the hand to continue from there. It means nothing else, however long you hold it |
| Thumb + middle | Right click (`--real-right-button`) |
| Thumb + ring held, move up/down | Scroll (`--real-scroll`) |
| `q` / `Esc` in the window, or Ctrl-C | Quit (any held button is released first) |

To stop real output without quitting, take your hand out of view: the cursor
stops at once and a held button is released within 0.15 s. With
`--control-server` you can also switch off `cursor_move` / `mouse_buttons`
on its page.

### Measure how well it works for you (gesture bench)

About 4.5 minutes. The preview window tells you what to do (rest, click,
double click, drag, clutch, hold), nothing reaches your real mouse, and every
frame is labelled so the result can be scored and tuned offline:

```bash
uv run holocontrol --gesture-bench --cursor-debug --real-cursor-dry-run --real-left-button --pinch-profile pinch_profile_v3.json --trace ~/holo_bench.jsonl
uv run holocontrol-bench-eval ~/holo_bench.jsonl
```

### If a pose is misread

Recalibrate the poses and record their landmarks (numbers only, never images)
so the classifier can be evaluated on your real hand:

```bash
uv run holocontrol --pose-calibrate --pinch-profile pinch_profile_v2.json --save-profile pinch_profile_v3.json --trace ~/holo_pose.jsonl
uv run holocontrol-pose-eval ~/holo_pose.jsonl
```

### If a drag drops or a click is missed

The `--cursor-debug` overlay shows the reason live:

- **`PINCH ST`**: the pinch state. `(3D)` means the tilt-proof 3D check is what
  keeps the pinch held right now. `BRIDGING` means the camera briefly lost
  your hand and the drag is being held for it (up to 0.15 s).
- **`PINCH END`**: how the last pinch ended. `opened` is normal. `fist` means
  you closed your hand. `interrupted` means it ended without your fingers
  opening, which is what a dropped drag is.

The same counts are printed in the session summary when you quit. If
`interrupted` keeps going up, record a trace and send it for analysis:

```bash
uv run holocontrol --cursor-debug --pinch-profile pinch_profile_v2.json --trace ~/holo_drag.jsonl
uv run holocontrol-replay ~/holo_drag.jsonl
```

**Retest checklist for drags** (virtual mode is enough):

1. Pinch and drag slowly left and right for ~5 s: `PINCH ST` stays `HOLD`.
2. The same while tilting the hand forward and back: stays `HOLD`, and may
   show `(3D)`.
3. Drag quickly across the camera's view: at most brief `BRIDGING`, no
   `interrupted`.
4. Open your fingers: the pinch ends within about 0.2 s, reason `opened`.
5. Pinch, then close the hand into a fist: the pinch ends, reason `fist`.

## Run

Three modes, in increasing order of how much they touch the real Mac.

```bash
# 1) SAFE VIRTUAL (default — zero OS input):
uv run holocontrol --cursor-debug \
  --pinch-profile pinch_profile_mp01021.json

# 2) REAL MOVEMENT ONLY (moves the real macOS cursor, nothing else):
uv run holocontrol --cursor-debug \
  --real-cursor \
  --pinch-profile pinch_profile_mp01021.json

# 3) REAL MOVEMENT + LEFT BUTTON (native click, hold, drag, double-click):
uv run holocontrol --cursor-debug \
  --real-cursor \
  --real-left-button \
  --pinch-profile pinch_profile_mp01021.json

# 4) + RIGHT BUTTON (T19, thumb-to-middle pinch; needs a profile with
#    middle-pinch calibration -- see --pinch-calibrate below):
uv run holocontrol --cursor-debug \
  --real-cursor \
  --real-left-button \
  --real-right-button \
  --pinch-profile pinch_profile_mp01021.json

# 5) + SCROLL (T20, thumb-to-ring pinch drives hand-movement scroll; needs a
#    profile with ring-pinch calibration -- see --pinch-calibrate below):
uv run holocontrol --cursor-debug \
  --real-cursor \
  --real-left-button \
  --real-right-button \
  --real-scroll \
  --pinch-profile pinch_profile_mp01021.json
```

`--real-cursor-dry-run` runs the full pipeline but posts no CGEvent (good
for validating the mapping before the real cursor is on the line).
`--real-left-click` is kept as an alias for `--real-left-button`.  All four
button/scroll/movement flags require `--real-cursor` (or the dry-run) and
are rejected otherwise; `--real-right-button` and `--real-scroll` are
additionally rejected unless the loaded profile has the matching finger's
calibration (T19/T20), since a wrongly tuned trigger would fire at random.
`--pinch-calibrate` now always collects the middle- and ring-finger stages
in the same session as the index ones (so the user never holds their hand
open three times); the middle/ring thresholds are simply absent from the
saved profile when their stages are not separable, and the matching feature
then refuses to run.  Quit with `q` or `Esc` in the debug window or with
Ctrl-C; any held button is released first, so nothing is left stuck.

### Headless mode and the status HUD (T21)

```bash
# No preview window; an always-on-top HUD shows the control state instead:
uv run holocontrol --headless \
  --real-cursor \
  --real-left-button \
  --pinch-profile pinch_profile_mp01021.json
```

`--headless` runs with no OpenCV window (and never imports the debug-view
module that draws one); `--cursor-debug` / `--gesture-debug` exist only to
draw in that window, so they are rejected together with `--headless`.
Quitting has no `q`/`Esc` to press, so both Ctrl-C (SIGINT) and `kill`
(SIGTERM, the default a process supervisor sends) now exit through the same
safety teardown that releases any held button — a signal handler only sets
a flag; the actual release always happens on the main thread. The terminal
prints a status line that rewrites in place (suppressed entirely when
stdout is not a TTY, so a log file never fills with control characters).

The HUD (`--hud` / `--no-hud`, default: on in `--headless` with real output)
is a small always-on-top AppKit panel showing the same control state as the
debug window's banner. It is borderless, never takes keyboard focus, never
intercepts a click (`ignoresMouseEvents` is always true), and follows the
user across Spaces. **It is windowing only** — it posts no events and needs
no permission, unlike the button/scroll backends.

### Face perception and context signals (T29 / T30)

```bash
# Face perception starts with the model already confirmed on (this flag IS
# that confirmation, same as --real-left-button confirms mouse_buttons):
uv run holocontrol --cursor-debug --face-tracking

# Or toggle it at runtime from the web control panel (needs a confirm click,
# same as mouse_buttons/scroll); it can also be started/stopped this way
# without restarting the process.
```

Face data gets **stricter rules than hand data**, enforced in code:

- **Off by default**, and enabling it needs explicit confirmation
  (`Capability.FACE_TRACKING`), same mechanism as `mouse_buttons`/`scroll`.
- **Numbers only.** The reading carries 52 named expression coefficients,
  head yaw/pitch/roll, and derived eye-openness — never the 478 face
  landmarks, never an image. Nothing here can be replayed into a face.
- **Not persisted by default.** `--trace` never includes face values; only
  `--trace-face` (which requires `--trace`) adds them.
- **Visible whenever active.** The overlay, the HUD, the terminal status
  line, and the web page's Capabilities/Context panels all show `FACE: ON`
  the moment the model is running — there is no state where a face is being
  analysed without a visible indicator.
- **Never drives input, structurally.** `Session` stores the reading on
  `SessionFrame.face` for display and reads it nowhere else; a test asserts
  a session's decisions are byte-identical with or without a face reading.
  The advisory signals built on top of it (attention/fatigue/expression,
  `holocontrol/context.py`) are equally inert: `gestures/`, `cursor/` and
  `platform/` cannot import that module, enforced by a test.

Measured cost of running the face model alongside hands (float16
`face_landmarker`, this machine): hands alone ~47 fps; hands + face at the
default 1-in-6 frame rate ~45 fps (≈5% slower); hands + face on every frame
~35 fps (≈25% slower) — which is exactly why the default only samples the
face model at roughly 5 Hz.

The web page's **Context** panel shows attention (`PRESENT`/`AWAY`/
`UNKNOWN` — absence of a face is `UNKNOWN`, never treated as "away"),
fatigue (`LOW`/`ELEVATED`, a coarse blink-rate heuristic — **not** a medical
or drowsiness signal), and expression, each with an explicit confidence
that stays low until its rolling window has filled. It greys out and reads
"face tracking off" rather than disappearing, so the feature stays
discoverable.

### Two hands: take, carry, stretch and throw windows

```bash
uv run holocontrol --cursor-debug --two-hands            # virtual windows, nothing else is touched
```

Your right hand moves the cursor as always. The left one takes hold:

| | |
|---|---|
| point at a window, **pinch left** | you hold it |
| move the right hand | it comes along, from anywhere on it |
| fist with the right hand | it waits while you bring the hand back |
| **pinch right too** | both hands hold it: move both to carry it, pull apart to enlarge, push together to shrink |
| open the left hand | it stays there |
| **swing** the right hand left or right and open the left one meanwhile | it flies there and fills that half |
| the same upwards / downwards | it fills the whole screen / goes back to where it was |

With only one hand in view nothing changes. While both are, a click comes up to 0.1 s
later, so that pinching both at once never clicks. If a hand goes out of view, the window
is let go.

### The holographic desktop

```bash
uv run holocontrol --holo                                # add --environment --spatial for the radar
```

Panels of light in a dark room, for the same gestures: take one with a pinch of the left
hand, carry, stretch or throw it. Pinch with the right hand to press: the clock is a
stopwatch, the model changes its shape. Throw the model sideways and it spins; hold it with
both hands and turn them like a wheel. Thrown down, a panel goes back to its place, and once
more, to the shelf. Your own notes (`.txt`, `.md`) and pictures (`.jpg`, `.png`) go into one
folder, `--desk FOLDER`; they are only read. Press a note or picture to turn to the next,
its left third to go back. With `--face-tracking` the screen becomes a window: move your
head, and what lies behind moves along. Keys: `c` camera picture behind it, `f` full screen, `q` quit. It is
drawn by HoloControl alone and touches neither your mouse nor your windows.

### Two hands with real windows

Once you like how it feels:

```bash
uv sync --extra dev                                      # once: a new macOS library
uv run holocontrol --cursor-debug --real-cursor --real-left-button --two-hands --real-windows --pinch-profile YOUR_PROFILE.json
```

It needs the same Accessibility permission as clicking. It asks macOS which window is
under the cursor, for its place and size, and how large the displays are; no title and no
content. Full-screen
windows cannot be moved, and part of a window always stays on the screen. This has been
tested against a stand-in for macOS, not yet on a Mac.

### Environment perception (people, animals, vehicles)

```bash
uv run holocontrol --cursor-debug --environment
# or on a recording, with no camera:
uv run holocontrol --environment --headless --source video --source-path clip.mp4
```

Every person, animal and vehicle gets a box, a name and a number, and the log,
the overlay and the control page report "dog #2 entered" and "dog #2 left after
12 s". It can also be switched on and off on the control page.

- **It says "a person", never who.** No face or appearance data is computed.
- **Off by default** and needs confirmation. `ENV: ON` shows while it runs.
- **Images stay in memory.** Events are log lines, so they reach disk only if
  you pass `--log-file`. The `--trace` file never contains environment data.
- **It cannot affect the mouse**, and it runs on its own thread at up to 5
  detections per second so it does not slow hand tracking. On four cloud CPU
  cores hand latency stayed at 24.5 ms, apart from one pause of about two
  frames when it is switched on. Neither has been measured on a Mac.
- **It is not an alarm.** It misses things and misnames things. The score
  thresholds come from two sample photos and still need real footage.

Recognized: person; bird, cat, dog, horse, sheep, cow, elephant, bear, zebra,
giraffe; bicycle, car, motorcycle, airplane, bus, train, truck, boat.

**Camera checklist:**

1. Run the first command. Your own box appears as `person #1`.
2. Move the cursor and pinch: it feels the same as without `--environment`.
3. Leave the view for 3 seconds: `person #1 left` appears.
4. Have a second person walk in: they get their own number, and yours stays.

### Distance and obstacles

```bash
uv sync --extra dev --extra spatial                 # once; needs macOS 14 or newer
uv run holocontrol --distance-calibrate             # once per camera, about a minute
uv run holocontrol --cursor-debug --environment --spatial
```

The overlay and the control page show the nearest obstacle in each direction a
sensor covers (`ahead ~1.1 m  NEAR`), and metres on every detected person,
animal and vehicle. With one camera that is only what is in front of it.

- **`unknown` is not `clear`.** It means the direction was not fully seen. One
  camera sees only `ahead` in full; to its sides it reports obstacles, but never
  `clear`.
- **A camera's metres are approximate.** On indoor photos with sensor ground
  truth it reported 105 of 111 obstacles nearer than 1.5 m, and warned in 34 of
  127 directions that had none. The distance was typically off by 14 %, and by
  about half in one case out of ten.
- **Low things disappear under the camera.** A level camera 1 m up cannot see a
  0.3 m tall object nearer than about 1.5 m, so the warning ends when it gets
  closer. The control page states the distance for each camera.
- **Never let it be the only thing that stops a vehicle.**
- Without calibration no distance is shown: raw values are about 1.6 times too
  far. The outdoor case has not been measured.
- Off by default, no image stored, cannot affect the mouse. The first use
  downloads a 99 MB model.

#### More cameras, lidar, distance sensors

List them in a rig file with their position and direction, and pass it with
`--rig`. `examples/rig_camera_and_lidar.toml` explains every setting and plays a
recorded lidar, so it can be tried without owning one:

```bash
uv run holocontrol --cursor-debug --spatial --rig examples/rig_camera_and_lidar.toml
```

Calibrate each extra camera by name: `--distance-calibrate rear --rig my_rig.toml`.
A calibration belongs to the camera number it was made on.
A real lidar or distance sensor needs a small adapter class; the interface is at
the top of `src/holocontrol/spatial/sensors.py`. Nothing else changes.

**Camera checklist:**

1. Calibrate. The last line should say the two distances agree within 25 %.
2. Stand 1 m, then 2 m away (tape measure): compare with the number on your box.
3. Hold a large object close to the camera: `ahead` turns `NEAR`.
4. Move the cursor and pinch: it feels the same as without `--spatial`.

### Fire watch

> **Never a replacement for a smoke detector.** It misses fires, above all small
> or hidden ones, and can mistake lamps and sunsets for flames.

```bash
uv run holocontrol --cursor-debug --fire-watch
```

It looks once per second and says `POSSIBLE FIRE` or `POSSIBLE SMOKE` when most
looks over about five seconds agree. The warning ends after ten seconds without a
sign. It calls nobody and makes no sound.

**Check on your camera:**

1. Let it run for ten minutes in normal light, then with lamps on: no warning.
2. Show it a video of a fire on a phone or tablet, large in the picture: a
   warning within about ten seconds. No real flame is needed.
3. Take the video away: the warning ends after about ten seconds.
4. Move the cursor and pinch: it feels the same as without `--fire-watch`.

### Vehicle simulator

```bash
uv run holocontrol-sim examples/sim/room.toml                    # a rover, a room, someone walking
uv run holocontrol-sim examples/sim/room.toml --vehicle drone
uv run holocontrol-sim examples/sim/harbour.toml                 # a boat, which brakes slowly
uv run holocontrol-sim examples/sim/commands.toml                # told to drive into a wall
uv run holocontrol-sim examples/sim/room.toml --drift 0.05       # wheels that slip: it finds its position
uv run holocontrol-sim examples/sim/room.toml --drift 0.05 --no-localize   # and what happens without
uv run holocontrol-sim examples/sim/open_water.toml              # nothing to recognize: satellites, with a gap
```

Green is space seen to be free, red is a remembered obstacle, grey is unknown,
white outlines are the real world, blue is the planned way, pink circles are people
and the distance kept from them. Space is the
emergency stop, `q` quits, `--headless` prints only the report.

The simulated sensors feed the code a real vehicle would use. It lets the
vehicle move only where it can still stop within space it has seen to be free,
and stops it when sensors, position or commands fall silent. The files in
`examples/sim/` explain every setting, including a sensor that fails on the way
(`silent_from`).

**No real vehicle is connected, and simulation does not prove that one would be
safe.** Cameras alone are not enough yet; plan for a lidar, plus distance sensors
for what a lidar misses (glass, low things).

## Permissions

- **Camera** is requested on the first run ("`python would like to access the
  camera`"). Grant once in **System Settings → Privacy & Security → Camera**.
- **Accessibility** is only needed for *real* mouse-button events.
  `CGWarpMouseCursorPosition` (movement only) works without it.  When a
  click cannot be posted, movement continues and button output is disabled
  with a clear message.  Grant Accessibility to the *terminal or IDE that
  launches Python* (iTerm2, Terminal, VS Code, …) — not to `python` itself
  — in **System Settings → Privacy & Security → Accessibility**.

## Safety model

- **In-memory processing only.** Camera frames are never written to disk,
  encoded into logs, or sent anywhere by HoloControl code. Face data (T29)
  is held to a stricter version of this same rule -- see above.
- **No first-party runtime network** except the one-time, hash-pinned model
  downloads (hand_landmarker, face_landmarker, object_detector, depth_indoor); each entry's
  SHA256 and size are pinned in `vision/model_store.py` and the cached file
  is re-verified on every run.
- **OS input is opt-in and minimal.** Phases 1–3 import no Quartz or
  Accessibility APIs.  Phase 4 adds a single, opt-in path
  (`pyobjc-framework-quartz==11.1`) that posts only cursor-warp, left mouse
  down/up, `kCGEventLeftMouseDragged`, (T19) right mouse down/up, and (T20)
  a line-unit scroll-wheel event; there is no right-drag, keyboard, global
  hook, or `pyautogui`.  `pyobjc-framework-cocoa==12.2.2` (T21, already a
  transitive dependency of the Quartz package, now also declared directly)
  is a **windowing** framework only, used by the status HUD
  (`platform/macos_hud.py`) to draw a panel — it widens no input surface
  and needs no new permission.  Scroll has no "held" OS state (a scroll post
  is fire-and-forget), so instead it is bounded per frame -- capped
  independently in both the pure controller and the backend -- and requires
  its own calibration to run at all.
- **Neither button is ever left stuck.** Every hand-loss, ownership-switch,
  mapping-error, output-disable, backend-failure, and shutdown path forces a
  best-effort UP on both the left and right button before teardown.
- **Real output starts UNARMED** and baselines to the current real cursor
  position before the first event is posted, so launch never moves the
  pointer.

Full audit (telemetry, dependency verification, etc.) lives in
`docs/reports/PHASE_2_6_REPORT.md`.

## Documentation

| Document | Purpose |
|---|---|
| `CLAUDE.md` | Project guide for engineers (architecture summary, invariants, conventions) |
| `docs/ARCHITECTURE.md` | End-to-end pipeline and module responsibilities |
| `docs/ROADMAP.md` | What is next and why |
| `docs/analysis/INTERACTION_MODEL.md` | The interaction model (move / pinch = button / fist = clutch), its latencies and the double-click root cause |
| `docs/analysis/DOUBLE_CLICK.md` | The original double-click analysis (resolved; see INTERACTION_MODEL.md) |
| `docs/reports/` | Historical engineering reports (one per phase) |

## License / attribution

The third-party repository [`gokulmc/tactyle-touch`](https://github.com/tactyle)
(Apache License 2.0) was reviewed **strictly as an architectural reference**
during design and lives read-only under `reference/tactyle-touch/`.  It is
gitignored, is never executed or built, and no source code was copied from
it.  HoloControl is an independent implementation; only high-level
architectural ideas (latest-frame capture, pure gesture state machine,
isolated event-injection backend) were used as inspiration.
