# Environment perception: people, animals, vehicles

Status: approved by the owner on 2026-12-22 (chat). Step 1 of 4; fire and
smoke, distance and obstacles, and a vehicle command layer follow as their own
designs.

## Intent

HoloControl should understand what the camera sees, not only the user's hands.
The same perception core is meant to be reused later on robots, drones and
land, sea and air vehicles.

## What the owner sees

With `--environment` (or the `environment` switch on the control page):

- every person, animal and vehicle in view has a box, a name and a track number;
- "person #1 entered" and "dog #2 left" appear in the log, in the overlay and
  on the control page, which also shows the current counts.

## Goals

- Works live and on a video file or image folder, headless included.
- Never slows or influences hand control.
- The tracking logic is pure and can be reused outside the desktop app.

## Non-goals

- **Who** a person is. Identity from a face is biometric data and needs its own
  decision by the owner. This feature says "a person", nothing more.
- Fire, distance, obstacles and vehicle commands.
- Any safety or alarm claim.
- Writing environment data to the `--trace` file.

## Constraints

- No new dependency. The pinned `mediapipe==0.10.21` contains an object
  detector, and its EfficientDet-Lite0 model covers these classes.
- The model is hash-pinned in `vision/model_store.py` like the others.
- Off by default, and needs confirmation to enable, because it reports on
  people other than the user.
- Images are never stored. Log lines carry only the name, number and duration.
  They do reach disk when the user passes `--log-file`.
- Every surface shows it while it runs: overlay, HUD, status line, web page.
- `Session` never receives environment data, and `gestures/`, `cursor/` and
  `platform/` cannot import it. A test enforces this.

## Approaches

1. **MediaPipe detector on its own thread (chosen).** Already installed, with
   an official model. On four cloud CPU cores one detection takes about 37 ms,
   longer than a 33 ms camera frame, so it must not run inside the frame loop.
2. **RF-DETR or another larger model.** More accurate, but needs PyTorch or
   ONNX Runtime. It becomes relevant for the fire step, which needs a trained
   model anyway. The detector sits behind a small protocol so it can be swapped.
3. **Ultralytics YOLO.** Rejected: AGPL-3.0.

## Behaviour

- **Detector thread:** takes the newest frame only when it is idle and the
  interval has passed. Nothing queues. A file source runs detection inline
  instead, so a recorded clip always gives the same result, except when real
  mouse output is on, where nothing may block the loop.
- **Tracking:** boxes are matched to tracks by overlap, within a group (person,
  animal, vehicle). The name shown is the one with the most accumulated score,
  so a dog read as "cat" for one frame stays a dog.
- **Two score levels:** a high score starts a track, a lower one keeps it.
- **Entered:** reported after several detections over a minimum time.
  **Left:** reported after the object has been missing for longer than a
  dropout.
- **Failure:** if the model cannot load or crashes, the switch turns itself
  off, the reason is logged, and hand control continues.
- **Turning it off** never blocks the frame loop, and clears the display.

## Left to the builder

Thresholds are provisional: two sample photos are not a measurement. They live
in `config.py` and say so.

## Watched places (2026-12-23)

`--environment --zones FILE` watches places in the picture: a door, a sofa, a drive. The
file (`examples/zones.toml`) gives each a name, its corners as shares of the picture *as the
preview shows it*, who counts there (people, animals, vehicles) and, if wanted, after how
long to say that somebody is still there. The log, the preview and the control page then
say "front door: person #1 came in" and "went out after 12 s".

- `zones.py` is pure and takes only what the tracker found, so the rules above hold: never
  who, no picture stored, not in the trace, nothing that drives input can import it.
- It tells the owner, here. It calls nobody and is no burglar alarm: the detector overlooks
  things, and the page therefore says "empty, as far as the camera sees".
- Where somebody stands (the middle of the box's lower edge) has to be inside, because a
  person before a door covers it in the picture without being at it. `at = "middle"` is for
  what is not on the ground. If the feet are hidden behind furniture, the lower edge is that
  of the visible part: draw the place accordingly.
- Three looks inside before somebody counts, one second outside before they have left.
  Both are guesses until tried.
