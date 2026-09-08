# TASK T29 — Face perception as an optional, off-by-default modality

## Goal

Add face landmark and expression detection as a second perception modality
that can be switched on and off at runtime, runs at a lower rate than hand
tracking, and is off unless the user asks for it.

Depends on T26 (the capability set) and T27 (so the switch has a home).

## The privacy position, decide it before writing code

Hand data is anonymous geometry. Face data is not: 478 landmarks and 52
expression coefficients describe a specific person's face and their emotional
state. This project's privacy claims are its foundation, so face tracking has
stricter rules than anything else in the codebase, and they are enforced in
code rather than promised in a README:

1. **Off by default.** It is already in `NEEDS_CONFIRMATION` from T26.
2. **Numbers only, never an image.** Same rule as hands, same guard.
3. **Not persisted.** Face values may appear in a trace only when the user
   explicitly enables face tracing with a separate flag; the default trace
   omits them even while face tracking is running.
4. **Visible whenever active.** The overlay, the HUD, the terminal status
   line and the web page each show that the face model is running. There must
   be no state in which a face is being analysed without the user seeing it.
5. **Never drives input.** Face signals inform, they do not click. Enforce it
   structurally: the face reading is not passed to `Session`'s gesture or
   cursor path at all.

Write these five rules as the module docstring, so the next person to touch
the file sees the contract before the code.

## Step 1 — The perception seam

Create `src/holocontrol/vision/perception.py`:

```python
"""Perception modalities behind one protocol.

Hands are required; face is optional and off by default.  Keeping them
behind a protocol means a modality can be started and stopped at runtime
without the frame loop knowing what it is running, and means a modality can
be replaced by a fake in tests.
"""

class Perception(Protocol):
    name: str

    def process(self, frame_bgr, t_ms: int) -> object | None:
        """Run inference, or return None when this frame is skipped."""

    def close(self) -> None: ...
```

Adapt the existing `HandTracker` to it without changing its behaviour.

## Step 2 — The face model

Extend `src/holocontrol/vision/model_store.py` to handle more than one model.
It currently hard-codes the hand model's URL, size and SHA256. Refactor to a
small table:

```python
@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
```

The hand model's existing pin must not change; add the face one:

```
url: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

**You do not know its SHA256 and must not invent one.** Download it once,
compute the digest and the byte size, and write both into the table with a
comment recording the date and how you obtained them:

```bash
curl -sL -o /tmp/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
shasum -a 256 /tmp/face_landmarker.task
wc -c /tmp/face_landmarker.task
```

Paste both values in your report. The verification logic itself is unchanged:
the download is checked against the pin before being placed in the cache, and
a cached copy is re-verified on every run.

## Step 3 — The face tracker

Create `src/holocontrol/vision/face_tracker.py`, modelled on
`hand_tracker.py`: lazy MediaPipe import, VIDEO running mode, one face.

```python
options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    min_face_detection_confidence=...,
    min_face_presence_confidence=...,
    min_tracking_confidence=...,
)
```

First confirm that `FaceLandmarker` exists in the pinned `mediapipe==0.10.21`
and that both output options are accepted. If either is missing, **stop and
report it** rather than upgrading the pin: the pin exists because later
wheels carry telemetry, and changing it is a decision with a security review
attached, not a workaround.

Output type, numbers only:

```python
@dataclass(frozen=True)
class FaceReading:
    present: bool
    blendshapes: dict[str, float]      # 52 named coefficients, 0..1
    head_yaw: float                    # degrees, from the transformation matrix
    head_pitch: float
    head_roll: float
    eye_openness_left: float           # derived, convenience
    eye_openness_right: float
    detection_score: float
    stale_frames: int                  # frames since the last real inference
```

Do not store the 478 landmarks on the reading. Nothing downstream needs
per-vertex face geometry, and not keeping it is the cheapest way to keep the
privacy promise. Say so in a comment.

Derive the head angles from the facial transformation matrix and state the
convention (which sign is looking left, which is looking up) in the
docstring, because every consumer will get it wrong otherwise.

## Step 4 — Run it at a lower rate

Face expressions change over hundreds of milliseconds; hand contact changes
over tens. Running the face model on every frame would roughly halve the
frame rate for no benefit, because the face pipeline is three stages against
the hand model's one.

```python
# Face inference runs on every Nth frame.  Expressions change far more
# slowly than hand contact, and the face pipeline is heavier, so matching
# the camera rate would cost frame rate on the path that actually needs it.
# 6 gives about 5 Hz at 30 fps, which is well above the rate at which an
# expression changes.
FACE_DETECT_EVERY_N_FRAMES: int = 6
```

On skipped frames the tracker returns the previous reading with
`stale_frames` incremented, so a consumer can tell fresh data from held data.
Add a maximum staleness after which `present` goes false, so a face that left
the frame does not linger.

Measure the real cost and report it: frame rate with hands only, and with
hands plus face at N=6 and at N=1.

## Step 5 — Wiring

- `Session` gains an optional face input: `step(..., face: FaceReading | None = None)`.
  It stores it on `SessionFrame` and **does nothing else with it**. No gesture,
  cursor or button code may read it. Add a test asserting that a `Session`
  given a face reading produces byte-identical decisions to one given `None`.
- The frame loop constructs the face tracker only when the `face_tracking`
  capability is on, and closes it when the capability is revoked. Turning it
  on mid-session loads the model then, which may take a moment; log it and
  show it in the UI rather than blocking silently.
- Trace: face values are written only under `--trace-face`, which requires
  `--trace`. The default trace omits them even while face tracking runs.
  Test both.
- Overlay, HUD, terminal line and web page: show `FACE: ON` whenever the
  model is loaded.

## Step 6 — Tests

Create `tests/test_face_perception.py`. None of them may need a camera or the
real model; use a fake tracker.

1. `test_face_capability_is_off_by_default`
2. `test_enabling_face_requires_confirmation`
3. `test_session_decisions_are_identical_with_and_without_a_face_reading` —
   the structural guarantee that face never drives input.
4. `test_face_reading_holds_no_landmarks` — assert the dataclass has no field
   containing 478 of anything.
5. `test_stale_frames_increments_on_skipped_frames`
6. `test_present_goes_false_after_max_staleness`
7. `test_default_trace_omits_face_fields`
8. `test_trace_face_flag_includes_them`
9. `test_trace_face_requires_trace`
10. `test_model_spec_table_keeps_the_hand_pin_unchanged` — assert the existing
    hand SHA256 constant is still exactly the previous value.
11. `test_model_verification_rejects_a_wrong_digest` — for both models.
12. `test_revoking_the_capability_closes_the_tracker`

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
grep -rn "478\|landmark" src/holocontrol/vision/face_tracker.py
```

## DONE WHEN

- [ ] Face tracking is off by default, needs confirmation, and is visible
      everywhere when on
- [ ] The model is hash-pinned with a digest you actually computed
- [ ] The reading carries no face landmarks, only derived numbers
- [ ] Face data never reaches the gesture, cursor or button path, proven by a test
- [ ] The default trace omits face values
- [ ] Twelve tests pass, full suite passes
- [ ] You reported the measured frame-rate cost

## FORBIDDEN

- Do not change the `mediapipe==0.10.21` pin.
- Do not invent a SHA256.
- Do not store or log face landmarks.
- Do not let any face value influence an OS event.

## Commit

```bash
git add -A
git commit -m "feat: optional face perception, off by default

A second perception modality behind the same protocol as hands, gated by the
face_tracking capability which requires explicit confirmation to enable. It
runs at roughly 5 Hz rather than the camera rate, because expressions change
far more slowly than hand contact and the face pipeline is heavier.

The privacy rules are structural rather than promised: the reading carries
derived numbers and no face landmarks, face values never reach the gesture,
cursor or button path, the default trace omits them, and every surface shows
when the model is running."
```

## User checklist (kamera testi — bu adımı sen yap)

1. Yüz takibi kapalıyken normal kullanım: kare hızı düştü mü? Düşmemeli.
2. Web arayüzünden yüz takibini aç. Onay istiyor mu?
3. Açıkken kare hızı ne oldu? El takibi hâlâ akıcı mı?
4. Overlay, HUD ve terminal: üçü de yüz takibinin açık olduğunu gösteriyor mu?
5. Kapat ve tekrar aç: model yeniden yükleniyor mu, takılma oluyor mu?
6. `--trace` ile kayıt al, dosyada yüz verisi var mı? Olmamalı.
   `--trace-face` ile tekrar al, şimdi var mı?
