# Phase 2.6 — MediaPipe Telemetry Security Remediation

Status: **COMPLETE** — decision A taken. Analysis → user decision (`A) switch to
mediapipe 0.10.21`) → isolated dependency change applied, verified telemetry-free.
Repo diff is the single dependency change described in §6/§14. No Phase 3 work started.

---

## 1. Exact source of the Clearcut log

Reproduced verbatim with the current wheel (headless HandLandmarker, VIDEO mode, real model,
~90–100 s session + teardown, stderr captured):

```
E0000 00:00:1787818394.154244 ... portable_clearcut_uploader.cc:90] Failed to send to clearcut:
FAILED_PRECONDITION: Not valid for uploading until: 2026-08-27T11:27:43.824062+03:00
=== Source Location Trace: ===
wireless/android/play/playlog/cplusplus/portable_clearcut_uploader.cc:180
```

The 90 s – 100 s teardown reproductions (2 of 4 runs) confirmed the flush fires at/near
landmarker close + process shutdown; a short (5 s) run did not. Source: Google's **playlog /
Clearcut** metric-upload library embedded inside the MediaPipe bundle — **not** HoloControl
code (a repository-wide grep for `clearcut|playlog|play.googleapis.com|telemetry|uploader`
in `src/` returns nothing).

## 2. Telemetry code inside the mediapipe 0.10.35 wheel — YES

`~/.venv/.../mediapipe/tasks/c/libmediapipe.dylib` (50.7 MB) contains, verified statically:

- Source-file strings embedded verbatim: `portable_clearcut_uploader.cc`,
  `clearcut_logger.cc`, `clearcut_logging_client.cc`, `clearcut_factory`, `clearcut_version`,
  and `mediapipe/tasks/cc/core/logging/google_internal/{clearcut_factory/logging_factory,
  clearcut_logging_client}.cc`.
- The upload endpoint hardcoded: `https://play.googleapis.com/log`.
- The exact error string: `Not valid for uploading until: `.
- Exported native symbols:
  `mediapipe::tasks::core::logging::google_internal::ClearcutLoggingClient`
  (`Create/Init/LogEvent/FlushLoop`), plus the playlog stack
  `wireless_android_play_playlog::{ClearcutLogger,ClementsLogLogRequest,portable uploader}`.
- Full playlog protobuf surface (`LogRequest`, `LogEvent`, `ClientInfo`, `LoggerId`, ...).

**Disabled dynamically?** No runtime opt-out exists. MediaPipe's team states (public issue
google-ai-edge/mediapipe#6291) that telemetry ships in the Google-built PyPI wheels by
design, that there is **no official API to disable it**, and that the documented remedies are
"build the SDK from source" (telemetry code absent) or "block the host" (i.e. firewall the
endpoint). A `clearcut_factory` implies per-tenant toggle code, but it is not reachable from
the Python Tasks API and is not a documented, supported switch.

**Trigger.** The Tasks C++ logging client (`FlushLoop`, playlog uploader) attempts to send
batched usage events at runtime intervals and on teardown. When the server grants no upload
window the attempt is refused locally and logged at ERROR by glog — the exact `E0000`
line above.

## 3. Outbound connections observed

Per-PID `lsof -nP -i` polling (1 s) plus system-wide `netstat` diffs during ~110 s sessions:
**zero sockets opened by the MediaPipe Python process** in either version. The Clearcut
flush was locally blocked by the upload pacing schedule ("Not valid for uploading until …"),
so no TCP was opened in these offline-observed runs. This is not a contradiction: it means the
pipeline is active and attempting, and it will dial `play.googleapis.com` once the pacing gate
opens or in a network-capable session. Treat mediapipe 0.10.35 as telemetry-emitting.

**Contrast:** the same 105 s + teardown run on **0.10.21** produced **no** Clearcut messages
and **no** sockets, and its binaries contain **zero** `clearcut|playlog|play.googleapis.com`
strings.

## 4. mediapipe 0.10.21 on Apple Silicon + Python 3.12

Verified live on this machine (arm64, macOS 26.5.2, CPython 3.12.13, official PyPI wheel
`mediapipe-0.10.21-cp312-cp312-macosx_11_0_universal2.whl`):

- import ✓ · `mp.tasks.vision.HandLandmarkerOptions` ✓ · `mp.tasks.BaseOptions` ✓ ·
  `RunningMode.VIDEO` ✓ · model load (same cached `.task`) ✓ · `detect_for_video` 200+ frames ✓ ·
  `hand_world_landmarks` present ✓ · `handedness` ✓ · clean `close()` ✓.
- API layout matches HoloControl exactly (`mediapipe.tasks.*`, same names — no code change needed).

## 5. HoloControl API compatibility

No source changes required. The full suite passes unchanged (see §7).

## 6. Dependency changes

**None applied to the repository** (repo still `mediapipe==0.10.35`, checkpoint commits:
`81729c7`, `bc49e75`). The isolated scratch evaluation of 0.10.21 revealed that adopting it
requires a **whole-stack re-pin**, because mediapipe 0.10.21 declares `numpy<2` while the
project pins `numpy==2.5.2` + `opencv-python==4.14.0.94` (`numpy>=2`). `uv lock` fails on
both sides. A self-consistent set resolves as:

| package | current | with 0.10.21 |
|---|---|---|
| mediapipe | 0.10.35 | 0.10.21 |
| numpy | 2.5.2 | 1.26.4 |
| opencv-python | 4.14.0.94 | (removed) |
| opencv-contrib-python | — | 4.10.0.84 |
| jax / jaxlib | — | 0.7.1 |
| + matplotlib, sounddevice, sentencepiece, flatbuffers, protobuf 4.25.9 | | drawn in by 0.10.21 |

This is more than a "minimum compatibility change", downgrades two validated pins, and adds a
large transitive set — the flagging decision below exists because of this.

## 7. Test suite result

- Current env (0.10.35): **339 passed** (0.31 s).
- Scratch env (0.10.21 + numpy 1.26.4 + opencv-contrib 4.10.0.84): **339 passed** (17.5 s;
  slower import), zero code changes.

## 8. Real camera smoke test

**Not performed in this CLI context** — macOS refused camera capture
(`OpenCV: not authorized to capture video`), i.e. the terminal process lacks the TCC camera
grant. No fake result is reported. The headless model-load + detect + close exercises the same
MediaPipe teardown path that produced the user's finding. A live-camera smoke test must be run
by the user from a granted app session and is part of whichever remediation path is chosen.

## 9. Did the Clearcut log recur?

- 0.10.35: **YES** — reproduced twice (90 s and 100 s runs) at teardown, exact match to the
  reported `E0000 portable_clearcut_uploader.cc:90`.
- 0.10.21: **NO** — absent across multiple runs including a 105 s + teardown session.

## 10. Outbound connection attributable to the process

None observed for either version during observation (see §3). The 0.10.35 attempt was pacing-
blocked; treat 0.10.35 as telemetry-emitting regardless.

## 11. Performance

HandLandmarker `detect_for_video`, 480×640 synthetic frames, 200 iterations (median):

| mediapipe | avg | median | p95 | p99 |
|---|---|---|---|---|
| 0.10.35 | 5.43 ms | 5.46 ms | 5.64 ms | 7.39 ms |
| 0.10.21 | 10.53 ms | 10.52 ms | 11.14 ms | 12.24 ms |

0.10.21 is ~2× slower but still real-time capable. 0.10.35 is faster; the phase-2.5
gesture-latency figure (17 µs) is HoloControl-side and unaffected by this choice.

## 12. pinch_profile.json

**Unchanged** (`contact_enter_2d 0.1856 / contact_exit_2d 0.2048 / local_gap_enter 1.0`),
loads via `profile_from_json`, ENTER < EXIT holds. Both versions run the **same
SHA-256-pinned `hand_landmarker.task`**, so landmark geometry is model-defined and expected
identical; no automatic recalibration is performed in either path (per instruction, geometry
drift would only be reported).

## 13. Recommended version / backend — DECISION REQUIRED

0.10.21 is clean (no telemetry code/messages/connections) and API/test-compatible, but forces
a full stack re-pin (numpy 1.26, opencv-contrib 4.10, + jax/matplotlib/…) and is ~2× slower.
0.10.35 keeps the validated fast stack but ships an active Google telemetry client with no
opt-out. Per instruction, no silent fallback occurs — the user chooses:

- **A) mediapipe 0.10.21** — telemetry-free; accept stack re-pin + 2× latency. (Meets the
  security finding head-on.)
- **B) source-built MediaPipe** — no telemetry, upstream-documented path; heavy build, not in
  this session's scope.
- **C) alternative backend (e.g. Apple Vision)** — full control, largest engineering change.
- **D) keep 0.10.35 + network sandbox** — keep fast stack; block `play.googleapis.com` at the
  OS/firewall layer (Google's own suggested mitigation); telemetry code remains dormant.

HoloControl's own code, all thresholds, the calibration pipeline, and `pinch_profile.json`
are untouched by every option. No Phase 3 work is started.

---

## 14. DECISION + IMPLEMENTATION (user chose A)

**Chosen: A) switch to mediapipe 0.10.21.**

Applied to the repository as an isolated dependency change:

- `pyproject.toml`: `mediapipe==0.10.35` → **`mediapipe==0.10.21`**,
  `numpy==2.5.2` → **`numpy==1.26.4`** (mediapipe 0.10.21 declares `numpy<2`),
  `opencv-python==4.14.0.94` → **`opencv-contrib-python==4.10.0.84`**
  (`numpy>=2` vs `numpy<2` are mutually exclusive; mediapipe 0.10.21 itself ships
  `opencv-contrib-python`, which 4.10.0.84 satisfies on numpy 1.26). No other pins changed.
- `uv.lock` regenerated (`uv lock`, exact/hashed pinning preserved).
- `.venv` re-synced — `mediapipe 0.10.21`, `numpy 1.26.4`, `cv2 4.10.0` confirmed.

Verification on the locked environment:

- **Full suite: 339 passed** (0.30 s).
- **Telemetry regression:** 75 s headless HandLandmarker session + teardown — zero
  `clearcut|telemetry|playlog|upload|Failed to send` on stderr; per-PID `lsof -i` shows no
  sockets; installed `libmediapipe.dylib` scores **0** Clearcut/`play.googleapis.com` string
  hits (tolerances documented in §2–§3).
- **pinch_profile.json** byte-identical, still loads (`0.1856 / 0.2048 / 1.0`, ENTER < EXIT);
  no recalibration (same SHA-256-pinned `.task` model → geometry invariant).
- Docs updated fail-closed: `README.md` security model now declares the verified 0.10.21 pin
  and the re-verify-on-bump policy; `main.py` and `model_store.py` docstrings aligned.

Commit: `5d8aa2f` (dependency change + docs).

**Residual notes.** Performance: 0.10.21 detect is ~2× slower than 0.10.35 (10.5 ms vs 5.4 ms
median, still >30 FPS headroom). Live-camera smoke test still requires a TCC-granted app
session (CLI context is blocked) and should be run by the user to confirm end-to-end quality;
a re-verify of landmark geometry against the old wheel can be done then, and any meaningful
drift would only be reported, never auto-calibrated.