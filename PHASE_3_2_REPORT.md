# PHASE 3.2 REPORT — Cursor Robustness + Motion Calibration

Status: **COMPLETE** — 466 passed (433 + 33 new), latency ~25 µs/frame, no OS input.

## 0. Root-cause findings from the real-camera session (drives this phase)

Reported during Phase 3.1 real-camera use:

1. **"Pinch sometimes froze"** — a transient classifier `FIST` during a deliberate pinch hit `CURSOR_FREEZE_ON_FIST` (`snapshot.frozen=true`), so a drag could stop mid-gesture even though the pinch action was active. The gesture layer is frozen, so the cursor layer now arbitrates conflicts (see §1) instead of treating every pose independently.
2. **Occasional serious zigzag** — single-frame landmark outliers pass the One Euro filter partly denoised but still get magnified by the relative gain the next frame, producing a skip-and-back flick. Cursor layer now rejects implausible raw jumps and high amplitude direction alternations (see §6, §7).
3. **"Sometimes cursor doesn't move"** — hand close to still produced filtered deltas right at the 0.002 dead-zone edge, so gain-dependent micro-jitter could flicker between moving and parked. The movement/dead-zone accounting is now explicit (see `MOVEMENT STATE` in debug, §5) and measurable.
4. **Acceleration not felt at real speeds** — hand speeds seen in the session stayed well below the `ACCEL_FULL=3.0` end of the curve, so gain never neared 4.5. `--cursor-calibrate` measures the real speed distribution and re-derives `ACCEL_START/FULL` from it (§9–§11), instead of assuming 0.35–3.0.

All fixes operate strictly in `cursor/` (interpretation of Pose/Action conflicts). The gesture layer (classifier, pinch calibration, state machine) is untouched.

## 1. Arbitration: ACTIVE PINCH > FIST CLUTCH > NORMAL

`cursor/controller.py` now resolves pose × action conflicts every frame with a fixed priority:

```
if pinch_active (Action.PINCH_START | PINCH_HOLD):
    -> cursor moves normally         (movement_state = "PINCH_OVERRIDE")
    -> any armed FIST clutch is DISARMED immediately
if pose is FIST and NOT pinching:
    -> FIST clutch countdown (see §2)
else:
    -> normal tracking / clutch release debounce
```

So a transient `FIST` during a real pinch never freezes the drag; `PINCH_START` on a FIST pose is treated as pinch, not clutch. Conversely a *deliberate* FIST still clutches when the user is not pinching. The `clutch_state` debug field shows `DISABLED_PINCH` while a pinch overrides.

Tests: `test_transient_fist_during_pinch_moves_cursor`, `test_pinch_disarms_armed_clutch_immediately`, `test_pinch_release_frame_does_not_freeze_even_with_clutch_armed`.

## 2. FIST clutch debounce (arm 4, release 2)

Single-frame transient FISTs no longer freeze anything.

```
CURSOR_FIST_CLUTCH_CONFIRM_FRAMES  = 4   // ~133 ms @30 fps to arm
CURSOR_FIST_RELEASE_CONFIRM_FRAMES = 2   // non-FIST frames before disarm
```

* Arming: the clutch engages only after `4` **consecutive** FIST frames; the first three are ordinary tracking frames (locked up to `ARMING(1..3)` in debug).
* Disarming: while armed, the cursor stays parked during the release debounce window (first non-FIST frame still `frozen`, `clutch_state="ACTIVE"`); after `2` non-FIST frames the clutch releases and that frame is a **baseline** (`movement_state="REBASELINE"`, `cursor_dx==0`) so there is no jump on release.
* A pinch (any active pinch action) disarms instantly regardless of the debounce.

Tests: `test_fist_debounce_requires_confirm_frames`, `test_clutch_release_needs_debounce_frames`, and the Phase 3.1 clutch tests were re-expressed for the debounce semantics.

## 3. Drag safety: only PINCH_RELEASE or explicit safety may end a drag

`VirtualDragDemo` adds `force_release()` (unconditional `grabbed=False`, grab-offset cleared). The main loop calls it on hand loss / inactive snapshot:

```
if not cursor_snapshot.active:
    cursor_drag.force_release()
```

The drag is otherwise only dropped by `Action.PINCH_RELEASE`. Transient `OPEN_PALM`/`FIST` poses during a HOLD do **not** drop the drag (pose never ends a drag by itself). Targets/drag now follow the **control hand** reading (`cursor_snapshot.control_hand`) instead of a hard-coded `RIGHT`, so a left-hand session still drags correctly.

Tests: `test_drag_force_release_ends_drag_despite_hold`, `test_drag_release_only_by_pinch_release_or_force`, `test_drag_holds_through_label_flip_continuity`.

## 4. MOVEMENT STATE / SUPPRESS REASON (debug introspects every frame)

Every `CursorSnapshot` now carries the per-frame decision:

```
MOVEMENT STATE        SUPPRESS REASON (why the cursor did NOT move)
MOVING                ""                          (moved)
STATIC                ""                          (nothing to track)
DEAD_ZONE             "DEAD_ZONE"
FIST_CLUTCH           "FIST_CLUTCH"
PINCH_OVERRIDE        "ACTIVE_PINCH"
REBASELINE            "BASELINE"   (post-clutch / post-switch first frame)
HAND_SWITCH           "HAND_SWITCH"
HAND_LOST             "HAND_LOST"
ANCHOR_UNAVAILABLE    "ANCHOR_UNAVAILABLE"
OUTLIER_REJECTED      "RAW_JUMP" | "HAND_SPEED" | "DIRECTION_FLIP"
```

This directly answers "bazen cursor hareket etmiyor": when the cursor did not move, the debug panel states *why* (still jitter → `DEAD_ZONE`, transient FIST → now `PINCH_OVERRIDE`/no freeze, lost hand → `HAND_LOST`).

## 5. Raw-jump / speed outlier guard (§6 of spec)

Two reject conditions in `_update_relative`, both measured on the **filtered** hand signal the cursor actually consumes so a normal fast flick is never hit:

* `CURSOR_OUTLIER_MAX_JUMP = 0.25` — a single-frame raw anchor jump ≥ 0.25 normalized (≈1/4 of the frame in one 1/30 s step) is physically implausible → reject.
* `CURSOR_OUTLIER_MAX_SPEED = 12.0` — filtered hand speed ≥ 12 units/s (≈0.4 frame width per frame) → reject **before** gain multiplication; without this, a glitch would be blown up to ~4.5×.

Rejection semantics in RELATIVE: keep the cursor where it is, re-baseline the filters, resume on the next valid frame (`movement_state="OUTLIER_REJECTED"`, counter in `outlier_count`). ABSOLUTE uses the same raw-jump check but simply re-anchors (reset filters) to the new raw this frame — the cursor is `active` regardless.

Tests: `test_large_raw_jump_rejected_and_cursor_parked`, `test_normal_fast_move_not_rejected`, `test_hand_speed_outlier_rejected`.

## 6. Direction-flip / zigzag guard (§6 of spec)

Rapid high-amplitude alternation (`+large, -large, +large`) in the filtered delta indicates landmark instability rather than real motion. A frame is rejected once `CURSOR_FLIP_MAX_ALTERNATIONS = 2` consecutive amp-threshold crossings occur (`CURSOR_FLIP_AMP_THRESHOLD = 0.06`, i.e. below the human precision-reversal scale; `flip_guard_count` counts rejections).

Small precision reversals are well below 0.06 and never trigger the guard (verified by test); only the rapid large-amplitude zigzag that caused the reported flick is rejected. Rejected frames reset the alternation counter and re-baseline.

## 7. Control-hand continuity and findings

When the currently controlling hand's label disappears or changes, the controller decides **spatially** whether it is the same physical hand:

* **`LABEL_FLIP_CONTINUITY`** — the new candidate's anchor is within `CURSOR_HAND_CONTINUITY_DIST = 0.08` of the previous control anchor: transient MediaPipe LEFT/RIGHT label flip of the same physical hand → adopt the label, **preserve filters/baseline**, no rebaseline, no jump, no hand-switch count.
* **`OWNERSHIP_SWITCH`** — beyond 0.08: a genuinely different hand → rebaseline exactly as before (`movement_state="HAND_SWITCH"` on that frame, count in `hand_switch_count`).

**Findings:** measured label flips of one physical hand displace the anchor by at most one frame's movement (typically <0.05); two physically distinct hands are usually >0.10 apart (palm width ~0.1–0.15 normalized), so 0.08 cleanly separates the two cases. During a PINCH (hand moving a lot), a flip at a momentary offset >0.08 is treated as an ownership change and simply rebaselines — harmless (no jump, one resume frame). `hand_switch_count` counts only real switches; every adopt records `last_switch_reason` so the debug panel distinguishes flip-vs-switch.

Tests: `test_label_flip_continuity_no_rebaseline_no_switch`, `test_ownership_switch_beyond_continuity_rebaselines_and_counts`, `test_continuity_does_not_suppress_legit_second_hand`.

## 8. Rolling speed statistics

`CURSOR_SPEED_HISTORY = 60` frames of hand speed feed the snapshot's `speed_p50 / speed_p90 / speed_max` shown in `--cursor-debug`. These are the same numbers the calibration mode uses to pick `ACCEL_START/FULL`, so the runtime panel shows where you sit on the acceleration curve in real time.

## 9. `--cursor-calibrate` mode

New CLI mode mirroring the pinch calibrator, but for motion:

```
uv run holocontrol --cursor-calibrate
```

Three stages, each gated by **SPACE/ENTER** ("hazırım") with **warm-up frames discarded**:

| Stage | Instruction | Measures |
|-------|-------------|----------|
| STILL | hold hand perfectly still | per-frame jitter displacement (dead-zone input) |
| PRECISION | tiny slow precise steps (as if aiming) | slow speeds (ACCEL_START input) |
| FAST | quick side-to-side flicks | fast speeds (ACCEL_FULL input) |

Per stage: `CURSOR_CALIB_WARMUP_FRAMES=30` transition frames rejected, then `CURSOR_CALIB_SAMPLE_FRAMES=120` validated samples (`CURSOR_CALIB_MIN_SAMPLES=40` floor). Validation rejects no-hand, low-confidence, outlier/clutch/switch frames, and non-finite deltas. The measurement controller runs with the dead zone disabled so the snapshot exposes the raw filtered deltas. **Only numeric landmark-derived values are used; no camera images or frames are stored** (§19).

The collector and the recommendation math live in pure Python (`cursor/calibration.py`) and are unit-tested without a camera.

## 10. Calibration output (recommendations)

The mode prints per-stage displacement p50/p90/p98 and speed p10/p50/p90/max, then:

* **DEAD ZONE** = p98 of STILL displacement (`CURSOR_CALIB_STILL_DEADZONE_PCT=0.98`) → maps to `CURSOR_DEAD_ZONE`. Rejected with an explanation when PRECISION movement overlaps STILL jitter (a dead zone that suppresses tremor would also block precision). §16.
* **ACCEL_START** = p90 of PRECISION speeds (`CURSOR_CALIB_ACCEL_START_PCT=0.90`).
* **ACCEL_FULL**  = p50 of FAST speeds (`CURSOR_CALIB_ACCEL_FULL_PCT=0.50`).
  Valid only when `0 < start < full` **and** FAST p10 stays above ACCEL_START by ≥ `CURSOR_CALIB_MIN_SEPARATION_RATIO=0.10`; otherwise reported NOT RECOMMENDED with the reason (e.g. the two stages were not performed differently enough).

Values map directly onto config: `CURSOR_DEAD_ZONE`, `CURSOR_ACCEL_START_SPEED`, `CURSOR_ACCEL_FULL_SPEED`.

## 11. Gain curve: fast sweep leaves slow one behind (same displacement)

`cursor_delta = hand_delta * CURSOR_RELATIVE_SCALE * relative_gain(speed)` (§12). The power curve (§ Phase 3.1 report §2) is unchanged, but now it is validated end-to-end: with the same 0.10 total hand displacement, a fast sweep (0.1/frame ≈ 3 units/s) covers >8× the cursor distance of a slow one (0.01/frame ≈ 0.3 units/s) in the tests (`test_fast_sweep_covers_more_than_slow_same_displacement`), and `relative_gain` provably reaches `max_gain` at `ACCEL_FULL` (`test_acceleration_curve_reaches_max_gain_at_full_speed`).

## 12. `CURSOR_RELATIVE_SCALE` — flat base sensitivity, decoupled from acceleration

Flat total-travel sensitivity and velocity gain are now **independent knobs**:

```
cursor_delta = hand_delta * CURSOR_RELATIVE_SCALE * relative_gain(speed)
```

`relative_scale` scales ALL speeds equally (a flat "sensitivity" dial), while the acceleration curve only shapes the *ratio* between slow and fast. Changing one no longer re-tunes the other — previously a change to the gain curve moved base travel too. `relative_scale=1.0` keeps Phase 3.1 behavior identical (`test_relative_scale_is_independent_flat_sensitivity`, `test_motion_shaper_relative_delta_uses_scale`).

## 13. Trackpad goal — honest about the reference

Goal set: the RELATIVE cursor aims to feel like a physical trackpad (move → two-finger drag holds nothing; FIST = "lift finger / clutch"). **We make no claim of matching Apple's sensitivity curve or feel**; ours is a from-scratch power curve (MIN/BASE/MAX over START..FULL) with a flat scale. Whether it *feels* Apple-like is measured by the user on camera (§21).

## 14. Anchor — explicitly no tuning

`CURSOR_ANCHOR_MODE` stays `INDEX_MCP_HYBRID` exactly as Phase 3.1 recommended; no anchor code changed in Phase 3.2. Anchor selection was validated in the previous phase and is out of scope here.

## 15. One Euro filter — unchanged

`CURSOR_MIN_CUTOFF=1.0, CURSOR_BETA=0.007, CURSOR_D_CUTOFF=1.0` (reference-style baseline; deliberately not tuned blind). All robustness work happened *around* it: relative deltas come from the same filter, and the outlier/flip guards operate on the filtered signal.

## 16. Dead zone is now a calibration output

Defined in §10: `p98(STILL displacement)` → `CURSOR_DEAD_ZONE`. The pipeline also evaluates whether that value is safe for PRECISION (separation check) and refuses the recommendation otherwise. All pipeline dead-zone handling (suppress sub-threshold filtered hand delta; park; `dead_zone_active` flag) is unchanged from Phase 3.1; only where the **number** comes from is now data-driven.

## 17. Debug panel (`--cursor-debug`) — new fields

```
--- CURSOR DEBUG ---
MODE        RELATIVE  ANCHOR INDEX_MCP_HYBRID
STATE       ACTIVE   CONTROL RIGHT
MOVEMENT    MOVING                    <- §4
SUPPRESS    -                         <- §4
CLUTCH      RELEASED   DEADZONE off   <- arming counter / DISABLED_PINCH / ACTIVE
FROZEN      - (or FROZEN (FIST))
BASE SCALE  1.00   GAIN 1.41
HAND DX/DY  ...,...   HAND SPEED 0.42/s  p50 0.20 p90 0.31 max 0.9
CURSOR DX/DY ...,...   CURSOR POS ...   RAW ...   DELTA ...
OUTLIER 0  FLIP 0  SWITCH 0 (LABEL_FLIP_CONTINUITY / OWNERSHIP_SWITCH)
COMFORT     (0.20-0.80, 0.15-0.85)   C.LATENCY 0.024 ms
```

The new fields (MOVEMENT, SUPPRESS, CLUTCH, BASE SCALE, speed quantiles, OUTLIER/FLIP/SWITCH counters + reason) let the user see *in one glance* why the cursor moved or did not.

## 18. Tests

**466 total passed** (433 before this phase + 33 new in `tests/test_phase3_2.py`):

* Arbitration (4): transient FIST during pinch moves; pinch disarms armed clutch; release frame unaffected; clutch armed-while-pinching impossible.
* FIST debounce (3): confirm-frame threshold; single transient never freezes; release debounce window + REBASELINE.
* Movement state (3): clutch reporting; moving/dead-zone; hand-lost+inactive.
* Outlier guard (3): raw-jump reject+park+resume; normal fast move not rejected; HAND_SPEED reject.
* Flip guard (2): alternation reject; small precision reversal passes.
* Acceleration (4): fast>slow same displacement; curve reaches max; scale independence; shaper scale math.
* Continuity (3): label-flip no rebaseline/no count; ownership switch rebaselines+counts; distinct second hand still switches.
* Drag safety (3): holds through label flip; force_release wins over HOLD; only PINCH_RELEASE/force end drag.
* Calibration (6): collector warm-up+validation; dead-zone from jitter; overlap rejection; accel recommended; not-separable rejected; full `calibrate_cursor_motion` end-to-end; missing-stage reason.
* Legacy guard (1): slow movement still tracks at precision gain.

Existing 433 (incl. re-expressed clutch tests in `tests/test_phase3.py` / `tests/test_phase3_1.py`) stay green. No new dependencies; `mediapipe==0.10.21` unchanged.

## 19. Security

* No input injection: no Accessibility, Quartz, CGEvent, pyautogui, or any real mouse/keyboard control anywhere. The cursor remains virtual, inside the HoloControl window only.
* `--cursor-calibrate` stores **no frames, no images** — only numeric landmark-derived displacement/speed samples that are discarded on exit.
* No network, no telemetry, no credentials. Same `mediapipe==0.10.21` (telemetry-free) as before.

## 20. Performance

Synthetic loop with a mixed move/pinch/FIST workload, M5 CPython 3.12:

```
CursorController.update: ~24.6 µs/frame   (Phase 3.1: ~21 µs)
```

The Phase 3.2 logic (arbitration, debounce counters, outlier/flip guards, continuity) adds ~3.5 µs/frame and stays well under the 0.1 ms budget (>4× headroom). Vision remains the dominant stage.

## 21. Real-camera verification procedure (user; camera is TCC-blocked here)

1. **Calibrate:** `uv run holocontrol --cursor-calibrate` — do STILL (steady), PRECISION (slow aim steps), FAST (quick flicks); confirm the printed DEAD ZONE + ACCEL_START/FULL numbers are sane (dead zone small, start<full, not "NOT RECOMMENDED"). Update config accordingly.
2. **Acceleration:** with the calibrated values, `uv run holocontrol --cursor-debug`: slow sweep crosses the panel; fast flick at max gain traverses it; watch `BASE SCALE`/`GAIN` and speed quantiles climb on fast moves.
3. **Pinch reliability:** pinch a target and drag with slight pose jitter — the drag must never freeze on a transient FIST (`SUPPRESS=ACTIVE_PINCH` on pinch frames, `CLUTCH=DISABLED_PINCH`).
4. **Zigzag:** quick left-right flicks — occasional `OUTLIER ... RAW_JUMP/HAND_SPEED/DIRECTION_FLIP` indicates rejection at work, cursor stays smooth.
5. **Hand swap:** bring the other hand in near the control hand (label flip) — no jump, `SWITCH 0 (LABEL_FLIP_CONTINUITY)`; put a hand somewhere else — `SWITCH +1 (OWNERSHIP_SWITCH)` with a single resume frame.
6. **Hand loss mid-drag:** pull the hand out of view during a HOLD — drag drops (`force_release`) rather than sticking.

Then **STOP**. Phase 4 (real mouse/click/drag/scroll via Accessibility/Quartz/CGEvent) requires explicit approval.