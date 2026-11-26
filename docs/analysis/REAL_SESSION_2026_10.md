# First real-mouse session (2026-10-25): why double-click still fails

Source: `~/holo_real.jsonl`. This is 182 s of `--real-cursor --real-left-button` at 29.9 fps
(p50), recorded with the interaction model of `INTERACTION_MODEL.md` and
the owner's `pinch_profile_v3.json`. It is the first trace of the product
used for real. It is **unlabelled**: nothing records what each gesture
was meant to be. That limits what it can prove, as section 4 explains.

## 1. What happened

| | value |
|---|---|
| clicks / drags | 23 / 11 |
| double-clicks | **3 of 22 attempts**: 9 cleared as drag, 6 too slow, 1 abort |
| contact -> mouseDown | p50 34 ms (as measured in the lab) |
| fist clutches | 40, of which 18 had the thumb tip on the index tip |
| pinches ended by the fist rule | 6 |
| hand used | LEFT 64% of tracked frames, two hands in view 12% |
| emergency releases | 1, and no stuck button |

The detection timing works as designed. What fails is *what* is detected.

## 2. Root causes

### A. A pinch with the other fingers curled reads as FIST

The owner mostly used the left hand, pinching with the middle, ring and
pinky curled. The pose classifier reads that hand as FIST, and FIST now
means three things in the pipeline:

- **It ends a held pinch.** The fist rule needs reach <= 0.55. Six presses
  were cut short while the tips still touched (contact_2d 0.06-0.29). A
  press cut short and re-grabbed is how 147.2-150.7 s became DOWN UP DOWN
  UP DOWN: one long press containing an *unwanted* double-click.
- **It starts the clutch.** These clutches lasted 1-4 s with the thumb on
  the index tip.
- **It blocks a new pinch from arming.**

The features separate it from a real fist:

| frames | local gap (p50) | index reach (p50 / p90) |
|---|---|---|
| deliberate fists, Sept session | 1.56 | 0.33 / 0.45 |
| clutch frames with tip contact, this session | 0.68 | 0.51 / 0.67 |
| ordinary held pinches, this session | 0.63 | 0.66 / 0.80 |

**Fix (shipped):** a frame that passes the calibrated tip-contact test
with index reach > `PINCH_TIP_MIN_REACH_3D` (0.50) is a pinch, never a
fist. 0 of 188 real fist frames qualify (78 live, 110 calibration). 107 of
the 280 tip-contact clutch frames do. At 0.45 the rule would rescue 189 of
280, but the synthetic fist (0.457) would then stop ending a drag, so 0.50
keeps the margin until labelled data says otherwise.

### B. The cursor drifts during a press, so the first click is not clean

The pinch lock freezes the cursor only for 150 ms after mouseDown. After
that, hand drift moves it. In this session, 12 of 29 first clicks
travelled more than 25 pt, too far to pair into a double-click. With the
OS drag slop at only 8 pt, macOS also saw these presses as drags.

**Candidate fix (built, OFF):** `CURSOR_PRESS_LOCK_SLOP` keeps the cursor
frozen until the hand moves that many hand-scales from where the pinch
began. The table replays this session at several values:

| slop | median click travel | doubles | drags |
|---|---|---|---|
| 0 (today) | 16 pt | 4 | 14 |
| 0.3 | 0 pt | 5 | 11 |
| 0.5 | 0 pt | 6 | 8 |
| 0.8 | 0 pt | 6 | 5 |

It cleans clicks, but past some value it also swallows real drags. Which
value keeps both cannot be read off an unlabelled trace.

### C. The contact signal sits close to the thresholds

The profile's thresholds are ENTER 0.297 and EXIT 0.370, calibrated in
September, when held pinches read 0.12-0.16. Here pinch onsets read
0.22-0.33, held pinches wandered up to 0.40-0.45, and single-frame spikes
went to 0.53 and 1.0. A two-frame release is then exposed to noise. This
points to recalibrating, or at least to checking the profile, under the
owner's current camera, distance and hand.

### D. The pace of a double pinch

Promoted pairs had gaps of 0.47-0.77 s. Six "attempts" had gaps of
1.6-1.9 s, or 5-29 s, which may not have been double-click attempts at all.

## 3. What was built

- **The tip-contact override (A):** it applies to arming, to the fist
  release and to the clutch. It is also in the trace as `tip_pinch`.
- **The press lock (B):** a mechanism with a sweepable constant, off by
  default.
- **The gesture bench** (`holocontrol --gesture-bench --trace FILE`):
  - It takes about 4.5 minutes.
  - The preview shows one instruction at a time: rest, move, 10 clicks, 8
    double clicks, 5 drags, 5 clutches, 3 holds, 4 drags dropped with a
    fist, and a final rest. The fist-drop stage stops a sweep from picking
    a value that would keep a fist from ending a drag.
  - Every frame is labelled with its stage.
- **The scorecard:** `holocontrol-bench-eval FILE` replays that trace
  through the current code and scores each stage against its instruction.
  `--set NAME=VALUE` and `--sweep NAME=V1,V2,...` rescore it with other
  constants, offline.

## 4. Plan to near-perfect

1. **Owner, about 5 minutes.** Record one bench with the hand and posture
   used every day (see the README).
2. **Offline.** Score that bench, sweep `CURSOR_PRESS_LOCK_SLOP`,
   `PINCH_TIP_MIN_REACH_3D`, the clean-click distance and the double-click
   window, then set defaults that pass every stage. Every change has to
   pass every bench stage and keep the full suite green.
3. **If the contact signal is the limit (C).** Recalibrate with
   `--pinch-calibrate --calibrate-all`, then record the bench again.
4. **Owner.** Confirm in Finder: open a folder by double pinch, drag a
   file, and use the clutch.
5. **Product shell (M4).** The menu-bar app and packaging wait on the
   owner's decision on ADR 0001.
