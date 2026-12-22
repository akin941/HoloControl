# Spatial perception: distance and obstacles from any sensor

Status: the owner approved the single-camera design with ONNX Runtime 1.27 on
2026-12-22 and asked for it to be built as an extensible system: more cameras,
lidar and distance sensors, as in autonomous cars. The architecture below is
the builder's answer to that.

## Intent

One picture of what is near the vehicle, whatever measures it. Today that is a
laptop camera; later a robot, car, boat or drone with several sensors.

## Architecture

```
camera ─▶ depth model ─┐
camera ─▶ depth model ─┤
lidar scan / cloud ────┼─▶ RangeReading ─▶ ObstacleMap ─▶ 8 sectors + events
distance sensor ───────┘   (metres, in the   (fusion)       │
                            vehicle's frame)                ├─▶ overlay, page, log (now)
                                                            └─▶ vehicle layer (step 4)
```

Everything to the right of `RangeReading` is unaware of what produced it.
Adding a sensor means one adapter that yields readings and one entry in the rig
file.

- **Vehicle frame:** x forward, y left, z up, metres, origin at the vehicle on
  the ground (the ROS convention). Each sensor has a mount: position, yaw,
  pitch, roll.
- **Rig file (TOML):** lists the sensors. Without one, the rig is the main
  camera alone.

## Fusion rules

1. **Unknown is not clear.** "Clear" means nearly all of a direction was seen to
   be free beyond the near distance. No sensor there, rays that could not
   measure, floor seen only at one's feet, a side seen only in part, or a few
   near points too weak to call an obstacle all give `unknown`, even when a wall
   behind them could be measured.
2. **The nearest warning wins.** Each reading carries its expected error; the
   warning uses distance minus that error. A precise sensor never cancels a
   nearer reading from another, because a flat lidar scan cannot see a table top.
3. **Old data expires.** A stalled or unplugged sensor makes its directions
   unknown within a stated time.
4. **One failed sensor does not stop the others,** and is shown as failed.
5. **Warn at once, clear slowly,** and only the sensor that saw an obstacle can
   withdraw it. If that sensor falls silent, its direction stays `unknown` until
   it looks again.

## Single-camera depth: what was measured

Depth Anything V2 Small, indoor metric version (Apache-2.0), on NYUv2 photos
with sensor ground truth, 252x336 input. NYUv2 was used for measuring only;
nothing from it is in the repository.

- Raw output is about 1.6 times too far, so an uncalibrated camera reports
  nothing at all. One scale number per camera, fitted on half the scenes, gave
  on the other half a median error of 12 % and 36 % at the 90th percentile.
- Warning at 1.25 times the wanted distance caught 69 of 72 zones with an
  obstacle nearer than 1.5 m, with 50 false warnings in 153. Under 1 m it
  caught 6 of 9. (Prototype, before the code existed.)
- About 290 ms per frame on two cloud CPU threads; hand latency unchanged.

The finished code, measured the same way (scale from 80 photos, tested on 80
others, its own directions, height band and thresholds):

| | result |
|---|---|
| obstacle truly nearer than 1.5 m, reported near | 105 of 111 |
| truly nearer than 1 m, reported near | 34 of 35 |
| nothing within 1.5 m, reported near anyway | 34 of 127 |
| reported clear with something nearer than 1.8 m | 0 |
| distance error per direction | median 14 %, 90th percentile 48 % |

The photos' white border was cut off first. They come from another camera, indoors; the camera's height and tilt were
assumed. The owner's camera has not been measured.

**It must not be the only thing that stops a moving vehicle.**

## Constraints

- `onnxruntime==1.27.0`, optional extra `spatial`. Version 1.32.0 contains
  Microsoft's telemetry client, on by default; 1.27.0 does not. The code
  refuses other versions. Its macOS wheel needs macOS 14.
- OpenCV can run the model without a new dependency, but only at 518x518
  (about 2 s per frame); on the smaller export it returned wrong depth with no
  error.
- The model runs in its own process: building it holds Python's global lock for
  about 0.28 s, which in the main process would freeze the loop that releases a
  held mouse button. With its own process the longest pause was 4 ms.
- Same rules as environment perception: off by default, confirmed, no images
  stored, shown on every surface, cannot influence the mouse, never blocks the
  frame loop.

## Known limits

- **Low things disappear under a camera.** A level camera 1 m up cannot see a
  0.3 m tall object nearer than about 1.5 m, or a 0.5 m tall one nearer than 1 m.
  When one gets that close its warning ends. The page states the distance for
  each camera. Mount the camera lower, tilt it down, or add a distance sensor.
- A direction whose reporting sensor died stays unknown until that sensor
  returns or the feature is switched off and on.
- A gap of up to 5 degrees between a lidar's measured rays is tolerated (9 cm at
  1 m from the sensor), and one unseen 5-degree slice in a direction.
- **A camera on the nose of a vehicle seldom says `clear`.** It cannot see the
  corners beside itself: with a 65-degree view, a 0.6 x 0.4 m vehicle already
  stays at `unknown`. This errs on the safe side, but the vehicle layer (step 4)
  must judge the path it is about to drive instead of a whole 45-degree
  direction, or it would never move.
- One lidar point inside the near distance is ignored when a wall stands close
  behind it (1.45 m with a wall at 2.0 m).

## Not in this version

- Drivers for particular lidars or distance sensors: none is owned yet. The
  adapter interface, the conversions and a replay of recorded readings are in,
  so the fusion is testable today.
- Outdoor use: the outdoor model has not been measured on outdoor data.
- People and animals on the extra cameras: detection stays on the main one.
- Moving-vehicle effects (ego motion), mapping, planning, vehicle commands.
