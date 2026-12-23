# Vehicle layer, in a simulator

Status: the owner chose this step on 2026-12-22 ("vehicle layer in a
simulator": stop, forward and turn commands tied to the obstacle picture, no
hardware). How it is built is the builder's call, described here.

## Intent

One command layer for ground, sea and air vehicles, that can be trusted not to
drive into what the sensors show, proven in simulation before any motor exists.

## Architecture

```
sensors ─▶ RangeReading ─▶ LocalGrid (what was seen free / occupied, and when)
                                │
goal ─▶ Planner ─▶ DriveCommand ─▶ Governor ─▶ allowed DriveCommand ─▶ VehicleAdapter
                    (or a person)   (may only slow or stop)              (simulator today)
```

- `vehicle/` is pure: no clock, no devices. `sim/` provides a world, sensors and
  vehicles behind the same interfaces a real one would use.
- **The governor is the only way to the vehicle.** It never adds motion: it
  scales a command down, along the same curve, or stops.
- Sensors enter as `RangeReading`, so the simulated ones pass through the same
  code as real ones.

## Safety rules

1. **Only drive where you can stop.** For every command, the governor predicts
   the vehicle obeying it for the reaction time and then braking, from its
   present speed and with its own limits. The whole of that must have been seen
   free recently, or the command is slowed. The age of the oldest place on the
   way counts as reaction time, so slow or failing sensors make a slow vehicle.
   What it does already must be safe to continue for the reaction time too,
   because a new command takes effect only after that.
2. **Remember obstacles, per sensor.** A mark stays until the sensor that made it
   sees through the same place in a newer reading. Another sensor may be unable to
   see the thing. A camera takes nothing back where a thing could be outside its
   picture, below or above. A point cloud vouches for free space only if its
   adapter states how far up and down it looks. Free space expires, and ends when its sensor falls silent.
3. **Unknown is not free.** A cell is free only if all of it was seen, with rays no
   further apart than a cell. A failed ray may have met something dark. In a flat
   scan it leaves a doubt from the distance on at which a thing 2.5 cm wide would
   fit between the measured rays beside it (4 cm for creeping); nearer, such a
   thing would have swallowed more rays. In a picture the doubt begins at the
   camera, because there a dark thing fails in the same direction in which the wall
   above it is measured. (At first every failed ray made everything along it unseen,
   and three thin dark posts kept a rover from setting off.) The planner goes round
   doubtful directions. The one exception:
   cells right beside the body may be entered at creeping speed, if the way behind
   them is seen free, or, when turning on the spot, if they were seen free in the
   last 10 seconds. Never into a place in doubt because of failed rays; that holds
   within the margin too, where the corners pass when it turns.
4. **Silence means stop:** no fresh sensor data, no fresh position, no fresh
   command, or an error.
5. **An emergency stop stays** until it is explicitly released.
6. **The vehicle stops by itself** when commands stop arriving. Every adapter
   must guarantee that without this program, as flight controllers do.

## Approaches

1. **Own small 2D simulator (chosen).** No dependency, runs anywhere, thousands
   of repeatable runs in tests, four vehicle types.
2. **CARLA, Gazebo, PX4 SITL.** Realistic, but heavy; CARLA has no official macOS
   build. The adapter interface is where they connect later.
3. **MetaDrive.** Road driving only; no boat or drone.

## Not in this step

Real vehicles or their drivers, height (drones fly at one level), wind and
current, traffic rules, driving by hand gesture, position from anything but the
vehicle itself. **Simulation shows that the logic holds, not that a real vehicle
is safe.**

## What the simulator and the review taught

Random worlds with clutter, moving things, wild commands, failing sensors and
brakes 15 % weaker than promised, and then a safety review, found these mistakes,
each now fixed and covered by a test:

- Checking the commanded curve is not enough: while speeding up, turning in and
  braking, the vehicle follows another one.
- Movement smaller than a grid cell was waved through, so a vehicle could crawl
  into the unseen a few millimetres at a time.
- A short-range sensor that saw nothing vouched for 10 m. Every sensor now states
  its own range (`max_range`), in the obstacle map too.
- One sensor's "free" erased what another had seen, and a living sensor hid a
  dead one.
- A low box was forgotten as it slipped under a camera's picture.
- Thin black posts, which give a lidar no echo, were taken for free space.
- **The first simulator hid the last three,** and counted some collisions as "hit
  by something moving". An early result of 640 runs without a collision was
  therefore worth less than it looked. Now things have height, some are black or
  glass, cameras produce depth pictures that go through the real conversion,
  commands take effect late, and every contact is reported with the vehicle's
  speed.

## Known limits

- **Cameras alone are not enough** with the present depth model. In calm random
  worlds a rover with three or four of them reached its goal in 2 of 8 runs and a
  drone in 5 of 8, slowly; the rest stood still or ran out of time. With a lidar
  all 8 did. One forward camera allows at most a creep, straight ahead.
- **The upper edge of the height band must be the vehicle's own height.** A camera
  has to see everything up to it. Left at 1.8 m, a camera 0.4 m up never sees the
  first 2 m well enough, and the vehicle does not move at all.
- **What no sensor can see is not avoided:** glass for a lidar, anything lower
  than a flat scanner. Combine different kinds, low enough on the vehicle.
- **Things that swallow a lidar's light are hard.** Standing still it cannot tell
  a thin dark post nearby from a thick one far away, so it may refuse to set off
  towards one. Driving, it can notice a thin one too late: with a 1-degree
  scanner at 10 Hz, posts under 4 cm at 2 m/s and under 7 cm at 4 m/s.
- A camera needs a few picture rows on a thing to know its height. Set the lower
  edge of the height band 5 cm below the lowest thing that matters.
- **Moving things are predicted in a straight line only,** and the vehicle slows
  down for them or plans round them, but does not step aside once it stands
  (`2026-12-22-motion-prediction-design.md`).
- Backing out of a dead end needs ground seen free behind the vehicle
  (`2026-12-23-maneuver-design.md`). Blind behind, it stands still and reports `blocked`.
- Creeping can touch something that stands unseen right beside the body. Set
  `creep_speed` to 0 where that matters.
- The vehicle's own count of its motion is trusted over the few seconds in which
  free space is remembered. Slow drift did no harm (5 % in 240 runs); sudden jumps
  need a rule before a real vehicle is connected. Finding the goal in spite of
  drift: `2026-12-22-localization-design.md`.
- The simulated vehicle moves by the same rules the governor predicts with, apart
  from the delay and the weaker brakes; the world is flat; positions are exact.
- The vehicle profiles are invented. A real one needs its braking measured.

## Plan

1. `vehicle/`: commands and profiles, grid, governor. Tests first.
2. `sim/`: world, sensors, vehicles, scenario files.
3. `vehicle/planner.py`: drive to a point, around obstacles.
4. `holocontrol-sim` command with a top-down window, examples, randomized
   collision tests, documentation, review.
