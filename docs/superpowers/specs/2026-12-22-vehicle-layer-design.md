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
   free recently, or the command is slowed. The age of the newest sensor data
   counts as reaction time, so slow sensors make a slow vehicle.
2. **Remember obstacles.** One that disappears under a camera stays until the
   same place is seen free. Free space expires instead.
3. **Unknown is not free.** The one exception: cells right beside the body, which
   a nose camera can never see, may be entered at creeping speed, and only while
   sensors are alive and the way behind those cells is seen free.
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

## What the simulator taught

Random worlds with clutter, moving things, wild commands, failing sensors and
brakes 15 % weaker than promised found these mistakes, each now fixed:

- Checking the commanded curve is not enough: while speeding up, turning in and
  braking, the vehicle follows another one.
- Movement smaller than a grid cell was waved through, so a vehicle could crawl
  into the unseen a few millimetres at a time.
- Something closer than the margin was treated as part of the body.
- A short-range sensor that saw nothing vouched for 10 m. Every sensor now states
  its own range (`max_range`), in the obstacle map too.

## Known limits

- **One forward camera is not enough to drive.** It cannot see beside the body,
  so the governor allows at most a creep, straight ahead. A lidar, or three
  90-degree cameras (ahead, left, right), is enough in simulation.
- **Moving things are not predicted.** The vehicle stops before what it sees, but
  someone may still walk into it.
- **The planner does not reverse.** A car can end up in a place it would have to
  back out of. It then stands still and reports `blocked`.
- Creeping can touch something that stands unseen right beside the body. Set
  `creep_speed` to 0 where that matters.
- The vehicle profiles are invented. A real one needs its braking measured.

## Plan

1. `vehicle/`: commands and profiles, grid, governor. Tests first.
2. `sim/`: world, sensors, vehicles, scenario files.
3. `vehicle/planner.py`: drive to a point, around obstacles.
4. `holocontrol-sim` command with a top-down window, examples, randomized
   collision tests, documentation, review.
