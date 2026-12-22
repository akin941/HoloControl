# Finding the way back: position from what the lidar sees

Status: chosen by the builder on 2026-12-22 under the owner's standing request to
continue with the recommended step.

## Intent

Until now the simulated vehicle knew exactly where it was. A real one counts its
wheel turns or listens to an inertial sensor, and the errors add up: with 5 % of
error a goal 10 m away was missed by metres. The vehicle should recognize what it
has passed before and correct itself.

## The one rule

**Safety never uses the corrected position.** The governor and its grid stay on the
vehicle's own, smoothly running count (what ROS calls the `odom` frame): it only
has to be right over the few seconds in which free space is remembered. The
correction (`map` to `odom`) is applied to the goal alone. A wrong correction can
therefore miss the goal, but not cause a collision, and a jump in it never moves a
remembered obstacle.

## Approaches

1. **Scan matching against a map of kept scans (chosen).** Every half metre a scan
   is kept; new ones are aligned to those nearby. Small, numpy only, works with any
   sensor that gives points all round.
2. **A full SLAM library** (Cartographer, slam_toolbox, GTSAM). Corrects long loops
   too. Heavy, not packaged for macOS; the natural partner once ROS 2 is used.
3. **Visual landmarks** (AprilTags, visual odometry). Good for cameras, needs a real
   camera to develop on.

## Behaviour

- Only standing things are used: points of something that moves are left out.
- Whatever stands where it was free a moment ago is no landmark, and a correction
  larger than the way since then explains is not believed. Without these a passing
  boat took the position along.
- A match is believed only if enough points agree, it is near what was expected and
  the surroundings fix all directions. Along a bare corridor the lengthwise
  position is left to the vehicle's own count.
- Without a believable match the last correction stays, and that is reported.
- An error while finding the position stops the vehicle; a clock set back starts over.

## Satellites

On open water or a large empty yard there is nothing to recognize: in random worlds
of 26 m with a 10 m lidar, a car and a boat missed the goal by 6.5 m, as without any
correction. `anchor.py` therefore ties the map to satellite positions with a small
Kalman filter over place and heading. It smooths, learns which way the vehicle faces
from driving, carries on through gaps, ignores single nonsense and gives in when
fifteen fixes in a row disagree. The same rule holds: goal only.

The vehicle has to start roughly facing as its map says (a compass will do).

## Result (simulation, 5 % of error in distance and turning)

| | without | with |
|---|---|---|
| room example, lidar | stops 0.85 m beside the goal | arrives |
| car and boat in the open, satellites (24 runs) | 6.5 m off (median) | 1.6 m |
| ... losing satellites just before the goal | | 2.5 m |

The receiver itself was off by about 1.1 m plus 0.5 m of noise per axis, so 1.6 m is
about as good as it gets.

Safety on the final code, 240 runs with everything hard at once (5 % of drift, thin
dark posts, weakened brakes, moving obstacles, a 1-degree lidar): no collision with
anything standing, one contact with something moving at 0.1 m/s, and 18 times
something moving ran into the standing vehicle. The vehicles went 4 to 16 m on
average, but **reached the goal in only 4 of 120 runs**: in such a place they are
careful, not capable. In calm sparse worlds with the same drift a rover arrived in 18
of 20 and a drone in 10 of 20; seven more drones stopped a little over a metre away.

## Limits

- **It takes time.** One step took 10 to 60 ms on a shared cloud processor, in the
  same thread as the control loop, and the simulator's clock does not show that.
  Before anything real is connected it has to move to a worker thread.
- Along a bare corridor only satellites or landmarks fix the lengthwise position.
- Large loops are not closed: the map bends slowly on long ways without satellites.
- Cameras do not contribute yet; a vehicle without a lidar or satellites drifts.
