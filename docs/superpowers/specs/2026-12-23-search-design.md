# Finding people again in a scan

Status: asked for by the owner ("use the direction people walk in") on 2026-12-23; the
way it is done was chosen by the builder. Extends
`2026-12-22-mindful-driving-design.md`, whose rules stay as they are.

## Intent

The vehicle waited needlessly near people, also beside someone who walks away. A camera
says who somebody is, but is wrong about the distance by 14 % and overlooks people, so
for up to three seconds the governor had to take everyone to have walked straight at the
vehicle since they were last seen: up to 4.8 m.

## Idea

A scan at the height of legs cannot tell a person from a chair, but it says ten times a
second where nobody is. For everyone the camera recognizes:

1. Start with everywhere along the camera's view where they can have been in the picture.
2. With every scan let that grow as fast as people walk, and take away what the scan sees
   free. Nobody crosses a watched place unseen.
3. Every place left counts as somebody standing there, by the same rules as before.

Whoever walks away takes the nearest of these places along. So the direction counts
without being guessed: nothing is ever concluded about where somebody will go next.

## Rules

1. **Either way of being sure will do.** For each person the governor allows what either
   the old rule or the new one allows. Each is enough by itself, so the vehicle is never
   slower than it was.
2. **Only for people the camera shows upright:** all of them in the picture, twice as
   tall as wide and at least 1.2 m. A scan passes over someone who lies there, and the
   wall behind them would pass for them.
3. **Only level scans** no higher than 0.45 m above the ground, and none on a vehicle that
   flies: how high it is, is not known.
4. What one scan sees free does not count where another sensor knows of something, and two
   scans in a row have to agree.
5. Someone whom no scan finds where the camera saw them is minded for one second instead
   of three, unless seen again. Mostly the detector made them up.

## Approaches

1. **Narrowing down where they can be (chosen).** Needs no speed and no guess about who
   is who.
2. **Following each thing that moves and foretelling where it goes.** Built first and
   thrown away. To be safe it had to allow for people turning round at any moment, which
   left little to gain: 23 instead of 21 of 48 journeys. It also believed swinging legs,
   and furniture passed with a wrong count of the own motion.
3. **Only a better distance from the camera.** Would help most, but needs other hardware.

## Result

Still being measured, and to be reviewed once more before anybody relies on it. The room
example (`examples/sim/room.toml`) now takes 44 s instead of 81 s.

## Limits

- Rule 2 rests on the box of the detector. Someone seated on a tall stool, say, whose
  feet the scan misses may pass for upright.
- The rule that people walk at up to 1.6 m/s is as before. A cell of 0.1 m is added at
  every scan, which covers about 2.6 m/s; a sprinter is not covered.
- A drone gains nothing until its height is known.
- Only tried in the simulator. Its lidar never takes dark trousers for free space; a real
  one that does so twice in a row would lose the person for as long as the camera does
  not see them again.
