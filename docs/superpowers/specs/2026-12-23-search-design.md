# Finding people again in a scan

Status: asked for by the owner ("use the direction people walk in") on 2026-12-23; the
way it is done was chosen by the builder. Extends
`2026-12-22-mindful-driving-design.md`, whose rules stay as they are
except for rule 6 below.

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

1. **Either way of being sure will do.** The governor allows what the old rule allows for
   everyone, or the new one for everyone. Each is enough by itself, so the vehicle is
   never slower than it was. Not one for this person and the other for that one: a
   sighting may have been credited to the wrong person.
2. **Only for people the camera shows upright:** all of them in the picture, twice as
   tall as wide, at least 1.2 m, and reaching the height of the camera. A scan passes
   over someone who lies there, and the wall behind them would pass for them.
3. **Only level scans** no higher than 0.45 m above the ground, and none on a vehicle that
   flies: how high it is, is not known.
4. What one scan sees free does not count where another sensor knows of something, and two
   scans in a row have to agree.
5. The sightings that a new one replaced keep counting, and of the ones before those all
   that cannot have come to the same place. The new one may be of nobody, or of somebody
   else.
6. Someone whom no scan finds where the camera saw them is minded for one second instead
   of three, unless seen again. Mostly the detector made them up.

## Approaches

1. **Narrowing down where they can be (chosen).** Needs no speed and no guess about who
   is who.
2. **Following each thing that moves and foretelling where it goes.** Built first and
   thrown away. To be safe it had to allow for people turning round at any moment, which
   left little to gain: it reached the goal in 23 instead of 21 of 48 journeys. It also
   believed swinging legs, and furniture passed with a wrong count of the own motion.
3. **Only a better distance from the camera.** Would help most, but needs other hardware.

## Result

Random furnished worlds with up to three people who look out for nobody, four detectors,
60 seconds at most, each world before and after. Whoever did not arrive counts as 60 s.

| 60 worlds not used while building it | goal reached in time | seconds saved per journey (95 % range) |
|---|---|---|
| rover | 16 / 16 of 40 | 0.8 (-0.6 to 2.2) |
| car | 11 / 14 of 20 | 5.8 (0.7 to 11.7) |
| both | 27 / 30 of 60 | 2.4 (0.4 to 4.7) |

- **The gain is small**, and for the rover not proven. In the worlds used while building
  it, the rover arrived in 8 / 7 of 24, the car in 12 / 13 of 16, the boat in 4 / 5 of 16.
- Versions before the reviews looked much better (rover 8 / 12 of 24). Part of that came
  from forgetting people who were there.
- It was decided beforehand to take this out again if the time saved could not be told
  from chance.
- What holds the vehicle up most is that the camera's distance is wrong by 14 %. In the
  same 60 worlds an error of 5 % would save another 5.8 s per journey (3.2 to 8.5), one of
  8 to 10 %, as the place of the feet in the picture could give, 2.6 s (1.4 to 4.0).
  Overlooking people in 10 instead of 30 % of the pictures would save nothing (-2.7 to 1.8).
- `examples/sim/room.toml` takes 64 s instead of 81.
- Nobody was touched while driving, before or after, and near people it was not faster:
  0.22 m/s at most within 1 m. Some walked into the standing vehicle.
- 120 random rover runs, in half of them one person overlooked in 85 % of the pictures: at
  every moment it could have stopped at least 0.88 m from everyone recognized, even if
  they had turned round and come at it. The promise is 0.5 m.
- The longest step took 43 ms with one to six people seen five times a second, of 50 ms
  there are, on a shared cloud computer.

An independent review stopped this three times. The first version drove into someone lying
in front of a wall; the second forgot a real person when the detector made somebody up; the
third when one camera saw somebody else. All three are tests now.

## Limits

- Someone standing on a table or a tall stool, whose feet the scan misses, passes for
  upright.
- A scanner that reports nothing in range when dark trousers give no echo would hide the
  person. So a scan counts only if its adapter vouches for that (`open_is_sure`), and
  recordings do not. **Has to be tried with every real scanner first.**
- People walk at up to 1.6 m/s, as before. One cell more is allowed at every scan, which
  covers 2 m/s. Runners are not covered. Legs as thin as a small child's (3.5 cm radius)
  were lost in 1 of 40 walks.
- If the detector points at the wrong place twice in a row, and something stands there, a
  real person nearby who is not seen again can be forgotten.
- Only the four nearest people are searched for, and only so much is worked out in one
  step; for the others the old rule holds.
- Two people who were never in one picture can still be taken for one, as before
  (`2026-12-22-mindful-driving-design.md`).
- A drone gains nothing until its height is known.
- Only tried in the simulator.
