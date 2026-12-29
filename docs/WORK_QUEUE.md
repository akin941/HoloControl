# Work queue

On 2026-12-23 the owner asked for all remaining work in one order, to be carried out one
after the other without asking in between. This is that order. A finished item keeps its
line and gets its commit.

Order: first what could do harm, then what makes the owner's next try on the camera worth
more, then what they asked for, then the rest.

| # | What | Why here | State |
|---|---|---|---|
| 1 | Release a held real mouse button when the camera stops delivering | the one known way to a stuck button | done |
| 2 | Limits of the real cursor from the first display, not the one with the focus | wrong with several displays | done |
| 3 | A report on a two-handed recording: grips, throws, near misses, thresholds | one recording by the owner is then enough to tune | done |
| 4 | Holographic desktop: notes and pictures of the owner's, Turkish letters | turns a show into something to use | done |
| 5 | How far away a person is, from where their feet are in the picture | 14 % error of the depth model holds the vehicle up most | waits for real pictures. Measured in 60 worlds: 2.6 s saved per journey (1.4 to 4.0), so worth it. But behind a low table the edge of the table passes for the feet, and somebody 3 m away is taken to be 4.5 m away. Whether hidden feet can be told from visible ones cannot be tested without pictures from the camera that will do it |
| 6 | A flying vehicle that knows its height may use its scan to find people | the drone gains nothing so far | dropped: a drone that speeds up tilts by 10 degrees and more, so its scan is a metre too high or low 5 m away. Knowing the height is not enough; it needs a drone that reports its tilt |
| 7 | Holographic desktop with real depth | after the owner has something of their own on it | done |
| 8 | Tell other programs what the hands do (`--intents`) | the first step from the desktop to the owner's own robots; in the roadmap from the start | done |
| 9 | Steer the simulated vehicle with the hand | shows that step working, without anything real that could do harm | done |
| 10 | Independent safety review of all changes since the last one | the rule for everything that touches the mouse, windows or privacy | done: stopped twice, approved the third time, all findings closed |
| 11 | `--check`: permissions, models, camera, light and folders in one command | the owner tries everything in one go; nothing should fail for a missing permission | done |

The first round ended here. The owner then said to go on without waiting for tests on the
camera, and to choose what comes next. So the second round begins with what can find faults
without a camera, and otherwise takes what does not depend on how a gesture feels.

| # | What | Why here | State |
|---|---|---|---|
| 12 | A virtual owner: hundreds of clicks, drags, grips and throws with tremor, blur and missed pictures | finds what a camera would find, as far as numbers can | done |
| 13 | Put right what that shows | | done: throws 64 to 94 %, stretching 74 to 98 % |
| 14 | A vehicle that can back out when there is no way ahead | it stands and waits today, with someone close in front for ever | done: cars reach 31 of 31 goals in random clutter, before it 8 of 20 |
| 15 | Places in the picture that are watched: who enters, who leaves, how long | the first use of the environment perception in a home; still never who | done: `--zones FILE` |
| 16 | How far away a person is, from two cameras that both see them | the one way to a better distance that does not depend on seeing feet | dropped after calculating it: with cameras 0.3 m apart, as on a rover, the error is 30 to 50 % at 3 m, worse than the 14 % one camera is taken to have; it pays from 1.6 m apart on (6 to 12 %), so for a car or the corners of a room, when there is one |
| 17 | `app/loop.py` in parts | 1400 lines in one function; every new part makes the next one harder | done: half as long; 5866 lines of what three made-up sessions give out are the same as before |

Third round, chosen the same day:

| # | What | Why here | State |
|---|---|---|---|
| 18 | A guided trial for two hands: the preview says what to do, the recording knows what was asked | when the owner tries everything at once, it must cost minutes and answer with numbers | done: `--gesture-bench --two-hands` |
| 19 | Vehicles that remember more than 12 m | they forget the end of a long dead end and drive in once more | done: `vehicle/memory.py` |
| 20 | A vehicle that follows somebody (a person with a number, never who) | the first thing one wants of a robot at home; the parts are there | done in the simulator: `[follow]` |
| 21 | The holographic desktop remembers where things were put | it begins anew every time | done; `--tidy-desk` puts everything back |

Fourth round, 2026-12-29:

| # | What | Why here | State |
|---|---|---|---|
| 22 | Doors as narrow as real ones | several attempts at each, and one house of three not finished | done: 7 of 8 houses in time, before 3; the eighth takes a little longer |
| 23 | The vehicle layer in half the time | a control step has 50 ms; some took longer. The tests wait for it too | done: 20 instead of 45 ms for half of the steps, with the same decisions |
| 24 | Instructions of the guided trial in the owner's language | they are read standing in front of a camera, with both hands busy | done: `--language`, by itself where the computer speaks Turkish |
| 25 | Learning from what failed: a way refused several times becomes dear for a while | one car of 40 tries the same tight gap for ever | done: 40 of 40 |

Fifth round, the same day:

| # | What | Why here | State |
|---|---|---|---|
| 26 | Everything on a real Mac, on GitHub's machines | the code that only a Mac can run had only met stand-ins; whatever is wrong there should not be found by the owner | done: the owner's kind of machine (macOS 26, Apple silicon) runs the suite, Apple's real mouse, window and screen calls with nothing sent, and every model once. The first run failed 16 tests, all of them the tests' own fault; it also showed that the control page's server waited 35 s for an answer from the network, which is gone |
| 27 | Known security flaws in what is installed | Dependabot could not update two packages by itself | Pillow 13.0.0. protobuf stays at 4.25.9, which mediapipe 0.10.21 needs: its flaw is in reading JSON into messages, which nothing here does |
| 28 | A bound for the longest control step | half take 20 ms, the longest 94 of the 50 there are | what can wait is done in steps without a new scan, and never two such things at once. Longest now 55 to 61 ms; over 50 ms: 3 of 501 steps in a house (11 before), 1 of 601 for a car (32 before) |
| 29 | Giving way to what crosses | something that looks out for nobody runs into the vehicle that waits for it | tried, no benefit, taken out: 65 of 100 crossings ended well with it, 68 without. Noticing a ship from 9.8 instead of 4.7 m made standing walls count as moving in most steps, whatever the margin |
| 30 | Drawing time of the holographic desktop | it has to share 33 ms with finding the hands | measured: 21 ms on one slow core, spread over many small parts, so left as it is until the owner's Mac shows its frame rate |

## Waits for the owner

Nothing here is started without them.

- **Trying it on the Mac:** everything in `CAMERA_TESTS.md`. The most valuable are 1b (two
  hands, with `--trace`) and a real double-click in Finder.
- **`--real-windows`** has never moved a real window.
- **Decisions:** packaging (ADR 0001), whether anything may ever go to an assistant outside
  the Mac, recognizing *who* somebody is, any real vehicle, merging to `main`.
