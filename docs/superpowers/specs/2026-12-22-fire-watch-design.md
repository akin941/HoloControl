# Fire watch: possible fire or smoke in the camera's view

Status: the owner asked for fire recognition on 2026-12-22; order and method
chosen by the builder under the owner's standing request to continue with the
recommended step.

## Intent

Say "possible fire" or "possible smoke" when the camera has seen it for a few
seconds. **A hint, never a replacement for a smoke detector.**

## Approaches

1. **Small head on a ready-made image model (chosen).** The pinned MediaPipe
   contains an image embedder (MobileNetV3). A head of a few hundred kilobytes is
   trained on its output, on a processor, in minutes. No new dependency, nothing
   under the AGPL.
2. **Fine-tuning a detector** (RF-DETR). More accurate, with exact boxes, but
   needs a graphics card to train and a larger runtime. The natural next step if
   the first is not good enough.
3. **Colour and flicker rules.** No data needed, but every orange lamp is a fire.

## Data

D-Fire (GAIA, 21,527 pictures, boxes for fire and smoke; Venâncio et al.,
https://github.com/gaiasd/DFireDataset). Its authors place the collection under
CC0 but give no guarantee for the rights in single pictures. Only the trained head
is in the repository, no picture.

FASDD was used **for testing only**. Copies call it CC BY 4.0, but its registry
entry (doi:10.57760/sciencedb.j00104.00103) says CC BY-SA 4.0. Training on it
could oblige the project to share alike; that would be the owner's decision.

## Behaviour

- One look per second: the whole picture and nine overlapping parts, so that a
  small flame fills enough of one of them.
- `suspected` at the first sign; `possible fire` when five of the last six looks
  agree; withdrawn after looking for ten seconds without a sign. While nothing is
  looked at (frozen camera), the state is `unknown`, never `clear`.
- Off by default, confirmed, visible on every surface, no picture stored, cannot
  affect the mouse. It never calls anyone and sounds no alarm.

## How good it is

Single pictures, none of them used in training:

| Pictures | fire found | false fire | smoke found | false smoke |
|---|---|---|---|---|
| D-Fire's own test part (4,306) | 92 % | 0.9 % | 78 % | 1.1 % |
| FASDD, another collection (3,000) | 85 % | 8.3 % | 61 % | 11.0 % |
| 654 photos of rooms, no fire | | 0.2 % | | 0.6 % |

- **The first row flatters it.** Training and test parts share cameras. The second
  is closer to a new place; its pictures without fire were partly chosen to be
  hard (lamps, sunsets, clouds), and it may contain a few D-Fire pictures.
- With one of D-Fire's sources left out of training, and tested on it, fire found
  fell from 86-93 % to 41-66 % and false smoke rose to 14-45 % (measured with the
  smaller embedder). **A place unlike the training pictures can be much worse.**
- Rooms: hardly any false alarms, but no indoor fires were tested.
- The larger embedder (11 MB) was chosen over the smaller (4 MB): fewer false
  fires on FASDD (8.3 % against 13.5 %) and in rooms (0.2 % against 0.9 %).

## Limits

- Agreeing looks filter out flickers, not a lamp that looks like fire all the
  time. Then turn the camera, or retrain with pictures of the place
  (`scripts/train_fire_head.py`).
- Sequences were not measured: no video data. How often it warns per day is unknown.
- Flames smaller than about 0.2 % of the picture are often missed, smoke more often
  than fire.
- The mark shows a quarter of the picture, not the exact place.
