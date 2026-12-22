"""What is around the camera: people, animals and vehicles, tracked over time.

A detector reports boxes for one image and forgets them. This module turns
those boxes into objects with a number that lasts, and into two events:
``entered`` and ``left``.

It says *that* there is a person, never *who*: no image, face or appearance
feature reaches it, only a label, a score and a box.

Advisory only. Nothing here may influence an OS event: ``Session``, and the
gesture, cursor and platform packages, must not import it (enforced by
tests/test_environment.py).

Pure: time is passed in and no clock is held, so the same detections always
give the same events, and the module can be reused away from the desktop app.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

from holocontrol import config

PERSON = "person"
ANIMAL = "animal"
VEHICLE = "vehicle"

ENTERED = "entered"
LEFT = "left"

#: Detector label -> group. Names are the COCO labels stored in the model.
#: Anything else the detector knows (furniture, food, ...) is ignored.
LABEL_GROUPS: dict[str, str] = {
    "person": PERSON,
    **dict.fromkeys(
        ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"),
        ANIMAL,
    ),
    **dict.fromkeys(
        ("bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"),
        VEHICLE,
    ),
}


@dataclass(frozen=True)
class Box:
    """Normalized corners: 0..1, origin top left, ``x1 >= x0``, ``y1 >= y0``."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def iou(self, other: Box) -> float:
        """Overlap divided by combined area: 0 is apart, 1 is identical."""
        inter = Box(
            max(self.x0, other.x0),
            max(self.y0, other.y0),
            min(self.x1, other.x1),
            min(self.y1, other.y1),
        ).area
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def mirrored(self) -> Box:
        return Box(1.0 - self.x1, self.y0, 1.0 - self.x0, self.y1)


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: Box


@dataclass(frozen=True)
class EnvironmentObject:
    id: int
    label: str
    group: str
    score: float
    box: Box
    age_seconds: float


@dataclass(frozen=True)
class EnvironmentEvent:
    kind: str
    """``entered`` or ``left``."""
    id: int
    label: str
    group: str
    t: float
    duration_seconds: float
    """How long the object had been seen when the event happened."""


@dataclass(frozen=True)
class EnvironmentSnapshot:
    objects: tuple[EnvironmentObject, ...] = ()

    @property
    def counts(self) -> dict[str, int]:
        """Objects per group; a group with none is absent."""
        return dict(Counter(o.group for o in self.objects))

    def mirrored(self) -> EnvironmentSnapshot:
        """The same objects for a mirrored (selfie-view) preview."""
        return EnvironmentSnapshot(
            tuple(replace(o, box=o.box.mirrored()) for o in self.objects)
        )


@dataclass
class _Track:
    group: str
    box: Box
    score: float
    first_seen: float
    last_seen: float
    hits: int = 1
    id: int | None = None
    """Set when the track is confirmed, so ghosts never use up a number."""
    votes: dict[str, float] = field(default_factory=dict)
    """Summed score per label, so one misread frame cannot rename an object."""

    @property
    def label(self) -> str:
        return max(self.votes, key=lambda label: self.votes[label])

    @property
    def seen_for(self) -> float:
        return self.last_seen - self.first_seen


class EnvironmentTracker:
    """Feed it every detection result in order, including the empty ones."""

    def __init__(self) -> None:
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._last_t: float | None = None

    def update(
        self, detections: list[Detection], t: float
    ) -> tuple[EnvironmentSnapshot, list[EnvironmentEvent]]:
        self._rebase_clock(t)
        remaining = _usable(detections)
        remaining = self._match(remaining, t)
        for det in remaining:
            if det.score >= config.ENVIRONMENT_START_SCORE:
                self._tracks.append(
                    _Track(
                        LABEL_GROUPS[det.label], det.box, det.score, t, t,
                        votes={det.label: det.score},
                    )
                )
        events = self._confirm(t) + self._expire(t)
        objects = tuple(
            EnvironmentObject(
                track.id, track.label, track.group, track.score, track.box, t - track.first_seen
            )
            for track in sorted(self._tracks, key=lambda tr: tr.id or 0)
            if track.id is not None
        )
        return EnvironmentSnapshot(objects), events

    def _rebase_clock(self, t: float) -> None:
        """A restarted source makes time jump back: carry every age across."""
        if self._last_t is not None and t < self._last_t:
            shift = t - self._last_t
            for track in self._tracks:
                track.first_seen += shift
                track.last_seen += shift
        self._last_t = t

    def _match(self, detections: list[Detection], t: float) -> list[Detection]:
        """Give each track its best-overlapping detection; return the unused ones."""
        pairs = sorted(
            (
                (track.box.iou(det.box), ti, di)
                for ti, track in enumerate(self._tracks)
                for di, det in enumerate(detections)
                if track.group == LABEL_GROUPS[det.label]
            ),
            key=lambda pair: -pair[0],
        )
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for iou, ti, di in pairs:
            if iou < config.ENVIRONMENT_MATCH_MIN_IOU:
                break
            if ti in used_tracks or di in used_detections:
                continue
            used_tracks.add(ti)
            used_detections.add(di)
            track, det = self._tracks[ti], detections[di]
            track.box = det.box
            track.score = det.score
            track.last_seen = t
            track.hits += 1
            track.votes[det.label] = track.votes.get(det.label, 0.0) + det.score
        return [d for i, d in enumerate(detections) if i not in used_detections]

    def _confirm(self, t: float) -> list[EnvironmentEvent]:
        events = []
        for track in self._tracks:
            if (
                track.id is None
                and track.hits >= config.ENVIRONMENT_ENTER_DETECTIONS
                # Tolerance: 3 detections 0.2 s apart sum to 0.4 only roughly.
                and track.seen_for >= config.ENVIRONMENT_ENTER_SECONDS - 1e-6
            ):
                track.id = self._next_id
                self._next_id += 1
                events.append(_event(ENTERED, track, track.id, t))
        return events

    def _expire(self, t: float) -> list[EnvironmentEvent]:
        events = []
        kept = []
        for track in self._tracks:
            confirmed = track.id is not None
            limit = (
                config.ENVIRONMENT_EXIT_SECONDS if confirmed else config.ENVIRONMENT_ENTER_SECONDS
            )
            if t - track.last_seen <= limit:
                kept.append(track)
            elif track.id is not None:
                events.append(_event(LEFT, track, track.id, t))
        self._tracks = kept
        return events


def _event(kind: str, track: _Track, track_id: int, t: float) -> EnvironmentEvent:
    return EnvironmentEvent(kind, track_id, track.label, track.group, t, track.seen_for)


def _usable(detections: list[Detection]) -> list[Detection]:
    """Known labels above KEEP, with double-named objects merged, best first."""
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: -d.score):
        group = LABEL_GROUPS.get(det.label)
        if group is None or det.score < config.ENVIRONMENT_KEEP_SCORE:
            continue
        if any(
            LABEL_GROUPS[k.label] == group
            and k.box.iou(det.box) > config.ENVIRONMENT_DUPLICATE_IOU
            for k in kept
        ):
            continue
        kept.append(det)
    return kept
