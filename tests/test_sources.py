"""Tests for holocontrol.vision.sources (T23: camera-free frame sources)."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from holocontrol.vision.sources import (
    CameraSource,
    FrameSourceError,
    ImageDirSource,
    VideoFileSource,
    _natural_key,
)


def _write_test_image(path: Path, value: int) -> None:
    """Write a tiny solid-color BGR image.  A test fixture, not a camera
    frame: nothing here is captured from a real camera or persisted by the
    application itself."""
    img = np.full((8, 8, 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _write_test_video(path: Path, n_frames: int, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (8, 8))
    for i in range(n_frames):
        writer.write(np.full((8, 8, 3), i % 256, dtype=np.uint8))
    writer.release()


# ------------------------------------------------------------------ #
# ImageDirSource
# ------------------------------------------------------------------ #

def test_image_dir_source_sorts_naturally(tmp_path: Path):
    for name in ("frame_10.png", "frame_2.png", "frame_1.png"):
        _write_test_image(tmp_path / name, 0)
    src = ImageDirSource(tmp_path, fps=30.0)
    assert [p.name for p in src._files] == ["frame_1.png", "frame_2.png", "frame_10.png"]


def test_image_dir_timestamps_follow_the_declared_fps(tmp_path: Path):
    for i in range(3):
        _write_test_image(tmp_path / f"f{i}.png", i * 10)
    src = ImageDirSource(tmp_path, fps=10.0)
    _, t0, _ = src.latest()
    _, t1, _ = src.latest()
    _, t2, _ = src.latest()
    assert t0 == pytest.approx(0.0)
    assert t1 == pytest.approx(0.1)
    assert t2 == pytest.approx(0.2)


def test_image_dir_sequence_increases_by_one_per_frame(tmp_path: Path):
    for i in range(3):
        _write_test_image(tmp_path / f"f{i}.png", 0)
    src = ImageDirSource(tmp_path, fps=30.0)
    seqs = [src.latest()[2] for _ in range(3)]
    assert seqs == [0, 1, 2]


def test_finite_image_dir_source_reports_exhausted(tmp_path: Path):
    _write_test_image(tmp_path / "f0.png", 0)
    src = ImageDirSource(tmp_path, fps=30.0, loop=False)
    src.latest()
    assert src.exhausted is False
    src.latest()  # past the end
    assert src.exhausted is True


def test_looping_image_dir_source_never_reports_exhausted(tmp_path: Path):
    _write_test_image(tmp_path / "f0.png", 0)
    src = ImageDirSource(tmp_path, fps=30.0, loop=True)
    for _ in range(10):
        src.latest()
        assert src.exhausted is False


def test_looping_image_dir_timestamps_strictly_increase_across_the_wrap(tmp_path: Path):
    for i in range(2):
        _write_test_image(tmp_path / f"f{i}.png", 0)
    src = ImageDirSource(tmp_path, fps=10.0, loop=True)
    timestamps = [src.latest()[1] for _ in range(6)]  # wraps twice
    assert all(b > a for a, b in pairwise(timestamps))


def test_empty_image_dir_raises_frame_source_error(tmp_path: Path):
    with pytest.raises(FrameSourceError):
        ImageDirSource(tmp_path, fps=30.0)


def test_image_dir_rejects_a_missing_directory(tmp_path: Path):
    with pytest.raises(FrameSourceError):
        ImageDirSource(tmp_path / "does_not_exist", fps=30.0)


def test_natural_key_orders_numbers_not_strings():
    paths = [Path("frame_2.png"), Path("frame_10.png"), Path("frame_1.png")]
    assert sorted(paths, key=_natural_key) == [
        Path("frame_1.png"),
        Path("frame_2.png"),
        Path("frame_10.png"),
    ]


# ------------------------------------------------------------------ #
# VideoFileSource
# ------------------------------------------------------------------ #

def test_video_source_rejects_a_missing_file(tmp_path: Path):
    with pytest.raises(FrameSourceError):
        VideoFileSource(tmp_path / "nope.mp4")


def test_video_source_timestamps_strictly_increase(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    _write_test_video(video, n_frames=4, fps=10.0)
    src = VideoFileSource(video, fps=10.0, pace="fast")
    timestamps = []
    for _ in range(4):
        _, t, _ = src.latest()
        timestamps.append(t)
    src.close()
    assert all(b > a for a, b in pairwise(timestamps))


def test_video_source_timestamps_strictly_increase_across_a_loop(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    _write_test_video(video, n_frames=3, fps=10.0)
    src = VideoFileSource(video, fps=10.0, pace="fast", loop=True)
    timestamps = [src.latest()[1] for _ in range(9)]  # wraps three times
    src.close()
    assert all(b > a for a, b in pairwise(timestamps))


def test_finite_video_source_reports_exhausted(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    _write_test_video(video, n_frames=2, fps=10.0)
    src = VideoFileSource(video, fps=10.0, pace="fast", loop=False)
    src.latest()
    src.latest()
    assert src.exhausted is False
    src.latest()
    assert src.exhausted is True
    src.close()


def test_video_source_latest_returns_the_same_frame_once_exhausted(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    _write_test_video(video, n_frames=1, fps=10.0)
    src = VideoFileSource(video, fps=10.0, pace="fast", loop=False)
    _frame1, t1, seq1 = src.latest()
    _frame2, t2, seq2 = src.latest()
    assert seq1 == seq2
    assert t1 == t2
    src.close()


# ------------------------------------------------------------------ #
# Shared validation
# ------------------------------------------------------------------ #

def test_zero_fps_is_rejected(tmp_path: Path):
    _write_test_image(tmp_path / "f0.png", 0)
    with pytest.raises(FrameSourceError):
        ImageDirSource(tmp_path, fps=0.0)


def test_invalid_pace_is_rejected(tmp_path: Path):
    _write_test_image(tmp_path / "f0.png", 0)
    with pytest.raises(FrameSourceError):
        ImageDirSource(tmp_path, fps=30.0, pace="turbo")


# ------------------------------------------------------------------ #
# CameraSource adapter
# ------------------------------------------------------------------ #

class _FakeCamera:
    def __init__(self) -> None:
        self.closed = False

    def latest(self):
        return (np.zeros((2, 2, 3), dtype=np.uint8), 1.23, 5)

    def close(self) -> None:
        self.closed = True


def test_camera_source_adapts_the_existing_camera_interface():
    fake = _FakeCamera()
    src = CameraSource(fake)  # type: ignore[arg-type]
    _frame, t, seq = src.latest()
    assert t == 1.23
    assert seq == 5
    assert src.exhausted is False
    src.close()
    assert fake.closed is True
