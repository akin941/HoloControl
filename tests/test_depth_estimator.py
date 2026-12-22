"""The depth model wrapper, and the audit of the runtime it depends on."""

from __future__ import annotations

import importlib.metadata
import pathlib
import re
import tomllib

import numpy as np
import pytest

from holocontrol.vision import depth_estimator, model_store
from holocontrol.vision.depth_estimator import AUDITED_ONNXRUNTIME, check_runtime, input_size


@pytest.mark.parametrize(
    ("frame", "expected"), [((480, 640), (252, 336)), ((720, 1280), (224, 392)), ((640, 480), (336, 252))]
)
def test_the_input_keeps_the_frames_shape_in_multiples_of_14(frame, expected):
    assert input_size(*frame) == expected


def test_an_unaudited_runtime_is_refused(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.32.0")
    with pytest.raises(RuntimeError, match=r"1\.32\.0 has not been checked for telemetry"):
        check_runtime()


def test_a_missing_runtime_says_how_to_install_it(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    with pytest.raises(RuntimeError, match="uv sync --extra dev --extra spatial"):
        check_runtime()


def test_the_pin_matches_the_audited_version():
    extras = tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert extras["spatial"] == [f"onnxruntime=={AUDITED_ONNXRUNTIME}"]


def test_the_installed_runtime_contains_no_telemetry_client():
    pytest.importorskip("onnxruntime")
    markers = (b"Microsoft12Applications6Events", b"events.data.microsoft.com", b"ORT_DISABLE_TELEMETRY")
    binaries = [
        f.locate() for f in importlib.metadata.files("onnxruntime") or []
        if re.search(r"\.(so|dylib)(\.[\d.]+)?$", f.name)
    ]
    assert binaries
    for path in binaries:
        data = pathlib.Path(str(path)).read_bytes()
        assert not [m for m in markers if m in data], path


def test_the_depth_model_is_pinned_to_a_commit():
    spec = model_store.MODELS["depth_indoor"]
    assert re.search(r"/resolve/[0-9a-f]{40}/", spec.url)
    assert len(spec.sha256) == 64


def test_the_estimator_feeds_normalized_rgb(monkeypatch):
    seen = {}

    class Session:
        def run(self, _, feeds):
            seen.update(feeds)
            return [np.full((1, 252, 336), 3.0, dtype=np.float32)]

    estimator = depth_estimator.DepthEstimator.__new__(depth_estimator.DepthEstimator)
    estimator._session = Session()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :, 2] = 255  # red, in OpenCV's BGR order
    assert estimator.estimate(frame).shape == (252, 336)
    image = seen["pixel_values"]
    assert image.shape == (1, 3, 252, 336) and image.dtype == np.float32
    assert image[0, 0, 0, 0] == pytest.approx((1 - 0.485) / 0.229, abs=1e-4)
    assert image[0, 2, 0, 0] == pytest.approx(-0.406 / 0.225, abs=1e-4)
