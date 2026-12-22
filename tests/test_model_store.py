"""Model downloads: concurrent requests, partial files and bad cache entries."""

from __future__ import annotations

import hashlib
import io
import threading
import time

import pytest

from holocontrol.vision import model_store

DATA = bytes(range(256)) * 2048  # several read chunks
SPEC = model_store.ModelSpec(
    "fake", "fake.tflite", "https://example.invalid/fake", hashlib.sha256(DATA).hexdigest(), len(DATA)
)


class _SlowResponse(io.BytesIO):
    def read(self, size=-1):
        time.sleep(0.01)
        return super().read(size)


@pytest.fixture
def downloads(monkeypatch):
    calls = []

    def urlopen(request, **kwargs):
        calls.append(request.full_url)
        return _SlowResponse(DATA)

    monkeypatch.setattr(model_store.urllib.request, "urlopen", urlopen)
    return calls


def test_overlapping_requests_share_one_download(tmp_path, downloads):
    results = []

    def load():
        try:
            results.append(model_store.ensure_model(SPEC, tmp_path).read_bytes() == DATA)
        except Exception as exc:
            results.append(exc)

    threads = [threading.Thread(target=load) for _ in range(4)]
    for thread in threads:
        thread.start()
        time.sleep(0.01)
    for thread in threads:
        thread.join(10)
    assert results == [True] * 4
    assert len(downloads) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["fake.tflite"]


def test_another_process_downloading_cannot_touch_our_partial_file(tmp_path, downloads):
    # A second process shares the folder but not the lock: a leftover or
    # in-progress file under the plain temporary name must not be ours.
    other = tmp_path / "fake.tmp"
    other.write_bytes(b"someone else's partial download")
    assert model_store.ensure_model(SPEC, tmp_path).read_bytes() == DATA
    assert other.read_bytes() == b"someone else's partial download"


def test_a_bad_cached_file_is_deleted_so_the_next_start_recovers(tmp_path, downloads):
    (tmp_path / "fake.tflite").write_bytes(b"corrupt")
    with pytest.raises(model_store.ModelIntegrityError):
        model_store.ensure_model(SPEC, tmp_path)
    assert model_store.ensure_model(SPEC, tmp_path).read_bytes() == DATA


def test_a_bad_download_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(
        model_store.urllib.request, "urlopen", lambda *a, **k: _SlowResponse(b"x" * len(DATA))
    )
    with pytest.raises(model_store.ModelIntegrityError):
        model_store.ensure_model(SPEC, tmp_path)
    assert list(tmp_path.iterdir()) == []
