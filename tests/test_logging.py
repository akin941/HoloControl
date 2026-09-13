"""Tests for holocontrol.logging_setup (T25)."""

from __future__ import annotations

import logging
import threading

import numpy as np

from holocontrol.logging_setup import RingBufferHandler, log_event


def _fresh_logger(name: str, handler: RingBufferHandler) -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.handlers = [handler]
    return log


def test_record_is_valid_with_the_expected_keys():
    buf = RingBufferHandler()
    log = _fresh_logger("test.keys", buf)
    log_event("session", "hello", logger=log)
    records = buf.records_since(0)
    assert len(records) == 1
    r = records[0]
    for key in ("t", "level", "src", "msg", "seq"):
        assert key in r
    assert r["src"] == "session"
    assert r["msg"] == "hello"


def test_sequence_numbers_increase_monotonically():
    buf = RingBufferHandler()
    log = _fresh_logger("test.seq", buf)
    for i in range(5):
        log_event("session", f"event {i}", logger=log)
    seqs = [r["seq"] for r in buf.records_since(0)]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == 5


def test_ring_buffer_drops_the_oldest_beyond_capacity():
    buf = RingBufferHandler(capacity=3)
    log = _fresh_logger("test.capacity", buf)
    for i in range(5):
        log_event("session", f"event {i}", logger=log)
    records = buf.records_since(0)
    assert len(records) == 3
    assert [r["msg"] for r in records] == ["event 2", "event 3", "event 4"]


def test_records_since_returns_only_newer_records():
    buf = RingBufferHandler()
    log = _fresh_logger("test.since", buf)
    for i in range(5):
        log_event("session", f"event {i}", logger=log)
    all_records = buf.records_since(0)
    cutoff = all_records[2]["seq"]
    newer = buf.records_since(cutoff)
    assert [r["msg"] for r in newer] == ["event 3", "event 4"]


def test_records_since_respects_the_limit():
    buf = RingBufferHandler()
    log = _fresh_logger("test.limit", buf)
    for i in range(10):
        log_event("session", f"event {i}", logger=log)
    limited = buf.records_since(0, limit=3)
    assert len(limited) == 3
    assert [r["msg"] for r in limited] == ["event 7", "event 8", "event 9"]


def test_landmark_list_is_redacted_at_info():
    buf = RingBufferHandler()
    log = _fresh_logger("test.redact_list", buf)
    log_event("gesture", "frame", logger=log, points=[0.1] * 21)
    r = buf.records_since(0)[0]
    assert r["fields"]["points"] == "<redacted: bulk data>"


def test_numpy_array_is_redacted():
    buf = RingBufferHandler()
    log = _fresh_logger("test.redact_array", buf)
    log_event("vision", "frame", logger=log, frame=np.zeros((4, 4, 3)))
    r = buf.records_since(0)[0]
    assert r["fields"]["frame"] == "<redacted: bulk data>"


def test_bytes_are_redacted():
    buf = RingBufferHandler()
    log = _fresh_logger("test.redact_bytes", buf)
    log_event("vision", "frame", logger=log, blob=b"\x00\x01\x02")
    r = buf.records_since(0)[0]
    assert r["fields"]["blob"] == "<redacted: bulk data>"


def test_short_numeric_field_is_kept():
    buf = RingBufferHandler()
    log = _fresh_logger("test.keep_short", buf)
    log_event("cursor", "moved", logger=log, delta=[1.0, 2.0, 3.0])
    r = buf.records_since(0)[0]
    assert r["fields"]["delta"] == [1.0, 2.0, 3.0]


def test_redaction_emits_one_warning_and_does_not_raise():
    buf = RingBufferHandler()
    log = _fresh_logger("test.redact_warn", buf)
    warn_log = logging.getLogger("holocontrol.logging_setup")
    warn_log.propagate = False
    warn_log.handlers = [buf]
    warn_log.setLevel(logging.WARNING)

    log_event("gesture", "frame", logger=log, points=[0.1] * 21)

    records = buf.records_since(0)
    warnings = [r for r in records if r["level"] == "WARNING"]
    assert len(warnings) == 1
    assert "redacted" in warnings[0]["msg"]


def test_debug_level_allows_bulk_fields():
    buf = RingBufferHandler()
    log = _fresh_logger("test.debug_bulk", buf)
    log_event("gesture", "frame", logger=log, level=logging.DEBUG, points=[0.1] * 21)
    r = buf.records_since(0)[0]
    assert r["fields"]["points"] == [0.1] * 21


def test_ring_buffer_is_thread_safe():
    buf = RingBufferHandler(capacity=10_000)
    log = _fresh_logger("test.threads", buf)

    def worker(n: int) -> None:
        for i in range(200):
            log_event("session", f"w{n}-{i}", logger=log)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    records = buf.records_since(0, limit=1000)
    assert len(records) == 800
    seqs = [r["seq"] for r in records]
    assert len(set(seqs)) == 800  # no duplicate/lost sequence numbers
