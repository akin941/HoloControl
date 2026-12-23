"""Hands the messages of ``protocol/intents.py`` to other programs on this computer.

A Unix socket only this user can open. It is never reachable over a network, and nothing
is read from it: other programs can listen, not steer. A program too slow to listen is
let go, as old messages about a hand are worse than none.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import stat
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MOST_LISTENERS = 8
_WAITING_BYTES = 4096


class IntentSocketError(RuntimeError):
    """The socket cannot be made."""


class IntentSocket:
    def __init__(self, path: Path, hello: dict[str, Any]) -> None:
        self.path = path
        self._hello = _line(hello)
        self._listeners: list[socket.socket] = []
        try:
            # Before the umask below, or nobody could enter the folder.
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise IntentSocketError(f"cannot listen at {path}: {exc}") from exc
        _clear(path)
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        # Only for this user from the first moment on, not only after a chmod.
        before = os.umask(0o177)
        try:
            self._server.bind(str(path))
            self._made = _which(path)
        except OSError as exc:
            self._server.close()
            raise IntentSocketError(f"cannot listen at {path}: {exc}") from exc
        finally:
            os.umask(before)
        self._server.listen(_MOST_LISTENERS)
        self._server.setblocking(False)

    @property
    def listeners(self) -> int:
        return len(self._listeners)

    def publish(self, messages: list[dict[str, Any]]) -> None:
        """Never waits and never raises."""
        self._welcome()
        if not messages or not self._listeners:
            return
        data = b"".join(_line(m) for m in messages)
        for one in list(self._listeners):
            if not _sent(one, data):
                self._let_go(one)

    def _welcome(self) -> None:
        for _ in range(_MOST_LISTENERS):  # the others next time
            try:
                one, _ = self._server.accept()
            except OSError:
                return  # nobody more is waiting
            one.setblocking(False)
            with contextlib.suppress(OSError):
                # Little may wait on the way: what is heard late steers wrongly.
                one.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _WAITING_BYTES)
            with contextlib.suppress(OSError):
                one.shutdown(socket.SHUT_RD)  # whoever tries to talk is told at once
            if len(self._listeners) >= _MOST_LISTENERS or not _sent(one, self._hello):
                one.close()
                continue
            self._listeners.append(one)

    def _let_go(self, one: socket.socket) -> None:
        self._listeners.remove(one)
        one.close()
        logger.info("a program stopped listening, or was too slow")

    def close(self) -> None:
        for one in self._listeners:
            with contextlib.suppress(OSError):
                one.close()
        self._listeners.clear()
        self._server.close()
        with contextlib.suppress(OSError):
            if _which(self.path) == self._made:  # and not what somebody put there since
                self.path.unlink()


def _which(path: Path) -> tuple[int, int]:
    about = path.lstat()
    return about.st_dev, about.st_ino


def _line(message: dict[str, Any]) -> bytes:
    return json.dumps(message, separators=(",", ":")).encode() + b"\n"


def _sent(one: socket.socket, data: bytes) -> bool:
    """All or nothing: after half a message the rest would make no sense."""
    try:
        return one.send(data) == len(data)
    except OSError:
        return False


def _clear(path: Path) -> None:
    """Take away what a program that crashed has left. Nothing else."""
    try:
        kind = path.lstat().st_mode
    except FileNotFoundError:
        return
    except OSError as exc:
        raise IntentSocketError(f"cannot listen at {path}: {exc}") from exc
    if not stat.S_ISSOCK(kind):
        raise IntentSocketError(f"{path} exists and is no socket; it is left alone")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.2)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError:
            try:
                path.unlink()  # nobody is behind it any more
            except OSError as exc:
                raise IntentSocketError(f"cannot listen at {path}: {exc}") from exc
            return
        except OSError as exc:
            raise IntentSocketError(f"{path} is in use or not ours: {exc}") from exc
    raise IntentSocketError(f"another HoloControl is already listening at {path}")
