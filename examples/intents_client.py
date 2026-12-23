"""Listens to what the hands do. A start for your own robot, lamp or game.

    uv run holocontrol --cursor-debug --two-hands --intents
    uv run python examples/intents_client.py

Whatever moves because of these messages has to stop by itself when they stop coming:
the camera may freeze, the program may crash. That is what the timeout is for. This is a
way to steer things, no emergency stop and no safety function.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

DEFAULT = Path.home() / "Library" / "Application Support" / "HoloControl" / "intents.sock"
TIMEOUT = 0.3  # seconds without a message: stop


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(path)
        connection.settimeout(TIMEOUT)
        waiting, stopped = b"", False
        while True:
            try:
                data = connection.recv(65536)
            except TimeoutError:
                if not stopped:
                    print("STOP: nothing heard")
                stopped = True
                continue
            except OSError:
                data = b""
            if not data:
                print("STOP: HoloControl has ended")
                return 0
            stopped = False
            *lines, waiting = (waiting + data).split(b"\n")
            for line in lines:
                message = json.loads(line)
                if message["type"] != "state":
                    print(message)
                elif message["pressed"]:
                    print(f"pressed at {message.get('x', 0):.2f}, {message.get('y', 0):.2f}")


if __name__ == "__main__":
    raise SystemExit(main())
