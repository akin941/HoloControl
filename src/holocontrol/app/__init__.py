"""Application layer: session pipeline, OS output wiring and the CLI.

The layers below (vision, gestures, cursor, platform) stay independent and
pure.  This package is where they are composed:

* ``session.py`` -- the per-frame pipeline as a class, driven by hands and
  timestamps.  No camera, no window, no OS input: it is what the live loop,
  the replay tool and the tests all call.
* ``outputs.py`` -- real cursor and button wiring, including the emergency
  release policy and the dry-run fakes.
* ``loop.py``    -- the live loop: camera, window, keyboard, trace.
* ``cli.py``     -- argument parsing and mode dispatch.
"""

from __future__ import annotations
