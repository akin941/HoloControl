"""Entry point shim.  The implementation lives in holocontrol.app."""
from __future__ import annotations

from holocontrol.app.cli import main

__all__ = ["main"]


if __name__ == "__main__":
    main()
