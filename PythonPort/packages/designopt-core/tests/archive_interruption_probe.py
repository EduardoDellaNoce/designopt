"""Interrupt a controlled archive update after the destination move.

The injected path collaborator terminates the process before cleanup. The recovery test
can then examine the next archive update.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from designopt.core.io import archive_files


class InterruptingPath(type(Path())):
    """Terminate the process after moving the caller's completed ``Files`` destination."""

    def replace(self, target: str | Path) -> Path:
        """Complete the destination move, then terminate the process before cleanup."""
        moved = super().replace(target)
        if self == Path(sys.argv[1]) / "Files":
            os._exit(73)
        return moved


def main() -> None:
    """Attempt an archive addition with the supplied path collaborator that interrupts
    the destination move.
    """
    archive_files(InterruptingPath(sys.argv[1]), ("uncommitted.txt",), (Path(sys.argv[2]),))


if __name__ == "__main__":
    main()
