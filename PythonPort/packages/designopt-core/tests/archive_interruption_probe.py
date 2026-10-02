"""Terminate a controlled archive update after its public destination moves.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from designopt.core.io import archive_files


class InterruptingPath(type(Path())):
    """Inject process death at the move of the caller's completed Files destination."""

    def replace(self, target: str | Path) -> Path:
        """Complete the controlled destination move, then exit without cleanup."""
        moved = super().replace(target)
        if self == Path(sys.argv[1]) / "Files":
            os._exit(73)
        return moved


def main() -> None:
    """Attempt one uncommitted addition using the caller-supplied path collaborator."""
    archive_files(InterruptingPath(sys.argv[1]), ("uncommitted.txt",), (Path(sys.argv[2]),))


if __name__ == "__main__":
    main()
