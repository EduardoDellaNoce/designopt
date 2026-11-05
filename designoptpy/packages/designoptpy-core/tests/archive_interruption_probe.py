# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Interrupt a controlled archive update after the destination move.

The supplied path object terminates the process before cleanup. The recovery test can then
examine the next archive update.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from designoptpy.core.io import archive_files


class InterruptingPath(type(Path())):
    """Terminate the process after moving the caller's completed ``Files`` destination."""

    def replace(self, target: str | Path) -> Path:
        """Move a destination and terminate the probe at the controlled interruption.

        Parameters
        ----------
        target : str | Path
            Destination path accepted by Path.replace.

        Returns
        -------
        Path
            Replacement Path except when moving the requested Files directory, which exits the
            process with status 73.

        Notes
        -----
        Forced exit bypasses cleanup and models a process interruption after the completed
        destination move. The enclosing test inspects recovery in another process.
        """
        moved = super().replace(target)
        if self == Path(sys.argv[1]) / "Files":
            os._exit(73)
        return moved


def main() -> None:
    """Start an archive update that interrupts the destination swap.

    No input arguments.

    Returns
    -------
    None
        No value on normal return; the controlled move normally terminates the process with status
        73.

    Notes
    -----
    No function arguments. sys.argv[1] names the run directory and sys.argv[2] names the search
    directory containing uncommitted.txt. The script is only a subprocess fixture.
    """
    archive_files(InterruptingPath(sys.argv[1]), ("uncommitted.txt",), (Path(sys.argv[2]),))


if __name__ == "__main__":
    main()
