# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Own a temporary X-Ray export folder until all output files are written.

The module commits complete output through a directory rename. It removes incomplete staged
output on failure.
The controller retains figure rendering and scientific export decisions.
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from designoptpy.core.io.outputs import rename_staged


@contextmanager
def _staged_export(folder: Path) -> Iterator[Path]:
    """Yield an owned export folder and commit it after its writers finish.

    Parameters
    ----------
    folder : pathlib.Path
        New destination folder. Its parent is created when needed.

    Yields
    ------
    pathlib.Path
        Unique temporary folder in the destination's parent.

    Raises
    ------
    FileExistsError
        If the final destination already exists before staging starts.
    OSError
        If allocation, commitment, or cleanup fails.

    Notes
    -----
    Reject an existing destination before allocating staging. Rename the complete folder
    after the writers finish. The finally block owns staging cleanup from allocation onward,
    including cancellation and unexpected writer failures. Staging and destination share a
    parent so commitment uses a directory rename rather than copying partially completed
    files. Exceptions raised by writers propagate after cleanup. No byte limit applies: a
    full disk raises ``OSError`` from the writer, and the cleanup removes the staging folder.
    """
    if folder.exists():
        raise FileExistsError(f"X-Ray save destination already exists: {folder}")
    root = folder.parent
    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".{folder.name}.{uuid.uuid4().hex}.stage"
    staging.mkdir()
    try:
        yield staging
        rename_staged(staging, folder)
    finally:
        if staging.exists() and staging.resolve().parent == root.resolve():
            shutil.rmtree(staging)
