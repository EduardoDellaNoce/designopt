"""Own a temporary X-Ray export folder until all output files pass their byte limit.

Commit complete output through a directory rename. Remove incomplete staged output on failure.
The controller retains figure rendering and scientific export decisions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _staged_export(folder: Path, *, maximum_bytes: int) -> Iterator[Path]:
    """Yield an owned export folder and commit it after its writers finish.

    Parameters
    ----------
    folder : pathlib.Path
        New destination folder. Its parent is created when needed.
    maximum_bytes : int
        Largest combined file size, in bytes, accepted before commitment. The caller passes
        the positive domain limit ``maximum_output_bytes``.

    Yields
    ------
    pathlib.Path
        Unique temporary folder in the destination's parent.

    Raises
    ------
    FileExistsError
        If the final destination already exists before staging starts.
    ValueError
        If the combined written files exceed maximum_bytes.
    OSError
        If allocation, file inspection, commitment, or cleanup fails.

    Notes
    -----
    Reject an existing destination before allocating staging. Check the combined byte count
    after writing, then rename the complete folder. The finally block owns staging cleanup
    from allocation onward, including cancellation and unexpected writer failures. Staging
    and destination share a parent so commitment uses a directory rename rather than copying
    partially completed files. Exceptions raised by writers propagate after cleanup.
    """
    if folder.exists():
        raise FileExistsError(f"X-Ray save destination already exists: {folder}")
    root = folder.parent
    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".{folder.name}.{uuid.uuid4().hex}.stage"
    staging.mkdir()
    try:
        yield staging
        actual_bytes = sum(path.stat().st_size for path in staging.rglob("*") if path.is_file())
        if actual_bytes > maximum_bytes:
            raise ValueError(
                f"Box X-Ray save produced {actual_bytes:,} bytes; the configured "
                f"maximum_output_bytes is {maximum_bytes:,}"
            )
        staging.replace(folder)
    finally:
        if staging.exists() and staging.resolve().parent == root.resolve():
            shutil.rmtree(staging)
