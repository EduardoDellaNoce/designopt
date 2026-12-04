# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Stage an X-Ray export folder, and publish it only when every file is complete.

The writers fill a staging folder: a uniquely named folder, with a leading dot, next to the
destination. After the writers finish, one folder rename gives the staging folder the
destination name. The staging folder and the destination share a parent, so the rename copies
no file data. Thus the destination appears only with the complete set of files. If a writer
or the rename fails, the staging folder is removed and the destination does not appear.

This module manages only the folder. The controller in :mod:`designoptpy.xray.gui` draws the
figures and selects the files to export.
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
    """Yield a staging folder, and rename it to ``folder`` when the ``with`` block succeeds.

    If the ``with`` block raises or is cancelled, or the rename fails, the staging folder is
    removed and the exception propagates. The module docstring explains the staging scheme.

    Parameters
    ----------
    folder : pathlib.Path
        Destination folder. It must not exist. Missing parent folders are created.

    Yields
    ------
    pathlib.Path
        Empty staging folder in the parent of ``folder``. Write all export files into it.

    Raises
    ------
    FileExistsError
        If ``folder`` exists before staging starts.
    OSError
        If a folder cannot be created, renamed, or removed. No size limit applies, so a full
        disk raises ``OSError`` from the writer.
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
