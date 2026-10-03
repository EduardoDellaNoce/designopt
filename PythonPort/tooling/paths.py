"""Resolve retained files inside their declared evidence directory.

Resolve links before checking containment so verification uses the actual file location.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from pathlib import Path


def contained_path(root: Path, candidate: Path, *, require_file: bool = False) -> Path:
    """Resolve a retained path and reject links outside its declared root.

    Parameters
    ----------
    root : pathlib.Path
        Existing owning directory.
    candidate : pathlib.Path
        Existing candidate, including a possible symbolic link or junction.
    require_file : bool, default=False
        Whether the candidate must be a regular file.

    Returns
    -------
    pathlib.Path
        Resolved path contained in the resolved root.

    Raises
    ------
    ValueError
        If the path escapes the root or is not a required regular file.
    OSError
        If resolution or inspection fails.

    Notes
    -----
    Resolve both paths before checking ancestry. This check rejects symbolic links and
    junctions
    whose targets escape the owning directory.

    A symbolic link refers to another filesystem path. A Windows junction redirects a
    directory to another directory.
    Resolving those links checks the target location rather than the written path alone.
    """
    owning_root = root.resolve(strict=True)
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(owning_root):
        raise ValueError("retained path escapes its owning root")
    if require_file and not resolved.is_file():
        raise ValueError("retained path must be a regular file")
    return resolved
