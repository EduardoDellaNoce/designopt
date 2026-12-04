# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select the current workspace source files without version-control metadata.

The selection reads the folder tree, so it works without Git. It leaves out caches,
version-control folders, environments, local settings, and generated output. Inside the
``src`` and ``tests`` folders of a project, only cache, bytecode, installed-metadata, and
version-control names are left out, so that a source subpackage named, for example,
``build`` stays selected. The documentation checks read the selected Markdown files, and the
package checks copy the selected files into a private candidate.

A folder link is rejected, not followed, because it can alias source or form a cycle. A
file link that stays inside the workspace is selected as its current bytes.
"""

from __future__ import annotations

import shutil
from pathlib import Path

EXCLUDED_SOURCE_NAMES = frozenset(
    {
        ".cache",
        ".git",
        ".grimp_cache",
        ".hg",
        ".hypothesis",
        ".import_linter_cache",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".svn",
        "__pycache__",
    }
)
GENERATED_PROJECT_DIRECTORY_NAMES = frozenset(
    {
        ".artifacts",
        ".coverage",
        ".cursor",
        ".env",
        ".envrc",
        ".idea",
        ".isolated",
        ".mpl-cache",
        ".mplconfig",
        ".nox",
        ".pypirc",
        ".pytest-tmp",
        ".tox",
        ".uv-cache",
        ".venv",
        ".vscode",
        ".wheelcheck",
        "__pypackages__",
        "artifacts",
        "build",
        "coverage.xml",
        "dist",
        "env",
        "ENV",
        "htmlcov",
        "node_modules",
        "reports",
        "RESULTS",
        "site",
        "venv",
    }
)


def excluded_source_name(name: str) -> bool:
    """Return whether a file or folder name is a cache, bytecode, or version-control name.

    These names are left out at every depth, also inside ``src`` and ``tests``. Authored hidden
    files are kept.

    Parameters
    ----------
    name : str
        One base name. The comparison is case-sensitive.

    Returns
    -------
    bool
        True for a name in ``EXCLUDED_SOURCE_NAMES`` or a name that ends in ``.pyc``,
        ``.pyo``, ``.egg-info``, or ``.dist-info``.
    """
    return name in EXCLUDED_SOURCE_NAMES or name.endswith(
        (".pyc", ".pyo", ".egg-info", ".dist-info")
    )


def workspace_source_files(workspace: Path) -> tuple[Path, ...]:
    """Return the selected source files below a workspace root.

    Outside the ``src`` and ``tests`` folders of a project, the function also leaves out the
    names in ``GENERATED_PROJECT_DIRECTORY_NAMES``, names that start with ``.env.``,
    ``.coverage.``, ``.nox-``, ``.pytest-``, or ``.venv-``, and each folder that holds a
    ``pyvenv.cfg`` file (a virtual environment).

    Parameters
    ----------
    workspace : pathlib.Path
        Existing workspace root.

    Returns
    -------
    tuple of pathlib.Path
        Absolute file paths, sorted by their relative path with forward slashes.

    Raises
    ------
    ValueError
        If the root is not a folder, a selected entry resolves outside the root, a selected
        folder is a symbolic link or a junction, or a selected entry is neither a file nor a
        folder.
    FileNotFoundError
        If the root or the target of a selected link does not exist.
    """
    root = workspace.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Workspace source is not a directory: {root}")
    selected: list[Path] = []

    def visit(directory: Path, *, owned_source: bool = False) -> None:
        """Select the files below ``directory``; ``owned_source`` marks a src or tests tree."""
        project_root = directory == root or (directory / "pyproject.toml").is_file()
        for entry in sorted(directory.iterdir()):
            relative = entry.relative_to(root)
            project_output = not owned_source and (
                entry.name in GENERATED_PROJECT_DIRECTORY_NAMES
                or entry.name.startswith((".env.", ".coverage.", ".nox-", ".pytest-", ".venv-"))
            )
            if excluded_source_name(entry.name) or project_output:
                continue
            resolved = entry.resolve(strict=True)
            if not resolved.is_relative_to(root):
                raise ValueError(f"Candidate source leaves the workspace: {relative}")
            if entry.is_dir():
                if entry.is_symlink() or entry.is_junction():
                    raise ValueError(f"Candidate source directory is linked: {relative}")
                if owned_source or not (entry / "pyvenv.cfg").is_file():
                    visit(
                        entry,
                        owned_source=owned_source
                        or (project_root and entry.name in {"src", "tests"}),
                    )
            elif entry.is_file():
                selected.append(entry)
            else:
                raise ValueError(f"Candidate source is not a regular file: {relative}")

    visit(root)

    def relative_source_path(path: Path) -> str:
        """Return the path relative to the root, with forward slashes, as the sort key."""
        return path.relative_to(root).as_posix()

    return tuple(sorted(selected, key=relative_source_path))


def copy_workspace_source(workspace: Path, destination: Path) -> Path:
    """Copy the selected source files into a new candidate folder outside the workspace.

    The destination must not exist, so that no earlier file can become an untested part of the
    candidate. The copy keeps relative paths and file metadata.

    Parameters
    ----------
    workspace : pathlib.Path
        Existing workspace root.
    destination : pathlib.Path
        New folder outside the workspace.

    Returns
    -------
    pathlib.Path
        ``destination``, after every selected file is copied.

    Raises
    ------
    ValueError
        If ``destination`` is inside the workspace, or for a selection error (see
        :func:`workspace_source_files`).
    FileExistsError
        If ``destination`` already exists.
    """
    root = workspace.resolve(strict=True)
    sources = workspace_source_files(root)
    if destination.resolve().is_relative_to(root):
        raise ValueError("Candidate destination must be outside the source workspace")
    destination.mkdir(parents=True, exist_ok=False)
    for source in sources:
        relative = source.relative_to(root)
        if not source.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"Candidate source leaves the workspace: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return destination
