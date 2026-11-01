# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select current workspace source files without version control.

Exclude local state and generated output. The documentation check reads the selected
Markdown files, and the package checks copy the selected files into a private candidate.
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
    """Return whether a name denotes a cache or version-control metadata.

    Authored hidden files and archive resources are included.
    The function excludes bytecode and installed package metadata at every depth.
    Project-level output names are handled separately to preserve source namespaces.

    Parameters
    ----------
    name : str
        One file or directory basename, compared case-sensitively with the exclusion policy.

    Returns
    -------
    bool
        True for cache, bytecode, installed metadata, or version-control names; False for
        other names.
    """
    return name in EXCLUDED_SOURCE_NAMES or name.endswith(
        (".pyc", ".pyo", ".egg-info", ".dist-info")
    )


def workspace_source_files(workspace: Path) -> tuple[Path, ...]:
    """Return selected current files beneath a complete workspace directory.

    Parameters
    ----------
    workspace : pathlib.Path
        Existing source root. Version-control metadata is unnecessary.

    Returns
    -------
    tuple of pathlib.Path
        Source files in relative-path order.

    Raises
    ------
    ValueError
        If selected links leave the root or directory links can alias source.

    Notes
    -----
    The function excludes names selected by excluded_source_name.
    Outside project src and tests trees, it excludes named output directories and local
    settings. It also excludes names starting .env., .coverage., .nox-, .pytest-, or .venv-.
    Outside src and tests trees, a directory with pyvenv.cfg is an environment.
    Ordinary source subpackages named build, env, or site remain included.
    The function rejects directory links instead of following aliases or possible cycles.
    Contained file links are copied and hashed as their current file bytes.
    """
    root = workspace.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Workspace source is not a directory: {root}")
    selected: list[Path] = []

    def visit(directory: Path, *, owned_source: bool = False) -> None:
        """Walk one contained directory after applying local-state exclusions.

        Parameters
        ----------
        directory : Path
            Contained directory to scan. Selected paths accumulate in the enclosing selected
            list.
        owned_source : bool, optional
            Whether this directory is inside project src or tests. False applies
            output/environment exclusions.

        Returns
        -------
        None
            No return value.
        """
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
        """Return a forward-slash relative source path for stable inventory ordering.

        Parameters
        ----------
        path : Path
            Selected source file contained in the enclosing resolved workspace root.

        Returns
        -------
        str
            a forward-slash relative source path for stable inventory ordering.
        """
        return path.relative_to(root).as_posix()

    return tuple(sorted(selected, key=relative_source_path))


def copy_workspace_source(workspace: Path, destination: Path) -> Path:
    """Copy selected current bytes into a new source candidate outside the workspace.

    The function uses the selection of ``workspace_source_files`` and preserves relative paths
    and file metadata. It requires a fresh destination, so existing files cannot become
    untested candidate inputs.

    Parameters
    ----------
    workspace : Path
        Existing authored workspace root. Source selection does not require Git metadata.
    destination : Path
        Fresh destination outside workspace. Existing destinations are rejected.

    Returns
    -------
    Path
        The supplied destination path after all selected files and their metadata are
        copied.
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
