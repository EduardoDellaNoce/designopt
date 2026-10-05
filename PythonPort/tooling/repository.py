"""Select current workspace source and identify its contents without version control.

Exclude local state and generated output. Hash sorted relative paths and file contents.
This identifies the bytes checked, including source additions and deletions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

SOURCE_IDENTITY_SCHEME = "workspace-files-sha256-v1"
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
    Exclude bytecode and installed package metadata at every depth.
    Project-level output names are handled separately to preserve source namespaces.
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
    Exclude names selected by excluded_source_name and docs/_build output.
    Outside project src and tests trees, exclude named output directories and local settings.
    Exclude root names starting .env., .coverage., .nox-, .pytest-, or .venv-.
    Outside src and tests trees, a directory with pyvenv.cfg is an environment.
    Ordinary source subpackages named build, env, or site remain included.
    Reject directory links instead of following aliases or possible cycles.
    Contained file links are copied and hashed as their current file bytes.
    """
    root = workspace.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Workspace source is not a directory: {root}")
    selected: list[Path] = []

    def visit(directory: Path, *, owned_source: bool = False) -> None:
        """Walk one contained directory after applying local-state exclusions."""
        project_root = directory == root or (directory / "pyproject.toml").is_file()
        for entry in sorted(directory.iterdir()):
            relative = entry.relative_to(root)
            project_output = not owned_source and (
                entry.name in GENERATED_PROJECT_DIRECTORY_NAMES
                or entry.name.startswith((".env.", ".coverage.", ".nox-", ".pytest-", ".venv-"))
            )
            if (
                excluded_source_name(entry.name)
                or project_output
                or relative.as_posix() == "docs/_build"
            ):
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
    return tuple(sorted(selected, key=lambda path: path.relative_to(root).as_posix()))


def source_inventory(workspace: Path) -> list[dict[str, str | int]]:
    """Return relative file paths, SHA-256 hashes, and byte sizes for selected source.

    SHA-256 means Secure Hash Algorithm with a 256-bit digest.
    Stream each file once so its digest and size describe the same read.
    """
    root = workspace.resolve(strict=True)
    inventory: list[dict[str, str | int]] = []
    for path in workspace_source_files(root):
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
                size += len(block)
        inventory.append(
            {"file": path.relative_to(root).as_posix(), "sha256": digest.hexdigest(), "size": size}
        )
    return inventory


def copy_workspace_source(workspace: Path, destination: Path) -> Path:
    """Copy selected current bytes into a new source candidate outside the workspace.

    Use the same scope as source identity. Preserve relative paths and file metadata.
    Require a fresh destination so existing files cannot become untested candidate inputs.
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


def repository_identity(workspace: Path) -> dict[str, str | int]:
    """Return a content identity for current selected source, independent of its location.

    Hash the canonical sorted file inventory. Relative paths detect renames and deletions.
    File digests detect edits. Excluded caches and reports do not change this identity.
    The digest describes current source; it does not compare version-control history.
    """
    inventory = source_inventory(workspace)
    encoded = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "scheme": SOURCE_IDENTITY_SCHEME,
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "file_count": len(inventory),
    }
