"""Find the owning Git repository and report Python workspace source state.

Scope cleanliness checks to the product subtree, including when other products share the
repository.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RepositoryContext:
    """Owning Git root and the product subtree whose cleanliness is inspected.

    Parameters
    ----------
    root, workspace : pathlib.Path
        Resolved Git root and contained Python product root.

    Notes
    -----
    Keep the owning repository and inspected subtree together so Git queries use a consistent scope.
    A dataclass generates initialization for the two path fields.
    Its frozen setting prevents field reassignment; slots reserve declared attribute storage.
    """

    root: Path
    workspace: Path

    @property
    def prefix(self) -> str:
        """Return the workspace path relative to its Git root.

        Return a dot when the workspace itself is the repository root.
        """
        return self.workspace.relative_to(self.root).as_posix()

    def git(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run a read-only Git query from the owning root and capture its text output.

        Set safe.directory for this root without changing the user Git configuration.
        """
        return subprocess.run(
            ("git", "-c", f"safe.directory={self.root.as_posix()}", *arguments),
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
        )

    def identity(self) -> dict[str, str | bool | None]:
        """Return the source commit and workspace cleanliness evidence.

        Restrict Git status to the product subtree. Record query failures as dirty
        source state.

        A commit identifies a saved Git revision. Dirty source contains uncommitted
        changes in the inspected workspace.
        """
        commit = self.git("rev-parse", "HEAD")
        status = self.git("status", "--porcelain", "--untracked-files=all", "--", self.prefix)
        if commit.returncode or status.returncode:
            return {
                "commit": None,
                "dirty": True,
                "error": (commit.stderr or status.stderr).strip() or "Git identity failed",
            }
        return {
            "commit": commit.stdout.strip(),
            "dirty": bool(status.stdout.strip()),
            "error": None,
        }


def discover_repository(workspace: Path) -> RepositoryContext:
    """Find the nearest Git repository that contains the workspace.

    Parameters
    ----------
    workspace : pathlib.Path
        Existing Python product directory from which Git ownership is resolved.

    Returns
    -------
    RepositoryContext
        Owning root and the product-relative cleanliness scope.

    Raises
    ------
    RuntimeError
        If Git discovery fails or returns a root outside the workspace ancestry.

    Notes
    -----
    Ask Git for its top-level directory, then verify that the workspace lies inside that
    directory.
    """
    product = workspace.resolve(strict=True)
    result = subprocess.run(
        (
            "git",
            "-c",
            f"safe.directory={product.as_posix()}",
            "-c",
            f"safe.directory={product.parent.as_posix()}",
            "rev-parse",
            "--show-toplevel",
        ),
        cwd=product,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Git ownership discovery failed")
    root = Path(result.stdout.strip()).resolve(strict=True)
    if not product.is_relative_to(root):
        raise RuntimeError("Git root does not own the Python workspace")
    return RepositoryContext(root, product)


def repository_identity(workspace: Path) -> dict[str, str | bool | None]:
    """Return the commit and scoped source state for a workspace.

    If repository discovery fails, retain the error and mark the source as dirty
    (containing uncommitted source changes).
    """
    try:
        return discover_repository(workspace).identity()
    except (OSError, RuntimeError) as error:
        return {"commit": None, "dirty": True, "error": str(error)}
