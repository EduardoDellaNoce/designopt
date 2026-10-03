"""Git ownership and Python-workspace source-state queries.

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
    """

    root: Path
    workspace: Path

    @property
    def prefix(self) -> str:
        """Return the product's relative Git path, or '.' for a standalone tree."""
        return self.workspace.relative_to(self.root).as_posix()

    def git(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run a read-only Git query from the owning root with captured text output."""
        return subprocess.run(
            ("git", "-c", f"safe.directory={self.root.as_posix()}", *arguments),
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
        )

    def identity(self) -> dict[str, str | bool | None]:
        """Report commit and cleanliness scoped to this product subtree."""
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
    """Discover the nearest Git tree owning a combined or standalone workspace.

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
    """Return scoped source identity, retaining discovery failures as dirty evidence."""
    try:
        return discover_repository(workspace).identity()
    except (OSError, RuntimeError) as error:
        return {"commit": None, "dirty": True, "error": str(error)}
