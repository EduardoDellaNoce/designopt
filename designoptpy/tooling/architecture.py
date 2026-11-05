# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the import-contract check reads the selected workspace source.

Import Linter (the ``lint-imports`` command) checks the dependency directions that
``pyproject.toml`` declares, for example that no library imports the X-Ray application. It
finds each package through Python's import search path, the folders that Python searches
when it imports a module. If the active environment installed another checkout, Import
Linter would check that other source and its verdict would not describe this workspace.

This module compares the folder from which Python imports each declared import root with the
``src`` folder of its workspace project. The static quality runner calls it before
``lint-imports``. An editable installation, which imports directly from the working source
tree, satisfies the check.

The declared contracts allow only upward edges toward ``designoptpy.core`` and the X-Ray edges
to SSO and core, so a dependency cycle between distributions cannot pass them. A separate
cycle check is therefore unnecessary.
"""

from __future__ import annotations

import argparse
import importlib.util
from collections.abc import Sequence
from pathlib import Path

from tooling.workspace import WorkspaceProject, discover_workspace


def _check_source_locations(projects: Sequence[WorkspaceProject]) -> None:
    """Reject import roots that do not resolve to the selected workspace's source projects.

    Parameters
    ----------
    projects : sequence of WorkspaceProject
        Buildable workspace projects with their declared import roots, such as
        ``designoptpy.core``.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If Python would import an import root from a folder other than
        ``<project>/src/<import path>``. The message names the import root.

    Notes
    -----
    ``importlib.util.find_spec`` returns the locations from which Python would load a
    package without running the package body. A namespace package, such as ``designoptpy``,
    can list several locations; the expected source folder must be one of them.
    """
    for project in projects:
        for root in project.import_roots:
            spec = importlib.util.find_spec(root)
            expected = (project.root / "src" / root.replace(".", "/")).resolve()
            locations = (
                {Path(path).resolve() for path in spec.submodule_search_locations}
                if spec is not None and spec.submodule_search_locations is not None
                else set()
            )
            if expected not in locations:
                raise ValueError(f"Install the selected workspace in editable mode: {root}")


def main(argv: Sequence[str] | None = None) -> int:
    """Check the import locations of the workspace source projects and return a status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments. ``--root`` selects the workspace; it defaults to the folder
        that contains ``tooling``. None reads the process arguments.

    Returns
    -------
    int
        Zero when every import root resolves to its workspace source folder. One when the
        workspace has no source project, when discovery fails, or when an import root
        resolves elsewhere; the printed message names the reason.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    options = parser.parse_args(argv)
    try:
        projects = tuple(
            project
            for project in discover_workspace(options.root.resolve())
            if project.buildable and project.import_roots
        )
        if not projects:
            raise ValueError("Workspace discovery found no source projects")
        _check_source_locations(projects)
    except (ImportError, OSError, ValueError) as error:
        print(f"Import source check failed: {error}")
        return 1
    roots = sorted(root for project in projects for root in project.import_roots)
    print(f"Import Linter reads the selected workspace source for: {', '.join(roots)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
