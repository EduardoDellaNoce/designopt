"""Select Python runtime checks from each distribution's declared compatibility.

Projects can declare different Python ranges. A selected runtime includes only projects
that accept it. Their dependency installations still check incompatible declarations.
Open ranges select through the running interpreter and the declared boundary versions.
This selection cannot establish support for future interpreter releases.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.version import Version

from tooling.workspace import discover_workspace


def declared_python_support(workspace: Path) -> dict[str, str]:
    """Return the Python requirement declared by each buildable workspace project.

    Parameters
    ----------
    workspace : pathlib.Path
        Workspace containing distribution metadata.

    Returns
    -------
    dict of str to str
        Distribution names and their independent requires-python specifications.
    """
    return {
        project.name: str(
            tomllib.loads((project.root / "pyproject.toml").read_text(encoding="utf-8"))[
                "project"
            ].get("requires-python", "")
        )
        for project in discover_workspace(workspace)
        if project.buildable
    }


def compatible_projects(specifications: Mapping[str, str], runtime: str) -> tuple[str, ...]:
    """Return projects whose declared Python range includes the selected runtime.

    Parameters
    ----------
    specifications : mapping of str to str
        Distribution names and requires-python specifications.
    runtime : str
        Selected Python version such as 3.13.

    Returns
    -------
    tuple of str
        Eligible distribution names. Eligibility does not prove dependency compatibility.
    """
    return tuple(
        name
        for name, specification in specifications.items()
        if SpecifierSet(specification).contains(runtime)
    )


def selected_python_versions(
    specifications: Mapping[str, str],
    *,
    current: tuple[int, int] | None = None,
) -> tuple[str, ...]:
    """Return selected runtimes from declared bounds and the current interpreter.

    Parameters
    ----------
    specifications : mapping of str to str
        Independent distribution compatibility ranges.
    current : tuple of int and int or None, optional
        Current major and minor version. None reads the running interpreter.

    Returns
    -------
    tuple of str
        Selected compatible runtimes in numeric order. Patch bounds use an explicit
        compatible patch version instead of an ambiguous minor-version label.

    Notes
    -----
    Expand minor versions between declared minor bounds. Compatible-release bounds
    provide their implied upper endpoint. Major wildcards select the supplied current
    interpreter. Open ranges do not qualify untested future interpreter releases.
    """
    current = sys.version_info[:2] if current is None else current
    selected: set[Version] = set()
    for specification in specifications.values():
        constraint = SpecifierSet(specification)
        points: set[tuple[int, int]] = set()
        patch_boundaries: dict[tuple[int, int], set[int]] = {}
        if constraint.contains(f"{current[0]}.{current[1]}"):
            points.add(current)
        for item in constraint:
            version = Version(item.version.removesuffix(".*"))
            if len(version.release) < 2:
                continue
            major, minor = version.release[:2]
            points.add((major, minor))
            patch = version.release[2] if len(version.release) > 2 else 0
            patch_boundaries.setdefault((major, minor), set()).update((patch, patch + 1))
            if item.operator == "<" and minor:
                points.add((major, minor - 1))
            if item.operator == "~=":
                if len(version.release) > 2:
                    points.add((major, minor + 1))
                elif major == current[0]:
                    points.add(current)
        for major in {point[0] for point in points}:
            minors = [point[1] for point in points if point[0] == major]
            for minor in range(min(minors), max(minors) + 1):
                patches = {0, *patch_boundaries.get((major, minor), ())}
                for patch in sorted(patches):
                    candidate = Version(f"{major}.{minor}.{patch}" if patch else f"{major}.{minor}")
                    if constraint.contains(candidate):
                        selected.add(candidate)
                        break
    return tuple(str(version) for version in sorted(selected))
