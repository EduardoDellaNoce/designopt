# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select the Python versions for the runtime checks from the declared project support.

Each buildable project declares its supported Python versions in ``requires-python``, and
projects can declare different ranges. A runtime check includes only the projects whose
range accepts that runtime. The dependency installation still checks the declarations that
a runtime does not accept.

An open range, such as ``">=3.12"``, has no upper end. The selection then stops at the
running interpreter or at the highest minor version that the range names, whichever is
higher. No test can qualify an interpreter release that does not exist yet. Thus the
selection cannot establish support for future releases.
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
    """Return the ``requires-python`` value of each buildable workspace project.

    Parameters
    ----------
    workspace : pathlib.Path
        Workspace root.

    Returns
    -------
    dict of str to str
        Specification per canonical distribution name. A project without
        ``requires-python`` maps to ``""``, which accepts every version.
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
    """Return the projects whose declared Python range accepts ``runtime``.

    Parameters
    ----------
    specifications : mapping of str to str
        ``requires-python`` specification per distribution name.
    runtime : str
        Python version, such as ``"3.13"``.

    Returns
    -------
    tuple of str
        Accepted distribution names, in mapping order. Acceptance does not prove that the
        dependencies of a project install on that runtime.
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
    """Return the Python minor versions that at least one declared range accepts.

    Parameters
    ----------
    specifications : mapping of str to str
        ``requires-python`` specification per distribution name, such as
        ``">=3.12,<3.15"``.
    current : tuple of (int, int) or None, default=None
        Major and minor version of the running interpreter. None reads
        :data:`sys.version_info`.

    Returns
    -------
    tuple of str
        Minor versions, such as ``"3.12"``, in numeric order.

    Notes
    -----
    For each specification, the candidates are ``major.0`` through ``major.N`` of the current
    major version. ``N`` is the largest minor version that the specification names, or the
    current minor version if that is larger. The specification then filters its candidates.
    Thus a bounded range, such as ``">=3.12,<3.15"``, gives 3.12, 3.13, and 3.14, and an
    open range stops at ``major.N`` (see the module docstring).

    Only ``major.minor`` candidates are tested, so a patch-level lower bound, such as
    ``">=3.12.1"``, excludes its own minor version. Every workspace project declares
    minor-level bounds.
    """
    major, current_minor = sys.version_info[:2] if current is None else current
    selected: set[Version] = set()
    for specification in specifications.values():
        constraint = SpecifierSet(specification)
        named_minors = (Version(item.version.removesuffix(".*")).minor for item in constraint)
        highest_minor = max([current_minor, *named_minors])
        candidates = [Version(f"{major}.{minor}") for minor in range(highest_minor + 1)]
        selected.update(constraint.filter(candidates))
    return tuple(str(version) for version in sorted(selected))
