# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select Python runtime checks from each distribution's declared compatibility.

Projects can declare different Python ranges. A selected runtime includes only projects
that accept it. Their dependency installations still check incompatible declarations.
Open ranges select through the running interpreter and the declared boundary versions.
This selection cannot establish support for future interpreter releases.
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
    """Return the Python minor versions that the declared ranges accept, up to known bounds.

    Parameters
    ----------
    specifications : mapping of str to str
        Distribution names and their requires-python specifications, such as
        ``">=3.12,<3.15"``.
    current : tuple of int and int or None, optional
        Major and minor version of the running interpreter. None reads it from
        :data:`sys.version_info`.

    Returns
    -------
    tuple of str
        Minor versions such as ``"3.12"``, in numeric order, that at least one specification
        accepts.

    Notes
    -----
    The candidates are ``major.0`` through ``major.N`` of the current major version. ``N`` is
    the largest minor version that a specification names or the current minor version,
    whichever is larger. A SpecifierSet (the parsed form of a requires-python value) then
    filters the candidates. A bounded range, such as ``">=3.12,<3.15"``, gives 3.12, 3.13,
    and 3.14. An open range, such as ``">=3.12"``, stops at the running interpreter, because
    no test can qualify an interpreter release that does not exist yet.

    Limitations: only ``major.minor`` candidates are tested, so a patch-level lower bound,
    such as ``">=3.12.1"``, excludes its own minor version. Every workspace project declares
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
