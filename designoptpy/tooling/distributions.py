# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Identify the buildable distributions and check their wheel and source archives.

The package checks build every buildable workspace project (:mod:`tooling.workspace` defines
the terms). A wheel is a built archive that pip installs directly. A source distribution
(sdist) holds the sources from which pip builds a wheel. The file name of each archive holds
the distribution name and version, so the names alone show whether a set of archives is
complete.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from packaging.utils import parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

from tooling.workspace import discover_workspace


@dataclass(frozen=True)
class Distribution:
    """Store one buildable distribution with its Nox session target and its test folders.

    Parameters
    ----------
    name : str
        Canonical distribution name.
    project : str
        Project folder relative to the workspace root, with forward slashes.
    target : str
        Short name used by the Nox sessions: ``name`` without the ``designoptpy-`` prefix.
    tests : tuple of str
        Behavior test folders. Empty for the metadata-only umbrella, which has no runtime
        suite.
    import_roots : tuple of str, default=()
        Import roots of the distribution.
    """

    name: str
    project: str
    target: str
    tests: tuple[str, ...]
    import_roots: tuple[str, ...] = ()


def discover_distributions(workspace: Path) -> tuple[Distribution, ...]:
    """Return the buildable workspace projects as distributions, in discovery order.

    Parameters
    ----------
    workspace : pathlib.Path
        Workspace root.

    Returns
    -------
    tuple of Distribution
        One entry per buildable project. Development members are left out.

    Raises
    ------
    ValueError
        If the workspace metadata is invalid (see
        :func:`tooling.workspace.discover_workspace`).
    """
    result = []
    for project in discover_workspace(workspace):
        if not project.buildable:
            continue
        relative = project.root.relative_to(workspace.resolve()).as_posix()
        # The metadata-only umbrella has no runtime suite.
        # Workspace sessions qualify release tooling and package composition.
        tests = () if project.role == "umbrella" else project.test_roots
        result.append(
            Distribution(
                project.name,
                relative,
                project.name.removeprefix("designoptpy-"),
                tests,
                project.import_roots,
            )
        )
    return tuple(result)


RELEASE_DISTRIBUTIONS = discover_distributions(Path(__file__).resolve().parents[1])


def artifact_identity(
    filename: str,
    *,
    projects: Iterable[str] | None = None,
) -> tuple[str, str, Version]:
    """Return the project name, archive kind, and version of a wheel or sdist file name.

    Parameters
    ----------
    filename : str
        Archive base name: a ``.whl`` wheel or a ``.tar.gz`` source distribution.
    projects : iterable of str or None, default=None
        Allowed canonical project names. None accepts any project.

    Returns
    -------
    tuple of (str, str, packaging.version.Version)
        Canonical project name, ``"wheel"`` or ``"sdist"``, and the version (Python
        Enhancement Proposal (PEP) 440).

    Raises
    ------
    ValueError
        If the file name has another suffix, breaks the naming rules of its archive kind, or
        names a project outside ``projects``.
    """
    if filename.endswith(".whl"):
        name, version, _, _ = parse_wheel_filename(filename)
        kind = "wheel"
    elif filename.endswith(".tar.gz"):
        name, version = parse_sdist_filename(filename)
        kind = "sdist"
    else:
        raise ValueError(f"Unsupported artifact filename: {filename}")
    if projects is not None and name not in set(projects):
        raise ValueError(f"Unsupported artifact distribution: {name}")
    return str(name), kind, version


def matching_artifact_pairs(filenames: Iterable[str], projects: Iterable[str]) -> bool:
    """Return whether the archives are exactly one wheel and one sdist of each project.

    Projects can have different versions, but the wheel and the sdist of one project must
    have the same version.

    Parameters
    ----------
    filenames : iterable of str
        Archive base names. A name that is not a wheel or sdist of a listed project makes the
        result False.
    projects : iterable of str
        Canonical distribution names that the archives must cover.

    Returns
    -------
    bool
        True only when each project has exactly one wheel and one sdist of equal version, and
        no other file is present. An empty project set passes only with no file names.
    """
    required_projects = set(projects)
    try:
        identities = [artifact_identity(name, projects=required_projects) for name in filenames]
    except ValueError:
        return False
    required = {(name, kind) for name in required_projects for kind in ("wheel", "sdist")}
    if (
        len(identities) != len(required)
        or {(name, kind) for name, kind, _ in identities} != required
    ):
        return False
    return all(
        len({version for name, _, version in identities if name == project}) == 1
        for project in required_projects
    )
