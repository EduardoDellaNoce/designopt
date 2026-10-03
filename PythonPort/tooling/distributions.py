"""Identify publishable projects and release archives for local release tools.

Project metadata determines release eligibility. Archive names identify each
distribution and
its version.

A distribution is an installable project with its own metadata and version.
Its import packages can have different names from the distribution installed by pip.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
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
    """Store one release project, its Nox session target, and its behavioral test selection.

    A distribution is an installable project with its own metadata and version.
    A Nox session runs named commands in an isolated Python environment.
    A dataclass generates initialization for these fields. Its frozen setting prevents
    field reassignment; the stored sequences are immutable tuples.
    """

    name: str
    project: str
    target: str
    tests: tuple[str, ...]
    import_roots: tuple[str, ...] = ()


def discover_distributions(workspace: Path) -> tuple[Distribution, ...]:
    """Discover buildable projects and their independently owned behavioral suites.

    Parameters
    ----------
    workspace : pathlib.Path
        Root containing the umbrella (the metadata-only project that selects component
        dependencies) and component/application projects.

    Returns
    -------
    tuple of Distribution (an installable Python project with its own metadata and
    version)
        Buildable projects. Development-only workspace members are excluded.

    Notes
    -----
    Workspace metadata determines which projects declare a build system. The
    metadata-only
    umbrella has no runtime test suite.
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
                project.name.removeprefix("designopt-"),
                tests,
                project.import_roots,
            )
        )
    return tuple(result)


RELEASE_DISTRIBUTIONS = discover_distributions(Path(__file__).resolve().parents[1])


def artifact_identity(filename: str) -> tuple[str, str, Version]:
    """Identify a supported wheel (a built Python installation archive) or source archive,
    rejecting foreign projects.

    Parameters
    ----------
    filename : str
        Archive basename using the wheel or source-distribution convention.

    Returns
    -------
    tuple
        Normalized project name, archive kind (``wheel`` or ``sdist``), and version parsed under
        Python Enhancement Proposal (PEP) 440.

    Raises
    ------
    ValueError
        If the filename is malformed, unsupported, or belongs to another project.

    Notes
    -----
    Wheel and source-distribution filename parsers enforce archive naming rules. The
    declared
    release projects restrict which normalized names are accepted.
    """
    if filename.endswith(".whl"):
        name, version, _, _ = parse_wheel_filename(filename)
        kind = "wheel"
    elif filename.endswith(".tar.gz"):
        name, version = parse_sdist_filename(filename)
        kind = "sdist"
    else:
        raise ValueError(f"Unsupported artifact filename: {filename}")
    if name not in {item.name for item in RELEASE_DISTRIBUTIONS}:
        raise ValueError(f"Unsupported artifact distribution: {name}")
    return str(name), kind, version


def matching_artifact_pairs(filenames: Iterable[str], projects: Iterable[str]) -> bool:
    """Return whether each selected project has one wheel (a built Python installation archive)
    and one source distribution (an archive of source files used for building) (an
    installable Python project with its own metadata and version).

    Each project must have matching archive versions. Projects can use independent
    versions.
    Return false for duplicate archive kinds, foreign projects, or version mismatches.
    Grouping
    archives by normalized project name prevents unrelated files from completing a pair.
    """
    required_projects = set(projects)
    try:
        identities = [artifact_identity(name) for name in filenames]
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


def complete_artifact_set(filenames: Iterable[str]) -> bool:
    """Return whether all supported projects have one matching wheel (a built Python
    installation archive) and source-distribution pair.

    Use the complete release-project selection when checking archive identities and
    versions.
    """
    return matching_artifact_pairs(filenames, (item.name for item in RELEASE_DISTRIBUTIONS))
