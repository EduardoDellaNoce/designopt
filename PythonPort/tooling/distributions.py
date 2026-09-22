"""Explicit publishable projects and archive identities for local release tools.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from packaging.utils import parse_sdist_filename, parse_wheel_filename


@dataclass(frozen=True)
class Distribution:
    """A supported release project, its Nox target and behavioral test selection."""

    name: str
    project: str
    target: str
    tests: tuple[str, ...]


def discover_distributions(workspace: Path) -> tuple[Distribution, ...]:
    """Discover buildable projects and their independently owned behavioral suites.

    Parameters
    ----------
    workspace : pathlib.Path
        Root containing the umbrella and component/application projects.

    Returns
    -------
    tuple of Distribution
        Buildable projects; development-only workspace members are excluded.
    """
    projects = [workspace, *sorted(workspace.glob("packages/*")), *sorted(workspace.glob("apps/*"))]
    result = []
    for project in projects:
        metadata_file = project / "pyproject.toml"
        if not metadata_file.is_file():
            continue
        metadata = tomllib.loads(metadata_file.read_text(encoding="utf-8"))
        if "build-system" not in metadata:
            continue
        name = metadata["project"]["name"]
        relative = project.relative_to(workspace).as_posix()
        tests = ((project / "tests").relative_to(workspace).as_posix(),)
        if project == workspace:
            tests = ("tests/test_metadata.py",)
        result.append(Distribution(name, relative, name.removeprefix("designopt-"), tests))
    return tuple(result)


RELEASE_DISTRIBUTIONS = discover_distributions(Path(__file__).resolve().parents[1])


def artifact_identity(filename: str) -> tuple[str, str]:
    """Identify a supported wheel or source archive, rejecting foreign projects.

    Parameters
    ----------
    filename : str
        Archive basename using the wheel or source-distribution convention.

    Returns
    -------
    tuple of str
        Normalized project name and archive kind (``wheel`` or ``sdist``).

    Raises
    ------
    ValueError
        If the filename is malformed, unsupported, or belongs to another project.
    """
    if filename.endswith(".whl"):
        name, _, _, _ = parse_wheel_filename(filename)
        kind = "wheel"
    elif filename.endswith(".tar.gz"):
        name, _ = parse_sdist_filename(filename)
        kind = "sdist"
    else:
        raise ValueError(f"Unsupported artifact filename: {filename}")
    if name not in {item.name for item in RELEASE_DISTRIBUTIONS}:
        raise ValueError(f"Unsupported artifact distribution: {name}")
    return str(name), kind


def complete_artifact_set(filenames: Iterable[str]) -> bool:
    """Require exactly one wheel and sdist for every supported release project."""
    try:
        identities = [artifact_identity(name) for name in filenames]
    except ValueError:
        return False
    required = {(item.name, kind) for item in RELEASE_DISTRIBUTIONS for kind in ("wheel", "sdist")}
    return len(identities) == len(required) and set(identities) == required
