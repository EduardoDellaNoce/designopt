# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Discover workspace projects and validate their declared metadata.

The module uses project metadata and source layout to select release, development, and
qualification inputs.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from packaging.utils import canonicalize_name
from packaging.version import Version


@dataclass(frozen=True, slots=True)
class WorkspaceProject:
    """Store project metadata, release eligibility, import roots, and behavioral test roots.

    Parameters
    ----------
    name, version : str
        Canonical distribution name and declared version.
    root : pathlib.Path
        Existing owning directory.
    buildable : bool
        Whether build-system metadata declares a publishable distribution.
    role : str
        Umbrella, library, application, or development member.
    import_roots, test_roots : tuple of str
        Public import roots derived from source layout and existing test roots.
    extras : mapping of str to tuple of str
        Declared optional dependency requirements.
    dependencies : tuple of str
        Declared ordinary requirements.

    Notes
    -----
    A dataclass generates initialization for the declared fields.
    Its frozen setting prevents field reassignment; slots reserve declared attribute storage.
    Freezing fields alone does not make referenced containers immutable.
    Discovery also stores dependency sequences as tuples and extras in a read-only mapping.
    A distribution is an installable project with its own metadata and version. Import
    roots are its top-level Python import names.
    An umbrella project selects component dependencies without providing its own
    implementation packages.
    """

    name: str
    version: str
    root: Path
    buildable: bool
    role: str
    import_roots: tuple[str, ...]
    test_roots: tuple[str, ...]
    extras: Mapping[str, tuple[str, ...]]
    dependencies: tuple[str, ...]


def _import_roots(project: Path, *, development: bool) -> tuple[str, ...]:
    """Return public import roots from the project source layout.

    Include ordinary packages and immediate namespace components defined by Python
    Enhancement
    Proposal (PEP) 420. Development projects use their own directory. Buildable projects
    use
    their src directory.

    A namespace package can combine package portions from separate directories without a
    common __init__.py file.
    Import roots are the top-level names used to import those packages.

    Parameters
    ----------
    project : Path
        Workspace project directory containing source packages or development modules.
    development : bool
        True scans the project directory. False scans its src directory.

    Returns
    -------
    tuple[str, ...]
        Sorted import-root names. Missing source directories produce an empty tuple.
    """
    source = project if development else project / "src"
    if not source.is_dir():
        return ()
    result: list[str] = []
    for child in sorted(source.iterdir()):
        if child.name.startswith(("_", ".")) or child.name == "tests":
            continue
        if child.is_file() and child.suffix == ".py":
            result.append(child.stem)
        elif (child.is_dir() and (child / "__init__.py").is_file()) or (
            child.is_dir() and any(child.glob("*.py"))
        ):
            result.append(child.name)
        elif child.is_dir():
            result.extend(
                f"{child.name}.{member.name}"
                for member in sorted(child.iterdir())
                if member.is_dir() and not member.name.startswith("_")
            )
    return tuple(result)


def discover_workspace(workspace: Path) -> tuple[WorkspaceProject, ...]:
    """Discover buildable projects and development members without a fixed inventory.

    Parameters
    ----------
    workspace : pathlib.Path
        Root containing umbrella (the metadata-only project that selects component
        dependencies) metadata and the packages, apps, and examples directories.

    Returns
    -------
    tuple of WorkspaceProject
        Projects in stable path order. Release tools select buildable members.
        Development and
        security checks can include development members.

    Raises
    ------
    ValueError
        If project metadata is invalid or canonical distribution (an installable Python
        project with its own metadata and version) names collide.

    Notes
    -----
    The function reads each existing project metadata file and derives its role, imports,
    tests, and dependencies. It rejects duplicate normalized distribution names, which keeps
    project selection unambiguous.
    """
    root = workspace.resolve()
    locations = [
        root,
        *sorted(root.glob("packages/*")),
        *sorted(root.glob("apps/*")),
        root / "examples",
    ]
    result: list[WorkspaceProject] = []
    names: set[str] = set()
    for location in locations:
        metadata_file = location / "pyproject.toml"
        if not metadata_file.is_file():
            continue
        try:
            metadata = tomllib.loads(metadata_file.read_text(encoding="utf-8"))
            project = metadata["project"]
            if not isinstance(project["name"], str) or not isinstance(project["version"], str):
                raise ValueError("project name and version must be strings")
            name = str(canonicalize_name(project["name"], validate=True))
            Version(project["version"])
            if not name or name in names:
                raise ValueError("duplicate or empty canonical project name")
            names.add(name)
            buildable = "build-system" in metadata
            role = (
                "development"
                if not buildable
                else "umbrella"
                if location == root
                else "application"
                if location.parent == root / "apps"
                else "library"
            )
            tests = (
                ((location / "tests").relative_to(root).as_posix(),)
                if (location / "tests").is_dir()
                else ()
            )
            result.append(
                WorkspaceProject(
                    name,
                    project["version"],
                    location,
                    buildable,
                    role,
                    _import_roots(location, development=not buildable),
                    tests,
                    MappingProxyType(
                        {
                            str(canonicalize_name(key)): tuple(value)
                            for key, value in project.get("optional-dependencies", {}).items()
                        }
                    ),
                    tuple(project.get("dependencies", ())),
                )
            )
        except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError, ValueError) as error:
            raise ValueError(f"invalid workspace metadata in {metadata_file}: {error}") from error
    return tuple(result)
