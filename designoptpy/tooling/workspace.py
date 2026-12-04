# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Discover the workspace projects and validate their declared metadata.

The workspace is the ``designoptpy`` folder. Discovery finds each project from its
``pyproject.toml`` file, not from a fixed inventory, so a new project needs no list update.

The tooling modules use these terms:

- A distribution is an installable project with its own metadata and version. Its import
  packages can have names that differ from the distribution name.
- A buildable project declares a ``build-system`` table, so it can be built and published. A
  project without one is a development member, such as the examples project.
- The umbrella is the buildable project at the workspace root. It holds only metadata that
  selects the other distributions, the components; it has no implementation packages.
- An import root is a top-level name used to import a package, such as ``designoptpy.core``.
  A namespace package (Python Enhancement Proposal (PEP) 420) combines portions from several
  folders without a common ``__init__.py`` file. For a namespace package, each immediate
  subpackage is one import root.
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
    """Store the metadata, role, import roots, and test roots of one workspace project.

    The module docstring defines the terms. The record is frozen. Discovery stores the
    sequences as tuples and ``extras`` as a read-only mapping, so a record cannot change.

    Parameters
    ----------
    name : str
        Canonical (normalized) distribution name.
    version : str
        Declared version, as written. It is a valid PEP 440 version.
    root : pathlib.Path
        Absolute project folder.
    buildable : bool
        Whether the metadata declares a build system.
    role : str
        ``"umbrella"`` (the workspace root), ``"library"`` (under ``packages``),
        ``"application"`` (under ``apps``), or ``"development"`` (not buildable).
    import_roots : tuple of str
        Import roots of the project source.
    test_roots : tuple of str
        The ``tests`` folder of the project, relative to the workspace root with forward
        slashes, or an empty tuple when the project has no ``tests`` folder.
    extras : mapping of str to tuple of str
        Optional-dependency requirements per canonical extra name.
    dependencies : tuple of str
        Declared ordinary requirements.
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
    """Return the import roots in the source folder of a project, in folder-name order.

    A module file, or a folder that holds Python files, is one import root. A folder without
    Python files is a namespace package: each of its subfolders whose name does not start with
    ``_`` is one import root. Names that start with ``_`` or ``.``, and ``tests``, are skipped.

    Parameters
    ----------
    project : pathlib.Path
        Project folder.
    development : bool
        True scans ``project`` itself (a development member). False scans ``project / "src"``.

    Returns
    -------
    tuple of str
        Import roots, such as ``"designoptpy.core"``. Empty when the source folder does not
        exist.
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
    """Return the workspace projects found from their metadata files.

    Parameters
    ----------
    workspace : pathlib.Path
        Workspace root. The function reads ``pyproject.toml`` in the root, in each folder of
        ``packages`` and ``apps``, and in ``examples``, where the file exists.

    Returns
    -------
    tuple of WorkspaceProject
        Projects in that path order, development members included.

    Raises
    ------
    ValueError
        If a metadata file cannot be read, lacks a string name or version, has an invalid
        name or PEP 440 version, or repeats the canonical name of another project. Unique
        names keep project selection unambiguous.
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
