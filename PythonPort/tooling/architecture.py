"""Calculate workspace dependency edges and reject cycles between distributions.

Use Grimp's current-source import graph. Derive distribution ownership from metadata.
Keep intentional dependency direction rules in the import-linter configuration.
No persisted edge inventory is required.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections.abc import Iterable, Mapping, Sequence
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import grimp

from tooling.workspace import WorkspaceProject, discover_workspace


def distribution_dependencies(
    owners: Mapping[str, str], imports: Mapping[str, Iterable[str]]
) -> dict[str, set[str]]:
    """Return distribution dependencies from import ownership and direct module imports.

    Match each module to its most specific owned import root.
    Ignore dependencies within a distribution and imports outside the workspace.
    A distribution is an installable Python project with independent metadata.
    """
    edges: dict[str, set[str]] = {owner: set() for owner in owners.values()}
    roots = sorted(owners, key=len, reverse=True)

    def owner_of(module: str) -> str | None:
        """Resolve one module using the most specific declared import root."""
        return next(
            (owners[root] for root in roots if module == root or module.startswith(root + ".")),
            None,
        )

    for module, dependencies in imports.items():
        source = owner_of(module)
        if source is None:
            continue
        for dependency in dependencies:
            destination = owner_of(dependency)
            if destination is not None and destination != source:
                edges[source].add(destination)
    return edges


def dependency_cycle(edges: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return a dependency cycle, or an empty tuple when all distributions are acyclic.

    Python's topological sorter orders nodes whose dependencies can be satisfied.
    A cycle prevents that ordering because every member waits for another member.
    """
    try:
        TopologicalSorter(edges).prepare()
    except CycleError as error:
        return tuple(str(node) for node in error.args[1])
    return ()


def _check_source_locations(projects: Sequence[WorkspaceProject]) -> None:
    """Reject imports that do not resolve to the selected workspace's source projects.

    Grimp uses Python's import search path. Editable workspace installation makes
    that path refer to current source. This guard prevents checking another checkout.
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


def workspace_dependencies(root: Path) -> dict[str, set[str]]:
    """Calculate distribution edges from the selected workspace's current source imports.

    Require an editable workspace installation and at least one source project.
    Grimp scans import syntax without executing library module bodies.
    Derived ownership connects each import edge to its distribution.
    """
    projects = tuple(
        project
        for project in discover_workspace(root)
        if project.buildable and project.import_roots
    )
    owners = {name: project.name for project in projects for name in project.import_roots}
    if not owners:
        raise ValueError("Architecture discovery found no source projects")
    _check_source_locations(projects)
    packages = sorted({name.split(".", 1)[0] for name in owners})
    graph = grimp.build_graph(packages[0], *packages[1:], cache_dir=None)
    imports = {module: graph.find_modules_directly_imported_by(module) for module in graph.modules}
    return distribution_dependencies(owners, imports)


def main(argv: Sequence[str] | None = None) -> int:
    """Print calculated dependency edges and return failure when a cycle exists."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    options = parser.parse_args(argv)
    try:
        edges = workspace_dependencies(options.root.resolve())
    except (ImportError, OSError, ValueError) as error:
        print(json.dumps({"error": str(error)}, indent=2))
        return 1
    cycle = dependency_cycle(edges)
    print(
        json.dumps(
            {"dependencies": {key: sorted(value) for key, value in edges.items()}, "cycle": cycle},
            indent=2,
        )
    )
    return int(bool(cycle))


if __name__ == "__main__":
    raise SystemExit(main())
