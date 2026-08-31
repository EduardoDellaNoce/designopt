"""Regression test asserting the API reference documents every public name.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import re
from collections import deque
from pathlib import Path

import pytest

pytestmark = pytest.mark.repository_policy

PYTHON_ROOT = Path(__file__).resolve().parents[1]


def _discover_source_roots(python_root: Path) -> list[Path]:
    """Return current library and application ``src`` roots containing Python."""

    candidates = [python_root / "src", *sorted((python_root / "apps").glob("*/src"))]
    return [root for root in candidates if root.is_dir() and any(root.rglob("*.py"))]


SRC_ROOTS = _discover_source_roots(PYTHON_ROOT)


def _module_dotted_name(src_root: Path, module_path: Path) -> str:
    """Translate a file below ``src_root`` into its importable dotted name."""

    relative = module_path.relative_to(src_root).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_relative_module(
    importing_module: str, is_package: bool, level: int, module: str | None
) -> str:
    """Resolve a ``from . import x`` / ``from .pkg import x`` target to a dotted name.

    Mirrors Python's own ``__package__``-based rule: a package's ``__init__``
    module is its own containing package, while a plain module's containing
    package is its dotted name minus the last segment.
    """

    if level == 0:
        assert module is not None
        return module
    parts = importing_module.split(".")
    package_parts = parts if is_package else parts[:-1]
    # Level 1 means "this package"; each additional level strips one more segment.
    base_parts = package_parts[: len(package_parts) - (level - 1)] if level > 1 else package_parts
    dotted = ".".join(base_parts)
    return f"{dotted}.{module}" if module else dotted


def _workspace_module_names(src_roots: list[Path]) -> set[str]:
    names: set[str] = set()
    for src_root in src_roots:
        for module_path in src_root.rglob("*.py"):
            names.add(_module_dotted_name(src_root, module_path))
    return names


def _parse_module(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


class WorkspaceIndex:
    """Public ``__all__`` names and the intra-workspace import graph, in one pass."""

    def __init__(self, src_roots: list[Path]) -> None:
        self.public_names: dict[str, list[str]] = {}
        # Names bound at module level by something other than `def`/`class` (plain
        # assignments, annotated assignments, and PEP 695 `type` aliases). The
        # installed mkdocstrings/griffe version does not render a heading for these.
        self.non_callable_attribute_names: dict[str, set[str]] = {}
        # imported_from[(module, local_name)] = (source_module, source_name)
        self.imported_from: dict[tuple[str, str], tuple[str, str]] = {}
        # imported_by[(source_module, source_name)] = [(module, local_name), ...]
        self.imported_by: dict[tuple[str, str], list[tuple[str, str]]] = {}

        known_modules = _workspace_module_names(src_roots)
        if not known_modules:
            raise ValueError("API coverage discovered zero Python modules under the src roots")
        self.module_count = len(known_modules)
        for src_root in src_roots:
            for module_path in sorted(src_root.rglob("*.py")):
                if any(
                    part.startswith((".", "_"))
                    for part in module_path.relative_to(src_root).parts[:-1]
                ):
                    continue
                dotted = _module_dotted_name(src_root, module_path)
                tree = _parse_module(module_path)
                self._index_all(dotted, tree)
                self._index_attributes(dotted, tree)
                self._index_imports(dotted, module_path.stem == "__init__", tree, known_modules)
        self.public_symbol_count = sum(len(names) for names in self.public_names.values())
        if not self.public_symbol_count:
            raise ValueError("API coverage discovered zero public __all__ symbols")

    def _index_all(self, dotted: str, tree: ast.Module) -> None:
        for node in tree.body:
            if not isinstance(node, ast.Assign | ast.AnnAssign):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(
                isinstance(target, ast.Name) and target.id == "__all__" for target in targets
            ):
                continue
            value = node.value
            if not isinstance(value, ast.List | ast.Tuple):
                continue
            names = [
                element.value
                for element in value.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            ]
            if names:
                self.public_names[dotted] = names

    def _index_attributes(self, dotted: str, tree: ast.Module) -> None:
        names: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.TypeAlias):
                names.add(node.name.id)
            elif isinstance(node, ast.Assign | ast.AnnAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names.update(target.id for target in targets if isinstance(target, ast.Name))
        names.discard("__all__")
        self.non_callable_attribute_names[dotted] = names

    def _index_imports(
        self, dotted: str, is_package: bool, tree: ast.Module, known_modules: set[str]
    ) -> None:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            source_module = _resolve_relative_module(dotted, is_package, node.level, node.module)
            if source_module not in known_modules and not any(
                source_module.startswith(f"{m}.") or m == source_module for m in known_modules
            ):
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                self.imported_from[(dotted, local_name)] = (source_module, alias.name)
                self.imported_by.setdefault((source_module, alias.name), []).append(
                    (dotted, local_name)
                )

    def _origin(self, module: str, name: str) -> tuple[str, str]:
        """Follow re-export chains back to the module that actually defines ``name``."""

        origin_module, origin_name = module, name
        visited_backward: set[tuple[str, str]] = set()
        while (origin_module, origin_name) in self.imported_from:
            if (origin_module, origin_name) in visited_backward:
                break
            visited_backward.add((origin_module, origin_name))
            origin_module, origin_name = self.imported_from[(origin_module, origin_name)]
        return origin_module, origin_name

    def is_renderable(self, module: str, name: str) -> bool:
        """Whether ``module.name`` is a ``def``/``class`` rather than a bare module attribute."""

        origin_module, origin_name = self._origin(module, name)
        return origin_name not in self.non_callable_attribute_names.get(origin_module, set())

    def candidate_qualified_names(self, module: str, name: str) -> set[str]:
        """All dotted paths under which ``module.name`` could legitimately be documented.

        Follows the intra-workspace import graph in both directions: back to
        the module that actually defines the object, and forward to every
        other module that re-exports it (directly or transitively). Any one
        of these paths being present in the built site counts as coverage,
        since they all resolve to the same underlying object.
        """

        origin_module, origin_name = self._origin(module, name)

        equivalence: set[tuple[str, str]] = {(origin_module, origin_name)}
        queue: deque[tuple[str, str]] = deque([(origin_module, origin_name)])
        while queue:
            current = queue.popleft()
            for reexporter in self.imported_by.get(current, []):
                if reexporter not in equivalence:
                    equivalence.add(reexporter)
                    queue.append(reexporter)

        equivalence.add((module, name))
        return {f"{mod}.{nm}" for mod, nm in equivalence}


@pytest.fixture(scope="module")
def workspace_index() -> WorkspaceIndex:
    """Build and report a nonempty index of the current source layout."""

    index = WorkspaceIndex(SRC_ROOTS)
    print(
        f"API coverage audited {index.module_count} modules and "
        f"{index.public_symbol_count} public symbols."
    )
    return index


def test_every_public_name_is_requested_by_the_api_reference(
    workspace_index: WorkspaceIndex,
) -> None:
    """Each public callable module or bare attribute is requested by ``api.md``."""

    api_text = (PYTHON_ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    documented_modules = set(re.findall(r"(?m)^:::\s+([A-Za-z_]\w*(?:\.\w+)+)\s*$", api_text))
    missing: list[str] = []
    for module, names in sorted(workspace_index.public_names.items()):
        for name in names:
            qualified_name = f"{module}.{name}"
            candidates = workspace_index.candidate_qualified_names(module, name)
            if workspace_index.is_renderable(module, name):
                candidate_modules = {
                    candidate.rsplit(".", maxsplit=1)[0] for candidate in candidates
                }
                is_documented = bool(candidate_modules & documented_modules)
            else:
                is_documented = any(candidate in api_text for candidate in candidates)
            if is_documented:
                continue
            missing.append(qualified_name)

    assert not missing, (
        "Public names missing from docs/api.md; add a module directive or explicit "
        f"attribute entry: {missing}"
    )


def test_api_discovery_uses_current_library_and_application_roots() -> None:
    """The scanner includes the consolidated library and separate X-Ray sources."""

    relative_roots = {root.relative_to(PYTHON_ROOT).as_posix() for root in SRC_ROOTS}
    assert relative_roots == {"src", "apps/designopt-xray/src"}


def test_api_index_rejects_zero_discovery(tmp_path: Path) -> None:
    """A stale or empty source-root configuration fails instead of passing vacuously."""

    empty_src = tmp_path / "src"
    empty_src.mkdir()
    with pytest.raises(ValueError, match="zero Python modules"):
        WorkspaceIndex([empty_src])
