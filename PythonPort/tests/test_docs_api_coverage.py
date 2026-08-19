"""Regression test asserting the API reference documents every public name.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import deque
from pathlib import Path

import pytest

PYTHON_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOTS = [
    *sorted((PYTHON_ROOT / "packages").glob("*/src")),
    *sorted((PYTHON_ROOT / "apps").glob("*/src")),
]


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
    return WorkspaceIndex(SRC_ROOTS)


@pytest.fixture(scope="module")
def built_docs_text() -> str:
    """Build the documentation site once and return its concatenated HTML text.

    A real ``mkdocs build`` is used, rather than statically parsing
    ``docs/api.md``, so the assertion tracks what mkdocstrings actually
    renders (including alias resolution through re-exporting ``__init__``
    modules) instead of what the source file merely requests.
    """

    site_dir = Path.cwd() / ".pytest-tmp" / "docs-api-coverage-site"
    subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(site_dir)],
        cwd=PYTHON_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    html_files = sorted(site_dir.rglob("*.html"))
    assert html_files, "mkdocs build produced no HTML output"
    return "\n".join(path.read_text(encoding="utf-8") for path in html_files)


def test_every_public_all_name_appears_in_the_built_api_reference(
    workspace_index: WorkspaceIndex,
    built_docs_text: str,
) -> None:
    """Every name in every module's ``__all__`` must be reachable from the docs site.

    This is the regression test for the API reference silently omitting
    entire submodules (for example ``designopt.core.geometry`` or
    ``designopt.sso.family``): a name is only counted as documented when at
    least one of its fully qualified ``module.Name`` forms -- its own module,
    or any module that re-exports it -- is present somewhere in the built
    site, which is how mkdocstrings renders both headings and cross-references.

    Bare module-level attributes -- plain constants and PEP 695 ``type X = ...``
    aliases, as opposed to ``def``/``class`` statements -- are reported
    separately: the installed mkdocstrings/griffe version tracks them as
    objects but does not render a heading for them, so they cannot pass this
    check even when a mkdocstrings block covers their module.
    """

    missing: list[str] = []
    unrenderable_attributes: list[str] = []
    for module, names in sorted(workspace_index.public_names.items()):
        for name in names:
            candidates = workspace_index.candidate_qualified_names(module, name)
            if any(candidate in built_docs_text for candidate in candidates):
                continue
            if workspace_index.is_renderable(module, name):
                missing.append(f"{module}.{name}")
            else:
                unrenderable_attributes.append(f"{module}.{name}")

    assert not missing, (
        f"{len(missing)} public name(s) declared in __all__ are missing from the built "
        f"API reference (docs/api.md); add a mkdocstrings section covering their module "
        f"(or the module that re-exports them): {missing}"
    )
    # Bare module attributes are exempt from the hard failure above (see docstring), but a
    # regression that grows this list unexpectedly is still worth a human looking at it.
    assert len(unrenderable_attributes) < 40, (
        f"Unexpectedly many undocumentable module attributes ({len(unrenderable_attributes)}); "
        f"re-check whether mkdocstrings gained support for rendering them: "
        f"{unrenderable_attributes}"
    )
