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


def _discover_source_roots(python_root: Path) -> list[Path]:
    """Return current library and application ``src`` roots containing Python."""

    candidates = [python_root / "src", *sorted((python_root / "apps").glob("*/src"))]
    return [root for root in candidates if root.is_dir() and any(root.rglob("*.py"))]


SRC_ROOTS = _discover_source_roots(PYTHON_ROOT)

# mkdocstrings/griffe does not currently render headings for bare module
# attributes. These public constants and PEP 695 aliases are therefore covered
# by an explicit table in docs/api.md. This exact set is a reviewed API policy,
# not a numeric threshold that permits arbitrary omissions.
DOCUMENTED_PUBLIC_ATTRIBUTES = frozenset(
    {
        "designopt.core.arrays.BoolArray",
        "designopt.core.arrays.FloatArray",
        "designopt.core.arrays.IntArray",
        "designopt.core.io.SpreadsheetValue",
        "designopt.core.plotting.SSO_COLORS",
        "designopt.point.workflows.SolverCallStyle",
        "designopt.point.workflows.SolverFunction",
        "designopt.point.workflows.SolverOptions",
        "designopt.point.workflows.SolverResult",
        "designopt.sso.component.SelectionCriterion",
        "designopt.sso.family.DEFAULT_MAXIMUM_PATTERNS",
        "designopt.sso.family.DEFAULT_MAXIMUM_SCHEMES",
        "designopt.sso.family.GroupingSampler",
        "designopt.sso.family.common.BoolArray",
        "designopt.sso.family.common.DEFAULT_MAXIMUM_PATTERNS",
        "designopt.sso.family.common.DEFAULT_MAXIMUM_SCHEMES",
        "designopt.sso.family.common.FloatArray",
        "designopt.sso.family.common.IntArray",
        "designopt.sso.family.common.OrderMode",
        "designopt.sso.family.components.GroupingSampler",
        "designopt.sso.family.components.ScoreFunction",
        "designopt.sso.family.search.FamilyCostFunction",
        "designopt.sso.family.search.InequalityConstraint",
        "designopt.sso.family.search.PatternKey",
        "designopt.sso.family.search.ScalarObjective",
        "designopt.sso.family.search.VariantConstraint",
        "designopt.sso.regions.MEASURE_ESTIMATION_SEED",
        "designopt.surrogate.gaussian_process.GaussianBasisFunction",
        "designopt.surrogate.gaussian_process.GaussianBasisName",
        "designopt.surrogate.gaussian_process.GaussianKernelFunction",
        "designopt.surrogate.gaussian_process.GaussianKernelName",
        "designopt.surrogate.models.FitFailureKind",
        "designopt.surrogate.models.GaussianBasisFunction",
        "designopt.surrogate.models.GaussianBasisName",
        "designopt.surrogate.models.GaussianKernelFunction",
        "designopt.surrogate.models.GaussianKernelName",
        "designopt.surrogate.models.NonlinearModelFunction",
    }
)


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


@pytest.fixture(scope="module")
def built_docs_text(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Build the documentation site once and return its concatenated HTML text.

    A real ``mkdocs build`` is used, rather than statically parsing
    ``docs/api.md``, so the assertion tracks what mkdocstrings actually
    renders (including alias resolution through re-exporting ``__init__``
    modules) instead of what the source file merely requests.
    """

    site_dir = tmp_path_factory.mktemp("docs-api-coverage") / "site"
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
    unrenderable_attributes: set[str] = set()
    for module, names in sorted(workspace_index.public_names.items()):
        for name in names:
            qualified_name = f"{module}.{name}"
            if not workspace_index.is_renderable(module, name):
                unrenderable_attributes.add(qualified_name)
                continue
            candidates = workspace_index.candidate_qualified_names(module, name)
            if any(candidate in built_docs_text for candidate in candidates):
                continue
            missing.append(qualified_name)

    assert not missing, (
        f"{len(missing)} public name(s) declared in __all__ are missing from the built "
        f"API reference (docs/api.md); add a mkdocstrings section covering their module "
        f"(or the module that re-exports them): {missing}"
    )
    assert unrenderable_attributes == DOCUMENTED_PUBLIC_ATTRIBUTES, (
        "Bare public attributes differ from the exact reviewed documentation policy; "
        f"actual={sorted(unrenderable_attributes)}, "
        f"expected={sorted(DOCUMENTED_PUBLIC_ATTRIBUTES)}"
    )
    missing_attribute_docs = sorted(
        name for name in DOCUMENTED_PUBLIC_ATTRIBUTES if name not in built_docs_text
    )
    assert not missing_attribute_docs, (
        "Public constants/type aliases are absent from the explicit docs/api.md table: "
        f"{missing_attribute_docs}"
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
