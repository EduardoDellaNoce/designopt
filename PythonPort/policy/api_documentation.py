"""Find public application programming interface (API) names missing from documentation.

Inspect source definitions and re-export paths without importing runtime modules.

A re-export makes an imported object available under another module's public name.
A dotted path identifies the module and object by period-separated name segments.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import re
from collections import deque
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parents[1]


def _discover_source_roots(python_root: Path) -> list[Path]:
    """Return existing library and application src directories that contain Python source.

    Discover project roots from the workspace layout rather than a fixed project count.
    """

    candidates = [
        python_root / "src",
        *sorted((python_root / "packages").glob("*/src")),
        *sorted((python_root / "apps").glob("*/src")),
    ]
    return [root for root in candidates if root.is_dir() and any(root.rglob("*.py"))]


def _module_dotted_name(src_root: Path, module_path: Path) -> str:
    """Return the dotted import name for a Python file below its source root.

    Treat package __init__ files as the package name instead of adding an __init__
    segment.

    A dotted import name uses periods to separate packages and the module name.
    __init__.py initializes a package.
    """

    relative = module_path.relative_to(src_root).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_relative_module(
    importing_module: str, is_package: bool, level: int, module: str | None
) -> str:
    """Return the absolute import name for a relative from-import target.

    Follow Python __package__ rules. A package __init__ module belongs to its own
    package. An
    ordinary module belongs to its dotted parent package.

    Relative imports start from the containing package. __package__ identifies that
    package for Python import resolution.
    """

    if level == 0:
        assert module is not None
        return module
    parts = importing_module.split(".")
    package_parts = parts if is_package else parts[:-1]
    # Level 1 selects the current package. Each additional level removes one parent-name segment.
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


def _bound_names(target: ast.AST) -> set[str]:
    """Return names assigned by a simple or unpacked module-level assignment target."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, ast.Tuple | ast.List):
        return {name for child in target.elts for name in _bound_names(child)}
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    return set()


def _module_bindings(
    statements: list[ast.stmt],
    initial: dict[str, set[tuple[str, str]]],
    dotted: str,
    is_package: bool,
    known_modules: set[str],
) -> dict[str, set[tuple[str, str]]]:
    """Return surviving module name assignments across possible control-flow branches.

    Do not infer a different origin from a missing optional import. Conflicting origins
    or
    possible local replacements cannot establish equivalent public interfaces. Exclude
    bindings
    inside functions and classes because they are outside module scope.

    A binding associates a name with a value. Module scope means the file's top-level
    names, outside functions and classes.
    """
    state = {name: set(origins) for name, origins in initial.items()}

    def merge(branches: list[dict[str, set[tuple[str, str]]]]) -> None:
        state.clear()
        for branch in branches:
            for name, origins in branch.items():
                state.setdefault(name, set()).update(origins)

    def walk(body: list[ast.stmt]) -> dict[str, set[tuple[str, str]]]:
        return _module_bindings(body, state, dotted, is_package, known_modules)

    for node in statements:
        if isinstance(node, ast.If):
            merge([walk(node.body), walk(node.orelse)])
        elif isinstance(node, ast.Try | ast.TryStar):
            success = _module_bindings(
                node.orelse, walk(node.body), dotted, is_package, known_modules
            )
            alternatives = [success, *(walk(handler.body) for handler in node.handlers)]
            merge(alternatives)
            state = walk(node.finalbody)
        elif isinstance(node, ast.For | ast.AsyncFor | ast.While):
            body_state = {name: set(origins) for name, origins in state.items()}
            if isinstance(node, ast.For | ast.AsyncFor):
                for name in _bound_names(node.target):
                    body_state[name] = {("", "attribute")}
            body_state = _module_bindings(node.body, body_state, dotted, is_package, known_modules)
            merge([state.copy(), body_state])
            state = walk(node.orelse)
        elif isinstance(node, ast.With | ast.AsyncWith):
            for item in node.items:
                if item.optional_vars is not None:
                    for name in _bound_names(item.optional_vars):
                        state[name] = {("", "attribute")}
            state = walk(node.body)
        elif isinstance(node, ast.Match):
            merge([state.copy(), *(walk(case.body) for case in node.cases)])
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            state[node.name] = {("", "callable")}
        elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign | ast.Delete):
            targets = node.targets if isinstance(node, ast.Assign | ast.Delete) else [node.target]
            for target in targets:
                for name in _bound_names(target):
                    state[name] = {("", "attribute")}
        elif isinstance(node, ast.ImportFrom):
            source = _resolve_relative_module(dotted, is_package, node.level, node.module)
            workspace_import = source in known_modules
            for alias in node.names:
                if alias.name != "*":
                    state[alias.asname or alias.name] = {
                        (source, alias.name) if workspace_import else ("", "external")
                    }
        elif isinstance(node, ast.Import):
            for alias in node.names:
                state[alias.asname or alias.name.split(".")[0]] = {("", "external")}
        elif isinstance(node, ast.TypeAlias):
            state[node.name.id] = {("", "attribute")}
    return state


class WorkspaceIndex:
    """Store public exported names and workspace import relationships discovered in one source
    pass.
    """

    def __init__(self, src_roots: list[Path]) -> None:
        self.public_names: dict[str, list[str]] = {}
        # Track module bindings from plain assignments, annotated assignments,
        # and Python Enhancement Proposal (PEP) 695 type aliases.
        # The installed mkdocstrings/griffe renderer creates no headings for these bindings.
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

    def _index_imports(
        self, dotted: str, is_package: bool, tree: ast.Module, known_modules: set[str]
    ) -> None:
        bindings = _module_bindings(tree.body, {}, dotted, is_package, known_modules)
        self.non_callable_attribute_names[dotted] = {
            name for name, origins in bindings.items() if origins == {("", "attribute")}
        } - {"__all__"}
        for name, origins in bindings.items():
            if len(origins) == 1:
                origin = next(iter(origins))
                if origin[0]:
                    self.imported_from[(dotted, name)] = origin
        # Add reverse import relationships only for aliases that remain bound.
        self.imported_by.clear()
        for local, origin in self.imported_from.items():
            self.imported_by.setdefault(origin, []).append(local)

    def _origin(self, module: str, name: str) -> tuple[str, str]:
        """Return the defining module by following exported aliases.

        Track visited bindings to prevent an import cycle from causing unbounded
        traversal.
        """

        origin_module, origin_name = module, name
        visited_backward: set[tuple[str, str]] = set()
        while (origin_module, origin_name) in self.imported_from:
            if (origin_module, origin_name) in visited_backward:
                break
            visited_backward.add((origin_module, origin_name))
            origin_module, origin_name = self.imported_from[(origin_module, origin_name)]
        return origin_module, origin_name

    def is_renderable(self, module: str, name: str) -> bool:
        """Return whether the referenced name resolves to a function or class definition.

        Bare module attributes do not produce headings in the installed documentation
        renderer.
        """

        origin_module, origin_name = self._origin(module, name)
        return origin_name not in self.non_callable_attribute_names.get(origin_module, set())

    def candidate_qualified_names(self, module: str, name: str) -> set[str]:
        """Return dotted paths that can document the same underlying public object.

        Follow imports back to the definition and forward through direct or indirect
        re-exports. Any rendered path establishes coverage because each path refers to
        the same
        definition.

        A qualified name contains its package, module, and object path.
        Indirect re-exports pass the same imported object through more than one module.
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


def undocumented_names(python_root: Path) -> list[str]:
    """Return public names absent from the authored application programming interface (API)
    reference pages.

    Resolve documented paths through the workspace import graph before comparing names.
    """
    index = WorkspaceIndex(_discover_source_roots(python_root))
    documents = [
        python_root / "docs" / "api.md",
        *sorted((python_root / "docs" / "api").glob("*.md")),
    ]
    text = "\n".join(path.read_text(encoding="utf-8") for path in documents)
    modules = set(re.findall(r"(?m)^:::\s+([A-Za-z_]\w*(?:\.\w+)+)\s*$", text))
    missing = []
    for module, names in index.public_names.items():
        for name in names:
            candidates = index.candidate_qualified_names(module, name)
            if index.is_renderable(module, name):
                documented = any(
                    candidate in modules or candidate.rsplit(".", 1)[0] in modules
                    for candidate in candidates
                )
            else:
                documented = any(candidate in text for candidate in candidates)
            if not documented:
                missing.append(f"{module}.{name}")
    return sorted(missing)
