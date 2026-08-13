"""Repository-level architecture, naming, typing, and license checks.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import importlib.util
import re
import tomllib
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
SNAKE_CASE = re.compile(r"^_*[a-z][a-z0-9_]*$|^_+$")
FRAMEWORK_METHODS = {"setUp", "tearDown", "setUpClass", "tearDownClass"}


def _source_files() -> tuple[Path, ...]:
    return tuple(sorted(SOURCE_ROOT.rglob("*.py")))


def _project_python_files() -> tuple[Path, ...]:
    scopes = ("src", "tests", "examples", "tutorials")
    return tuple(path for scope in scopes for path in sorted((PROJECT_ROOT / scope).rglob("*.py")))


def _module_name(path: Path) -> str:
    relative = path.relative_to(SOURCE_ROOT).with_suffix("")
    parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
    return ".".join(parts)


def _local_imports(
    tree: ast.AST,
    modules: set[str],
    *,
    current_module: str,
    is_package: bool,
) -> set[str]:
    imported: set[str] = set()
    type_only_ranges = [
        (node.body[0].lineno, node.body[-1].end_lineno or node.body[-1].lineno)
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
        and node.body
    ]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom) and any(
            start <= node.lineno <= end for start, end in type_only_ranges
        ):
            continue
        targets: tuple[str, ...] = ()
        if isinstance(node, ast.Import):
            targets = tuple(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = current_module if is_package else current_module.rpartition(".")[0]
                relative = "." * node.level + (node.module or "")
                resolved = importlib.util.resolve_name(relative, package)
                targets = (resolved, *(f"{resolved}.{alias.name}" for alias in node.names))
            elif node.module is not None:
                targets = (node.module,)
        for target in targets:
            matches = [name for name in modules if target == name or target.startswith(f"{name}.")]
            if matches:
                imported.add(max(matches, key=len))
    return imported


class ProjectQualityTests(unittest.TestCase):
    """Keep the project's architectural promises executable."""

    def test_every_python_file_has_the_project_license_header(self) -> None:
        for path in _project_python_files():
            with self.subTest(path=path):
                source = path.read_text(encoding="utf-8")
                self.assertIn("Copyright 2026 Eduardo Rodrigues Della Noce", source)
                self.assertIn("SPDX-License-Identifier: MIT OR Apache-2.0", source)

    def test_every_source_callable_is_fully_annotated(self) -> None:
        missing: list[str] = []
        for path in _source_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                for argument in arguments:
                    if argument.arg not in {"self", "cls"} and argument.annotation is None:
                        missing.append(f"{path}:{node.lineno} argument {argument.arg}")
                if node.args.vararg is not None and node.args.vararg.annotation is None:
                    missing.append(f"{path}:{node.lineno} variadic argument")
                if node.args.kwarg is not None and node.args.kwarg.annotation is None:
                    missing.append(f"{path}:{node.lineno} keyword variadic argument")
                if node.returns is None:
                    missing.append(f"{path}:{node.lineno} return")
        self.assertEqual(missing, [])

    def test_every_public_top_level_definition_is_documented(self) -> None:
        """Public functions, classes, protocols, and records require useful API help."""

        missing: list[str] = []
        for path in _source_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in tree.body:
                if (
                    isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                    and not node.name.startswith("_")
                    and ast.get_docstring(node) is None
                ):
                    missing.append(f"{path}:{node.lineno} {node.name}")
        self.assertEqual(missing, [])

    def test_source_arguments_and_local_variables_use_snake_case(self) -> None:
        invalid: list[str] = []
        for path in _source_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for function in (
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            ):
                if function.name not in FRAMEWORK_METHODS and not SNAKE_CASE.fullmatch(
                    function.name
                ):
                    invalid.append(f"{path}:{function.lineno} function {function.name}")
                arguments = (
                    *function.args.posonlyargs,
                    *function.args.args,
                    *function.args.kwonlyargs,
                )
                for argument in arguments:
                    if not SNAKE_CASE.fullmatch(argument.arg):
                        invalid.append(f"{path}:{function.lineno} argument {argument.arg}")
                for node in ast.walk(function):
                    if (
                        isinstance(node, ast.Name)
                        and isinstance(node.ctx, ast.Store)
                        and not SNAKE_CASE.fullmatch(node.id)
                    ):
                        invalid.append(f"{path}:{node.lineno} variable {node.id}")
        self.assertEqual(invalid, [])

    def test_internal_dependency_graph_is_acyclic_and_point_package_is_independent(self) -> None:
        module_paths = {_module_name(path): path for path in _source_files()}
        modules = set(module_paths)
        edges = {
            name: _local_imports(
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path)),
                modules,
                current_module=name,
                is_package=path.name == "__init__.py",
            )
            for name, path in module_paths.items()
        }
        point_to_sso = {
            target
            for source, targets in edges.items()
            if source.startswith("transparent_optimization")
            for target in targets
            if target.startswith("designopt")
        }
        self.assertEqual(point_to_sso, set())

        visited: set[str] = set()
        active: list[str] = []

        def visit(module: str) -> None:
            if module in active:
                cycle = " -> ".join((*active[active.index(module) :], module))
                self.fail(f"internal import cycle: {cycle}")
            if module in visited:
                return
            active.append(module)
            for dependency in edges[module]:
                visit(dependency)
            active.pop()
            visited.add(module)

        for module in modules:
            visit(module)

    def test_runtime_imports_stay_within_the_dependency_policy(self) -> None:
        allowed = {
            # Matplotlib requires Pillow and the GIF writer uses its public
            # save options directly to set the frame delay and the loop count.
            "PIL",
            "cmocean",
            "matplotlib",
            "mpl_toolkits",
            "numpy",
            "openpyxl",
            "scipy",
            "sklearn",
            "designopt",
            "transparent_optimization",
        }
        standard_library = {
            "__future__",
            "collections",
            "colorsys",
            "copy",
            "csv",
            "dataclasses",
            "datetime",
            "enum",
            "functools",
            "importlib",
            "inspect",
            "itertools",
            "logging",
            "math",
            "numbers",
            "pathlib",
            "re",
            "shutil",
            "sys",
            "time",
            "typing",
            "warnings",
            "xml",
        }
        unexpected: set[str] = set()
        for path in _source_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = (alias.name.partition(".")[0] for alias in node.names)
                elif (
                    isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0
                ):
                    roots = (node.module.partition(".")[0],)
                else:
                    continue
                unexpected.update(
                    root for root in roots if root not in allowed and root not in standard_library
                )
        self.assertEqual(unexpected, set())

    def test_distribution_metadata_keeps_the_requested_identity_and_lean_dependencies(self) -> None:
        with (PROJECT_ROOT / "pyproject.toml").open("rb") as stream:
            project = tomllib.load(stream)["project"]
        self.assertEqual(project["name"], "designopt")
        self.assertEqual(project["authors"], [{"name": "Eduardo Rodrigues Della Noce"}])
        self.assertEqual(project["license"], "MIT OR Apache-2.0")
        self.assertEqual(project["license-files"], ["LICENSE-MIT", "LICENSE-APACHE", "NOTICE"])
        dependencies = tuple(project["dependencies"])
        self.assertEqual(len(dependencies), 3)
        self.assertEqual(
            {dependency.partition(">=")[0] for dependency in dependencies},
            {"numpy", "scipy", "matplotlib"},
        )
        complete_metadata = repr(project).casefold()
        self.assertNotIn("pydantic", complete_metadata)
        self.assertNotIn("pandas", complete_metadata)
        self.assertNotIn("lpl optimization toolbox", complete_metadata)


if __name__ == "__main__":
    unittest.main()
