"""Workspace architecture, typing, documentation, and license checks.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = PYTHON_ROOT / "packages"
APP_ROOT = PYTHON_ROOT / "apps" / "designopt-xray"
PACKAGE_SPECS = {
    "designopt-core": ("designopt.core", set()),
    "designopt-point": ("designopt.point", {"designopt.core"}),
    "designopt-surrogate": ("designopt.surrogate", {"designopt.core"}),
    "designopt-sso": ("designopt.sso", {"designopt.core", "designopt.point"}),
    "designopt-truss": ("designopt.truss", {"designopt.core"}),
}
SNAKE_CASE = re.compile(r"^_*[a-z][a-z0-9_]*$|^_+$")
FRAMEWORK_METHODS = {"setUp", "tearDown", "setUpClass", "tearDownClass"}


def _library_source_files() -> tuple[Path, ...]:
    """Return every source file shipped by a library or application distribution."""

    roots = (*(PACKAGE_ROOT / name / "src" for name in PACKAGE_SPECS), APP_ROOT / "src")
    return tuple(path for root in roots for path in sorted(root.rglob("*.py")))


def _imports(path: Path) -> set[str]:
    """Return absolute DesignOpt module imports found in one Python file."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(
                alias.name for alias in node.names if alias.name.startswith("designopt")
            )
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and node.module.startswith("designopt")
        ):
            imported.add(node.module)
    return imported


def test_workspace_uses_split_ready_namespace_packages() -> None:
    """Each distribution owns one namespace subtree and no namespace root initializer."""

    for distribution, (module, _allowed) in PACKAGE_SPECS.items():
        source = PACKAGE_ROOT / distribution / "src"
        package = source.joinpath(*module.split("."))
        assert package.is_dir()
        assert (package / "__init__.py").is_file()
        assert not (source / "designopt" / "__init__.py").exists()
        assert (PACKAGE_ROOT / distribution / "tests").is_dir()
    assert not tuple((PYTHON_ROOT / "src").rglob("*.py"))


def test_declared_dependency_direction_matches_runtime_imports() -> None:
    """Source imports may point only inward according to the package layering."""

    roots = {module for module, _allowed in PACKAGE_SPECS.values()}
    violations: list[str] = []
    for distribution, (module, allowed) in PACKAGE_SPECS.items():
        source = PACKAGE_ROOT / distribution / "src"
        for path in source.rglob("*.py"):
            for imported in _imports(path):
                owner = next(
                    (
                        candidate
                        for candidate in roots
                        if imported == candidate or imported.startswith(candidate + ".")
                    ),
                    None,
                )
                if owner is not None and owner != module and owner not in allowed:
                    violations.append(f"{path.relative_to(PYTHON_ROOT)} imports {imported}")
    assert violations == []


def test_distributions_have_independent_metadata_and_split_assets() -> None:
    """Every future repository is buildable and documented from its own directory."""

    expected_names = set(PACKAGE_SPECS) | {"designopt-xray"}
    roots = [*(PACKAGE_ROOT / name for name in PACKAGE_SPECS), APP_ROOT]
    found: set[str] = set()
    for root in roots:
        with (root / "pyproject.toml").open("rb") as stream:
            project = tomllib.load(stream)["project"]
        found.add(project["name"])
        assert project["license"] == "MIT OR Apache-2.0"
        assert project["requires-python"] == ">=3.12"
        assert (root / "LICENSE-MIT").is_file()
        assert (root / "LICENSE-APACHE").is_file()
        assert (root / "NOTICE").is_file()
        assert (root / "README.md").is_file()
        assert (root / "CHANGELOG.md").is_file()
    assert found == expected_names


def test_legacy_package_and_compatibility_aliases_are_absent() -> None:
    """The workspace exposes only DesignOpt package paths and idiomatic SSO entry names."""

    forbidden_text = (
        "designopt.solution_spaces",
        "designopt.surrogates",
        "designopt.product_family",
        "transparent_optimization",
    )
    offenders: list[str] = []
    for path in _library_source_files():
        source = path.read_text(encoding="utf-8")
        if any(name in source for name in forbidden_text):
            offenders.append(str(path.relative_to(PYTHON_ROOT)))
    assert offenders == []
    from designopt import sso

    assert not hasattr(sso, "sso_box_stochastic")
    assert not hasattr(sso, "sso_component_stochastic")


def test_every_source_callable_is_fully_annotated() -> None:
    """Shipped functions retain the strict typing contract during the move."""

    missing: list[str] = []
    for path in _library_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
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
    assert missing == []


def test_public_definitions_are_documented_and_snake_case() -> None:
    """Public callables remain discoverable and Python-native after re-homing."""

    invalid: list[str] = []
    for path in _library_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and not node.name.startswith("_")
                and ast.get_docstring(node) is None
            ):
                invalid.append(f"{path}:{node.lineno} undocumented {node.name}")
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name not in FRAMEWORK_METHODS
                and not SNAKE_CASE.fullmatch(node.name)
            ):
                invalid.append(f"{path}:{node.lineno} function {node.name}")
    assert invalid == []


def test_source_files_carry_the_spdx_header() -> None:
    """All library and application implementation files retain file-scoped SPDX notices."""

    for path in _library_source_files():
        source = path.read_text(encoding="utf-8")
        assert "Copyright 2026 Eduardo Rodrigues Della Noce" in source
        assert "SPDX-License-Identifier: MIT OR Apache-2.0" in source


def test_examples_are_a_separate_project() -> None:
    """Tutorials and integration examples carry their own project metadata and license files."""

    with (PYTHON_ROOT / "examples" / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    assert project["name"] == "designopt-examples"
    assert project["license"] == "MIT OR Apache-2.0"
    assert (PYTHON_ROOT / "examples" / "LICENSE-MIT").is_file()
    assert (PYTHON_ROOT / "examples" / "LICENSE-APACHE").is_file()
