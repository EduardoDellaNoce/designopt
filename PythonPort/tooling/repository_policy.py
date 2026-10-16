"""Check declared build inputs, lazy export listings, and useful documentation diagnostics.

Discover current workspace projects. Publication checks also inspect source licenses.
Keep repository rules separate from numerical and other product behavior tests.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import ast
import json
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from tooling import documentation_policy
from tooling.workspace import discover_workspace


@dataclass(frozen=True)
class Diagnostic:
    """Store a rule identifier, input path, and actionable explanation."""

    rule: str
    path: str
    message: str


def source_license_errors(root: Path, identifier: str) -> list[Diagnostic]:
    """Return source files missing the owning project's declared license identifier.

    Publication uses Software Package Data Exchange (SPDX) headers to identify licenses.
    This check compares each Python source header with its declared project license.
    It does not establish copyright ownership or replace legal review.
    """
    return [
        Diagnostic("source-license", str(path), f"Missing SPDX identifier {identifier}")
        for path in sorted(root.rglob("*.py"))
        if f"SPDX-License-Identifier: {identifier}" not in path.read_text(encoding="utf-8")
    ]


def lazy_export_errors(source_root: Path) -> list[Diagnostic]:
    """Return disagreements between the three export listings of lazily loaded packages.

    A lazily loaded package initializer defines a module-level ``_EXPORT_MODULES`` map from each
    export name to its owning module. Its ``__getattr__`` imports that owner when a caller first
    requests the name. Static type checkers read the imports under ``if TYPE_CHECKING:`` instead.
    Documentation tools, linters, and ``from package import *`` read the literal ``__all__``.
    All three listings must name the same exports. The type-checking import and the map must also
    name the same owning module. Strict type checking verifies that each type-checking import
    exists. Agreement therefore also shows that every runtime lookup names an existing export.
    The check parses ``__init__.py`` files with ``ast`` and imports no package.
    """
    errors: list[Diagnostic] = []
    for path in sorted(source_root.rglob("__init__.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported: dict[str, str] = {}
        listings: dict[str, ast.expr] = {}
        for node in tree.body:
            if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
                for statement in node.body:
                    if isinstance(statement, ast.ImportFrom) and statement.module is not None:
                        for alias in statement.names:
                            imported[alias.asname or alias.name] = statement.module
            elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        listings[target.id] = node.value
        if "_EXPORT_MODULES" not in listings:
            continue
        package = ".".join(path.parent.relative_to(source_root).parts)
        try:
            mapped = dict(ast.literal_eval(listings["_EXPORT_MODULES"]))
            exported = set(ast.literal_eval(listings.get("__all__", ast.List(elts=[]))))
        except (TypeError, ValueError):
            message = f"{package}: _EXPORT_MODULES and __all__ must be literal listings"
            errors.append(Diagnostic("lazy-exports", str(path), message))
            continue
        shared = imported.keys() & mapped.keys()
        owners_differ = {name for name in shared if imported[name] != mapped[name]}
        mismatches = {
            "only under TYPE_CHECKING": imported.keys() - mapped,
            "only in _EXPORT_MODULES": mapped.keys() - imported,
            "missing from __all__": mapped.keys() - exported,
            "only in __all__": exported - mapped.keys(),
            "with different TYPE_CHECKING and _EXPORT_MODULES owners": owners_differ,
        }
        problems = [
            f"names {description}: {', '.join(sorted(names))}"
            for description, names in mismatches.items()
            if names
        ]
        if problems:
            message = f"{package}: " + "; ".join(problems)
            errors.append(Diagnostic("lazy-exports", str(path), message))
    return errors


def metadata_errors(root: Path) -> list[Diagnostic]:
    """Return missing declared license files and package build inputs.

    Resolve patterns in project metadata against the selected project directory.
    A missing input can produce an incomplete distribution archive.
    """
    errors: list[Diagnostic] = []
    document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    for pattern in document["project"].get("license-files", ()):
        if not any(root.glob(pattern)):
            errors.append(Diagnostic("license-file", str(root), f"No file matches {pattern}"))
    targets = document.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {})
    for target in targets.values():
        for entry in (*target.get("packages", ()), *target.get("include", ())):
            if not any(root.glob(entry.lstrip("/"))):
                errors.append(Diagnostic("build-input", str(root), f"No input matches {entry}"))
    return errors


def check_repository(root: Path, *, publication: bool = False) -> list[Diagnostic]:
    """Return build, lazy export, and documentation errors for the selected workspace.

    If publication is selected, also check licenses in buildable source projects.
    Read current metadata and authored documentation instead of stored inventories.
    Runtime and installation lanes validate each project's declared Python support.
    """
    root = root.resolve()
    errors: list[Diagnostic] = []
    for project in discover_workspace(root):
        errors.extend(metadata_errors(project.root))
        if project.buildable and (project.root / "src").is_dir():
            errors.extend(lazy_export_errors(project.root / "src"))
        if publication and project.buildable:
            metadata = tomllib.loads((project.root / "pyproject.toml").read_text(encoding="utf-8"))
            errors.extend(
                source_license_errors(project.root / "src", metadata["project"]["license"])
            )
    for check in (
        documentation_policy.check_python_markdown_local_links_and_anchors_resolve,
        documentation_policy.check_documented_extras_exist_in_project_metadata,
        documentation_policy.check_python_docs_are_utf8_without_known_mojibake,
    ):
        try:
            check(root)
        except (AssertionError, ValueError, OSError) as error:
            errors.append(Diagnostic("documentation", str(root / "docs"), str(error)))
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """Print JavaScript Object Notation (JSON) diagnostics and fail when errors exist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--publication", action="store_true", help="Also check source licenses")
    options = parser.parse_args(argv)
    errors = check_repository(options.root, publication=options.publication)
    print(json.dumps([asdict(error) for error in errors], indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
