"""Check local repository policy and return diagnostics with stable identifiers.

Discover current source and project inputs instead of enforcing fixed file or test
counts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import ast
import json
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from policy import documentation_policy
from policy.api_documentation import undocumented_names
from tooling.workspace import discover_workspace


@dataclass(frozen=True)
class Diagnostic:
    """Store one policy failure with a stable identifier, path, and readable explanation."""

    rule: str
    path: str
    message: str


def source_license_errors(root: Path, identifier: str) -> list[Diagnostic]:
    """Return authored-source license errors for each owning distribution (an installable
    Python project with its own metadata and version).

    Compare source headers with the declared project license in the static-policy
    session.
    """
    return [
        Diagnostic("source-license", str(path), f"Missing SPDX identifier {identifier}")
        for path in sorted(root.rglob("*.py"))
        if f"SPDX-License-Identifier: {identifier}" not in path.read_text(encoding="utf-8")
    ]


def metadata_errors(root: Path) -> list[Diagnostic]:
    """Return invalid build-input diagnostics without requiring fixed inventory counts.

    Discover current projects, dependencies, and import roots from their metadata.
    """
    errors: list[Diagnostic] = []
    document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = document["project"]
    for pattern in project.get("license-files", ()):
        if not any(root.glob(pattern)):
            errors.append(Diagnostic("license-file", str(root), f"No file matches {pattern}"))
    for target in (
        document.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {}).values()
    ):
        for entry in (*target.get("packages", ()), *target.get("include", ())):
            if not any(root.glob(entry.lstrip("/"))):
                errors.append(Diagnostic("build-input", str(root), f"No input matches {entry}"))
    errors.extend(source_license_errors(root / "src", project["license"]))
    return errors


def discover_component_owners(root: Path) -> dict[str, tuple[str, ...]]:
    """Return test ownership from current buildable Python projects and their test directories.

    New suites inherit their owning project without a separate stored suite list.
    """
    owners: dict[str, tuple[str, ...]] = {}
    for project in discover_workspace(root):
        suites = tuple(
            path.relative_to(root).as_posix()
            for path in sorted((project.root / "tests").rglob("test_*.py"))
        )
        owners[project.name] = suites
    return owners


def private_distribution_import_errors(root: Path) -> list[Diagnostic]:
    """Reject literal imports of private modules or symbols across distributions.

    Parameters
    ----------
    root : pathlib.Path
        Python workspace whose buildable source projects define ownership.

    Returns
    -------
    list of Diagnostic
        Private imports across distribution (an installable Python project with its own
        metadata and version) boundaries reported by local static policy. Imports
        within the same distribution remain valid. This rule checks literal imports.
        Dynamic
        lookup and attribute access are outside its scope. Independent behavior checks
        remain
        necessary.

    Notes
    -----
    Derive source ownership from workspace projects and inspect declared import syntax.
    """
    workspace = root.resolve()
    projects = tuple(item for item in discover_workspace(workspace) if item.buildable)
    import_owners = {
        public_root: project.name for project in projects for public_root in project.import_roots
    }
    errors: list[Diagnostic] = []
    for project in projects:
        for path in sorted((project.root / "src").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                imports: tuple[tuple[str, tuple[str, ...]], ...] = ()
                if isinstance(node, ast.Import):
                    imports = tuple((alias.name, ()) for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    imports = ((node.module, tuple(alias.name for alias in node.names)),)
                for module, symbols in imports:
                    for public_root, owner in import_owners.items():
                        if owner == project.name or not (
                            module == public_root or module.startswith(public_root + ".")
                        ):
                            continue
                        private_module = any(part.startswith("_") for part in module.split("."))
                        private_symbols = tuple(name for name in symbols if name.startswith("_"))
                        if private_module or private_symbols:
                            errors.append(
                                Diagnostic(
                                    "private-distribution-import",
                                    f"{path.relative_to(workspace).as_posix()}:{node.lineno}",
                                    f"{project.name} imports private API from {owner}: "
                                    f"{module} {', '.join(private_symbols)}".strip(),
                                )
                            )
    return errors


def check_repository(root: Path) -> list[Diagnostic]:
    """Return diagnostics from local static-policy checks.

    Run these source and metadata rules separately from numerical and behavioral tests.
    """
    root = root.resolve()
    errors: list[Diagnostic] = []
    for project in discover_workspace(root):
        errors.extend(metadata_errors(project.root))
    errors.extend(
        Diagnostic("api-documentation", name, "Public name is undocumented")
        for name in undocumented_names(root)
    )
    for check in (
        documentation_policy.check_python_markdown_local_links_and_anchors_resolve,
        documentation_policy.check_documented_extras_exist_in_project_metadata,
        documentation_policy.check_python_project_ranges_agree,
        documentation_policy.check_python_docs_are_utf8_without_known_mojibake,
    ):
        try:
            check(root)
        except (AssertionError, ValueError, OSError) as error:
            errors.append(Diagnostic("documentation", str(root / "docs"), str(error)))
    errors.extend(private_distribution_import_errors(root))
    owners = discover_component_owners(root)
    if not any(owners.values()):
        errors.append(Diagnostic("suite-discovery", str(root), "No Python behavior suites"))
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """Print JavaScript Object Notation (JSON) diagnostics and return a nonzero status when
    policy
    fails.
    """
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    options = parser.parse_args(argv)
    errors = check_repository(options.root)
    print(json.dumps([asdict(error) for error in errors], indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
