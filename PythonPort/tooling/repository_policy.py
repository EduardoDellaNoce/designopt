# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check declared build inputs and useful documentation diagnostics.

The checks discover current workspace projects. Publication checks also inspect source
licenses. Repository rules stay separate from numerical and other product behavior tests.
"""

from __future__ import annotations

import argparse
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

    Parameters
    ----------
    root : Path
        Source directory recursively scanned for Python files.
    identifier : str
        Expected SPDX license expression, compared as literal header text.

    Returns
    -------
    list[Diagnostic]
        One diagnostic for each source file missing the expected SPDX declaration.
    """
    return [
        Diagnostic("source-license", str(path), f"Missing SPDX identifier {identifier}")
        for path in sorted(root.rglob("*.py"))
        if f"SPDX-License-Identifier: {identifier}" not in path.read_text(encoding="utf-8")
    ]


def metadata_errors(root: Path) -> list[Diagnostic]:
    """Return missing declared license files and package build inputs.

    The function resolves patterns in project metadata against the selected project
    directory.
    A missing input can produce an incomplete distribution archive.

    Parameters
    ----------
    root : Path
        Project directory containing pyproject.toml and its declared license/build inputs.

    Returns
    -------
    list[Diagnostic]
        Diagnostics for unmatched license-file patterns and missing declared build inputs.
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
    """Return build and documentation errors for the selected workspace.

    If publication is selected, also check licenses in buildable source projects.
    The function reads current metadata and authored documentation instead of stored
    inventories.
    Runtime and installation lanes validate each project's declared Python support.

    Parameters
    ----------
    root : Path
        Workspace root used to discover current projects and documentation.
    publication : bool, optional
        True also checks declared source licenses in buildable projects. False checks
        metadata and documentation.

    Returns
    -------
    list[Diagnostic]
        Collected build, documentation, and optional publication-license diagnostics. Empty
        means these rules passed.
    """
    root = root.resolve()
    errors: list[Diagnostic] = []
    for project in discover_workspace(root):
        errors.extend(metadata_errors(project.root))
        if publication and project.buildable:
            metadata = tomllib.loads((project.root / "pyproject.toml").read_text(encoding="utf-8"))
            errors.extend(
                source_license_errors(project.root / "src", metadata["project"]["license"])
            )
    for check in (
        documentation_policy.check_python_markdown_local_links_and_anchors_resolve,
        documentation_policy.check_python_docs_are_utf8_without_known_mojibake,
    ):
        try:
            check(root)
        except (AssertionError, ValueError, OSError) as error:
            errors.append(Diagnostic("documentation", str(root), str(error)))
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """Print JavaScript Object Notation (JSON) diagnostics and fail when errors exist.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Command-line tokens without the executable name. None reads process arguments.
        --root selects the workspace.

    Returns
    -------
    int
        Zero when no diagnostics exist; one after printing a nonempty JSON diagnostic list.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--publication", action="store_true", help="Also check source licenses")
    options = parser.parse_args(argv)
    errors = check_repository(options.root, publication=options.publication)
    print(json.dumps([asdict(error) for error in errors], indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
