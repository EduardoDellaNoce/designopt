"""Static repository policy with discoverable inputs and structured diagnostics.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from policy import documentation_policy
from policy.api_documentation import undocumented_names


@dataclass(frozen=True)
class Diagnostic:
    """One actionable policy failure, identified independently of its prose."""

    rule: str
    path: str
    message: str


def source_license_errors(root: Path, identifier: str) -> list[Diagnostic]:
    """Check authored source headers against the owning distribution license."""
    return [
        Diagnostic("source-license", str(path), f"Missing SPDX identifier {identifier}")
        for path in sorted(root.rglob("*.py"))
        if f"SPDX-License-Identifier: {identifier}" not in path.read_text(encoding="utf-8")
    ]


def metadata_errors(root: Path) -> list[Diagnostic]:
    """Validate build inputs without fixing package, dependency, or module counts."""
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
    """Discover suite ownership from live Python projects and their test trees.

    New suites automatically belong to their buildable project. No maintained
    suite list participates in qualification.
    """
    projects = [
        root,
        *sorted(root.glob("packages/*")),
        *sorted(root.glob("apps/*")),
        root / "examples",
    ]
    owners: dict[str, tuple[str, ...]] = {}
    for project in projects:
        metadata = project / "pyproject.toml"
        if not metadata.is_file():
            continue
        name = tomllib.loads(metadata.read_text(encoding="utf-8"))["project"]["name"]
        suites = tuple(
            path.relative_to(root).as_posix()
            for path in sorted((project / "tests").rglob("test_*.py"))
        )
        owners[name] = suites
    return owners


def check_repository(root: Path) -> list[Diagnostic]:
    """Run local static policy separately from numerical and behavioral tests."""
    root = root.resolve()
    errors: list[Diagnostic] = []
    projects = [
        root,
        *sorted((root / "packages").glob("*")),
        *sorted((root / "apps").glob("*")),
        root / "examples",
    ]
    for project in projects:
        if (project / "pyproject.toml").is_file():
            errors.extend(metadata_errors(project))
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
    owners = discover_component_owners(root)
    if not any(owners.values()):
        errors.append(Diagnostic("suite-discovery", str(root), "No Python behavior suites"))
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """Print JSON diagnostics and return nonzero when static policy fails."""
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    options = parser.parse_args(argv)
    errors = check_repository(options.root)
    print(json.dumps([asdict(error) for error in errors], indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
