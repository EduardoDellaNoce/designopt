"""Tests for independent distribution release preparation and validation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import prepare_release
import run_pre_release_checks


def _write_project(root: Path, name: str, version: str, notes: str = "- Pending change.\n") -> Path:
    """Create minimal publishable metadata used by release-management tests.

    Parameters
    ----------
    root : pathlib.Path
        Empty project directory to populate.
    name : str
        Distribution name written to ``pyproject.toml``.
    version : str
        Project version written to ``pyproject.toml``.
    notes : str, optional
        Content placed in the ``Unreleased`` changelog section.

    Returns
    -------
    pathlib.Path
        Populated project root.
    """

    root.mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (root / "CHANGELOG.md").write_text(
        f"# Changelog\n\n## Unreleased\n\n{notes}",
        encoding="utf-8",
    )
    return root


def test_development_release_changes_only_the_selected_distribution(tmp_path: Path) -> None:
    """A development bump leaves other project versions and changelog notes untouched."""

    selected = _write_project(tmp_path / "packages" / "designopt-core", "designopt-core", "1.2.0")
    other = _write_project(tmp_path / "packages" / "designopt-point", "designopt-point", "7.0.0")

    changes = prepare_release.prepare_changes(
        tmp_path,
        "designopt-core",
        "1.3.0.dev0",
        date(2026, 8, 23),
    )

    assert set(changes) == {selected / "pyproject.toml"}
    assert 'version = "1.3.0.dev0"' in changes[selected / "pyproject.toml"][1]
    assert 'version = "7.0.0"' in (other / "pyproject.toml").read_text(encoding="utf-8")


def test_final_release_cuts_only_the_selected_changelog(tmp_path: Path) -> None:
    """A final release moves pending notes below a dated version heading."""

    selected = _write_project(
        tmp_path / "apps" / "designopt-xray",
        "designopt-xray",
        "2.0.0.dev3",
        "- Added a control.\n",
    )

    changes = prepare_release.prepare_changes(
        tmp_path,
        "designopt-xray",
        "2.0.0",
        date(2026, 8, 23),
    )

    changelog = changes[selected / "CHANGELOG.md"][1]
    assert "## Unreleased\n\n## 2.0.0 - 2026-08-23" in changelog
    assert "- Added a control." in changelog


def test_umbrella_bounds_follow_current_component_versions() -> None:
    """Preparing the umbrella records each independently versioned component floor."""

    projects = {
        name: prepare_release.Project(name, f"{index}.0.0", Path(name))
        for index, name in enumerate(prepare_release.UMBRELLA_REQUIREMENTS, start=1)
    }
    requirements = "\n".join(
        f'    "{name}>=0.1.0",' for name in prepare_release.UMBRELLA_REQUIREMENTS
    )

    updated = prepare_release.update_umbrella_bounds(requirements, projects)

    for index, name in enumerate(prepare_release.UMBRELLA_REQUIREMENTS, start=1):
        assert f'"{name}>={index}.0.0"' in updated


def test_metadata_validation_accepts_independent_versions(tmp_path: Path) -> None:
    """The quality gate validates versions without requiring family-wide equality."""

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "workspace"\nversion = "99.0.0"\n',
        encoding="utf-8",
    )
    _write_project(tmp_path / "packages" / "designopt", "designopt", "3.0.0")
    _write_project(tmp_path / "packages" / "designopt-core", "designopt-core", "1.4.2")
    _write_project(tmp_path / "apps" / "designopt-xray", "designopt-xray", "8.1.0rc1")
    for name in run_pre_release_checks.REQUIRED_METADATA_FILES:
        path = tmp_path / name
        if name == "CITATION.cff":
            path.write_text('version: "3.0.0"\n', encoding="utf-8")
        elif name == "CHANGELOG.md":
            path.write_text("# Changelog\n\n## Unreleased\n", encoding="utf-8")
        else:
            path.write_text(f"{name}\n", encoding="utf-8")

    assert run_pre_release_checks._release_metadata_errors(tmp_path) == []
