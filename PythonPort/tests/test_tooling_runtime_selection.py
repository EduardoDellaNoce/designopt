"""Check independent compatibility ranges with small controlled metadata fixtures.

Runtime selection uses declared bounds and a supplied current interpreter.
Project eligibility follows each declaration instead of requiring equal ranges.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

from noxfile import matrix_test_roots
from tooling.runtimes import (
    compatible_projects,
    declared_python_support,
    selected_python_versions,
)


def test_independent_ranges_select_their_combined_minor_runtimes() -> None:
    """Check that overlapping project declarations contribute their supported runtimes."""
    specifications = {"first": ">=3.12,<3.14", "second": ">=3.13,<3.15"}
    assert set(selected_python_versions(specifications, current=(3, 13))) == {
        "3.12",
        "3.13",
        "3.14",
    }
    assert set(compatible_projects(specifications, "3.12")) == {"first"}
    assert set(compatible_projects(specifications, "3.14")) == {"second"}
    assert set(compatible_projects(specifications, "3.13")) == {"first", "second"}


def test_open_range_selects_through_the_supplied_current_runtime() -> None:
    """Check that open upper bounds select current runtimes without claiming future support."""
    assert set(selected_python_versions({"project": ">=3.12"}, current=(3, 14))) == {
        "3.12",
        "3.13",
        "3.14",
    }


def test_runtime_selection_uses_distribution_metadata_independently(tmp_path: Path) -> None:
    """Check that actual discovered metadata preserves each distribution's eligibility."""
    for relative, name, specification in (
        (".", "umbrella", ">=3.13,<3.15"),
        ("packages/component", "component", ">=3.12,<3.14"),
    ):
        project = tmp_path / relative
        project.mkdir(parents=True, exist_ok=True)
        (project / "pyproject.toml").write_text(
            '[build-system]\nrequires=[]\nbuild-backend="example"\n'
            f'[project]\nname="{name}"\nversion="1.0"\nrequires-python="{specification}"\n',
            encoding="utf-8",
        )
    specifications = declared_python_support(tmp_path)
    assert set(compatible_projects(specifications, "3.12")) == {"component"}
    assert set(compatible_projects(specifications, "3.14")) == {"umbrella"}


def test_compatible_release_bounds_include_current_minor_runtimes() -> None:
    """Check the implied major-version bound of a two-part compatible-release declaration."""
    assert set(selected_python_versions({"project": "~=3.12"}, current=(3, 14))) == {
        "3.12",
        "3.13",
        "3.14",
    }


def test_major_wildcard_selects_the_current_eligible_runtime() -> None:
    """Check that a major wildcard selects a real current version instead of inventing 3.0."""
    assert selected_python_versions({"project": "==3.*"}, current=(3, 14)) == ("3.14",)


def test_patch_minimum_selects_an_explicit_compatible_patch_runtime() -> None:
    """Check that a patch minimum retains its minor family with an unambiguous runtime."""
    specifications = {"project": ">=3.12.1,<3.15"}
    runtimes = selected_python_versions(specifications, current=(3, 14))
    assert set(runtimes) == {"3.12.1", "3.13", "3.14"}
    assert all(compatible_projects(specifications, runtime) for runtime in runtimes)


def test_patch_compatible_release_selects_only_its_minor_family() -> None:
    """Check that a three-part compatible-release requirement excludes the next minor family."""
    assert selected_python_versions({"project": "~=3.12.1"}, current=(3, 14)) == ("3.12.1",)


def test_matrix_behavior_roots_follow_runtime_eligibility_and_implementation_ownership(
    tmp_path: Path,
) -> None:
    """Check implementation tests without collecting umbrella or development tooling."""
    for relative, name, specification, buildable in (
        (".", "umbrella", ">=3.13,<3.15", True),
        ("packages/earlier", "earlier", ">=3.12,<3.14", True),
        ("apps/later", "later", ">=3.13,<3.15", True),
        ("examples", "development", ">=3.12,<3.15", False),
    ):
        project = tmp_path / relative
        (project / "tests").mkdir(parents=True)
        source = project / "src" / name if buildable else project / name
        source.mkdir(parents=True)
        (source / "__init__.py").write_text("", encoding="utf-8")
        build = '[build-system]\nrequires=[]\nbuild-backend="example"\n' if buildable else ""
        (project / "pyproject.toml").write_text(
            build + f'[project]\nname="{name}"\nversion="1.0"\nrequires-python="{specification}"\n',
            encoding="utf-8",
        )
    (tmp_path / "tests" / "integration").mkdir()
    specifications = declared_python_support(tmp_path)
    assert set(matrix_test_roots(compatible_projects(specifications, "3.12"), tmp_path)) == {
        "packages/earlier/tests"
    }
    assert set(matrix_test_roots(compatible_projects(specifications, "3.14"), tmp_path)) == {
        "apps/later/tests",
        "tests/integration",
    }
