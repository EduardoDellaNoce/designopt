# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check independent compatibility ranges with small controlled metadata fixtures.

Runtime selection uses declared bounds and a supplied current interpreter.
Project eligibility follows each declaration instead of requiring equal ranges.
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
    """Check that overlapping project declarations contribute their supported runtimes.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A runtime belongs in the matrix when at least one project's declared range accepts it.

    Regression: runtime selection intersecting independent project support ranges.
    """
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
    """Check that open upper bounds select current runtimes without claiming future support.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The supplied current interpreter bounds the otherwise open candidate range.

    Regression: open support ranges selecting unprovided future runtimes.
    """
    assert set(selected_python_versions({"project": ">=3.12"}, current=(3, 14))) == {
        "3.12",
        "3.13",
        "3.14",
    }


def test_runtime_selection_uses_distribution_metadata_independently(tmp_path: Path) -> None:
    """Check that actual discovered metadata preserves each distribution's eligibility.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The controlled distributions accept opposite endpoint runtimes.

    Regression: one distribution's Python bounds overriding another's metadata.
    """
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


def test_matrix_behavior_roots_follow_runtime_eligibility_and_implementation_ownership(
    tmp_path: Path,
) -> None:
    """Check implementation tests without collecting umbrella or development tooling.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Only eligible implementation projects own behavior roots; the umbrella adds integration
    tests.

    Regression: runtime matrices collecting ineligible projects or development-only tests.
    """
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
