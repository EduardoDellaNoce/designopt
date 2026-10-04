"""Check release archive identity, pair completeness, and project dependency discovery.

Use controlled filenames and project metadata to test the release-selection rules.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import runpy
import subprocess
from pathlib import Path

import pytest
from packaging.version import Version

import noxfile
from tooling.distributions import (
    artifact_identity,
    complete_artifact_set,
    discover_distributions,
)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("designopt-1.2-py3-none-any.whl", ("designopt", "wheel", Version("1.2"))),
        ("designopt_xray-1.2.tar.gz", ("designopt-xray", "sdist", Version("1.2"))),
    ],
)
def test_artifact_identity_normalizes_supported_projects(
    filename: str, expected: tuple[str, str, Version]
) -> None:
    """Verify that wheel (a built Python installation archive) and source-distribution naming
    conventions yield the supported project identity."""
    assert artifact_identity(filename) == expected


@pytest.mark.parametrize(
    "filename",
    ["other-1.0-py3-none-any.whl", "designopt-1.0.zip", "designopt-1.0.whl"],
)
def test_foreign_or_malformed_artifact_is_rejected(filename: str) -> None:
    """Verify that an archive cannot silently inherit the library's release policy."""
    with pytest.raises(ValueError):
        artifact_identity(filename, projects=("designopt",))


def test_release_requires_a_matching_wheel_and_sdist_for_each_selected_project() -> None:
    """Check that controlled candidate pairs reject duplicates, missing pairs, and foreign names."""
    projects = ("first", "second")
    complete = (
        "first-1.0-py3-none-any.whl",
        "first-1.0.tar.gz",
        "second-2.0-py3-none-any.whl",
        "second-2.0.tar.gz",
    )
    assert complete_artifact_set(reversed(complete), projects=projects)
    assert not complete_artifact_set(complete[:-1], projects=projects)
    assert not complete_artifact_set((*complete[:-1], complete[0]), projects=projects)
    assert not complete_artifact_set((*complete, "first-2.0.tar.gz"), projects=projects)
    assert not complete_artifact_set((*complete[:-1], "foreign-1.0.tar.gz"), projects=projects)


def test_discovery_and_install_closure_follow_project_dependencies(tmp_path: Path) -> None:
    """Check that selection includes indirect extras (named groups of optional dependencies)
    without installing sibling consumers."""
    fixtures = {
        ".": ("designopt", '["designopt-point", "designopt-truss"]'),
        "packages/designopt-core": ("designopt-core", "[]"),
        "packages/designopt-point": ("designopt-point", '["designopt-core[io]"]'),
        "packages/designopt-truss": ("designopt-truss", '["designopt-core"]'),
        "apps/designopt-view": ("designopt-view", '["designopt-point"]'),
    }
    for relative, (name, dependencies) in fixtures.items():
        project = tmp_path / relative
        project.mkdir(parents=True, exist_ok=True)
        optional = (
            '[project.optional-dependencies]\nio=["openpyxl"]\n' if name == "designopt-core" else ""
        )
        (project / "pyproject.toml").write_text(
            '[build-system]\nrequires=[]\nbuild-backend="example"\n'
            f'[project]\nname="{name}"\nversion="1.0"\ndependencies={dependencies}\n' + optional,
            encoding="utf-8",
        )
    app_tests = tmp_path / "apps/designopt-view/tests"
    app_tests.mkdir()
    (app_tests / "test_behavior.py").write_text("def test_view(): pass\n", encoding="utf-8")
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "pyproject.toml").write_text(
        '[project]\nname="examples"\nversion="1.0"\n', encoding="utf-8"
    )
    discovered = {item.name: item for item in discover_distributions(tmp_path)}
    assert discovered["designopt-point"].project == "packages/designopt-point"
    assert discovered["designopt-view"].tests == ("apps/designopt-view/tests",)
    assert "examples" not in discovered
    assert set(noxfile.workspace_installs("designopt-point", tmp_path)) == {
        "packages/designopt-point",
        "packages/designopt-core[io]",
    }


def test_candidate_snapshot_uses_current_and_added_source(tmp_path: Path) -> None:
    """Check that package candidates include modified and added working source.

    Git selects source paths. The snapshot copies current bytes rather than staged bytes.
    Evaluate copied functions so the test observes the candidate's usable behavior.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tracked = workspace / "calculation.py"
    tracked.write_text("def calculate(): return 1 + 2\n", encoding="utf-8")
    subprocess.run(("git", "init", str(workspace)), check=True, capture_output=True)
    git = ("git", "-c", f"safe.directory={workspace.as_posix()}")
    subprocess.run((*git, "add", "calculation.py"), cwd=workspace, check=True, capture_output=True)
    tracked.write_text("def calculate(): return 2 + 3\n", encoding="utf-8")
    added = workspace / "added.py"
    added.write_text("def calculate(): return 4 * 2\n", encoding="utf-8")

    snapshot = noxfile.snapshot_workspace(tmp_path / "candidate", workspace)
    assert runpy.run_path(str(snapshot / "calculation.py"))["calculate"]() == 5
    assert runpy.run_path(str(snapshot / "added.py"))["calculate"]() == 8
    tracked.write_text("def calculate(): return 100\n", encoding="utf-8")
    assert runpy.run_path(str(snapshot / "calculation.py"))["calculate"]() == 5
