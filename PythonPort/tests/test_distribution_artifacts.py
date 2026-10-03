"""Check release archive identity, pair completeness, and project dependency discovery.

Use controlled filenames and project metadata to test the release-selection rules.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import pytest
from packaging.version import Version

import noxfile
from tooling.distributions import (
    RELEASE_DISTRIBUTIONS,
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
        artifact_identity(filename)


def test_release_requires_a_wheel_and_sdist_for_each_project() -> None:
    """Verify that duplicates, missing pairs, foreign archives and extras (named groups of
    optional dependencies) fail completeness."""
    complete = tuple(
        item.name.replace("-", "_") + suffix
        for item in RELEASE_DISTRIBUTIONS
        for suffix in ("-1.0-py3-none-any.whl", "-1.0.tar.gz")
    )
    assert complete_artifact_set(reversed(complete))
    assert not complete_artifact_set(complete[:-1])
    assert not complete_artifact_set((*complete[:-1], complete[0]))
    assert not complete_artifact_set((*complete, "designopt-2.0.tar.gz"))
    assert not complete_artifact_set((*complete[:-1], "other-1.0.tar.gz"))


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
