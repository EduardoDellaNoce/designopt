"""Check archive identity, pair completeness, project discovery, and the source candidate.

Use controlled filenames, source files, and project metadata to test the package rules.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from packaging.version import Version

import noxfile
from tooling.distributions import artifact_identity, discover_distributions, matching_artifact_pairs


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


@pytest.mark.parametrize(
    "filenames,accepted",
    [
        pytest.param(
            (
                "second-2.0.tar.gz",
                "second-2.0-py3-none-any.whl",
                "first-1.0.tar.gz",
                "first-1.0-py3-none-any.whl",
            ),
            True,
            id="complete-independent-versions-reversed",
        ),
        pytest.param(
            (
                "first-1.0-py3-none-any.whl",
                "first-1.0.tar.gz",
                "second-2.0-py3-none-any.whl",
            ),
            False,
            id="missing-source-archive",
        ),
        pytest.param(
            (
                "first-1.0-py3-none-any.whl",
                "first-1.0-py3-none-any.whl",
                "first-1.0.tar.gz",
                "second-2.0-py3-none-any.whl",
                "second-2.0.tar.gz",
            ),
            False,
            id="duplicate-wheel",
        ),
        pytest.param(
            (
                "first-1.0-py3-none-any.whl",
                "first-2.0.tar.gz",
                "second-2.0-py3-none-any.whl",
                "second-2.0.tar.gz",
            ),
            False,
            id="within-project-version-mismatch",
        ),
        pytest.param(
            (
                "first-1.0-py3-none-any.whl",
                "first-1.0.tar.gz",
                "second-2.0-py3-none-any.whl",
                "second-2.0.tar.gz",
                "foreign-1.0.tar.gz",
            ),
            False,
            id="foreign-extra-project",
        ),
    ],
)
def test_release_archive_pairs_apply_each_selected_project_rule(
    filenames: tuple[str, ...], accepted: bool
) -> None:
    """Accept independent project versions only when each wheel and source archive agree.

    A wheel is a built Python installation archive.
    Each rejection fixture changes one rule while retaining the other projects' complete pairs.
    Archive order does not affect a complete release.
    """
    assert matching_artifact_pairs(filenames, ("first", "second")) is accepted


def test_discovery_selects_buildable_projects_and_their_tests(tmp_path: Path) -> None:
    fixtures = {
        ".": ("designopt", True),
        "packages/strange-folder": ("Other.Component", True),
        "apps/designopt-view": ("designopt-view", True),
        "examples": ("examples", False),
    }
    for relative, (name, buildable) in fixtures.items():
        project = tmp_path / relative
        project.mkdir(parents=True, exist_ok=True)
        build = '[build-system]\nrequires=[]\nbuild-backend="example"\n' if buildable else ""
        (project / "pyproject.toml").write_text(
            build + f'[project]\nname="{name}"\nversion="1.0"\n', encoding="utf-8"
        )
    (tmp_path / "packages/strange-folder/src/independent_import").mkdir(parents=True)
    (tmp_path / "packages/strange-folder/src/independent_import/__init__.py").write_text("")
    (tmp_path / "apps/designopt-view/tests").mkdir()
    discovered = {item.name: item for item in discover_distributions(tmp_path)}
    assert set(discovered) == {"designopt", "other-component", "designopt-view"}
    assert discovered["other-component"].project == "packages/strange-folder"
    assert discovered["other-component"].import_roots == ("independent_import",)
    assert discovered["designopt-view"].tests == ("apps/designopt-view/tests",)


def test_candidate_snapshot_uses_current_and_added_source(tmp_path: Path) -> None:
    """Check that package candidates include modified and added working source.

    Filesystem selection copies current bytes without version-control metadata.
    Evaluate copied functions so the test observes the candidate's usable behavior.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    current = workspace / "calculation.py"
    current.write_text("def calculate(): return 1 + 2\n", encoding="utf-8")
    current.write_text("def calculate(): return 2 + 3\n", encoding="utf-8")
    added = workspace / "added.py"
    added.write_text("def calculate(): return 4 * 2\n", encoding="utf-8")

    snapshot = noxfile.snapshot_workspace(tmp_path / "candidate", workspace)
    assert runpy.run_path(str(snapshot / "calculation.py"))["calculate"]() == 5
    assert runpy.run_path(str(snapshot / "added.py"))["calculate"]() == 8
    current.write_text("def calculate(): return 100\n", encoding="utf-8")
    assert runpy.run_path(str(snapshot / "calculation.py"))["calculate"]() == 5


@pytest.mark.parametrize(
    "authored",
    ['title: "Controlled software"\n', 'title: "Controlled software"\nversion: "0.9"\n'],
)
def test_citation_rendering_uses_candidate_version(authored: str) -> None:
    rendered = noxfile.render_citation(authored, "2.1.0")
    assert 'title: "Controlled software"' in rendered
    assert 'version: "2.1.0"' in rendered
    assert 'version: "0.9"' not in rendered


def test_citation_rendering_rejects_ambiguous_version_fields() -> None:
    with pytest.raises(ValueError, match="duplicate version"):
        noxfile.render_citation('version: "1.0"\nversion: "1.1"\n', "2.0")
