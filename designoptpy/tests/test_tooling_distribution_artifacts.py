# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check archive identity, pair completeness, project discovery, and the source candidate."""

from __future__ import annotations

import runpy
from pathlib import Path
from unittest.mock import Mock

import nox
import pytest
from packaging.version import Version

import noxfile
from tooling.distributions import (
    artifact_identity,
    discover_distributions,
    matching_artifact_pairs,
    record_candidate_archives,
    verify_candidate_archives,
)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("designoptpy-1.2-py3-none-any.whl", ("designoptpy", "wheel", Version("1.2"))),
        ("designoptpy_xray-1.2.tar.gz", ("designoptpy-xray", "sdist", Version("1.2"))),
    ],
)
def test_artifact_identity_normalizes_supported_projects(
    filename: str, expected: tuple[str, str, Version]
) -> None:
    """Wheel and source archive names give one normalized project name, kind, and version."""
    assert artifact_identity(filename) == expected


@pytest.mark.parametrize(
    "filename",
    ["other-1.0-py3-none-any.whl", "designoptpy-1.0.zip", "designoptpy-1.0.whl"],
)
def test_foreign_or_malformed_artifact_is_rejected(filename: str) -> None:
    """A foreign or malformed archive name is rejected for a selected project."""
    with pytest.raises(ValueError):
        artifact_identity(filename, projects=("designoptpy",))


# Each rejected set breaks one rule and keeps the complete pairs of the other project.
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
    """An archive set passes only with one matching wheel and sdist per selected project."""
    assert matching_artifact_pairs(filenames, ("first", "second")) is accepted


@pytest.mark.parametrize("suffix", ["-py3-none-any.whl", ".tar.gz"])
def test_candidate_rejects_replaced_archives(tmp_path: Path, suffix: str) -> None:
    """A same-name, same-size replacement must invalidate the package check."""
    retained = tmp_path / "distributions"
    retained.mkdir()
    archive = retained / f"first-1.0{suffix}"
    archive.write_bytes(b"tested")
    candidate = tmp_path / "candidate"
    record_candidate_archives(candidate, [archive])
    verify_candidate_archives(candidate, retained)
    archive.write_bytes(b"edited")
    with pytest.raises(ValueError, match="differ"):
        verify_candidate_archives(candidate, retained)


@pytest.mark.parametrize("tag", ["py3-none-any", "cp312-cp312-win_amd64"])
def test_only_universal_wheels_are_shared_across_interpreters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tag: str
) -> None:
    """A platform-specific wheel requires a fresh build for the session."""
    candidate = tmp_path / "candidate"
    retained = tmp_path / "distributions"
    retained.mkdir()
    archive = retained / f"first-1.0-{tag}.whl"
    archive.write_bytes(b"tested")
    marker = tmp_path / "reused"
    monkeypatch.setattr(noxfile, "PYTHON_ROOT", candidate)
    monkeypatch.setenv("DESIGNOPTPY_CANDIDATE_WORKSPACE", str(candidate))
    monkeypatch.setenv("DESIGNOPTPY_ARTIFACT_DIR", str(retained))
    monkeypatch.setenv("DESIGNOPTPY_WHEEL_REUSE_MARKER", str(marker))
    session = Mock(spec=nox.Session)
    session.create_tmp.return_value = str(tmp_path / "session")
    with pytest.raises(ValueError, match="Cannot verify"):
        noxfile._built_wheels(session)
    record_candidate_archives(candidate, [archive])
    wheels = noxfile._built_wheels(session)
    if tag == "py3-none-any":
        assert wheels == retained and marker.exists()
        session.run.assert_not_called()
    else:
        assert wheels != retained and not marker.exists()
        session.run.assert_called_once()


def test_discovery_selects_buildable_projects_and_their_tests(tmp_path: Path) -> None:
    """Discovery finds buildable projects with their normalized names, import roots, and tests."""
    fixtures = {
        ".": ("designoptpy", True),
        "packages/strange-folder": ("Other.Component", True),
        "apps/designoptpy-view": ("designoptpy-view", True),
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
    (tmp_path / "apps/designoptpy-view/tests").mkdir()
    discovered = {item.name: item for item in discover_distributions(tmp_path)}
    assert set(discovered) == {"designoptpy", "other-component", "designoptpy-view"}
    assert discovered["other-component"].project == "packages/strange-folder"
    assert discovered["other-component"].import_roots == ("independent_import",)
    assert discovered["designoptpy-view"].tests == ("apps/designoptpy-view/tests",)


def test_candidate_snapshot_uses_current_and_added_source(tmp_path: Path) -> None:
    """The candidate snapshot copies current and added source and does not share later edits."""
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
    """Citation rendering inserts or replaces the version and keeps the other fields."""
    rendered = noxfile.render_citation(authored, "2.1.0")
    assert 'title: "Controlled software"' in rendered
    assert 'version: "2.1.0"' in rendered
    assert 'version: "0.9"' not in rendered


def test_citation_rendering_rejects_ambiguous_version_fields() -> None:
    """Citation rendering rejects a citation with two version fields."""
    with pytest.raises(ValueError, match="duplicate version"):
        noxfile.render_citation('version: "1.0"\nversion: "1.1"\n', "2.0")
