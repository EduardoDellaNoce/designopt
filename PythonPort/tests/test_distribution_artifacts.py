"""Check release archive identity, pair completeness, and project dependency discovery.

Use controlled filenames and project metadata to test the release-selection rules.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import runpy
import zipfile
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
    assert complete_artifact_set(filenames, projects=("first", "second")) is accepted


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


def _metadata_workspace(root: Path, declarations: str = "") -> Path:
    """Create a controlled metadata-only candidate without implicit license files.

    Bypass import-package selection so archive tests isolate generated metadata policy.
    """
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname="designopt"\nversion="1.0"\nlicense-files=[]\n'
        "[tool.hatch.build.targets.wheel]\nbypass-selection=true\n" + declarations,
        encoding="utf-8",
    )
    return root


def _metadata_wheel(root: Path, members: set[str], *, workspace: Path | None = None) -> Path:
    """Create a wheel with independently specified metadata member names.

    Use placeholder bytes for generated metadata. If a workspace is supplied, copy
    each legal member from its project-relative source path. This preserves both legal
    member selection and the source bytes required by archive qualification.
    """
    wheel = root / "designopt-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for member in members:
            content = (
                (workspace / member.removeprefix("licenses/")).read_bytes()
                if workspace is not None and member.startswith("licenses/")
                else b"metadata"
            )
            archive.writestr(f"designopt-1.0.dist-info/{member}", content)
    return wheel


@pytest.mark.parametrize(
    "declarations",
    (
        '[project.scripts]\ncalculate="designopt:calculate"\n',
        '[project.gui-scripts]\nview="designopt:view"\n',
        '[project.entry-points."designopt.plugins"]\nsolver="designopt:solve"\n',
    ),
)
def test_wheel_accepts_entry_point_metadata_for_declared_commands_and_plugins(
    tmp_path: Path, declarations: str
) -> None:
    """Accept entry-point records for each standard project declaration.

    The same wheel member stores console commands, graphical commands, and plugins.
    Project metadata identifies this requirement without a distribution-specific list.
    """
    workspace = _metadata_workspace(tmp_path / "workspace", declarations)
    wheel = _metadata_wheel(tmp_path, {"METADATA", "RECORD", "WHEEL", "entry_points.txt"})
    noxfile.validate_artifact_contents(wheel, workspace)


def test_wheel_rejects_missing_declared_entry_point_metadata(tmp_path: Path) -> None:
    """Reject a wheel that drops declared command installation metadata.

    Package source can pass its tests while the installed command remains unavailable.
    """
    workspace = _metadata_workspace(
        tmp_path / "workspace", '[project.scripts]\ncalculate="designopt:calculate"\n'
    )
    wheel = _metadata_wheel(tmp_path, {"METADATA", "RECORD", "WHEEL"})
    with pytest.raises(ValueError, match=r"missing=.*entry_points\.txt"):
        noxfile.validate_artifact_contents(wheel, workspace)


@pytest.mark.parametrize(
    "declarations",
    ("", "[project.scripts]\n", '[project.entry-points."designopt.plugins"]\n'),
)
def test_wheel_rejects_entry_point_metadata_without_declared_entries(
    tmp_path: Path, declarations: str
) -> None:
    """Reject unexpected command metadata for absent or empty declarations.

    Empty entry-point tables do not request generated entry-point records.
    """
    workspace = _metadata_workspace(tmp_path / "workspace", declarations)
    wheel = _metadata_wheel(tmp_path, {"METADATA", "RECORD", "WHEEL"})
    noxfile.validate_artifact_contents(wheel, workspace)
    wheel = _metadata_wheel(tmp_path, {"METADATA", "RECORD", "WHEEL", "entry_points.txt"})
    with pytest.raises(ValueError, match=r"unexpected=.*entry_points\.txt"):
        noxfile.validate_artifact_contents(wheel, workspace)


def test_wheel_accepts_renamed_and_nested_license_files_from_declared_patterns(
    tmp_path: Path,
) -> None:
    """Accept exact license member paths selected by project-relative glob patterns.

    Glob patterns select authored legal notices. Their directory structure remains
    below the wheel's licenses directory, so unrelated filenames need no checker edit.
    """
    workspace = _metadata_workspace(tmp_path / "workspace")
    (workspace / "pyproject.toml").write_text(
        '[project]\nname="designopt"\nversion="1.0"\n'
        'license-files=["legal/*.txt", "NOTICE-renamed"]\n'
        "[tool.hatch.build.targets.wheel]\nbypass-selection=true\n",
        encoding="utf-8",
    )
    legal = workspace / "legal"
    legal.mkdir()
    (legal / "terms.txt").write_text("Terms\n", encoding="utf-8")
    (legal / "third-party.txt").write_text("Third-party terms\n", encoding="utf-8")
    (legal / "working-copy.md").write_text("Draft\n", encoding="utf-8")
    (legal / ".draft.txt").write_text("Private draft\n", encoding="utf-8")
    (workspace / "NOTICE-renamed").write_text("Notice\n", encoding="utf-8")
    members = {
        "METADATA",
        "RECORD",
        "WHEEL",
        "licenses/legal/terms.txt",
        "licenses/legal/third-party.txt",
        "licenses/NOTICE-renamed",
    }
    wheel = _metadata_wheel(tmp_path, members, workspace=workspace)
    noxfile.validate_artifact_contents(wheel, workspace)
    wheel = _metadata_wheel(
        tmp_path, members - {"licenses/legal/third-party.txt"}, workspace=workspace
    )
    with pytest.raises(ValueError, match=r"missing=.*legal/third-party\.txt"):
        noxfile.validate_artifact_contents(wheel, workspace)


def test_expected_wheel_metadata_uses_backend_license_defaults_when_unspecified(
    tmp_path: Path,
) -> None:
    """Resolve backend license defaults when project metadata omits license-files.

    Hatch discovers standard license names automatically. The checker must accept those
    records while excluding a filename that does not match a default pattern.
    """
    (tmp_path / "pyproject.toml").write_text('[project]\nname="designopt"\n', encoding="utf-8")
    for name in ("LICENSE-custom", "COPYING", "NOTICE", "draft.txt"):
        (tmp_path / name).write_text("Legal notice\n", encoding="utf-8")
    assert noxfile.expected_wheel_dist_info_members(tmp_path, "designopt") == {
        "METADATA",
        "RECORD",
        "WHEEL",
        "licenses/LICENSE-custom",
        "licenses/COPYING",
        "licenses/NOTICE",
    }


def test_expected_wheel_metadata_rejects_unmatched_declared_license_patterns(
    tmp_path: Path,
) -> None:
    """Reject a declaration whose legal notice cannot be included in the wheel.

    A pattern with no files cannot supply the declared legal metadata.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="designopt"\nlicense-files=["missing/*.txt"]\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"missing/\*\.txt"):
        noxfile.expected_wheel_dist_info_members(tmp_path, "designopt")


@pytest.mark.parametrize("missing", ("METADATA", "RECORD", "WHEEL"))
def test_wheel_still_requires_base_metadata(tmp_path: Path, missing: str) -> None:
    """Reject a wheel that omits a required metadata record.

    Optional project-derived members cannot replace wheel format requirements.
    """
    workspace = _metadata_workspace(tmp_path / "workspace")
    wheel = _metadata_wheel(tmp_path, {"METADATA", "RECORD", "WHEEL"} - {missing})
    with pytest.raises(ValueError, match=f"missing=.*{missing}"):
        noxfile.validate_artifact_contents(wheel, workspace)


def test_wheel_rejects_unexpected_metadata_after_deriving_declared_members(tmp_path: Path) -> None:
    """Reject an extra metadata file even when required records are complete.

    Deriving optional members preserves the archive's exact membership policy.
    """
    workspace = _metadata_workspace(tmp_path / "workspace")
    wheel = _metadata_wheel(tmp_path, {"METADATA", "RECORD", "WHEEL", "unrelated.txt"})
    with pytest.raises(ValueError, match=r"unexpected=.*unrelated\.txt"):
        noxfile.validate_artifact_contents(wheel, workspace)
