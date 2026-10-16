"""Check release preparation with ``uv version`` in a small controlled uv workspace.

Each workspace holds the umbrella, one library, and one application without third-party
dependencies, so ``uv lock`` resolves only local projects.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tomllib
from datetime import date
from pathlib import Path

import pytest

import prepare_release

PROJECTS = {
    ".": "designopt",
    "packages/designopt-point": "designopt-point",
    "apps/designopt-xray": "designopt-xray",
}


def _workspace(root: Path, notes: str = "- Pending change.\n") -> Path:
    """Write a uv workspace whose three projects have version 1.0.0 and pending notes."""
    for relative, name in PROJECTS.items():
        project = root / relative
        project.mkdir(parents=True, exist_ok=True)
        workspace = '[tool.uv.workspace]\nmembers = ["packages/*", "apps/*"]\n'
        (project / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n'
            f'[project]\nname = "{name}"\nversion = "1.0.0"\nrequires-python = ">=3.12"\n'
            + (workspace if relative == "." else ""),
            encoding="utf-8",
        )
        (project / "CHANGELOG.md").write_text(
            f"# Changelog\n\n## Unreleased\n\n{notes}", encoding="utf-8"
        )
    return root


def _version(root: Path, relative: str) -> str:
    return str(
        tomllib.loads((root / relative / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "version"
        ]
    )


def test_final_release_sets_the_version_and_dates_the_notes(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    prepare_release.prepare_release(root, "designopt-point", "1.1.0", date(2026, 10, 2))
    assert _version(root, "packages/designopt-point") == "1.1.0"
    changelog = (root / "packages/designopt-point/CHANGELOG.md").read_text(encoding="utf-8")
    assert "## Unreleased\n\n## 1.1.0 - 2026-10-02\n\n- Pending change." in changelog
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    locked = {package["name"]: package["version"] for package in lock["package"]}
    assert locked["designopt-point"] == "1.1.0"


def test_release_leaves_the_umbrella_and_siblings_unchanged(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    before = {
        relative: (root / relative / name).read_bytes()
        for relative in (".", "apps/designopt-xray")
        for name in ("pyproject.toml", "CHANGELOG.md")
    }
    prepare_release.prepare_release(root, "designopt-point", "1.0.1", date(2026, 10, 2))
    assert {
        relative: (root / relative / name).read_bytes()
        for relative in (".", "apps/designopt-xray")
        for name in ("pyproject.toml", "CHANGELOG.md")
    } == before


def test_development_release_keeps_the_notes_unreleased(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    notes = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    prepare_release.prepare_release(root, "designopt", "1.1.0.dev0", date(2026, 10, 2))
    assert _version(root, ".") == "1.1.0.dev0"
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == notes


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    prepare_release.prepare_release(
        root, "designopt-xray", "2.0.0", date(2026, 10, 2), dry_run=True
    )
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize(
    ("distribution", "version", "message"),
    [
        ("designopt-point", "0.9.0", "downgrades"),
        ("designopt-point", "1.1.0-rc1", "canonical"),
        ("designopt-unknown", "1.1.0", "Unknown distribution"),
    ],
)
def test_invalid_release_request_writes_nothing(
    tmp_path: Path, distribution: str, version: str, message: str
) -> None:
    root = _workspace(tmp_path)
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match=message):
        prepare_release.prepare_release(root, distribution, version, date(2026, 10, 2))
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


def test_pending_notes_cannot_reuse_an_existing_release_heading(tmp_path: Path) -> None:
    root = _workspace(tmp_path, "- New.\n\n## 1.1.0 - 2026-08-01\n\n- Old.\n")
    with pytest.raises(ValueError, match="already contains"):
        prepare_release.prepare_release(root, "designopt-point", "1.1.0", date(2026, 10, 2))


def test_empty_notes_require_explicit_permission(tmp_path: Path) -> None:
    root = _workspace(tmp_path, "")
    with pytest.raises(ValueError, match="empty"):
        prepare_release.prepare_release(root, "designopt-point", "1.1.0", date(2026, 10, 2))
    prepare_release.prepare_release(
        root, "designopt-point", "1.1.0", date(2026, 10, 2), allow_empty_changelog=True
    )
    assert "## 1.1.0 - 2026-10-02" in (root / "packages/designopt-point/CHANGELOG.md").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    "authored",
    ['title: "Controlled software"\n', 'title: "Controlled software"\nversion: "0.9"\n'],
)
def test_citation_rendering_uses_candidate_version(authored: str) -> None:
    rendered = prepare_release.render_citation(authored, "2.1.0")
    assert 'title: "Controlled software"' in rendered
    assert 'version: "2.1.0"' in rendered
    assert 'version: "0.9"' not in rendered


def test_citation_rendering_rejects_ambiguous_version_fields() -> None:
    with pytest.raises(ValueError, match="duplicate version"):
        prepare_release.render_citation('version: "1.0"\nversion: "1.1"\n', "2.0")
