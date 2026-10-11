"""Check independent distribution (an installable Python project with its own metadata and
version) release preparation and metadata validation.

Use controlled project files and caller-supplied failures to verify candidate isolation,
input
validation, and rollback.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import subprocess
from datetime import date
from pathlib import Path

import pytest

import prepare_release
from tooling import qualification as run_pre_release_checks


def _write_project(root: Path, name: str, version: str, notes: str = "- Pending change.\n") -> Path:
    """Create minimal publishable metadata used by release-management tests.

    Parameters
    ----------
    root : pathlib.Path
        Empty project directory to populate.
    name : str
        Distribution (an installable Python project with its own metadata and version) name written
        to ``pyproject.toml``.
    version : str
        Project version written to ``pyproject.toml``.
    notes : str, optional
        Content placed in the ``Unreleased`` changelog section.

    Returns
    -------
    pathlib.Path
        Populated project root.
    """

    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n'
        f'[project]\nname = "{name}"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (root / "CHANGELOG.md").write_text(
        f"# Changelog\n\n## Unreleased\n\n{notes}",
        encoding="utf-8",
    )
    return root


def test_development_release_changes_only_the_selected_distribution(tmp_path: Path) -> None:
    """Verify that a development version change leaves other project versions and changelog
    notes
    untouched.
    """

    selected = _write_project(tmp_path, "designopt", "1.2.0")
    _write_project(tmp_path / "apps" / "designopt-xray", "designopt-xray", "7.0.0")
    (tmp_path / "CITATION.cff").write_text('version: "1.2.0"\n', encoding="utf-8")

    changes = prepare_release.prepare_changes(
        tmp_path,
        "designopt",
        "1.3.0.dev0",
        date(2026, 8, 23),
    )

    assert set(changes) == {selected / "pyproject.toml"}
    assert 'version = "1.3.0.dev0"' in changes[selected / "pyproject.toml"][1]


def test_final_release_cuts_only_the_selected_changelog(tmp_path: Path) -> None:
    """Verify that a final release moves pending notes below a dated version heading."""

    _write_project(tmp_path, "designopt", "1.0.0")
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


@pytest.mark.parametrize(
    "authored",
    ['title: "Controlled software"\n', 'title: "Controlled software"\nversion: "0.9"\n'],
)
def test_citation_rendering_uses_candidate_version(authored: str) -> None:
    """Verify that generated citation text uses the supplied package version.

    Authored fields remain intact when packaging adds or replaces the generated field.
    """

    rendered = prepare_release.render_citation(authored, "2.1.0")
    assert 'title: "Controlled software"' in rendered
    assert 'version: "2.1.0"' in rendered
    assert 'version: "0.9"' not in rendered


def test_citation_rendering_rejects_ambiguous_version_fields() -> None:
    """Verify that duplicate authored fields cannot produce an ambiguous release citation."""

    with pytest.raises(ValueError, match="duplicate version"):
        prepare_release.render_citation('version: "1.0"\nversion: "1.1"\n', "2.0")


def test_metadata_validation_accepts_independent_versions(tmp_path: Path) -> None:
    """Verify that the required quality check lets the umbrella (the metadata-only project that
    selects component dependencies) and application versions differ."""

    _write_project(tmp_path, "designopt", "3.0.0")
    _write_project(tmp_path / "apps" / "designopt-xray", "designopt-xray", "8.1.0rc1")
    for name in run_pre_release_checks.REQUIRED_METADATA_FILES:
        path = tmp_path / name
        if name == "CITATION.cff":
            path.write_text('title: "Controlled software"\n', encoding="utf-8")
        elif name == "CHANGELOG.md":
            path.write_text("# Changelog\n\n## Unreleased\n", encoding="utf-8")
        else:
            path.write_text(f"{name}\n", encoding="utf-8")

    assert run_pre_release_checks.release_metadata_errors(tmp_path) == []


def test_release_preparation_rejects_version_downgrade(tmp_path: Path) -> None:
    """Verify that a target older than published metadata is rejected before planning writes."""

    _write_project(tmp_path, "designopt", "2.0.0")
    (tmp_path / "CITATION.cff").write_text('version: "2.0.0"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="downgrades are not allowed"):
        prepare_release.prepare_changes(
            tmp_path,
            "designopt",
            "1.9.9",
            date(2026, 8, 23),
        )


def test_release_preparation_rejects_duplicate_release_heading(tmp_path: Path) -> None:
    """Verify that pending notes cannot be moved below an existing target heading."""

    project = _write_project(tmp_path, "designopt", "1.2.0")
    (project / "CHANGELOG.md").write_text(
        "# Changelog\n\n## Unreleased\n\n- New.\n\n## 1.3.0 - 2026-08-01\n\n- Old.\n",
        encoding="utf-8",
    )
    (tmp_path / "CITATION.cff").write_text('version: "1.2.0"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="already contains"):
        prepare_release.prepare_changes(
            tmp_path,
            "designopt",
            "1.3.0",
            date(2026, 8, 23),
        )


def test_candidate_lock_failure_preserves_live_release_inputs(tmp_path: Path) -> None:
    """Keep transaction inputs unchanged when the supplied candidate generator fails.

    Candidate generation completes before any live replacement starts.
    The preparation ownership lock must also close after the failure.
    """

    _write_project(tmp_path, "designopt", "1.2.0")
    (tmp_path / "CITATION.cff").write_text('version: "1.2.0"\n', encoding="utf-8")
    lockfile = tmp_path / "uv.lock"
    lockfile.write_bytes(b"lock-before\r\n")
    changes = prepare_release.prepare_changes(
        tmp_path,
        "designopt",
        "1.3.0.dev0",
        date(2026, 8, 23),
    )
    originals = {path: path.read_bytes() for path in (*changes, lockfile)}

    def fail_candidate(
        _changes: dict[Path, tuple[str, str]], _python_root: Path, _uv_executable: str
    ) -> bytes:
        """Reject candidate generation before the transaction can replace live inputs."""
        raise RuntimeError("controlled-candidate-lock-failure")

    with pytest.raises(RuntimeError, match="controlled-candidate-lock-failure"):
        prepare_release.apply_changes(
            changes, tmp_path, lock=True, candidate_lock_factory=fail_candidate
        )

    assert all(path.read_bytes() == content for path, content in originals.items())
    assert not (tmp_path / ".release-preparation.lock").exists()


@pytest.mark.parametrize("failure_stage", (None, "generate", "check", "launch"))
def test_candidate_lock_generation_validates_isolated_metadata(
    tmp_path: Path,
    failure_stage: str | None,
) -> None:
    """Generate lock bytes only from prepared candidate metadata and remove the private copy.

    A supplied command executor sees the isolated workspace. Failed commands return no lock bytes.
    Each outcome leaves live metadata and lock bytes unchanged.
    """

    _write_project(tmp_path, "designopt", "1.2.0")
    (tmp_path / "CITATION.cff").write_text('version: "1.2.0"\n', encoding="utf-8")
    (tmp_path / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "designopt"\nversion = "1.2.0"\n',
        encoding="utf-8",
    )
    changes = prepare_release.prepare_changes(
        tmp_path,
        "designopt",
        "1.3.0.dev0",
        date(2026, 8, 23),
    )
    originals = {path: path.read_bytes() for path in (*changes, tmp_path / "uv.lock")}
    candidates: set[Path] = set()
    expected_lock = b'version = 1\n\n[[package]]\nname = "designopt"\nversion = "1.3.0.dev0"\n'

    def execute_uv(
        command: tuple[str, ...],
        *,
        cwd: Path,
        **_options: object,
    ) -> subprocess.CompletedProcess[str]:
        """Generate a controlled lock or reject the prepared candidate check."""
        candidates.add(cwd)
        assert cwd != tmp_path
        assert 'version = "1.3.0.dev0"' in (cwd / "pyproject.toml").read_text(encoding="utf-8")
        if failure_stage == "launch":
            raise OSError("controlled-lock-launch-failure")
        operation = "check" if "--check" in command else "generate"
        if failure_stage == operation:
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="controlled-lock-command-failure"
            )
        if operation == "generate":
            (cwd / "uv.lock").write_bytes(expected_lock)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    if failure_stage is None:
        candidate_lock = prepare_release._candidate_lock_bytes(
            changes, tmp_path, "controlled-uv", command_executor=execute_uv
        )
        assert candidate_lock == expected_lock
    else:
        with pytest.raises(RuntimeError, match="controlled-lock"):
            prepare_release._candidate_lock_bytes(
                changes, tmp_path, "controlled-uv", command_executor=execute_uv
            )
    assert all(path.read_bytes() == content for path, content in originals.items())
    assert candidates and all(not candidate.exists() for candidate in candidates)


def test_release_preparation_rolls_back_injected_commit_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that an atomic replacement failure restores all transaction inputs exactly."""

    _write_project(tmp_path, "designopt", "1.2.0")
    (tmp_path / "CITATION.cff").write_text('version: "1.2.0"\n', encoding="utf-8")
    lockfile = tmp_path / "uv.lock"
    lockfile.write_bytes(b"original-lock\n")
    changes = prepare_release.prepare_changes(
        tmp_path,
        "designopt",
        "1.3.0.dev0",
        date(2026, 8, 23),
    )
    originals = {path: path.read_bytes() for path in (*changes, lockfile)}

    real_atomic_write = prepare_release._atomic_write

    def fail_candidate_lock(path: Path, content: bytes) -> None:
        """Reject the controlled candidate lock while allowing original-byte restoration."""

        if path == lockfile and content == b"candidate-lock\n":
            raise OSError("injected replacement failure")
        real_atomic_write(path, content)

    monkeypatch.setattr(prepare_release, "_atomic_write", fail_candidate_lock)

    with pytest.raises(RuntimeError, match="restored byte-for-byte"):
        prepare_release.apply_changes(
            changes,
            tmp_path,
            lock=True,
            candidate_lock=b"candidate-lock\n",
        )

    assert all(path.read_bytes() == content for path, content in originals.items())


def test_final_release_preparation_preserves_uncommitted_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that final-release metadata can be prepared while unrelated source edits remain.

    Candidate lock generation isolates metadata changes from the source workspace.
    """

    project = _write_project(tmp_path, "designopt", "1.2.0")
    citation = tmp_path / "CITATION.cff"
    citation.write_text('version: "1.2.0"\n', encoding="utf-8")
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text("version = 1\n", encoding="utf-8")
    source = tmp_path / "source.py"
    source.write_bytes(b"uncommitted source bytes\n")
    monkeypatch.setattr(prepare_release, "PYTHON_ROOT", tmp_path)
    monkeypatch.setattr(prepare_release, "_require_executable", lambda name: name)
    monkeypatch.setattr(
        prepare_release,
        "_candidate_lock_bytes",
        lambda *_args: b"prepared candidate lock\n",
    )

    assert prepare_release.main(("designopt", "1.3.0")) == 0
    assert 'version = "1.3.0"' in (project / "pyproject.toml").read_text(encoding="utf-8")
    assert source.read_bytes() == b"uncommitted source bytes\n"
    assert citation.read_text(encoding="utf-8") == 'version: "1.2.0"\n'
    assert lockfile.read_bytes() == b"prepared candidate lock\n"


def test_missing_lock_tool_fails_before_writes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that tool availability is a precondition even for a validated development version
    change.
    """

    project = _write_project(tmp_path, "designopt", "1.2.0")
    citation = tmp_path / "CITATION.cff"
    citation.write_text('version: "1.2.0"\n', encoding="utf-8")
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text("version = 1\n", encoding="utf-8")
    originals = {
        path: path.read_bytes() for path in (project / "pyproject.toml", citation, lockfile)
    }
    monkeypatch.setattr(prepare_release, "PYTHON_ROOT", tmp_path)

    def unavailable_tool(_name: str) -> str:
        """Reject tool lookup so preparation cannot start lock generation."""

        raise RuntimeError("uv unavailable")

    monkeypatch.setattr(prepare_release, "_require_executable", unavailable_tool)

    assert prepare_release.main(("designopt", "1.3.0.dev0")) == 2
    assert all(path.read_bytes() == content for path, content in originals.items())


def test_dry_run_evidence_is_idempotent_and_read_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify that identical inputs produce identical evidence without mutating source bytes."""

    project = _write_project(tmp_path, "designopt", "1.2.0")
    citation = tmp_path / "CITATION.cff"
    citation.write_text('version: "1.2.0"\n', encoding="utf-8")
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text("version = 1\n", encoding="utf-8")
    originals = {
        path: path.read_bytes() for path in (project / "pyproject.toml", citation, lockfile)
    }
    monkeypatch.setattr(prepare_release, "PYTHON_ROOT", tmp_path)
    monkeypatch.setattr(prepare_release, "_require_executable", lambda _name: "uv")
    monkeypatch.setattr(
        prepare_release,
        "_candidate_lock_bytes",
        lambda *_args: b"deterministic-candidate-lock\n",
    )
    arguments = ("designopt", "1.3.0.dev0", "--dry-run")

    assert prepare_release.main(arguments) == 0
    first = capsys.readouterr().out
    assert prepare_release.main(arguments) == 0
    second = capsys.readouterr().out

    assert first == second
    assert "candidate_lock_validated=true" in first
    assert all(path.read_bytes() == content for path, content in originals.items())


@pytest.mark.parametrize("component", ["core", "point", "sso", "surrogate", "truss"])
def test_component_release_does_not_change_umbrella_or_siblings(
    tmp_path: Path, component: str
) -> None:
    """Verify that a component can advance its version without a coordinated family release."""
    umbrella = _write_project(tmp_path, "designopt", "1.0.0")
    name = f"designopt-{component}"
    selected = _write_project(tmp_path / "packages" / name, name, "1.0.0")
    _write_project(tmp_path / "apps" / "designopt-xray", "designopt-xray", "2.0.0")
    changes = prepare_release.prepare_changes(tmp_path, name, "1.0.1", date(2026, 9, 22))
    assert selected / "pyproject.toml" in changes
    assert selected / "CHANGELOG.md" in changes
    assert all(path.parent == selected for path in changes)
    assert umbrella / "pyproject.toml" not in changes


@pytest.mark.parametrize(
    "content,diagnostic",
    [
        pytest.param(None, "missing", id="missing-root-changelog"),
        pytest.param("# Changelog\n", "heading", id="no-release-heading"),
        pytest.param("# Changelog\n\n## 1.0.0\n", "Unreleased", id="released-heading-first"),
    ],
)
def test_root_changelog_has_one_actionable_metadata_diagnostic(
    tmp_path: Path, content: str | None, diagnostic: str
) -> None:
    """Report one actionable error for a missing or invalid root distribution changelog.

    Other required metadata exists in this temporary workspace.
    The distribution-local check owns the changelog diagnostic without a duplicate generic error.
    """

    _write_project(tmp_path, "designopt", "1.0.0")
    for name in run_pre_release_checks.REQUIRED_METADATA_FILES:
        if name != "CHANGELOG.md":
            (tmp_path / name).write_text("controlled metadata\n", encoding="utf-8")
    changelog = tmp_path / "CHANGELOG.md"
    if content is None:
        changelog.unlink()
    else:
        changelog.write_text(content, encoding="utf-8")

    errors = run_pre_release_checks.release_metadata_errors(tmp_path)
    assert len(errors) == 1
    assert "CHANGELOG.md" in errors[0]
    assert diagnostic in errors[0]
