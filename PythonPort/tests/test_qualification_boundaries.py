"""Check source identity, private execution storage, and retained evidence boundaries.

Use temporary workspaces and caller-supplied stage outputs to test cleanup, relocation,
and
qualification completeness.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import noxfile
from tests.release_evidence_support import _qualified_report, controlled_workspace
from tooling import publication
from tooling import qualification as checks
from tooling.repository import repository_identity


def test_execution_storage_is_exclusive_and_preserves_sibling_runs(tmp_path: Path) -> None:
    """Verify that concurrent runs receive fresh storage and remove only their owned trees."""
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    sentinel = sibling / "retained.txt"
    sentinel.write_text("previous evidence", encoding="utf-8")
    with checks.qualification_storage(tmp_path, windows=False) as first:
        first_payload = first / "temporary.txt"
        first_payload.write_text("run one", encoding="utf-8")
        with checks.qualification_storage(tmp_path, windows=False) as second:
            second_payload = second / "temporary.txt"
            second_payload.write_text("run two", encoding="utf-8")
            assert first != second
            assert first.is_relative_to(tmp_path)
            assert second.is_relative_to(tmp_path)
            assert first_payload.read_text(encoding="utf-8") == "run one"
        assert not second.exists()
        assert first_payload.read_text(encoding="utf-8") == "run one"
    assert not first.exists()
    assert sentinel.read_text(encoding="utf-8") == "previous evidence"


def test_execution_storage_cleans_up_after_cancellation(tmp_path: Path) -> None:
    """Verify that an interrupted required check leaves its chosen parent and existing evidence
    intact."""
    with (
        pytest.raises(KeyboardInterrupt),
        checks.qualification_storage(tmp_path, windows=False) as root,
    ):
        (root / "partial-build").write_bytes(b"temporary build")
        raise KeyboardInterrupt
    assert not root.exists()
    assert tmp_path.is_dir()


def test_nested_execution_storage_reuses_the_bound_short_parent(tmp_path: Path) -> None:
    """Verify that nested required checks allocate fresh siblings rather than extending a
    session's TEMP."""
    with checks.qualification_storage(tmp_path, windows=False) as outer:
        environment = checks.qualification_environment(
            tmp_path / "evidence",
            {"DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "ambient")},
            environment_root=outer,
        )
        environment["TEMP"] = str(outer / "package" / "tmp" / "pytest")
        retained = outer / "other-stage.txt"
        retained.write_text("outer stage", encoding="utf-8")
        with checks.qualification_storage(source=environment, windows=False) as root:
            assert root.parent == tmp_path
            assert root != outer
            assert not root.is_relative_to(outer)
            (root / "controlled-build").write_bytes(b"temporary")
        assert not root.exists()
        assert retained.read_text(encoding="utf-8") == "outer stage"
    assert not root.exists()
    assert not outer.exists()


def test_standalone_child_environment_discards_ambient_storage_binding(tmp_path: Path) -> None:
    """Verify that an unbound child cannot inherit a scratch redirector from the caller."""
    environment = checks.qualification_environment(
        tmp_path / "evidence",
        {
            "DESIGNOPT_QUALIFICATION": "1",
            "DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "ambient"),
        },
    )
    assert "DESIGNOPT_QUALIFICATION_STORAGE_PARENT" not in environment


def test_explicit_execution_parent_overrides_an_enclosing_binding(tmp_path: Path) -> None:
    """Verify that the requested parent controls storage even inside another qualification run."""
    requested = tmp_path / "requested"
    environment = {
        "DESIGNOPT_QUALIFICATION": "1",
        "DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "enclosing"),
    }
    with checks.qualification_storage(requested, source=environment, windows=False) as root:
        assert root.parent == requested
        (root / "controlled-build").write_bytes(b"temporary")
    assert not root.exists()


def test_unbound_storage_redirector_does_not_control_default_parent(tmp_path: Path) -> None:
    """Check that a recorded execution-storage path takes effect only for an enclosing
    qualification environment."""
    ambient_parent = tmp_path / "ambient"
    environment = {"DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(ambient_parent)}
    with checks.qualification_storage(source=environment, windows=False) as root:
        assert not root.is_relative_to(ambient_parent)
        (root / "controlled-build").write_bytes(b"temporary")
    assert not root.exists()


def test_windows_execution_storage_rejects_an_excessively_long_parent(tmp_path: Path) -> None:
    """Verify that a long scratch base is rejected before launching compiled dependency
    imports."""
    parent = tmp_path / ("long-parent-" * 8)
    with (
        pytest.raises(checks.ExecutionPathError, match="environment-root"),
        checks.qualification_storage(parent, windows=True),
    ):
        pytest.fail("An over-budget execution root was accepted")
    assert not tuple(parent.iterdir())


def test_gate_routes_nox_and_transient_storage_away_from_retained_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a deep evidence path does not lengthen Nox installs or temporary test files.

    A Nox session runs named commands in an isolated Python environment.
    """
    source = controlled_workspace(tmp_path / "source-inputs")
    monkeypatch.setattr(checks, "PYTHON_ROOT", source)
    artifacts = tmp_path / "reports" / "deep" / "candidate"
    scratch = Path(
        os.environ.get("DESIGNOPT_QUALIFICATION_STORAGE_PARENT", tempfile.gettempdir())
    ).resolve()
    observed_root: Path | None = None

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
        declared_outputs: tuple[str, ...] = (),
    ) -> checks.StageResult:
        """Validate the child execution interface rules, failing the first Nox stage.

        A Nox session runs named commands in an isolated Python environment.
        """
        nonlocal observed_root
        temporary = Path(environment["TEMP"])
        observed_root = temporary.parent
        assert temporary.is_dir()
        assert temporary.is_relative_to(scratch)
        assert not temporary.is_relative_to(artifacts)
        assert environment["TMPDIR"] == environment["TMP"] == environment["TEMP"]
        assert Path(environment["MPLCONFIGDIR"]).is_relative_to(observed_root)
        assert Path(environment["DESIGNOPT_ARTIFACT_DIR"]).is_relative_to(artifacts)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text("controlled stage outcome\n", encoding="utf-8")
        return_code = 0
        if "--envdir" in command:
            nox_root = Path(command[command.index("--envdir") + 1])
            assert nox_root == observed_root
            return_code = 7
        return checks.StageResult(
            name=name,
            command=command,
            duration_seconds=0.0,
            return_code=return_code,
            log_file=str(log_file),
            declared_outputs=declared_outputs,
            environment={key: environment[key] for key in ("TEMP", "TMP", "TMPDIR")},
        )

    with tempfile.TemporaryDirectory(dir=scratch) as neighbor:
        retained = Path(neighbor) / "other-run.txt"
        retained.write_text("other run", encoding="utf-8")
        result = checks.main(
            ["--artifact-root", str(artifacts), "--environment-root", str(scratch)],
            stage_executor=execute,
        )
        assert retained.read_text(encoding="utf-8") == "other run"
    assert result == 7
    assert observed_root is not None
    assert not observed_root.exists()
    report = json.loads((artifacts / "pre-release-report.json").read_text(encoding="utf-8"))
    failed = next(stage for stage in report["stages"] if stage["return_code"] == 7)
    assert (artifacts / failed["log_file"]).read_text(encoding="utf-8")
    assert Path(failed["environment"]["TEMP"]).parent == observed_root
    assert report["package_checks_passed"] is False


def test_qualification_does_not_inherit_test_selection(tmp_path: Path) -> None:
    """Verify that an ambient selector cannot hide a failing controlled test from
    qualification."""
    (tmp_path / "test_controlled.py").write_text(
        "def test_selected(): pass\ndef test_required(): assert False\n", encoding="utf-8"
    )
    environment = checks.qualification_environment(tmp_path)
    environment = checks.qualification_environment(
        tmp_path, {**environment, "PYTEST_ADDOPTS": "-k selected"}
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            str(tmp_path / "test_controlled.py"),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr


def test_publisher_accepts_relocated_evidence(tmp_path: Path) -> None:
    """Verify that retained reports and their logs remain verifiable after moving the bundle."""
    from tooling.publication import verified_artifacts

    report, artifacts = _qualified_report(tmp_path / "original")
    relocated_root = tmp_path / "relocated"
    shutil.copytree(report.parent, relocated_root)
    shutil.rmtree(report.parent)
    relocated_report = relocated_root / report.name
    relocated = verified_artifacts(relocated_report)
    assert {path.name for path in relocated} == {path.name for path in artifacts}
    assert all(path.resolve().is_relative_to(relocated_root.resolve()) for path in relocated)
    relocated[0].write_bytes(b"tampered relocated artifact")
    with pytest.raises(ValueError, match="does not match"):
        verified_artifacts(relocated_report)


def test_source_drift_is_recorded_without_rejecting_tested_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that source changes remain recorded while tested archive hashes qualify."""
    report, _ = _qualified_report(tmp_path)
    payload = json.loads(report.read_text(encoding="utf-8"))
    stages = [
        checks.StageResult(**{**stage, "log_file": str(tmp_path / stage["log_file"])})
        for stage in payload["stages"]
    ]
    source = tmp_path / "source-inputs"
    candidate = tmp_path / "candidate"
    shutil.copytree(source, candidate)
    (source / "pyproject.toml").write_text("changed live source\n", encoding="utf-8")
    monkeypatch.setattr(checks, "PYTHON_ROOT", source)
    checks.write_report(
        report,
        started_at=payload["started_at"],
        finished_at=payload["finished_at"],
        mode="release",
        stages=stages,
        evidence_baseline={},
        initial_source=payload["environment"]["initial_source"],
        candidate_root=candidate,
    )
    changed = json.loads(report.read_text(encoding="utf-8"))
    assert changed["package_checks_passed"] is True
    assert changed["environment"]["source_unchanged"] is False
    assert changed["environment"]["source"] == repository_identity(candidate)
    assert changed["environment"]["source"]["sha256"] != repository_identity(source)["sha256"]


def test_candidate_source_changes_prevent_qualification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a candidate whose bytes changed while preserving completed check evidence."""

    report, _ = _qualified_report(tmp_path)
    payload = json.loads(report.read_text(encoding="utf-8"))
    stages = [
        checks.StageResult(**{**stage, "log_file": str(tmp_path / stage["log_file"])})
        for stage in payload["stages"]
    ]
    source = tmp_path / "source-inputs"
    initial_candidate = repository_identity(source)
    (source / "changed_module.py").write_text("VALUE = 2\n", encoding="utf-8")
    monkeypatch.setattr(checks, "PYTHON_ROOT", source)
    checks.write_report(
        report,
        started_at=payload["started_at"],
        finished_at=payload["finished_at"],
        mode="release",
        stages=stages,
        evidence_baseline={},
        initial_source=payload["environment"]["initial_source"],
        candidate_root=source,
        initial_candidate_source=initial_candidate,
    )
    changed = json.loads(report.read_text(encoding="utf-8"))

    assert changed["package_checks_passed"] is False
    assert changed["environment"]["candidate_unchanged"] is False


def test_restored_candidate_bytes_do_not_clear_observed_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a candidate when prior checks observed changes despite restored final bytes."""

    report, _ = _qualified_report(tmp_path)
    payload = json.loads(report.read_text(encoding="utf-8"))
    stages = [
        checks.StageResult(**{**stage, "log_file": str(tmp_path / stage["log_file"])})
        for stage in payload["stages"]
    ]
    source = tmp_path / "source-inputs"
    initial_candidate = repository_identity(source)
    changed_module = source / "transient_module.py"
    changed_module.write_text("VALUE = 2\n", encoding="utf-8")
    observed_drift = repository_identity(source) != initial_candidate
    changed_module.unlink()
    monkeypatch.setattr(checks, "PYTHON_ROOT", source)
    checks.write_report(
        report,
        started_at=payload["started_at"],
        finished_at=payload["finished_at"],
        mode="release",
        stages=stages,
        evidence_baseline={},
        initial_source=payload["environment"]["initial_source"],
        candidate_root=source,
        initial_candidate_source=initial_candidate,
        candidate_drifted=observed_drift,
    )
    changed = json.loads(report.read_text(encoding="utf-8"))

    assert changed["package_checks_passed"] is False
    assert changed["environment"]["candidate_unchanged"] is False


def test_wheel_source_bytes_must_match_export(tmp_path: Path) -> None:
    """Verify that matching member names cannot conceal changed implementation bytes."""
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    source = tmp_path / "src" / "designopt"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    wheel = tmp_path / "designopt-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("designopt/__init__.py", "VALUE = 999\n")
        for member in ("METADATA", "RECORD", "WHEEL"):
            archive.writestr("designopt-1.0.dist-info/" + member, "metadata")
    with pytest.raises(ValueError, match="Source bytes"):
        noxfile.validate_artifact_contents(wheel, tmp_path)


@pytest.mark.parametrize("cleanup_failure", ("none", "storage", "ownership-lock"))
def test_controlled_successful_stages_require_successful_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup_failure: str
) -> None:
    """Qualify complete controlled evidence only when execution-storage cleanup succeeds.

    Stage success precedes cleanup. A later cleanup failure must invalidate the completed report.
    The injected executor writes synthetic primary output bytes without running external checkers.
    This fixture examines coordinator freshness, ownership, and cleanup rather than checker content.
    """
    source = tmp_path / "source-inputs"
    source.mkdir()
    projects = ("first", "second")
    for relative, name in ((".", "first"), ("packages/second", "second")):
        project = source / relative
        project.mkdir(parents=True, exist_ok=True)
        (project / "pyproject.toml").write_text(
            '[build-system]\nrequires=[]\nbuild-backend="example"\n'
            f'[project]\nname="{name}"\nversion="1.0"\nrequires-python=">=3.12,<3.15"\n',
            encoding="utf-8",
        )
    (source / "uv.lock").write_text(
        'version = 1\n[[package]]\nname = "controlled"\nversion = "1.0"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(checks, "PYTHON_ROOT", source)

    @contextmanager
    def storage() -> Iterator[Path]:
        """Provide controlled private storage and an optional final cleanup failure."""

        yield tmp_path / "execution"
        # The provisional report stays nonqualifying before owned storage closes.
        pending_report = tmp_path / "pre-release-report.json"
        pending = json.loads(pending_report.read_text(encoding="utf-8"))
        assert pending["package_checks_passed"] is False
        assert pending["diagnostic_succeeded"] is False
        assert pending["completion_pending"] is True
        with pytest.raises(ValueError, match="cleanup"):
            publication.verify_release(pending_report)
        # Owned storage can still fail to close after every stage reports success.
        if cleanup_failure == "storage":
            raise RuntimeError("controlled-cleanup-failure")
        if cleanup_failure == "ownership-lock":
            lock = tmp_path / ".qualification.lock"
            if os.name == "nt":
                lock.chmod(stat.S_IREAD)
            else:
                lock.unlink()
                lock.mkdir()

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
        declared_outputs: tuple[str, ...] = (),
    ) -> checks.StageResult:
        """Retain controlled outputs while exercising the actual orchestration graph."""
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text("Controlled stage completed.\n", encoding="utf-8")
        for output in declared_outputs:
            if "*" in output:
                suffix = "-py3-none-any.whl" if output.endswith("*.whl") else ".tar.gz"
                for package in projects:
                    path = tmp_path / "distributions" / (package + "-1.0" + suffix)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"controlled artifact bytes")
            else:
                path = tmp_path / output
                path.parent.mkdir(parents=True, exist_ok=True)
                content = (
                    'version = 1\n[[package]]\nname = "controlled"\nversion = "1.0"\n'
                    if output == "qualification-inputs/uv.lock"
                    else "controlled evidence"
                )
                path.write_text(content, encoding="utf-8")
        return checks.StageResult(
            name=name,
            command=command,
            duration_seconds=0.0,
            return_code=0,
            log_file=str(log_file),
            declared_outputs=declared_outputs,
        )

    if cleanup_failure == "storage":
        with pytest.raises(RuntimeError, match="controlled-cleanup-failure"):
            checks.main(
                ["--artifact-root", str(tmp_path)],
                stage_executor=execute,
                execution_storage=storage(),
            )
    elif cleanup_failure == "ownership-lock":
        try:
            with pytest.raises(OSError):
                checks.main(
                    ["--artifact-root", str(tmp_path)],
                    stage_executor=execute,
                    execution_storage=storage(),
                )
        finally:
            lock = tmp_path / ".qualification.lock"
            if os.name == "nt":
                lock.chmod(stat.S_IWRITE)
            else:
                lock.rmdir()
    else:
        assert (
            checks.main(
                ["--artifact-root", str(tmp_path)],
                stage_executor=execute,
                execution_storage=storage(),
            )
            == 0
        )
    # Final qualification follows storage closure and ownership-marker cleanup.
    report = json.loads((tmp_path / "pre-release-report.json").read_text(encoding="utf-8"))
    assert report["package_checks_passed"] is (cleanup_failure == "none")
    assert report["support_qualified"] is False
    if cleanup_failure != "none":
        assert report["terminal_failure"]["status"] == "infrastructure_failed"
        assert report["stages"] and all(stage["status"] == "passed" for stage in report["stages"])
    else:
        assert report["environment"]["source"] == repository_identity(source)


def test_completed_evidence_is_not_overwritten(tmp_path: Path) -> None:
    """Check that an attempted artifact-root reuse preserves the existing completed report
    bytes."""
    report = tmp_path / "pre-release-report.json"
    original = b'{"finished_at": "2026-09-07T00:00:00Z", "evidence": "retained"}'
    report.write_bytes(original)
    assert checks.main(["--artifact-root", str(tmp_path)]) == 2
    assert report.read_bytes() == original
