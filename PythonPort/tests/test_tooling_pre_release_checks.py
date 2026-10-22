"""Check the pre-release stage runner, its private storage, its report, and its verdict.

Controlled stage executors replace the external checkers, so these tests examine the stage
order, the report, and the archive verdict without building packages.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import errno
import io
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Buffer, Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import IO

import pytest

from tooling import qualification as checks
from tooling.distributions import discover_distributions
from tooling.process_tree import owned_process
from tooling.workspace import discover_workspace

Executor = Callable[..., checks.StageResult]


def _executor(return_codes: dict[str, int] | None = None, *, archives: bool = True) -> Executor:
    """Return a stage executor that writes a log and returns a controlled status.

    The ``artifacts`` stage also writes one wheel and one source archive per workspace
    distribution, as the Nox package session does.
    """

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
    ) -> checks.StageResult:
        stage_id = log_file.stem
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(f"{stage_id} output\n", encoding="utf-8")
        if stage_id == "artifacts" and archives:
            folder = Path(environment["DESIGNOPT_ARTIFACT_DIR"])
            folder.mkdir(parents=True, exist_ok=True)
            versions = {
                project.name: project.version for project in discover_workspace(checks.PYTHON_ROOT)
            }
            for distribution in discover_distributions(checks.PYTHON_ROOT):
                stem = f"{distribution.name.replace('-', '_')}-{versions[distribution.name]}"
                for suffix in ("-py3-none-any.whl", ".tar.gz"):
                    path = folder / (stem + suffix)
                    path.write_bytes(f"controlled {path.name}".encode())
        return checks.StageResult(
            name=name,
            command=command,
            duration_seconds=0.0,
            return_code=(return_codes or {}).get(stage_id, 0),
            log_file=str(log_file),
        )

    return execute


def _report(root: Path) -> dict[str, object]:
    return json.loads((root / "pre-release-report.json").read_text(encoding="utf-8"))


def test_passing_stages_with_a_complete_archive_set_pass_the_package_checks(
    tmp_path: Path,
) -> None:
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=_executor()) == 0
    report = _report(tmp_path)
    assert report["package_checks_passed"] is True
    assert report["support_qualified"] is False
    assert set(report["archives"]) == {path.name for path in (tmp_path / "distributions").iterdir()}


def test_missing_archives_fail_the_package_checks(tmp_path: Path) -> None:
    executor = _executor(archives=False)
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=executor) == 1
    assert _report(tmp_path)["package_checks_passed"] is False


def _storage_with_failed_cleanup(root: Path) -> Callable[..., AbstractContextManager[Path]]:
    """Return a replacement for the private execution storage whose removal always fails.

    The removal fails after success and after an exception, as a real cleanup runs on every
    exit path.
    """

    @contextmanager
    def storage(parent: Path | None = None, **_options: object) -> Iterator[Path]:
        root.mkdir()
        try:
            yield root
        finally:
            raise PermissionError("controlled cleanup failure")

    return storage


def test_cleanup_failure_cannot_leave_a_passed_package_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every stage passes, but removing the private execution folder fails afterward.

    The final report and the success message come only after that removal, so the report
    records the failure and cannot pass.
    """

    storage = _storage_with_failed_cleanup(tmp_path / "execution")
    monkeypatch.setattr(checks, "qualification_storage", storage)
    artifacts = tmp_path / "artifacts"
    with pytest.raises(PermissionError, match="controlled cleanup failure"):
        checks.main(["--artifact-root", str(artifacts)], stage_executor=_executor())
    report = _report(artifacts)
    assert report["passed"] is False
    assert report["package_checks_passed"] is False
    assert report["terminal_failure"]["type"] == "PermissionError"
    assert "Pre-release checks passed" not in capsys.readouterr().out


def test_cleanup_failure_after_an_interrupted_stage_records_both_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage raises, and then removing the private execution folder also fails.

    The final report keeps the stage error, records the cleanup failure, and cannot pass.
    """

    def interrupted(*_arguments: object, **_options: object) -> checks.StageResult:
        raise RuntimeError("controlled stage failure")

    storage = _storage_with_failed_cleanup(tmp_path / "execution")
    monkeypatch.setattr(checks, "qualification_storage", storage)
    artifacts = tmp_path / "artifacts"
    with pytest.raises(PermissionError, match="controlled cleanup failure"):
        checks.main(["--artifact-root", str(artifacts)], stage_executor=interrupted)
    report = _report(artifacts)
    assert report["passed"] is False
    assert report["terminal_failure"]["type"] == "PermissionError"
    assert report["stages"][0]["status"] == "infrastructure_failed"
    assert "controlled stage failure" in report["stages"][0]["error"]


def test_failed_stage_stops_the_run_and_keeps_its_log(tmp_path: Path) -> None:
    executor = _executor({"lock": 3})
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=executor) == 3
    report = _report(tmp_path)
    stages = {stage["stage_id"]: stage for stage in report["stages"]}
    assert report["package_checks_passed"] is False
    assert report["finished_at"] is not None
    assert stages["metadata"]["status"] == "passed"
    assert stages["lock"]["status"] == "failed"
    assert stages["artifacts"]["status"] == "not_run"
    assert (tmp_path / stages["lock"]["log_file"]).read_text(encoding="utf-8") == "lock output\n"


def test_run_with_every_stage_skipped_is_a_diagnostic_that_cannot_pass(tmp_path: Path) -> None:
    arguments = ["--artifact-root", str(tmp_path)]
    for definition in checks.stage_commands(tmp_path):
        arguments.extend(("--skip-stage", definition.name))
    assert checks.main(arguments, stage_executor=_executor()) == 0
    report = _report(tmp_path)
    assert report["mode"] == checks.DIAGNOSTIC_MODE
    assert report["package_checks_passed"] is False
    assert report["diagnostic_succeeded"] is False
    assert all(stage["status"] == "skipped" for stage in report["stages"])


def test_unknown_stage_name_writes_a_report_that_cannot_pass(tmp_path: Path) -> None:
    arguments = ["--artifact-root", str(tmp_path), "--skip-stage", "not-a-stage"]
    assert checks.main(arguments, stage_executor=_executor()) == 2
    report = _report(tmp_path)
    assert report["package_checks_passed"] is False
    assert all(stage["status"] == "not_run" for stage in report["stages"])


def test_artifact_folder_with_an_earlier_report_is_refused(tmp_path: Path) -> None:
    """An earlier report stays unchanged, and no stage runs, so it cannot mix with this run."""
    earlier = '{"package_checks_passed": true}\n'
    (tmp_path / "pre-release-report.json").write_text(earlier, encoding="utf-8")
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=_executor()) == 2
    assert (tmp_path / "pre-release-report.json").read_text(encoding="utf-8") == earlier
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize(
    ("failure", "status"),
    [(KeyboardInterrupt, "cancelled"), (RuntimeError, "infrastructure_failed")],
)
def test_interrupted_stage_is_recorded_before_the_exception_propagates(
    tmp_path: Path, failure: type[BaseException], status: str
) -> None:
    def interrupted(*_arguments: object, **_options: object) -> checks.StageResult:
        raise failure("controlled interruption")

    with pytest.raises(failure):
        checks.main(["--artifact-root", str(tmp_path)], stage_executor=interrupted)
    report = _report(tmp_path)
    assert report["finished_at"] is not None
    assert report["package_checks_passed"] is False
    assert report["stages"][0]["status"] == status


def test_stage_deadline_returns_124_and_keeps_the_output_on_console_and_in_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    command = (
        sys.executable,
        "-c",
        "import threading; print('started', flush=True); threading.Event().wait()",
    )
    log_file = tmp_path / "logs" / "blocked.log"
    result = checks.run_stage(
        "Blocked stage", command, dict(os.environ), timeout_seconds=1, log_file=log_file
    )
    assert result.status == "timed_out"
    assert result.return_code == 124
    assert "started" in log_file.read_text(encoding="utf-8")
    assert "started" in capsys.readouterr().out


def test_stage_whose_output_cannot_be_logged_is_an_infrastructure_failure(tmp_path: Path) -> None:
    """The command succeeds, but its output cannot be saved, so the stage cannot pass.

    The log is the evidence of a stage. The controlled log opens on a device where each
    write fails, as on a full disk.
    """

    class FullDevice(io.BytesIO):
        """Accept the opening of a stage log, then reject each write."""

        def write(self, data: Buffer, /) -> int:
            raise OSError(errno.ENOSPC, "controlled full device")

    class LogOnFullDevice(Path):
        """Name a stage log whose binary writing goes to the full device."""

        def open(
            self,
            mode: str = "r",
            buffering: int = -1,
            encoding: str | None = None,
            errors: str | None = None,
            newline: str | None = None,
        ) -> IO[bytes] | IO[str]:
            if mode == "wb":
                return FullDevice()
            return super().open(mode, buffering, encoding, errors, newline)

    result = checks.run_stage(
        "Unsaved output",
        (sys.executable, "-c", "print('evidence')"),
        dict(os.environ),
        timeout_seconds=60,
        log_file=LogOnFullDevice(tmp_path / "logs" / "unsaved.log"),
    )
    assert result.status == "infrastructure_failed"
    assert result.return_code == 0
    assert result.error is not None
    assert "log write failed" in result.error


def test_command_that_cannot_start_returns_127(tmp_path: Path) -> None:
    result = checks.run_stage(
        "Missing command",
        ("designopt-command-that-does-not-exist",),
        dict(os.environ),
        timeout_seconds=60,
        log_file=tmp_path / "logs" / "missing.log",
    )
    assert result.status == "failed"
    assert result.return_code == 127


def test_process_cleanup_timeout_is_an_infrastructure_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cleanup deadline is an ``OSError`` subclass, but it must not read as exit status 127."""

    @contextmanager
    def cleanup_times_out(
        command: Sequence[str], *, cwd: Path, env: Mapping[str, str], stdout: int | None = None
    ) -> Iterator[subprocess.Popen[bytes]]:
        with owned_process(command, cwd=cwd, env=env, stdout=stdout) as process:
            yield process
        raise TimeoutError("controlled cleanup deadline")

    monkeypatch.setattr(checks, "owned_process", cleanup_times_out)
    result = checks.run_stage(
        "Clean exit",
        (sys.executable, "-c", "pass"),
        dict(os.environ),
        timeout_seconds=60,
        log_file=tmp_path / "logs" / "clean.log",
    )
    assert result.status == "infrastructure_failed"
    assert result.return_code is None


def test_stages_run_with_private_storage_outside_the_artifact_folder(tmp_path: Path) -> None:
    artifacts = tmp_path / "reports" / "deep" / "candidate"
    scratch = Path(
        os.environ.get("DESIGNOPT_QUALIFICATION_STORAGE_PARENT", tempfile.gettempdir())
    ).resolve()
    observed: dict[str, Path] = {}
    execute_controlled = _executor()

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
    ) -> checks.StageResult:
        temporary = Path(environment["TEMP"])
        observed["root"] = temporary.parent
        assert temporary.is_dir()
        assert temporary.is_relative_to(scratch)
        assert not temporary.is_relative_to(artifacts)
        assert environment["TMPDIR"] == environment["TMP"] == environment["TEMP"]
        return execute_controlled(
            name, command, environment, timeout_seconds=timeout_seconds, log_file=log_file
        )

    arguments = ["--artifact-root", str(artifacts), "--environment-root", str(scratch)]
    assert checks.main(arguments, stage_executor=execute) == 0
    assert not observed["root"].exists()


def test_package_verdict_requires_every_required_stage_and_a_complete_archive_set() -> None:
    passed = [
        checks.StageResult(
            name=definition.name,
            command=definition.command,
            duration_seconds=0.0,
            return_code=0,
            stage_id=definition.stage_id,
        )
        for definition in checks.stage_commands(Path("controlled"))
    ]
    archives = [
        "first-1.0-py3-none-any.whl",
        "first-1.0.tar.gz",
        "second-2.0-py3-none-any.whl",
        "second-2.0.tar.gz",
    ]
    release = checks.RELEASE_QUALIFICATION_MODE
    projects = ("first", "second")
    assert checks.are_package_checks_passed(release, passed, archives, projects=projects)
    assert not checks.are_package_checks_passed(release, passed[:1], archives, projects=projects)
    assert not checks.are_package_checks_passed(release, passed, archives[:-1], projects=projects)
    assert not checks.are_package_checks_passed(
        checks.DIAGNOSTIC_MODE, passed, archives, projects=projects
    )


def test_qualification_environment_removes_ambient_redirectors(tmp_path: Path) -> None:
    redirected = tmp_path / "redirected"
    environment = checks.qualification_environment(
        tmp_path / "evidence",
        {
            "PYTHONHOME": str(redirected / "python-home"),
            "PYTHONPATH": str(redirected / "imports"),
            "PYTEST_ADDOPTS": "-k selected",
            "UV_PROJECT": str(redirected / "project"),
            "UV_PROJECT_ENVIRONMENT": str(redirected / "environment"),
            "VIRTUAL_ENV": str(redirected / "venv"),
        },
    )
    assert environment["VIRTUAL_ENV"] == str(Path(sys.prefix).resolve())
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert not checks.UNTRUSTED_STAGE_ENVIRONMENT_KEYS & environment.keys()


def test_execution_storage_is_exclusive_and_preserves_sibling_runs(tmp_path: Path) -> None:
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    sentinel = sibling / "retained.txt"
    sentinel.write_text("previous evidence", encoding="utf-8")
    with checks.qualification_storage(tmp_path, windows=False) as first:
        (first / "temporary.txt").write_text("run one", encoding="utf-8")
        with checks.qualification_storage(tmp_path, windows=False) as second:
            assert first != second
            assert first.is_relative_to(tmp_path)
            assert second.is_relative_to(tmp_path)
        assert not second.exists()
        assert (first / "temporary.txt").read_text(encoding="utf-8") == "run one"
    assert not first.exists()
    assert sentinel.read_text(encoding="utf-8") == "previous evidence"


def test_execution_storage_is_removed_after_cancellation(tmp_path: Path) -> None:
    with (
        pytest.raises(KeyboardInterrupt),
        checks.qualification_storage(tmp_path, windows=False) as root,
    ):
        (root / "partial-build").write_bytes(b"temporary build")
        raise KeyboardInterrupt
    assert not root.exists()
    assert tmp_path.is_dir()


def test_nested_execution_storage_uses_the_bound_short_parent(tmp_path: Path) -> None:
    with checks.qualification_storage(tmp_path, windows=False) as outer:
        environment = checks.qualification_environment(
            tmp_path / "evidence",
            {"DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "ambient")},
            environment_root=outer,
        )
        with checks.qualification_storage(source=environment, windows=False) as root:
            assert root.parent == tmp_path
            assert not root.is_relative_to(outer)
        assert not root.exists()


def test_standalone_child_environment_discards_ambient_storage_binding(tmp_path: Path) -> None:
    environment = checks.qualification_environment(
        tmp_path / "evidence",
        {
            "DESIGNOPT_QUALIFICATION": "1",
            "DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "ambient"),
        },
    )
    assert "DESIGNOPT_QUALIFICATION_STORAGE_PARENT" not in environment


def test_explicit_execution_parent_overrides_an_enclosing_binding(tmp_path: Path) -> None:
    requested = tmp_path / "requested"
    environment = {
        "DESIGNOPT_QUALIFICATION": "1",
        "DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "enclosing"),
    }
    with checks.qualification_storage(requested, source=environment, windows=False) as root:
        assert root.parent == requested
    assert not root.exists()


def test_unbound_storage_redirector_does_not_control_default_parent(tmp_path: Path) -> None:
    ambient_parent = tmp_path / "ambient"
    environment = {"DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(ambient_parent)}
    with checks.qualification_storage(source=environment, windows=False) as root:
        assert not root.is_relative_to(ambient_parent)
    assert not root.exists()


def test_windows_execution_storage_rejects_an_excessively_long_parent(tmp_path: Path) -> None:
    parent = tmp_path / ("long-parent-" * 8)
    with (
        pytest.raises(checks.ExecutionPathError, match="environment-root"),
        checks.qualification_storage(parent, windows=True),
    ):
        pytest.fail("An over-budget execution root was accepted")
    assert not tuple(parent.iterdir())


def _metadata_workspace(root: Path) -> Path:
    """Write the required release metadata files of a controlled umbrella workspace."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "designopt"\nversion = "3.0.0"\n', encoding="utf-8"
    )
    for name in checks.REQUIRED_METADATA_FILES:
        text = "# Changelog\n\n## Unreleased\n" if name == "CHANGELOG.md" else f"{name}\n"
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_metadata_check_accepts_independent_distribution_versions(tmp_path: Path) -> None:
    root = _metadata_workspace(tmp_path)
    application = root / "apps" / "designopt-xray"
    application.mkdir(parents=True)
    (application / "pyproject.toml").write_text(
        '[project]\nname = "designopt-xray"\nversion = "8.1.0rc1"\n', encoding="utf-8"
    )
    (application / "CHANGELOG.md").write_text("# Changelog\n\n## Unreleased\n", encoding="utf-8")
    assert checks.release_metadata_errors(root) == []


@pytest.mark.parametrize(
    ("content", "diagnostic"),
    [
        pytest.param(None, "missing", id="missing-root-changelog"),
        pytest.param("# Changelog\n", "heading", id="no-release-heading"),
        pytest.param("# Changelog\n\n## 1.0.0\n", "Unreleased", id="released-heading-first"),
    ],
)
def test_root_changelog_has_one_actionable_metadata_diagnostic(
    tmp_path: Path, content: str | None, diagnostic: str
) -> None:
    root = _metadata_workspace(tmp_path)
    changelog = root / "CHANGELOG.md"
    if content is None:
        changelog.unlink()
    else:
        changelog.write_text(content, encoding="utf-8")
    errors = checks.release_metadata_errors(root)
    assert len(errors) == 1
    assert "CHANGELOG.md" in errors[0]
    assert diagnostic in errors[0]


@pytest.mark.parametrize(("version", "valid"), [("1.0.0", True), ("1.0-rc1", False)])
def test_metadata_check_requires_canonical_versions(
    tmp_path: Path, version: str, valid: bool
) -> None:
    root = _metadata_workspace(tmp_path)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "designopt"\nversion = "{version}"\n', encoding="utf-8"
    )
    assert (checks.release_metadata_errors(root) == []) is valid
