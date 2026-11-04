# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the pre-release stage runner, its private storage, its report, and its verdict.

Controlled stage executors replace the external checkers, so these tests examine the stage
order, the report, and the archive verdict without building packages.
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

Executor = checks.StageExecutor


@pytest.mark.parametrize("lane", ("tests", "local-quality", "pre-release"))
def test_default_run_folder_uses_hidden_output_root(tmp_path: Path, lane: str) -> None:
    """Select a dated folder below .artifacts for each local check lane.

    Parameters
    ----------
    tmp_path : Path
        Controlled workspace root. The test creates no output folder.
    lane : str
        Local check lane whose default run folder is requested.

    Returns
    -------
    None
        Assertions report whether the default uses the renamed output folder.

    Notes
    -----
    Regression: local check defaults recreating the old artifacts folder.
    """
    folder = checks.dated_artifact_root(lane, tmp_path)
    assert folder.parent == tmp_path / ".artifacts"
    assert folder.name.endswith(f"_{lane}")


def _executor(return_codes: dict[str, int] | None = None, *, archives: bool = True) -> Executor:
    """Return a stage executor that writes a log and returns a controlled status.

    Parameters
    ----------
    return_codes : dict[str, int] | None, optional
        Optional map from stage identifier to exit status; omitted stages default to zero.
    archives : bool, optional
        Whether the controlled artifact stage writes one wheel and one source archive per
        distribution.

    Returns
    -------
    Executor
        A callable that accepts the StageExecutor inputs and returns a StageResult.

    Notes
    -----
    The ``artifacts`` stage also writes one wheel and one source archive per workspace
    distribution, as the Nox package session does.

    Archive filenames follow current workspace versions; the bytes are controlled evidence
    rather than installable packages.
    """

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
    ) -> checks.StageResult:
        """Write a controlled stage log and return the selected outcome.

        Parameters
        ----------
        name : str
            Stage display name retained in the controlled result.
        command : tuple[str, ...]
            Requested stage command tokens; controlled executors accept them without
            launching a checker.
        environment : dict[str, str]
            Child environment containing the runner's private-storage and artifact bindings.
        timeout_seconds : int
            Positive stage or job deadline in seconds; controlled executors accept it
            without waiting.
        log_file : Path
            Destination of the current stage's evidence log.

        Returns
        -------
        checks.StageResult
            The requested stage identity, zero elapsed time, controlled exit status, and log
            location.

        Notes
        -----
        The artifact stage optionally writes one wheel and one source archive per discovered
        distribution.
        """
        stage_id = log_file.stem
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(f"{stage_id} output\n", encoding="utf-8")
        if stage_id == "artifacts" and archives:
            folder = Path(environment["DESIGNOPTPY_ARTIFACT_DIR"])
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


type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None


def _report(root: Path) -> dict[str, JsonValue]:
    """Read the saved pre-release report as JSON data.

    Parameters
    ----------
    root : Path
        Controlled temporary root used to create or read the fixture files.

    Returns
    -------
    dict[str, JsonValue]
        The decoded report mapping, including nested stage and terminal-failure records.

    Notes
    -----
    The report is produced by the tested runner; this helper performs no verdict
    calculation.
    """
    return json.loads((root / "pre-release-report.json").read_text(encoding="utf-8"))


def test_passing_stages_with_a_complete_archive_set_pass_the_package_checks(
    tmp_path: Path,
) -> None:
    """Pass package checks when every stage and archive pair is complete.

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
    Package success and interpreter-support qualification are separate verdicts.

    Regression: complete package evidence failing or claiming unrun support qualification.
    """
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=_executor()) == 0
    report = _report(tmp_path)
    assert report["package_checks_passed"] is True
    assert report["support_qualified"] is False
    assert set(report["archives"]) == {path.name for path in (tmp_path / "distributions").iterdir()}


def test_missing_archives_fail_the_package_checks(tmp_path: Path) -> None:
    """Fail package checks when stage success has no archive evidence.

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
    A zero exit status cannot replace the wheel and source archives being qualified.

    Regression: successful stage statuses qualifying missing package archives.
    """
    executor = _executor(archives=False)
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=executor) == 1
    assert _report(tmp_path)["package_checks_passed"] is False


def _storage_with_failed_cleanup(
    root: Path,
) -> Callable[[Path | None], AbstractContextManager[Path]]:
    """Return a replacement for the private execution storage whose removal always fails.

    Parameters
    ----------
    root : Path
        Controlled temporary root used to create or read the fixture files.

    Returns
    -------
    Callable[[Path | None], AbstractContextManager[Path]]
        A callable taking an optional parent and yielding the controlled root through a
        context manager.

    Notes
    -----
    The removal fails after success and after an exception, as a real cleanup runs on every
    exit path.

    The injected cleanup error occurs on normal exit and during exception propagation.
    """

    @contextmanager
    def storage(
        parent: Path | None = None, **_options: Mapping[str, str] | bool | None
    ) -> Iterator[Path]:
        """Yield a controlled private root and fail on every exit.

        Parameters
        ----------
        parent : Path | None, optional
            Optional storage-parent argument; this injected helper uses its captured root
            instead.
        **_options : Mapping[str, str] | bool | None
            Ignored keyword options accepted to preserve the injected callback's public
            calling contract.

        Yields
        ------
        Path
            The newly created controlled storage root. Cleanup always raises
            PermissionError.

        Notes
        -----
        The fixture leaves the temporary root to pytest cleanup so a simulated removal
        failure remains observable.
        """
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    monkeypatch : pytest.MonkeyPatch
        Pytest patch fixture that restores each changed attribute or environment variable
        after the test.
    capsys : pytest.CaptureFixture[str]
        Pytest text-capture fixture used to inspect the command's standard output and error.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The final report and the success message come only after that removal, so the report
    records the failure and cannot pass.

    Regression: cleanup failure leaving a passing report or success message.
    """

    storage = _storage_with_failed_cleanup(tmp_path / "execution")
    monkeypatch.setattr(checks, "qualification_storage", storage)
    artifacts = tmp_path / ".artifacts"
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    monkeypatch : pytest.MonkeyPatch
        Pytest patch fixture that restores each changed attribute or environment variable
        after the test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The final report keeps the stage error, records the cleanup failure, and cannot pass.

    Regression: cleanup errors erasing the interrupted stage's failure evidence.
    """

    def interrupted(
        *_arguments: str | tuple[str, ...] | dict[str, str], **_options: int | Path
    ) -> checks.StageResult:
        """Raise the controlled stage failure before any work completes.

        Parameters
        ----------
        *_arguments : str | tuple[str, ...] | dict[str, str]
            Ignored positional executor inputs: stage name, command tokens, and child
            environment.
        **_options : int | Path
            Ignored keyword options accepted to preserve the injected callback's public
            calling contract.

        Returns
        -------
        checks.StageResult
            No result is returned; RuntimeError always interrupts the stage.

        Notes
        -----
        Ignored executor inputs preserve the public injection interface without running
        external checkers.
        """
        raise RuntimeError("controlled stage failure")

    storage = _storage_with_failed_cleanup(tmp_path / "execution")
    monkeypatch.setattr(checks, "qualification_storage", storage)
    artifacts = tmp_path / ".artifacts"
    with pytest.raises(PermissionError, match="controlled cleanup failure"):
        checks.main(["--artifact-root", str(artifacts)], stage_executor=interrupted)
    report = _report(artifacts)
    assert report["passed"] is False
    assert report["terminal_failure"]["type"] == "PermissionError"
    assert report["stages"][0]["status"] == "infrastructure_failed"
    assert "controlled stage failure" in report["stages"][0]["error"]


def test_failed_stage_stops_the_run_and_keeps_its_log(tmp_path: Path) -> None:
    """Stop at a failed stage and retain its output and final status.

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
    The lock stage returns three; metadata passes and later archive work remains unrun.

    Regression: later stages running after failure or losing the failing stage's log.
    """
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
    """Record an all-skipped run without claiming qualification.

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
    Skipping every stage provides no execution evidence, even when the command returns zero.

    Regression: empty diagnostic runs being reported as successful package checks.
    """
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
    """Reject an unknown stage selection and record unrun stages.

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
    An invalid request returns status two before stage execution.

    Regression: invalid stage names producing a passing qualification report.
    """
    arguments = ["--artifact-root", str(tmp_path), "--skip-stage", "not-a-stage"]
    assert checks.main(arguments, stage_executor=_executor()) == 2
    report = _report(tmp_path)
    assert report["package_checks_passed"] is False
    assert all(stage["status"] == "not_run" for stage in report["stages"])


def test_artifact_folder_with_an_earlier_report_is_refused(tmp_path: Path) -> None:
    """An earlier report stays unchanged, and no stage runs, so it cannot mix with this run.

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
    An earlier report identifies a different run. Reusing its directory would mix
    independent qualification evidence.

    Regression: a new qualification run overwriting or mixing an earlier report.
    """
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
    """Record cancellation or infrastructure failure before raising it.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    failure : type[BaseException]
        Exception class injected into the stage: KeyboardInterrupt or RuntimeError.
    status : str
        Expected report status for the selected interruption class.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Keyboard interruption is cancellation; an ordinary executor error is an infrastructure
    failure.

    Regression: stage interruption escaping without a final failure record.
    """

    def interrupted(
        *_arguments: str | tuple[str, ...] | dict[str, str], **_options: int | Path
    ) -> checks.StageResult:
        """Raise the enclosing test's selected interruption.

        Parameters
        ----------
        *_arguments : str | tuple[str, ...] | dict[str, str]
            Ignored positional executor inputs: stage name, command tokens, and child
            environment.
        **_options : int | Path
            Ignored keyword options accepted to preserve the injected callback's public
            calling contract.

        Returns
        -------
        checks.StageResult
            No result is returned; the captured failure class always raises.

        Notes
        -----
        The chosen exception distinguishes cancellation from ordinary infrastructure
        failure.
        """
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
    """Retain streamed output when a stage exceeds its deadline.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    capsys : pytest.CaptureFixture[str]
        Pytest text-capture fixture used to inspect the command's standard output and error.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The command prints before blocking; status 124 identifies the deadline exit.

    Regression: timed-out stages losing output or returning a success status.
    """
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
    The log is the evidence of a stage. The controlled log opens on a device where each
    write fails, as on a full disk.

    Regression: a successful command qualifying without a writable evidence log.
    """

    class FullDevice(io.BytesIO):
        """Accept the opening of a stage log, then reject each write."""

        def write(self, data: Buffer, /) -> int:
            """Reject a binary log write as a full device would.

            Parameters
            ----------
            data : Buffer
                Binary buffer offered to the simulated full-device log stream.

            Returns
            -------
            int
                No byte count is returned; every write raises OSError with ENOSPC.

            Notes
            -----
            The failure happens during output copying after the command has started.
            """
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
            """Open a failing device for binary writes and ordinary files otherwise.

            Parameters
            ----------
            mode : str, optional
                File-open mode; wb selects the simulated full-device stream.
            buffering : int, optional
                Ordinary Path.open buffering option, forwarded outside wb mode; -1 uses the
                platform default.
            encoding : str | None, optional
                Optional text encoding forwarded for ordinary file modes.
            errors : str | None, optional
                Optional text-encoding error policy forwarded for ordinary file modes.
            newline : str | None, optional
                Optional newline policy forwarded for ordinary text modes.

            Returns
            -------
            IO[bytes] | IO[str]
                A FullDevice stream in wb mode, or the ordinary Path.open stream for other
                modes.

            Notes
            -----
            Opening succeeds so the test isolates log-write failure rather than log-creation
            failure.
            """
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
    """Report status 127 when a command cannot start.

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
    Startup failure has no child exit status; 127 identifies the missing command.

    Regression: a missing executable being reported as a successful stage.
    """
    result = checks.run_stage(
        "Missing command",
        ("designoptpy-command-that-does-not-exist",),
        dict(os.environ),
        timeout_seconds=60,
        log_file=tmp_path / "logs" / "missing.log",
    )
    assert result.status == "failed"
    assert result.return_code == 127


def test_process_cleanup_timeout_is_an_infrastructure_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cleanup deadline is an ``OSError`` subclass, but it must not read as exit status 127.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    monkeypatch : pytest.MonkeyPatch
        Pytest patch fixture that restores each changed attribute or environment variable
        after the test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The command started successfully, so a later TimeoutError cannot mean that its
    executable was missing.

    Regression: process-cleanup timeouts being mislabeled as missing executables.
    """

    @contextmanager
    def cleanup_times_out(
        command: Sequence[str], *, cwd: Path, env: Mapping[str, str], stdout: int | None = None
    ) -> Iterator[subprocess.Popen[bytes]]:
        """Yield a real owned process and inject a timeout after its cleanup.

        Parameters
        ----------
        command : Sequence[str]
            Requested stage command tokens; controlled executors accept them without
            launching a checker.
        cwd : Path
            Working directory for the real controlled subprocess.
        env : Mapping[str, str]
            Environment mapping passed to the real controlled subprocess.
        stdout : int | None, optional
            Optional subprocess output redirection, such as PIPE; None inherits the parent's
            stream.

        Yields
        ------
        subprocess.Popen[bytes]
            The owned subprocess, with bytes output when stdout is piped.

        Notes
        -----
        The real context first removes the process tree; the injected TimeoutError then
        simulates cleanup infrastructure failure.
        """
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
    """Keep private stage storage outside retained evidence and remove it.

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
    All temporary-directory variables identify one private folder under the requested
    scratch parent.

    Regression: temporary build storage leaking into retained artifacts or surviving qualification.
    """
    artifacts = tmp_path / "reports" / "deep" / "candidate"
    scratch = Path(
        os.environ.get("DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT", tempfile.gettempdir())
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
        """Check the stage's private-storage bindings before executing its controlled outcome.

        Parameters
        ----------
        name : str
            Stage display name retained in the controlled result.
        command : tuple[str, ...]
            Requested stage command tokens; controlled executors accept them without
            launching a checker.
        environment : dict[str, str]
            Child environment containing the runner's private-storage and artifact bindings.
        timeout_seconds : int
            Positive stage or job deadline in seconds; controlled executors accept it
            without waiting.
        log_file : Path
            Destination of the current stage's evidence log.

        Returns
        -------
        checks.StageResult
            The controlled executor's StageResult after verifying the temporary-directory
            environment.

        Notes
        -----
        TEMP, TMP, and TMPDIR must identify one private folder under the captured scratch
        parent.
        """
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
    """Require complete stage and archive evidence for a package verdict.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Independent projects need matching archive pairs, and each required stage must pass.

    Regression: partial stages, missing archives, or diagnostic mode qualifying a package.
    """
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
    """Remove ambient Python, pytest, and package-manager redirects.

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
    The qualified interpreter owns VIRTUAL_ENV; user site packages and redirectors cannot
    alter the candidate.

    Regression: ambient environment settings changing qualification imports or test selection.
    """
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
    """Allocate distinct temporary roots and preserve neighboring evidence.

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
    Nested allocations share a parent but own disjoint folders and independent cleanup.

    Regression: one qualification run deleting another run's storage.
    """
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
    """Remove private storage after keyboard cancellation.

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
    Context-manager cleanup runs while the interruption propagates and preserves the parent
    folder.

    Regression: cancelled qualification retaining partial build storage.
    """
    with (
        pytest.raises(KeyboardInterrupt),
        checks.qualification_storage(tmp_path, windows=False) as root,
    ):
        (root / "partial-build").write_bytes(b"temporary build")
        raise KeyboardInterrupt
    assert not root.exists()
    assert tmp_path.is_dir()


def test_nested_execution_storage_uses_the_bound_short_parent(tmp_path: Path) -> None:
    """Allocate nested storage beside the enclosing execution root.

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
    The explicit environment binding identifies the short parent rather than the outer run
    folder.

    Regression: nested qualification growing paths inside an enclosing temporary root.
    """
    with checks.qualification_storage(tmp_path, windows=False) as outer:
        environment = checks.qualification_environment(
            tmp_path / "evidence",
            {"DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "ambient")},
            environment_root=outer,
        )
        with checks.qualification_storage(source=environment, windows=False) as root:
            assert root.parent == tmp_path
            assert not root.is_relative_to(outer)
        assert not root.exists()


def test_standalone_child_environment_discards_ambient_storage_binding(tmp_path: Path) -> None:
    """Drop an inherited storage binding for a standalone child environment.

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
    Only an explicitly bound execution root may propagate its storage parent.

    Regression: standalone qualification trusting an ambient scratch-directory redirect.
    """
    environment = checks.qualification_environment(
        tmp_path / "evidence",
        {
            "DESIGNOPTPY_QUALIFICATION": "1",
            "DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "ambient"),
        },
    )
    assert "DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT" not in environment


def test_explicit_execution_parent_overrides_an_enclosing_binding(tmp_path: Path) -> None:
    """Honor an explicit storage parent over inherited configuration.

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
    An explicit argument has precedence over inherited environment settings.

    Regression: an enclosing qualification binding overriding the requested storage parent.
    """
    requested = tmp_path / "requested"
    environment = {
        "DESIGNOPTPY_QUALIFICATION": "1",
        "DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "enclosing"),
    }
    with checks.qualification_storage(requested, source=environment, windows=False) as root:
        assert root.parent == requested
    assert not root.exists()


def test_unbound_storage_redirector_does_not_control_default_parent(tmp_path: Path) -> None:
    """Ignore a storage-parent redirect without a qualification binding.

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
    A redirect alone provides no trusted enclosing execution context.

    Regression: unqualified environment variables choosing private execution storage.
    """
    ambient_parent = tmp_path / "ambient"
    environment = {"DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT": str(ambient_parent)}
    with checks.qualification_storage(source=environment, windows=False) as root:
        assert not root.is_relative_to(ambient_parent)
    assert not root.exists()


def test_windows_execution_storage_rejects_an_excessively_long_parent(tmp_path: Path) -> None:
    """Reject a Windows execution parent that exceeds the path budget.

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
    The storage check reserves room for nested build paths and removes any attempted run
    folder.

    Regression: deep Windows scratch roots failing later during package operations.
    """
    parent = tmp_path / ("long-parent-" * 8)
    with (
        pytest.raises(checks.ExecutionPathError, match="environment-root"),
        checks.qualification_storage(parent, windows=True),
    ):
        pytest.fail("An over-budget execution root was accepted")
    assert not tuple(parent.iterdir())


def _metadata_workspace(root: Path) -> Path:
    """Write the required release metadata files of a controlled umbrella workspace.

    Parameters
    ----------
    root : Path
        Controlled temporary root used to create or read the fixture files.

    Returns
    -------
    Path
        The root path after its project metadata and required release files are created.

    Notes
    -----
    The umbrella has canonical version 3.0.0 and an Unreleased changelog heading.
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "designoptpy"\nversion = "3.0.0"\n', encoding="utf-8"
    )
    for name in checks.REQUIRED_METADATA_FILES:
        text = "# Changelog\n\n## Unreleased\n" if name == "CHANGELOG.md" else f"{name}\n"
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_metadata_check_accepts_independent_distribution_versions(tmp_path: Path) -> None:
    """Accept different canonical versions in separate distributions.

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
    Each project owns its version and an Unreleased changelog heading.

    Regression: release metadata requiring unrelated projects to share one version.
    """
    root = _metadata_workspace(tmp_path)
    application = root / "apps" / "designoptpy-xray"
    application.mkdir(parents=True)
    (application / "pyproject.toml").write_text(
        '[project]\nname = "designoptpy-xray"\nversion = "8.1.0rc1"\n', encoding="utf-8"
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
    """Report one specific error for a missing or invalid root changelog.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    content : str | None
        Controlled changelog text, or None to simulate a missing root changelog.
    diagnostic : str
        Expected identifying word for the selected changelog defect.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each fixture changes one changelog requirement in an otherwise complete metadata
    workspace.

    Regression: root changelog defects producing duplicate or unhelpful diagnostics.
    """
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
    """Require canonical version spelling in release metadata.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    version : str
        Canonical or noncanonical project-version spelling from the parameterized case.
    valid : bool
        Whether the supplied version spelling is expected to pass metadata checks.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The version parser normalizes 1.0-rc1, so that original spelling is not canonical.

    Regression: noncanonical release versions passing metadata qualification.
    """
    root = _metadata_workspace(tmp_path)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "designoptpy"\nversion = "{version}"\n', encoding="utf-8"
    )
    assert (checks.release_metadata_errors(root) == []) is valid
