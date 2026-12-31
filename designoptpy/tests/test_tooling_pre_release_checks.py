# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the pre-release stage runner, its private storage, its report, and its verdict.

Controlled stage executors replace the external checkers, so no test builds packages.
"""

from __future__ import annotations

import errno
import io
import json
import os
import shutil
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
    """The default run folder of each local check lane is a dated folder below ``.artifacts``."""
    folder = checks.dated_artifact_root(lane, tmp_path)
    assert folder.parent == tmp_path / ".artifacts"
    assert folder.name.endswith(f"_{lane}")


@pytest.fixture(autouse=True)
def _private_failed_run_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the failed-run record of each gate call out of the repository ``.artifacts`` folder."""
    monkeypatch.setattr(checks, "LAST_FAILED_RUN_FILE", tmp_path / "last-failed-pre-release.json")


def _executor(return_codes: dict[str, int] | None = None, *, archives: bool = True) -> Executor:
    """Return a stage executor that writes a log and returns a controlled status.

    Parameters
    ----------
    return_codes : dict[str, int] | None, optional
        Exit status by stage identifier; an omitted stage returns zero.
    archives : bool, optional
        Whether the ``artifacts`` stage writes a placeholder wheel and sdist per distribution.
    """

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        log_file: Path,
    ) -> checks.StageResult:
        """Write a controlled stage log, optionally write archives, and return the status."""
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
    """Read the saved pre-release report as JSON data."""
    return json.loads((root / "pre-release-report.json").read_text(encoding="utf-8"))


def test_stage_result_without_a_status_derives_it_from_the_exit_status_and_error() -> None:
    """An omitted stage status follows the exit status and error; an explicit status stays."""
    command = ("check",)
    assert checks.StageResult("stage", command, 0.0, 0).status == "passed"
    assert checks.StageResult("stage", command, 0.0, 1).status == "failed"
    assert checks.StageResult("stage", command, 0.0, None).status == "failed"
    assert checks.StageResult("stage", command, 0.0, 0, error="log incomplete").status == "failed"
    explicit = checks.StageResult("stage", command, 0.0, None, status="cancelled")
    assert explicit.status == "cancelled"


def test_passing_stages_with_a_complete_archive_set_pass_the_package_checks(
    tmp_path: Path,
) -> None:
    """Passing stages and complete archives pass the package checks, not support qualification."""
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=_executor()) == 0
    report = _report(tmp_path)
    assert report["package_checks_passed"] is True
    # Package checks do not run the interpreter-support qualification.
    assert report["support_qualified"] is False
    assert set(report["archives"]) == {path.name for path in (tmp_path / "distributions").iterdir()}


def test_missing_archives_fail_the_package_checks(tmp_path: Path) -> None:
    """Passing stages without archives fail the package checks."""
    executor = _executor(archives=False)
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=executor) == 1
    assert _report(tmp_path)["package_checks_passed"] is False


def _storage_with_failed_cleanup(
    root: Path,
) -> Callable[[Path | None], AbstractContextManager[Path]]:
    """Return a private execution storage whose removal fails on every exit path."""

    @contextmanager
    def storage(
        parent: Path | None = None, **_options: Mapping[str, str] | bool | None
    ) -> Iterator[Path]:
        """Create and yield the controlled root, then raise ``PermissionError`` on exit."""
        root.mkdir()
        try:
            yield root
        finally:
            raise PermissionError("controlled cleanup failure")

    return storage


def test_cleanup_failure_cannot_leave_a_passed_package_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cleanup failure after passing stages gives a failed report and no success message."""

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
    """A cleanup failure after a stage error keeps the stage error in the failed report."""

    def interrupted(
        *_arguments: str | tuple[str, ...] | dict[str, str], **_options: int | Path
    ) -> checks.StageResult:
        """Raise the controlled stage failure."""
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
    """A failed stage stops the run, keeps its log, and leaves later stages not run."""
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


def test_rerun_failed_keeps_the_environment_root_of_that_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A retry uses the execution parent that the failed run selected."""
    parent = Path(
        os.environ.get("DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT", tempfile.gettempdir())
    ).resolve()
    # A distinct short folder shows that the rerun takes the root of the failed run.
    scratch = Path(tempfile.mkdtemp(prefix="rr-", dir=parent))
    observed: list[Path] = []
    execute_controlled = _executor()

    def execute(
        name: str, command: tuple[str, ...], environment: dict[str, str], *, log_file: Path
    ) -> checks.StageResult:
        """Record the private temporary folder, then run the controlled stage."""
        observed.append(Path(environment["TEMP"]))
        return execute_controlled(name, command, environment, log_file=log_file)

    try:
        failed = ["--artifact-root", str(tmp_path / "failed"), "--environment-root", str(scratch)]
        assert checks.main(failed, stage_executor=_executor({"lock": 3})) == 3
        assert "run_pre_release_checks.py --rerun-failed" in capsys.readouterr().err
        rerun = ["--artifact-root", str(tmp_path / "rerun"), "--rerun-failed"]
        assert checks.main(rerun, stage_executor=execute) == 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    stages = {stage["stage_id"]: stage for stage in _report(tmp_path / "rerun")["stages"]}
    assert stages["metadata"]["status"] == "skipped"
    assert stages["lock"]["status"] == "passed"
    assert observed and all(folder.is_relative_to(scratch) for folder in observed)


def test_failed_dependency_boundary_retries_only_that_environment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failing dependency session blocks the release and permits only a diagnostic retry."""
    failed = tmp_path / "failed"

    def execute(
        name: str, command: tuple[str, ...], environment: dict[str, str], *, log_file: Path
    ) -> checks.StageResult:
        """Check the initial plan and simulate wheel reuse before a dependency failure."""
        if log_file.stem == "metadata":
            plan = _report(failed)["stages"]
            ids = [stage["stage_id"] for stage in plan]
            assert ids.index("security") < ids.index("artifacts") < ids.index("slow-tests")
            assert all(stage["status"] == "not_run" for stage in plan)
        if log_file.stem == "dependencies-minimum":
            assert command[command.index("-s") + 1 :] == ("dependencies-minimum",)
            if log_file.parent.parent == failed:
                assert Path(environment["DESIGNOPTPY_ARTIFACT_DIR"]).is_dir()
                Path(environment["DESIGNOPTPY_WHEEL_REUSE_MARKER"]).touch()
                return _executor({"dependencies-minimum": 3})(
                    name, command, environment, log_file=log_file
                )
            assert "DESIGNOPTPY_ARTIFACT_DIR" not in environment
        return _executor()(name, command, environment, log_file=log_file)

    arguments = ["--artifact-root", str(failed), "--release-support"]
    assert checks.main(arguments, stage_executor=execute) == 3
    report = _report(failed)
    assert report["passed"] is report["support_qualified"] is False
    stages = {stage["stage_id"]: stage for stage in report["stages"]}
    assert stages["dependencies-minimum"]["status"] == "failed"
    assert stages["dependencies-minimum"]["reused_wheels"] is True
    assert stages["dependencies-latest"]["status"] == "not_run"
    assert stages["slow-tests"]["status"] == "not_run"
    output = capsys.readouterr().out
    assert "Failed stages: dependencies-minimum" in output
    assert "Omitted stages: dependencies-latest" in output
    assert "Stages that reused candidate wheels: dependencies-minimum" in output

    retry = tmp_path / "retry"
    arguments = ["--artifact-root", str(retry), "--rerun-failed"]
    assert checks.main(arguments, stage_executor=execute) == 0
    report = _report(retry)
    assert report["diagnostic_succeeded"] is True
    assert report["passed"] is report["support_qualified"] is False
    ran = [stage for stage in report["stages"] if stage["status"] != "skipped"]
    assert [stage["stage_id"] for stage in ran] == ["dependencies-minimum"]
    assert ran[0]["reused_wheels"] is False


def test_passing_run_deletes_the_record_of_an_earlier_failed_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """After a failed run, a passing run leaves ``--rerun-failed`` no stale stage to repeat."""
    failed = ["--artifact-root", str(tmp_path / "failed")]
    assert checks.main(failed, stage_executor=_executor({"lock": 3})) == 3
    assert (
        checks.main(["--artifact-root", str(tmp_path / "passed")], stage_executor=_executor()) == 0
    )
    capsys.readouterr()
    rerun = ["--artifact-root", str(tmp_path / "rerun"), "--rerun-failed"]
    with pytest.raises(SystemExit):
        checks.main(rerun, stage_executor=_executor())
    assert "no failed run is recorded" in capsys.readouterr().err
    assert not (tmp_path / "rerun").exists()


def test_run_with_every_stage_skipped_is_a_diagnostic_that_cannot_pass(tmp_path: Path) -> None:
    """A run with every stage skipped is a diagnostic that does not pass the package checks."""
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
    """An unknown stage name returns status 2 and writes a report that does not pass."""
    arguments = ["--artifact-root", str(tmp_path), "--skip-stage", "not-a-stage"]
    assert checks.main(arguments, stage_executor=_executor()) == 2
    report = _report(tmp_path)
    assert report["package_checks_passed"] is False
    assert all(stage["status"] == "not_run" for stage in report["stages"])


def test_artifact_folder_with_an_earlier_report_is_refused(tmp_path: Path) -> None:
    """A run refuses a folder with an earlier report, keeps that report, and runs no stage."""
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
    """An interrupted stage is recorded as cancelled or infrastructure-failed before it raises."""

    def interrupted(
        *_arguments: str | tuple[str, ...] | dict[str, str], **_options: int | Path
    ) -> checks.StageResult:
        """Raise the test's selected interruption."""
        raise failure("controlled interruption")

    with pytest.raises(failure):
        checks.main(["--artifact-root", str(tmp_path)], stage_executor=interrupted)
    report = _report(tmp_path)
    assert report["finished_at"] is not None
    assert report["package_checks_passed"] is False
    assert report["stages"][0]["status"] == status


def test_stage_whose_output_cannot_be_logged_is_an_infrastructure_failure(tmp_path: Path) -> None:
    """A stage whose log write fails is an infrastructure failure, even if the command passes."""

    class FullDevice(io.BytesIO):
        """Accept the opening of a stage log, then reject each write."""

        def write(self, data: Buffer, /) -> int:
            """Reject a binary log write with ``ENOSPC``, as a full device does."""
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
            """Open a ``FullDevice`` for ``wb`` mode and an ordinary file for other modes."""
            if mode == "wb":
                return FullDevice()
            return super().open(mode, buffering, encoding, errors, newline)

    result = checks.run_stage(
        "Unsaved output",
        (sys.executable, "-c", "print('evidence')"),
        dict(os.environ),
        log_file=LogOnFullDevice(tmp_path / "logs" / "unsaved.log"),
    )
    # The log is the evidence of a stage, so a passing command without it cannot pass.
    assert result.status == "infrastructure_failed"
    assert result.return_code == 0
    assert result.error is not None
    assert "log write failed" in result.error


def test_command_that_cannot_start_returns_127(tmp_path: Path) -> None:
    """A command that cannot start fails the stage with status 127."""
    result = checks.run_stage(
        "Missing command",
        ("designoptpy-command-that-does-not-exist",),
        dict(os.environ),
        log_file=tmp_path / "logs" / "missing.log",
    )
    assert result.status == "failed"
    assert result.return_code == 127


def test_process_cleanup_timeout_is_an_infrastructure_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process cleanup timeout is an infrastructure failure, not missing-command status 127."""

    @contextmanager
    def cleanup_times_out(
        command: Sequence[str], *, cwd: Path, env: Mapping[str, str], stdout: int | None = None
    ) -> Iterator[subprocess.Popen[bytes]]:
        """Yield a real owned process, then raise ``TimeoutError`` after its cleanup."""
        with owned_process(command, cwd=cwd, env=env, stdout=stdout) as process:
            yield process
        raise TimeoutError("controlled cleanup deadline")

    monkeypatch.setattr(checks, "owned_process", cleanup_times_out)
    result = checks.run_stage(
        "Clean exit",
        (sys.executable, "-c", "pass"),
        dict(os.environ),
        log_file=tmp_path / "logs" / "clean.log",
    )
    # The command started, so the later TimeoutError cannot mean a missing executable.
    assert result.status == "infrastructure_failed"
    assert result.return_code is None


def test_stages_run_with_private_storage_outside_the_artifact_folder(tmp_path: Path) -> None:
    """Stages use one private temporary folder outside the artifact folder, removed afterward."""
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
        log_file: Path,
    ) -> checks.StageResult:
        """Check that TEMP, TMP, and TMPDIR name one private folder, then run the stage."""
        temporary = Path(environment["TEMP"])
        observed["root"] = temporary.parent
        assert temporary.is_dir()
        assert temporary.is_relative_to(scratch)
        assert not temporary.is_relative_to(artifacts)
        assert environment["TMPDIR"] == environment["TMP"] == environment["TEMP"]
        return execute_controlled(name, command, environment, log_file=log_file)

    arguments = ["--artifact-root", str(artifacts), "--environment-root", str(scratch)]
    assert checks.main(arguments, stage_executor=execute) == 0
    assert not observed["root"].exists()


def test_package_verdict_requires_every_required_stage_and_a_complete_archive_set() -> None:
    """The package verdict needs every required stage, complete archive pairs, and release mode."""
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


def test_support_verdict_requires_each_environment_once() -> None:
    """Missing or duplicate support stages cannot qualify a complete archive set."""
    stages = [
        checks.StageResult(stage.name, stage.command, 0.0, 0, stage_id=stage.stage_id)
        for stage in checks.stage_commands(Path("controlled"), release_support=True)
    ]

    def qualified(results: list[checks.StageResult]) -> bool:
        """Check a release-support verdict with matching archive names."""
        return checks.are_package_checks_passed(
            checks.RELEASE_QUALIFICATION_MODE,
            results,
            ["first-1.0-py3-none-any.whl", "first-1.0.tar.gz"],
            projects=("first",),
            release_support=True,
        )

    assert qualified(stages)
    runtime = next(stage for stage in stages if stage.stage_id.startswith("matrix-"))
    assert not qualified([stage for stage in stages if stage != runtime])
    assert not qualified([*stages, runtime])


def test_qualification_environment_removes_ambient_redirectors(tmp_path: Path) -> None:
    """The qualification environment removes ambient Python, pytest, and uv redirects."""
    redirected = tmp_path / "redirected"
    environment = checks.qualification_environment(
        tmp_path / "evidence",
        {
            "DESIGNOPTPY_WHEEL_REUSE_MARKER": str(redirected / "reuse"),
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
    """Nested storage allocations get distinct folders and do not remove sibling folders."""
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
    """Private storage is removed after a keyboard interruption, and its parent stays."""
    with (
        pytest.raises(KeyboardInterrupt),
        checks.qualification_storage(tmp_path, windows=False) as root,
    ):
        (root / "partial-build").write_bytes(b"temporary build")
        raise KeyboardInterrupt
    assert not root.exists()
    assert tmp_path.is_dir()


def test_nested_execution_storage_uses_the_bound_short_parent(tmp_path: Path) -> None:
    """Nested storage uses the bound storage parent, not a folder inside the outer run."""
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
    """A standalone child environment drops an inherited storage-parent binding."""
    environment = checks.qualification_environment(
        tmp_path / "evidence",
        {
            "DESIGNOPTPY_QUALIFICATION": "1",
            "DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "ambient"),
        },
    )
    assert "DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT" not in environment


def test_explicit_execution_parent_overrides_an_enclosing_binding(tmp_path: Path) -> None:
    """An explicit storage parent takes precedence over an enclosing binding."""
    requested = tmp_path / "requested"
    environment = {
        "DESIGNOPTPY_QUALIFICATION": "1",
        "DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "enclosing"),
    }
    with checks.qualification_storage(requested, source=environment, windows=False) as root:
        assert root.parent == requested
    assert not root.exists()


def test_unbound_storage_redirector_does_not_control_default_parent(tmp_path: Path) -> None:
    """A storage-parent variable without a qualification binding does not select the parent."""
    ambient_parent = tmp_path / "ambient"
    environment = {"DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT": str(ambient_parent)}
    with checks.qualification_storage(source=environment, windows=False) as root:
        assert not root.is_relative_to(ambient_parent)
    assert not root.exists()


def test_windows_execution_storage_rejects_an_excessively_long_parent(tmp_path: Path) -> None:
    """Windows storage rejects a too-long parent and leaves no run folder."""
    # The storage check reserves path length for the nested build paths below the parent.
    parent = tmp_path / ("long-parent-" * 8)
    with (
        pytest.raises(checks.ExecutionPathError, match="environment-root"),
        checks.qualification_storage(parent, windows=True),
    ):
        pytest.fail("An over-budget execution root was accepted")
    assert not tuple(parent.iterdir())


def _metadata_workspace(root: Path) -> Path:
    """Write a controlled ``designoptpy`` 3.0.0 project with each required metadata file."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "designoptpy"\nversion = "3.0.0"\n', encoding="utf-8"
    )
    for name in checks.REQUIRED_METADATA_FILES:
        (root / name).write_text(f"{name}\n", encoding="utf-8")
    return root


def test_metadata_check_accepts_independent_distribution_versions(tmp_path: Path) -> None:
    """The metadata check accepts different versions in separate distributions."""
    root = _metadata_workspace(tmp_path)
    application = root / "apps" / "designoptpy-xray"
    application.mkdir(parents=True)
    (application / "pyproject.toml").write_text(
        '[project]\nname = "designoptpy-xray"\nversion = "8.1.0rc1"\n', encoding="utf-8"
    )
    assert checks.release_metadata_errors(root) == []


# The version parser normalizes "1.0-rc1" to "1.0rc1", so the first spelling is not canonical.
@pytest.mark.parametrize(("version", "valid"), [("1.0.0", True), ("1.0-rc1", False)])
def test_metadata_check_requires_canonical_versions(
    tmp_path: Path, version: str, valid: bool
) -> None:
    """The metadata check rejects a noncanonical version spelling."""
    root = _metadata_workspace(tmp_path)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "designoptpy"\nversion = "{version}"\n', encoding="utf-8"
    )
    assert (checks.release_metadata_errors(root) == []) is valid
