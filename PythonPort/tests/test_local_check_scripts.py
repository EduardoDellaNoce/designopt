"""Regression tests for the locally executed DesignOpt quality gates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import zipfile
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import noxfile
import run_all_tests
import run_local_quality_checks
import run_performance_checks
import run_pre_release_checks


def test_wheel_import_smoke_statement_is_valid_python() -> None:
    """The package session emits valid imports for all six built namespaces."""

    statement = noxfile._wheel_import_statement()
    compile(statement, "<wheel-import-check>", "exec")
    assert statement.count("import ") == len(noxfile.WHEEL_IMPORTS)


def test_installed_artifact_behavior_covers_every_shipped_module() -> None:
    """Installed wheel and sdist checks execute one behavior from every library module."""

    statement = noxfile.ARTIFACT_BEHAVIOR_STATEMENT
    compile(statement, "<artifact-behavior-check>", "exec")
    for expected in (
        "designopt.core",
        "designopt.point",
        "designopt.sso",
        "designopt.surrogate",
        "designopt.truss",
        "designopt.xray",
    ):
        assert expected in statement


def _artifact_policy_workspace(root: Path) -> Path:
    """Create the minimal recursive source policy used by archive tests."""

    for relative in (
        "src/designopt/__init__.py",
        "src/designopt/nested/module.py",
        "tests/test_api.py",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# source\n", encoding="utf-8")
    return root


def test_exact_recursive_wheel_policy_rejects_nested_tampering(tmp_path: Path) -> None:
    """Wheel validation compares every package and dist-info member exactly."""

    workspace = _artifact_policy_workspace(tmp_path / "workspace")
    wheel = tmp_path / "designopt-1.0-py3-none-any.whl"
    expected = noxfile._expected_wheel_package_members(workspace, "designopt")
    dist_info = "designopt-1.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        for member in sorted(expected):
            archive.writestr(member, b"source")
        for member in sorted(noxfile.WHEEL_DIST_INFO_ALLOWLISTS["designopt"]):
            archive.writestr(f"{dist_info}/{member}", b"metadata")
    noxfile._validate_artifact_contents(wheel, workspace)

    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("designopt/nested/untracked.py", b"unexpected")
    with pytest.raises(ValueError, match=r"unexpected=.*untracked"):
        noxfile._validate_artifact_contents(wheel, workspace)


def test_exact_recursive_sdist_policy_rejects_missing_source(tmp_path: Path) -> None:
    """Sdist validation rejects an archive missing even one nested clean-source file."""

    workspace = _artifact_policy_workspace(tmp_path / "workspace")
    sdist = tmp_path / "designopt-1.0.tar.gz"
    expected = noxfile._expected_sdist_members(workspace, "designopt")
    missing = "src/designopt/nested/module.py"
    with tarfile.open(sdist, "w:gz") as archive:
        for member in sorted(expected - {missing}):
            content = b"source"
            info = tarfile.TarInfo(f"designopt-1.0/{member}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    with pytest.raises(ValueError, match=r"missing=.*nested/module.py"):
        noxfile._validate_artifact_contents(sdist, workspace)


def test_clean_git_export_uses_only_committed_pythonport_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Release package input is materialized from a scoped Git archive."""

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as archive:
        content = b"[project]\nname='designopt'\n"
        info = tarfile.TarInfo("PythonPort/pyproject.toml")
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))

    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        command = args[0]
        assert command[-2:] == ("HEAD", "PythonPort")
        assert kwargs["check"] is True
        return SimpleNamespace(stdout=buffer.getvalue())

    monkeypatch.setattr(noxfile.subprocess, "run", fake_run)
    exported = noxfile._clean_git_export("HEAD", tmp_path / "export")

    assert exported == tmp_path / "export" / "PythonPort"
    assert (exported / "pyproject.toml").is_file()


def test_nox_uses_the_lock_and_early_headless_environment() -> None:
    """Nox sessions share the locked dependency and noninteractive plotting policy."""

    source = Path(noxfile.__file__).read_text(encoding="utf-8")
    assert '"--locked"' in source
    assert '"--no-emit-workspace"' in source
    assert 'session.install("-r", str(requirements))' in source
    assert 'session.env["MPLBACKEND"] = "Agg"' in source
    assert "pytest>=8" not in source
    assert "def security(session: nox.Session)" in source
    assert 'session.run("python", "run_security_checks.py")' in source
    assert '"pip-audit"' in source
    assert '"--require-hashes"' in source
    assert '@nox.session(python=["3.12", "3.13", "3.14"])' in source
    assert 'name="dependencies-minimum", python="3.12"' in source
    assert 'name="dependencies-latest", python="3.14"' in source
    assert "def release_tools(session: nox.Session)" in source
    assert "--cov=publish_qualified_artifacts" in source
    assert noxfile.RELEASE_TOOL_COVERAGE_FLOOR == 63


def test_release_tool_coverage_honors_the_qualification_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The Nox lane writes XML while keeping pytest state in private storage."""

    commands: list[tuple[str, ...]] = []
    session = SimpleNamespace(
        env={},
        run=lambda *arguments: commands.append(arguments),
        create_tmp=lambda: str(tmp_path / "nox-private"),
    )
    output = tmp_path / "release-tools-coverage.xml"
    monkeypatch.setenv("DESIGNOPT_RELEASE_COVERAGE_XML", str(output))
    monkeypatch.setattr(noxfile, "_configure_headless_environment", lambda _session: None)
    monkeypatch.setattr(noxfile, "_sync_locked", lambda _session, _packages: tmp_path / "lock")

    noxfile.release_tools(session)

    assert len(commands) == 1
    assert f"--cov-report=xml:{output}" in commands[0]
    private_pytest = tmp_path / "nox-private" / "pytest-release-tools"
    assert f"--basetemp={private_pytest}" in commands[0]
    cache_option = commands[0].index("-o")
    assert commands[0][cache_option : cache_option + 2] == (
        "-o",
        f"cache_dir={private_pytest / 'cache'}",
    )


def test_pre_release_lock_check_binds_and_sanitizes_the_active_environment(
    tmp_path: Path,
) -> None:
    """Ambient Python and uv redirectors cannot move the authoritative lock check."""

    attacker = tmp_path / "attacker"
    environment = run_pre_release_checks._qualification_environment(
        tmp_path / "evidence",
        {
            "PYTHONHOME": str(attacker / "python-home"),
            "PYTHONPATH": str(attacker / "imports"),
            "UV_PROJECT": str(attacker / "project"),
            "UV_PROJECT_ENVIRONMENT": str(attacker / "environment"),
            "UV_WORKING_DIRECTORY": str(attacker / "working-directory"),
            "VIRTUAL_ENV": str(attacker / "venv"),
        },
    )

    assert environment["VIRTUAL_ENV"] == str(Path(run_pre_release_checks.sys.prefix).resolve())
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert not run_pre_release_checks.UNTRUSTED_STAGE_ENVIRONMENT_KEYS & environment.keys()
    assert environment["UV_CACHE_DIR"] == str(tmp_path / "evidence" / ".uv-cache")


def test_pre_release_lock_check_precedes_every_ambient_tool(tmp_path: Path) -> None:
    """One fail-closed uv check guards all direct qualification commands."""

    stages = run_pre_release_checks._stage_commands(tmp_path)
    stage_ids = tuple(stage.stage_id for stage in stages)
    lock_index = stage_ids.index("lock")
    direct_stage_ids = (
        "ruff-check",
        "ruff-format",
        "mypy",
        "import-contracts",
        "performance-budgets",
        "tests-coverage",
    )

    assert all(lock_index < stage_ids.index(stage_id) for stage_id in direct_stage_ids)
    lock_stage = stages[lock_index]
    assert lock_stage.required is True
    assert lock_stage.command == run_pre_release_checks._locked_environment_command()
    assert lock_stage.command[1:] == (
        "sync",
        "--project",
        str(run_pre_release_checks.PYTHON_ROOT),
        "--locked",
        "--check",
        "--active",
        "--all-packages",
        "--group",
        "dev",
        "--group",
        "docs",
    )


def test_run_all_tests_translates_artifact_options_to_pytest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The general runner requests strict coverage and caller-selected reports."""

    observed: dict[str, Any] = {}

    def fake_run(
        command: Sequence[str],
        *,
        cwd: Path,
        check: bool,
        env: dict[str, str],
    ) -> SimpleNamespace:
        """Capture the subprocess contract without executing pytest."""

        observed.update(command=tuple(command), cwd=cwd, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("run_all_tests.subprocess.run", fake_run)
    monkeypatch.setattr(run_all_tests, "_module_coverage_errors", lambda _path: [])
    result = run_all_tests.main(
        (
            "tests/core",
            "--junit-file",
            str(tmp_path / "junit.xml"),
            "--coverage",
            "--coverage-html",
            str(tmp_path / "html"),
            "--coverage-xml",
            str(tmp_path / "coverage.xml"),
        )
    )

    command = observed["command"]
    assert result == 0
    assert observed["cwd"] == run_all_tests.PYTHON_ROOT
    assert observed["check"] is False
    assert observed["env"]["COVERAGE_FILE"] == str(tmp_path / ".coverage")
    assert observed["env"]["MPLBACKEND"] == "Agg"
    assert observed["env"]["TMPDIR"] == observed["env"]["TEMP"]
    assert observed["env"]["TEMP"] == observed["env"]["TMP"]
    assert command.count("--cov=designopt") == 1
    assert "--cov-branch" in command
    assert any(argument.startswith("--basetemp=") for argument in command)
    assert f"--junitxml={tmp_path / 'junit.xml'}" in command
    assert f"--cov-report=html:{tmp_path / 'html'}" in command
    assert f"--cov-report=xml:{tmp_path / 'coverage.xml'}" in command
    assert command[-1] == "tests/core"


def test_performance_runner_writes_json_and_html_evidence(tmp_path: Path) -> None:
    """Algorithmic probes emit both machine- and reviewer-readable evidence."""

    assert run_performance_checks.main(("--output-dir", str(tmp_path))) == 0
    report = json.loads((tmp_path / "performance.json").read_text(encoding="utf-8"))
    assert report["policy"] == "algorithmic-budgets-v4"
    assert report["wall_time_is_qualification_threshold"] is True
    assert report["qualification_passed"] is True
    assert report["calibration"]["reserved_stage_headroom_seconds"] > 0.0
    assert {item["name"] for item in report["probes"]} == {
        "polynomial-enumeration",
        "polynomial-features",
        "finite-difference-stencils",
        "gaussian-posterior",
        "family-enumeration-stream",
        "rejection-sampling",
        "pairwise-distance-chunks",
        "compensation-path",
    }
    assert all(
        item["python_peak_bytes"] <= item["python_peak_budget_bytes"]
        and item["python_peak_budget_passed"] is True
        and item["wall_time_passed"] is True
        and item["correctness_evidence"]["passed"] is True
        and item["scaling_evidence"]["passed"] is True
        and len(item["cases"]) == 2
        for item in report["probes"]
    )
    assert all(
        case["correctness"]["maximum_absolute_error"] <= case["correctness"]["tolerance"]
        and len(case["correctness"]["checksum_sha256"]) == 64
        and case["work_units"] > 0
        for item in report["probes"]
        for case in item["cases"]
    )
    stream = next(item for item in report["probes"] if item["name"] == "family-enumeration-stream")
    retention = stream["streaming_retention_evidence"]
    assert retention["maximum_retained_bytes"] <= retention["retained_budget_bytes"]
    assert retention["passed"] is True
    assert (tmp_path / "performance.html").is_file()


def test_performance_summary_fails_closed_without_valid_correctness_evidence() -> None:
    """A missing output checksum prevents an otherwise cheap probe qualifying."""

    def case(label: str, work_units: int) -> dict[str, object]:
        """Create one synthetic measured case with an invalid checksum."""

        return {
            "label": label,
            "elapsed_seconds": 0.01,
            "python_peak_bytes": 1,
            "python_peak_budget_passed": True,
            "work_units": work_units,
            "work_evidence_passed": True,
            "correctness": {
                "reference": "synthetic reference",
                "maximum_absolute_error": 0.0,
                "tolerance": 0.0,
                "checksum_sha256": "",
                "passed": False,
            },
            "correctness_evidence_passed": True,
            "case_measurement_passed": True,
        }

    summary = run_performance_checks._summarize_probe(
        "polynomial-enumeration",
        (case("small", 10), case("large", 20)),
    )

    assert summary["correctness_evidence"]["passed"] is False
    assert summary["qualification_passed"] is False


def test_performance_wall_ceiling_changes_main_qualification(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An over-budget probe writes failed evidence and makes the runner nonzero."""

    def case(label: str, elapsed: float, work_units: int) -> dict[str, object]:
        """Create one valid synthetic case with controlled elapsed time."""

        return {
            "label": label,
            "elapsed_seconds": elapsed,
            "python_peak_bytes": 1,
            "python_peak_budget_passed": True,
            "work_units": work_units,
            "work_evidence_passed": True,
            "correctness": {
                "reference": "synthetic reference",
                "maximum_absolute_error": 0.0,
                "tolerance": 0.0,
                "checksum_sha256": "0" * 64,
                "passed": True,
            },
            "correctness_evidence_passed": True,
            "case_measurement_passed": True,
        }

    failed = run_performance_checks._summarize_probe(
        "polynomial-enumeration",
        (case("small", 0.01, 10), case("large", 6.0, 20)),
    )
    monkeypatch.setattr(run_performance_checks, "_probes", lambda: [failed])

    assert run_performance_checks.main(("--output-dir", str(tmp_path))) == 1
    report = json.loads((tmp_path / "performance.json").read_text(encoding="utf-8"))
    assert report["probes"][0]["wall_time_passed"] is False
    assert report["qualification_passed"] is False
    assert "NOT QUALIFIED" in (tmp_path / "performance.html").read_text(encoding="utf-8")


def test_risk_module_coverage_ratchets_fail_on_missing_or_low_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Configured risk modules cannot disappear or regress behind aggregate coverage."""

    monkeypatch.setattr(
        run_all_tests,
        "_module_line_fail_under",
        lambda: {"src/designopt/core/validation.py": 45.0, "missing.py": 1.0},
    )
    report = tmp_path / "coverage.json"
    report.write_text(
        json.dumps(
            {
                "files": {
                    "src\\designopt\\core\\validation.py": {
                        "summary": {"num_statements": 100, "covered_lines": 44}
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    assert run_all_tests._module_coverage_errors(report) == [
        "src/designopt/core/validation.py line coverage 44.00% is below 45.0%",
        "missing.py is absent from the coverage report",
    ]


def test_local_quality_checks_propagate_test_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The convenience runner writes JUnit and both coverage formats together."""

    observed: list[tuple[str, ...]] = []

    def fake_run_tests(arguments: Sequence[str]) -> int:
        """Capture delegated test-runner arguments and report success."""

        observed.append(tuple(arguments))
        return 0

    monkeypatch.setattr(run_local_quality_checks, "run_tests", fake_run_tests)
    result = run_local_quality_checks.main((str(tmp_path),))

    assert result == 0
    assert observed == [
        (
            "--junit-file",
            str(tmp_path / "test-results.xml"),
            "--coverage",
            "--coverage-html",
            str(tmp_path / "coverage"),
            "--coverage-xml",
            str(tmp_path / "coverage.xml"),
        )
    ]


def test_pre_release_gate_stops_at_failure_and_saves_a_partial_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed local stage remains diagnosable without running later stages."""

    calls: list[str] = []
    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    monkeypatch.delenv("PIP_CACHE_DIR", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)

    def fake_stage(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
        declared_outputs: tuple[str, ...],
    ) -> run_pre_release_checks._StageResult:
        """Fail the second stage while retaining the requested command."""

        calls.append(name)
        assert environment["UV_CACHE_DIR"] == str(tmp_path / ".uv-cache")
        assert timeout_seconds > 0
        assert log_file.parent == tmp_path / "logs"
        assert declared_outputs[0].startswith("logs/")
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text("stage output\n", encoding="utf-8")
        return run_pre_release_checks._StageResult(
            name=name,
            command=command,
            duration_seconds=0.01,
            return_code=2 if len(calls) == 2 else 0,
            log_file=str(log_file),
            started_at="2026-08-23T00:00:00+00:00",
            finished_at="2026-08-23T00:00:01+00:00",
            declared_outputs=declared_outputs,
            environment={"MPLBACKEND": environment["MPLBACKEND"]},
        )

    monkeypatch.setattr(run_pre_release_checks, "_run_stage", fake_stage)
    result = run_pre_release_checks.main(("--artifact-root", str(tmp_path)))

    report = json.loads((tmp_path / "pre-release-report.json").read_text(encoding="utf-8"))
    assert result == 2
    assert len(calls) == 2
    assert report["passed"] is False
    assert report["release_qualified"] is False
    assert report["finished_at"] is not None
    assert [stage["name"] for stage in report["stages"][:2]] == calls
    assert report["stages"][0]["status"] == "passed"
    assert report["stages"][1]["status"] == "failed"
    assert report["stages"][0]["started_at"].endswith("+00:00")
    assert report["stages"][0]["declared_outputs"][0] == "logs/metadata.log"
    assert report["stages"][0]["environment"] == {"MPLBACKEND": "Agg"}
    assert all(stage["status"] == "not_run" for stage in report["stages"][2:])


def test_pre_release_stage_timeout_is_fail_closed_and_logged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A hung stage is killed as a tree and retains a bounded diagnostic tail."""

    class HungProcess:
        """Minimal process double that never completes before termination."""

        def wait(self, timeout: int) -> int:
            """Raise the same timeout signal as :class:`subprocess.Popen`."""

            assert timeout == 1
            raise subprocess.TimeoutExpired(("tool", "check"), timeout=timeout)

    process = HungProcess()
    terminated: list[object] = []

    def start_process(
        command: tuple[str, ...],
        environment: dict[str, str],
        log_stream: object,
    ) -> HungProcess:
        """Write a diagnostic and return the controlled hung process."""

        del environment
        assert command == ("tool", "check")
        log_stream.write("line before timeout\n")
        return process

    monkeypatch.setattr(run_pre_release_checks, "_start_stage_process", start_process)
    monkeypatch.setattr(
        run_pre_release_checks,
        "_terminate_process_tree",
        terminated.append,
    )
    result = run_pre_release_checks._run_stage(
        "Hung stage",
        ("tool", "check"),
        {},
        timeout_seconds=1,
        log_file=tmp_path / "logs" / "hung.log",
    )

    assert result.status == "timed_out"
    assert result.return_code == 124
    assert result.timeout_seconds == 1
    assert result.log_file == str(tmp_path / "logs" / "hung.log")
    assert result.log_tail == ("line before timeout",)
    assert terminated == [process]
    assert (tmp_path / "logs" / "hung.log").is_file()


def test_release_evidence_requires_primary_outputs_and_every_required_log(tmp_path: Path) -> None:
    """Required evidence must be complete and changed after the run baseline."""

    log_file = tmp_path / "logs" / "tests-coverage.log"
    stage = run_pre_release_checks._StageResult(
        name="Complete tests and branch coverage",
        command=("tool",),
        duration_seconds=0.1,
        return_code=0,
        stage_id="tests-coverage",
        status="passed",
        log_file=str(log_file),
        declared_outputs=(
            "logs/tests-coverage.log",
            "coverage.xml",
            "test-results.xml",
        ),
    )
    baseline = run_pre_release_checks._evidence_snapshot(tmp_path, (stage,))
    paths = (
        tmp_path / "coverage.xml",
        tmp_path / "test-results.xml",
        log_file,
    )
    assert not run_pre_release_checks._required_evidence_is_complete(
        tmp_path,
        (stage,),
        baseline,
    )
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")
    assert run_pre_release_checks._required_evidence_is_complete(
        tmp_path,
        (stage,),
        baseline,
    )
    stale_baseline = run_pre_release_checks._evidence_snapshot(tmp_path, (stage,))
    assert not run_pre_release_checks._required_evidence_is_complete(
        tmp_path,
        (stage,),
        stale_baseline,
    )
    for path in paths:
        path.write_text(f"fresh {path.name}", encoding="utf-8")
    assert run_pre_release_checks._required_evidence_is_complete(
        tmp_path,
        (stage,),
        stale_baseline,
    )
    retained = run_pre_release_checks._retained_evidence_inventory(tmp_path, (stage,))
    assert {item["file"] for item in retained} == {
        "coverage.xml",
        "logs/tests-coverage.log",
        "test-results.xml",
    }


def test_pre_release_report_cannot_qualify_when_every_stage_is_skipped(
    tmp_path: Path,
) -> None:
    """An all-skipped diagnostic records every omission and never passes release."""

    stage_names = [stage.name for stage in run_pre_release_checks._stage_commands(tmp_path)]
    arguments: list[str] = ["--artifact-root", str(tmp_path)]
    for name in stage_names:
        arguments.extend(("--skip-stage", name))

    result = run_pre_release_checks.main(arguments)

    report = json.loads((tmp_path / "pre-release-report.json").read_text(encoding="utf-8"))
    assert result == 0
    assert report["mode"] == run_pre_release_checks.DIAGNOSTIC_MODE
    assert report["passed"] is False
    assert report["release_qualified"] is False
    assert report["diagnostic_succeeded"] is False
    assert len(report["stages"]) == len(stage_names)
    assert all(stage["required"] is True for stage in report["stages"])
    assert all(stage["status"] == "skipped" for stage in report["stages"])
    sbom_file = tmp_path / report["evidence"]["sbom"]["file"]
    provenance_file = tmp_path / report["evidence"]["provenance"]["file"]
    sbom = json.loads(sbom_file.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
    assert sbom["bomFormat"] == "CycloneDX"
    assert any(component["name"] == "numpy" for component in sbom["components"])
    assert provenance["predicateType"] == "https://slsa.dev/provenance/v1"
    assert report["environment"]["uv_lock_sha256"]


def test_release_qualification_rejects_missing_stage_or_artifact_evidence() -> None:
    """A caller cannot manufacture qualification from only a passed subset."""

    partial_stage = run_pre_release_checks._StageResult(
        name="Release metadata consistency",
        command=("python",),
        duration_seconds=0.1,
        return_code=0,
        stage_id="metadata",
        status="passed",
    )
    artifacts = [
        {"file": "designopt-1.0-py3-none-any.whl", "sha256": "a", "size": 1},
        {"file": "designopt-1.0.tar.gz", "sha256": "b", "size": 1},
        {"file": "designopt_xray-1.0-py3-none-any.whl", "sha256": "c", "size": 1},
        {"file": "designopt_xray-1.0.tar.gz", "sha256": "d", "size": 1},
    ]

    complete_stages = [
        run_pre_release_checks._StageResult(
            name=stage_id,
            command=("python",),
            duration_seconds=0.1,
            return_code=0,
            stage_id=stage_id,
            status="passed",
        )
        for stage_id in run_pre_release_checks.REQUIRED_STAGE_IDS
    ]

    assert not run_pre_release_checks._is_release_qualified(
        run_pre_release_checks.RELEASE_QUALIFICATION_MODE,
        [partial_stage],
        artifacts,
    )
    assert not run_pre_release_checks._is_release_qualified(
        run_pre_release_checks.RELEASE_QUALIFICATION_MODE,
        complete_stages,
        artifacts[:-1],
    )
    assert not run_pre_release_checks._is_release_qualified(
        run_pre_release_checks.DIAGNOSTIC_MODE,
        complete_stages,
        artifacts,
    )
    assert run_pre_release_checks._is_release_qualified(
        run_pre_release_checks.RELEASE_QUALIFICATION_MODE,
        complete_stages,
        artifacts,
    )


def test_invalid_stage_selection_overwrites_stale_qualification(tmp_path: Path) -> None:
    """A malformed rerun cannot leave an earlier qualified report in place."""

    report_file = tmp_path / "pre-release-report.json"
    report_file.write_text('{"passed": true}\n', encoding="utf-8")

    result = run_pre_release_checks.main(
        ("--artifact-root", str(tmp_path), "--skip-stage", "not-a-stage")
    )

    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert result == 2
    assert report["passed"] is False
    assert report["release_qualified"] is False
    assert all(stage["status"] == "not_run" for stage in report["stages"])
