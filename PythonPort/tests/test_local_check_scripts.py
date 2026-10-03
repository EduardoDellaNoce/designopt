"""Check local test runners and qualification evidence with controlled processes and files.

Supply stage outcomes and archive contents to test failure propagation, freshness, and
containment.

pytest.mark.parametrize runs a test once for each specified input case.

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
from tooling.distributions import RELEASE_DISTRIBUTIONS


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
    (root / "pyproject.toml").write_text(
        '[tool.hatch.build.targets.sdist]\ninclude=["/src/designopt", "/tests"]\n',
        encoding="utf-8",
    )
    return root


def test_exact_recursive_wheel_policy_rejects_nested_tampering(tmp_path: Path) -> None:
    """Verify that wheel (a built Python installation archive) validation compares every
    package and distribution-metadata member exactly."""

    workspace = _artifact_policy_workspace(tmp_path / "workspace")
    wheel = tmp_path / "designopt-1.0-py3-none-any.whl"
    expected = noxfile.expected_wheel_package_members(workspace, "designopt")
    dist_info = "designopt-1.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        for member in sorted(expected):
            archive.writestr(member, (workspace / "src" / member).read_bytes())
        for member in sorted(noxfile.WHEEL_DIST_INFO_ALLOWLISTS["designopt"]):
            archive.writestr(f"{dist_info}/{member}", b"metadata")
    noxfile.validate_artifact_contents(wheel, workspace)

    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("designopt/nested/untracked.py", b"unexpected")
    with pytest.raises(ValueError, match=r"unexpected=.*untracked"):
        noxfile.validate_artifact_contents(wheel, workspace)


def test_exact_recursive_sdist_policy_rejects_missing_source(tmp_path: Path) -> None:
    """Verify that source-distribution validation rejects an archive missing even one nested
    clean-source file."""

    workspace = _artifact_policy_workspace(tmp_path / "workspace")
    sdist = tmp_path / "designopt-1.0.tar.gz"
    expected = noxfile.expected_sdist_members(workspace, "designopt")
    missing = "src/designopt/nested/module.py"
    with tarfile.open(sdist, "w:gz") as archive:
        for member in sorted(expected - {missing}):
            content = b"source"
            info = tarfile.TarInfo(f"designopt-1.0/{member}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    with pytest.raises(ValueError, match=r"missing=.*nested/module.py"):
        noxfile.validate_artifact_contents(sdist, workspace)


def test_pre_release_lock_check_binds_and_sanitizes_the_active_environment(
    tmp_path: Path,
) -> None:
    """Verify that ambient Python and uv redirectors cannot move the authoritative lock check."""

    attacker = tmp_path / "attacker"
    environment = run_pre_release_checks.qualification_environment(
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
    assert not Path(environment["UV_CACHE_DIR"]).is_relative_to(tmp_path / "evidence")


@pytest.mark.parametrize("return_code", [0, 3])
def test_run_all_tests_isolates_storage_and_propagates_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    return_code: int,
) -> None:
    """Verify that child tests receive isolated writable state and propagate their failure."""

    observed: dict[str, Any] = {}

    def fake_run(
        command: Sequence[str],
        *,
        cwd: Path,
        check: bool,
        env: dict[str, str],
    ) -> SimpleNamespace:
        """Capture the subprocess (a separate process started by this program) interface rules
        without executing pytest."""

        del command, cwd, check
        observed.update(env=env)
        return SimpleNamespace(returncode=return_code)

    monkeypatch.setattr("run_all_tests.subprocess.run", fake_run)
    monkeypatch.setattr(run_all_tests, "module_coverage_errors", lambda _path: [])
    result = run_all_tests.main(
        (
            "packages/designopt-core/tests",
            "--junit-file",
            str(tmp_path / "junit.xml"),
            "--coverage",
            "--coverage-html",
            str(tmp_path / "html"),
            "--coverage-xml",
            str(tmp_path / "coverage.xml"),
        )
    )

    assert result == return_code
    assert observed["env"]["COVERAGE_FILE"] == str(tmp_path / ".coverage")
    assert observed["env"]["MPLBACKEND"] == "Agg"
    assert observed["env"]["TMPDIR"] == observed["env"]["TEMP"]
    assert observed["env"]["TEMP"] == observed["env"]["TMP"]


def test_performance_summary_fails_closed_without_valid_correctness_evidence() -> None:
    """Verify that a missing output checksum (a value calculated from content for integrity
    comparisons) prevents an otherwise cheap probe qualifying."""

    def case(label: str, work_units: int) -> dict[str, object]:
        """Create one synthetic measured case with an invalid checksum (a value calculated from
        content for integrity comparisons)."""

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

    summary = run_performance_checks.summarize_probe(
        "polynomial-enumeration",
        (case("small", 10), case("large", 20)),
    )

    assert summary["correctness_evidence"]["passed"] is False
    assert summary["qualification_passed"] is False


def test_performance_wall_ceiling_changes_main_qualification(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that an over-budget probe writes failed evidence and makes the runner nonzero."""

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

    failed = run_performance_checks.summarize_probe(
        "polynomial-enumeration",
        (case("small", 0.01, 10), case("large", 6.0, 20)),
    )
    monkeypatch.setattr(run_performance_checks, "_probes", lambda: [failed])

    assert run_performance_checks.main(("--output-dir", str(tmp_path))) == 1
    report = json.loads((tmp_path / "performance.json").read_text(encoding="utf-8"))
    assert report["probes"][0]["wall_time_passed"] is False
    assert report["qualification_passed"] is False


def test_risk_module_coverage_ratchets_fail_on_missing_or_low_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that configured risk modules cannot disappear or regress when aggregate coverage
    is
    high.
    """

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

    errors = run_all_tests.module_coverage_errors(report)
    assert any("src/designopt/core/validation.py" in error for error in errors)
    assert any("missing.py" in error for error in errors)


@pytest.mark.parametrize("return_code", [0, 5])
def test_local_quality_checks_propagate_test_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    return_code: int,
) -> None:
    """Verify that the convenience runner preserves success and nonzero test outcomes."""
    monkeypatch.setattr(run_local_quality_checks, "run_tests", lambda _arguments: return_code)
    assert run_local_quality_checks.main((str(tmp_path),)) == return_code


def test_pre_release_gate_stops_at_failure_and_saves_a_partial_report(
    tmp_path: Path,
) -> None:
    """Verify that a failed local stage remains diagnosable and prevents later execution."""
    failed = False

    def fail_stage(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
        declared_outputs: tuple[str, ...],
    ) -> run_pre_release_checks.StageResult:
        """Fail the stage and reject any execution after that failure."""
        nonlocal failed
        if failed:
            pytest.fail("Execution continued after a failed prerequisite")
        failed = True
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text("controlled failure diagnostic\n", encoding="utf-8")
        return run_pre_release_checks.StageResult(
            name=name,
            command=command,
            duration_seconds=0.0,
            return_code=2,
            log_file=str(log_file),
            declared_outputs=declared_outputs,
        )

    result = run_pre_release_checks.main(
        ("--artifact-root", str(tmp_path)), stage_executor=fail_stage
    )
    report = json.loads((tmp_path / "pre-release-report.json").read_text(encoding="utf-8"))
    assert result == 2
    assert report["passed"] is False
    assert report["release_qualified"] is False
    assert report["finished_at"] is not None
    assert any(stage["status"] == "failed" for stage in report["stages"])
    assert all(stage["status"] in {"failed", "not_run"} for stage in report["stages"])
    failure = next(stage for stage in report["stages"] if stage["status"] == "failed")
    assert "controlled failure diagnostic" in (tmp_path / failure["log_file"]).read_text(
        encoding="utf-8"
    )


def test_pre_release_stage_timeout_is_fail_closed_and_logged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that a timed-out stage and its child processes are terminated and retains a
    bounded
    diagnostic tail.
    """

    class HungProcess:
        """Controlled process object that never completes before termination."""

        terminated = False

        def wait(self, timeout: int) -> int:
            """Raise the same timeout signal as :class:`subprocess.Popen`."""

            raise subprocess.TimeoutExpired(("tool", "check"), timeout=timeout)

    process = HungProcess()

    def start_process(
        command: tuple[str, ...],
        environment: dict[str, str],
        log_stream: object,
    ) -> HungProcess:
        """Write a diagnostic and return the controlled hung process."""

        del command, environment
        log_stream.write("line before timeout\n")
        return process

    class ProcessOwner:
        """Injected scope retains a controlled timeout without real workers."""

        start = staticmethod(start_process)

        def finish(self, target: object) -> bool:
            """Report no surviving worker after ordinary completion."""
            return False

        def terminate(self, target: HungProcess) -> None:
            """Make the externally controlled worker observe cancellation."""
            target.terminated = True

    result = run_pre_release_checks.run_stage(
        "Hung stage",
        ("tool", "check"),
        {},
        timeout_seconds=1,
        log_file=tmp_path / "logs" / "hung.log",
        process_owner=ProcessOwner(),
    )

    assert result.status == "timed_out"
    assert result.return_code == 124
    assert result.timeout_seconds == 1
    assert result.log_file == str(tmp_path / "logs" / "hung.log")
    assert result.log_tail == ("line before timeout",)
    assert process.terminated
    assert "line before timeout" in Path(result.log_file).read_text(encoding="utf-8")


def test_release_evidence_requires_primary_outputs_and_every_required_log(tmp_path: Path) -> None:
    """Verify that required evidence must be complete and changed after the run baseline (the
    saved state before the current run)."""

    log_file = tmp_path / "logs" / "tests-coverage.log"
    stage = run_pre_release_checks.StageResult(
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
    baseline = run_pre_release_checks.evidence_snapshot(tmp_path, (stage,))
    paths = (
        tmp_path / "coverage.xml",
        tmp_path / "test-results.xml",
        log_file,
    )
    assert not run_pre_release_checks.required_evidence_is_complete(
        tmp_path,
        (stage,),
        baseline,
    )
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")
    assert run_pre_release_checks.required_evidence_is_complete(
        tmp_path,
        (stage,),
        baseline,
    )
    stale_baseline = run_pre_release_checks.evidence_snapshot(tmp_path, (stage,))
    assert not run_pre_release_checks.required_evidence_is_complete(
        tmp_path,
        (stage,),
        stale_baseline,
    )
    for path in paths:
        path.write_text(f"fresh {path.name}", encoding="utf-8")
    assert run_pre_release_checks.required_evidence_is_complete(
        tmp_path,
        (stage,),
        stale_baseline,
    )
    retained = run_pre_release_checks.retained_evidence_inventory(tmp_path, (stage,))
    assert {item["file"] for item in retained} == {
        "coverage.xml",
        "logs/tests-coverage.log",
        "test-results.xml",
    }


def test_pre_release_report_cannot_qualify_when_every_stage_is_skipped(
    tmp_path: Path,
) -> None:
    """Verify that an all-skipped diagnostic records every omission and never passes release."""

    stage_names = [stage.name for stage in run_pre_release_checks.stage_commands(tmp_path)]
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
    assert {stage["name"] for stage in report["stages"]} >= set(stage_names)
    assert all(stage["status"] == "skipped" for stage in report["stages"])
    sbom_file = tmp_path / report["evidence"]["sbom"]["file"]
    provenance_file = tmp_path / report["evidence"]["provenance"]["file"]
    sbom = json.loads(sbom_file.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["components"]
    assert all(component.get("name") for component in sbom["components"])
    assert provenance["predicateType"] == "https://slsa.dev/provenance/v1"
    assert report["environment"]["uv_lock_sha256"]


def test_release_qualification_rejects_missing_stage_or_artifact_evidence() -> None:
    """Verify that a caller cannot manufacture qualification from only a passed subset."""

    partial_stage = run_pre_release_checks.StageResult(
        name="Release metadata consistency",
        command=("python",),
        duration_seconds=0.1,
        return_code=0,
        stage_id="metadata",
        status="passed",
    )
    artifacts = [
        {"file": item.name.replace("-", "_") + suffix, "sha256": "a", "size": 1}
        for item in RELEASE_DISTRIBUTIONS
        for suffix in ("-1.0-py3-none-any.whl", "-1.0.tar.gz")
    ]

    complete_stages = [
        run_pre_release_checks.StageResult(
            name=definition.name,
            command=definition.command,
            duration_seconds=0.1,
            return_code=0,
            stage_id=definition.stage_id,
            status="passed",
        )
        for definition in run_pre_release_checks.stage_commands(Path("controlled-evidence"))
    ]

    assert not run_pre_release_checks.is_release_qualified(
        run_pre_release_checks.RELEASE_QUALIFICATION_MODE,
        [partial_stage],
        artifacts,
    )
    assert not run_pre_release_checks.is_release_qualified(
        run_pre_release_checks.RELEASE_QUALIFICATION_MODE,
        complete_stages,
        artifacts[:-1],
    )
    assert not run_pre_release_checks.is_release_qualified(
        run_pre_release_checks.DIAGNOSTIC_MODE,
        complete_stages,
        artifacts,
    )
    assert run_pre_release_checks.is_release_qualified(
        run_pre_release_checks.RELEASE_QUALIFICATION_MODE,
        complete_stages,
        artifacts,
    )


def test_invalid_stage_selection_overwrites_stale_qualification(tmp_path: Path) -> None:
    """Verify that a malformed rerun cannot leave an earlier qualified report in place."""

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


def test_evidence_globs_require_every_existing_match_to_be_fresh(tmp_path: Path) -> None:
    """Verify that fresh logs and one fresh archive cannot conceal a stale sibling archive."""
    log = tmp_path / "logs" / "artifacts.log"
    stage = run_pre_release_checks.StageResult(
        name="Artifacts",
        command=("controlled",),
        duration_seconds=0.0,
        return_code=0,
        stage_id="artifacts",
        log_file=str(log),
        declared_outputs=("logs/artifacts.log", "distributions/*.whl", "distributions/*.tar.gz"),
    )
    log.parent.mkdir()
    distributions = tmp_path / "distributions"
    distributions.mkdir()
    stale = distributions / "designopt-1.0.tar.gz"
    stale.write_bytes(b"old source archive")
    baseline = run_pre_release_checks.evidence_snapshot(tmp_path, (stage,))
    log.write_text("completed", encoding="utf-8")
    wheel = distributions / "designopt-1.0-py3-none-any.whl"
    wheel.write_bytes(b"new wheel")
    assert not run_pre_release_checks.required_evidence_is_complete(tmp_path, (stage,), baseline)
    stale.write_bytes(b"new source archive")
    assert run_pre_release_checks.required_evidence_is_complete(tmp_path, (stage,), baseline)
    wheel.unlink()
    assert not run_pre_release_checks.required_evidence_is_complete(tmp_path, (stage,), baseline)


def test_evidence_inventory_excludes_paths_outside_the_report_root(tmp_path: Path) -> None:
    """Verify that an existing external log cannot become contained qualification evidence."""
    root = tmp_path / "report"
    root.mkdir()
    external = tmp_path / "outside.log"
    external.write_text("external evidence", encoding="utf-8")
    stage = run_pre_release_checks.StageResult(
        name="Metadata",
        command=("controlled",),
        duration_seconds=0.0,
        return_code=0,
        stage_id="metadata",
        log_file=str(external),
        declared_outputs=("logs/metadata.log",),
    )
    assert not run_pre_release_checks.required_evidence_is_complete(root, (stage,), {})
    assert not run_pre_release_checks.retained_evidence_inventory(root, (stage,))


def test_evidence_inventory_reports_captured_contents_once(tmp_path: Path) -> None:
    """Check that overlapping output declarations retain one record with the file's actual
    bytes."""
    import hashlib

    log = tmp_path / "metadata.log"
    log.write_bytes(b"completed metadata")
    stage = run_pre_release_checks.StageResult(
        name="Metadata",
        command=("controlled",),
        duration_seconds=0.0,
        return_code=0,
        log_file=str(log),
        declared_outputs=("metadata.log", "*.log"),
    )
    records = run_pre_release_checks.retained_evidence_inventory(tmp_path, (stage,))
    assert records == [
        {
            "file": "metadata.log",
            "size": 18,
            "sha256": hashlib.sha256(b"completed metadata").hexdigest(),
        }
    ]


def test_evidence_root_brackets_are_literal_path_characters(tmp_path: Path) -> None:
    """Verify that a legal directory name cannot turn an absolute log path into a glob (a
    file-path pattern using wildcards)."""
    root = tmp_path / "review[local]"
    log = root / "logs" / "metadata.log"
    log.parent.mkdir(parents=True)
    log.write_text("complete", encoding="utf-8")
    stage = run_pre_release_checks.StageResult(
        name="Metadata",
        command=("controlled",),
        duration_seconds=0.0,
        return_code=0,
        stage_id="metadata",
        log_file=str(log),
        declared_outputs=("logs/metadata.log",),
    )
    assert run_pre_release_checks.required_evidence_is_complete(root, (stage,), {})
