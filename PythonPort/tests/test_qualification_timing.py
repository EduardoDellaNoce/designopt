"""Check qualification timing reports with controlled stage outcomes and clock samples.

Caller-supplied executors replace external checkers. Literal durations test aggregation
without timing limits or full qualification pipelines.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import run_local_quality_checks
from tests.release_evidence_support import controlled_workspace
from tooling import qualification
from tooling.timing import TimingRecorder


def test_static_quality_timing_combines_checker_durations_and_retains_failure(
    tmp_path: Path,
) -> None:
    """Aggregate controlled static checker durations and preserve a failed checker result.

    The second checker fails. Its status remains fatal while the timing summary stays descriptive.
    """

    outcomes = iter(((1.25, 0), (2.5, 8)))

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
        declared_outputs: tuple[str, ...] = (),
    ) -> qualification.StageResult:
        """Return literal static checker costs without running external commands."""
        duration, return_code = next(outcomes)
        return qualification.StageResult(
            name=name,
            command=command,
            duration_seconds=duration,
            return_code=return_code,
            log_file=str(log_file),
            declared_outputs=declared_outputs,
        )

    assert run_local_quality_checks.main((str(tmp_path),), stage_executor=execute) == 8
    report = json.loads((tmp_path / "local-quality-report.json").read_text(encoding="utf-8"))
    timing = json.loads((tmp_path / report["timing_report_file"]).read_text(encoding="utf-8"))
    assert timing["stage_seconds"] == pytest.approx(3.75)
    assert any(row["status"] == "failed" for row in timing["entries"])
    assert report["passed"] is False
    assert any(stage["status"] == "failed" for stage in report["stages"])


def test_quality_timing_retains_failure_when_executor_raises(tmp_path: Path) -> None:
    """Retain failure status and timing output without replacing the executor exception."""

    def interrupted(*_arguments: object, **_options: object) -> qualification.StageResult:
        """Raise a controlled infrastructure error before returning a stage outcome."""

        raise RuntimeError("controlled-checker-failure")

    with pytest.raises(RuntimeError, match="controlled-checker-failure"):
        run_local_quality_checks.main((str(tmp_path),), stage_executor=interrupted)
    report = json.loads((tmp_path / "local-quality-report.json").read_text(encoding="utf-8"))
    timing = json.loads((tmp_path / report["timing_report_file"]).read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["terminal_failure"]["type"] == "RuntimeError"
    assert any(
        row["category"] == "stage" and row["status"] == "failed" for row in timing["entries"]
    )


def test_quality_cleanup_failure_invalidates_successful_checkers(tmp_path: Path) -> None:
    """Record cleanup failure after every checker passes and preserve the original exception.

    A completed stage list cannot establish success when the runner's owned storage cleanup fails.
    """

    @contextmanager
    def storage() -> Iterator[Path]:
        """Supply isolated storage and fail its final cleanup without external processes."""

        yield tmp_path / "execution"
        raise RuntimeError("controlled-cleanup-failure")

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
        declared_outputs: tuple[str, ...] = (),
    ) -> qualification.StageResult:
        """Return a successful checker outcome without running an external command."""

        return qualification.StageResult(name, command, 0.0, 0)

    with pytest.raises(RuntimeError, match="controlled-cleanup-failure"):
        run_local_quality_checks.main(
            (str(tmp_path),), stage_executor=execute, execution_storage=storage()
        )
    report = json.loads((tmp_path / "local-quality-report.json").read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["terminal_failure"]["type"] == "RuntimeError"
    assert report["stages"] and all(stage["status"] == "passed" for stage in report["stages"])


def test_pre_release_timing_preserves_failed_and_pending_stage_statuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retain measured failure and pending stages while returning the original failure status."""

    source = controlled_workspace(tmp_path / "source-inputs")
    monkeypatch.setattr(qualification, "PYTHON_ROOT", source)

    def fail_stage(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
        declared_outputs: tuple[str, ...] = (),
    ) -> qualification.StageResult:
        """Write a controlled failed result without running package or dependency commands."""

        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text("controlled checker failure\n", encoding="utf-8")
        return qualification.StageResult(
            name=name,
            command=command,
            duration_seconds=4.25,
            return_code=6,
            log_file=str(log_file),
            declared_outputs=declared_outputs,
        )

    assert qualification.main(("--artifact-root", str(tmp_path)), stage_executor=fail_stage) == 6
    report = json.loads((tmp_path / "pre-release-report.json").read_text(encoding="utf-8"))
    timing = json.loads((tmp_path / report["timing_report_file"]).read_text(encoding="utf-8"))
    assert report["package_checks_passed"] is False
    assert timing["stage_seconds"] == pytest.approx(4.25)
    assert {"failed", "not_run"}.issubset(row["status"] for row in timing["entries"])


@pytest.mark.parametrize("runner", ("quality", "pre-release"))
def test_descriptive_timing_write_failure_preserves_checker_exit(
    tmp_path: Path, runner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return the failed checker status when descriptive timing output cannot be written.

    A directory blocks the timing destination. Required checker reports still retain the failure.
    """

    timing_name = "local-quality-timing.json" if runner == "quality" else "pre-release-timing.json"
    (tmp_path / timing_name).mkdir()
    source = controlled_workspace(tmp_path / "source-inputs")
    monkeypatch.setattr(qualification, "PYTHON_ROOT", source)

    def fail_stage(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
        declared_outputs: tuple[str, ...] = (),
    ) -> qualification.StageResult:
        """Retain a controlled checker failure while avoiding external commands."""

        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text("controlled checker failure\n", encoding="utf-8")
        return qualification.StageResult(
            name=name,
            command=command,
            duration_seconds=0.0,
            return_code=7,
            log_file=str(log_file),
            declared_outputs=declared_outputs,
        )

    if runner == "quality":
        return_code = run_local_quality_checks.main((str(tmp_path),), stage_executor=fail_stage)
        report_name = "local-quality-report.json"
    else:
        return_code = qualification.main(
            ("--artifact-root", str(tmp_path)), stage_executor=fail_stage
        )
        report_name = "pre-release-report.json"
    report = json.loads((tmp_path / report_name).read_text(encoding="utf-8"))
    assert return_code == 7
    assert report["passed"] is False


def test_optional_overhead_measurement_uses_supplied_clock() -> None:
    """Measure an optional phase from controlled clock samples without a speed requirement."""

    current_time = 12.0
    timing = TimingRecorder(clock=lambda: current_time)
    with qualification._timing_measure(timing, "Controlled overhead"):
        current_time = 15.0
    summary = timing.summary(total_seconds=10.0)
    assert summary["measured_overhead_seconds"] == pytest.approx(3.0)
    assert summary["unmeasured_seconds"] == pytest.approx(7.0)


def test_optional_overhead_measurement_preserves_exception_without_recorder() -> None:
    """Run the same operation without a recorder and preserve its observable exception."""

    with (
        pytest.raises(ValueError, match="controlled-overhead-failure"),
        qualification._timing_measure(None, "Unmeasured overhead"),
    ):
        raise ValueError("controlled-overhead-failure")


def test_pending_stages_do_not_add_execution_time() -> None:
    """Retain pending stage labels while their unexecuted work contributes no stage duration."""

    timing = TimingRecorder(clock=lambda: 0.0)
    timing.record("Completed checker", 2.5)
    stages = (
        qualification.StageResult("Completed checker", (), 2.5, 0),
        qualification.StageResult("Pending checker", (), 0.0, None, status="not_run"),
    )
    qualification._record_unrun_stages(timing, stages)
    summary = timing.summary(total_seconds=10.0)
    assert summary["stage_seconds"] == pytest.approx(2.5)
    assert summary["overhead_seconds"] == pytest.approx(7.5)
    assert any(row["status"] == "not_run" for row in summary["entries"])
