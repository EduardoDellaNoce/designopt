"""Check runner timing with controlled reports, processes, and monotonic clocks.

Use literal phase durations and test intervals to examine accounting and outcome
aggregation. No test executes a qualification pipeline or requires a timing limit.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import run_all_tests
from tooling.pytest_timing import CollectionTiming, PhaseTiming, PytestTiming
from tooling.pytest_timing import TestSpan as ObservedSpan
from tooling.pytest_timing import summarize_pytest_timing as summarize_session
from tooling.timing import TimingRecorder


def test_file_wall_spans_differ_from_cumulative_fixture_inclusive_phases() -> None:
    """Aggregate interleaved file intervals without adding wall spans to phase totals."""

    summary = summarize_session(
        [
            PhaseTiming("a.py::first", "setup", 2.0, "passed"),
            PhaseTiming("a.py::first", "call", 3.0, "passed"),
            PhaseTiming("a.py::first", "teardown", 1.0, "passed"),
            PhaseTiming("b.py::only", "setup", 0.5, "passed"),
            PhaseTiming("b.py::only", "call", 5.0, "passed"),
            PhaseTiming("b.py::only", "teardown", 0.5, "passed"),
            PhaseTiming("a.py::second", "setup", 1.0, "passed"),
            PhaseTiming("a.py::second", "call", 4.0, "passed"),
            PhaseTiming("a.py::second", "teardown", 1.0, "passed"),
        ],
        [
            ObservedSpan("a.py::first", 10.0, 17.0),
            ObservedSpan("b.py::only", 17.0, 24.0),
            ObservedSpan("a.py::second", 25.0, 31.0),
        ],
        [CollectionTiming("a.py", 1.5, "passed"), CollectionTiming("a.py::Class", 0.5, "passed")],
        collection_seconds=4.0,
        session_seconds=30.0,
        collected_tests=3,
        exit_code=0,
    )

    files = {row["file"]: row for row in summary["files"]}
    assert files["a.py"]["phase_seconds"] == pytest.approx(12.0, abs=1e-6)
    assert files["a.py"]["wall_span_seconds"] == pytest.approx(21.0, abs=1e-6)
    assert files["a.py"]["collection_seconds"] == pytest.approx(2.0, abs=1e-6)
    assert files["b.py"]["phase_seconds"] == pytest.approx(6.0, abs=1e-6)
    assert files["b.py"]["wall_span_seconds"] == pytest.approx(7.0, abs=1e-6)
    assert summary["reported_phase_seconds"] == pytest.approx(18.0, abs=1e-6)
    assert summary["setup_seconds"] == pytest.approx(3.5, abs=1e-6)
    assert summary["teardown_seconds"] == pytest.approx(2.5, abs=1e-6)
    assert summary["unattributed_session_seconds"] == pytest.approx(8.0, abs=1e-6)


def test_setup_failures_skips_and_collection_errors_retain_outcome_details() -> None:
    """Preserve failed prerequisites and unavailable spans when test calls never run."""

    summary = summarize_session(
        [
            PhaseTiming("a.py::blocked", "setup", 2.0, "failed", "dependency unavailable"),
            PhaseTiming("a.py::blocked", "teardown", 1.0, "passed"),
            PhaseTiming("a.py::skipped", "setup", 0.5, "skipped", "optional input missing"),
            PhaseTiming("a.py::skipped", "teardown", 0.25, "passed"),
        ],
        [],
        [CollectionTiming("broken.py", 0.5, "failed", "import failed")],
        collection_seconds=None,
        session_seconds=None,
        collected_tests=None,
        exit_code=1,
    )

    tests = {row["nodeid"]: row for row in summary["tests"]}
    files = {row["file"]: row for row in summary["files"]}
    assert tests["a.py::blocked"]["outcome"] == "failed"
    assert tests["a.py::skipped"]["outcome"] == "skipped"
    assert any("dependency" in detail for detail in tests["a.py::blocked"]["details"])
    assert tests["a.py::blocked"]["wall_seconds"] is None
    assert files["broken.py"]["wall_span_seconds"] is None
    assert files["broken.py"]["collection_seconds"] == pytest.approx(0.5, abs=1e-6)
    assert summary["outcome_counts"].get("failed") == 1
    assert summary["outcome_counts"].get("skipped") == 1
    assert summary["unattributed_session_seconds"] is None


def test_repeated_overhead_and_exception_time_remain_in_runner_accounting() -> None:
    """Accumulate repeated phases and retain cleanup duration after a controlled error."""

    current = [10.0]
    recorder = TimingRecorder(clock=lambda: current[0])
    current[0] = 11.0
    with recorder.measure("preparation"):
        current[0] = 13.0
    current[0] = 14.0
    with recorder.measure("preparation"):
        current[0] = 17.0
    current[0] = 18.0
    with pytest.raises(ValueError, match="cleanup"), recorder.measure("cleanup"):
        current[0] = 20.0
        raise ValueError("cleanup failed")
    recorder.record("tests", 10.0, category="stage", status="failed")
    current[0] = 35.0
    summary = recorder.summary()

    rows = {row["name"]: row for row in summary["entries"]}
    assert summary["total_seconds"] == pytest.approx(25.0, abs=1e-6)
    assert summary["stage_seconds"] == pytest.approx(10.0, abs=1e-6)
    assert summary["overhead_seconds"] == pytest.approx(15.0, abs=1e-6)
    assert summary["measured_overhead_seconds"] == pytest.approx(7.0, abs=1e-6)
    assert summary["unmeasured_seconds"] == pytest.approx(8.0, abs=1e-6)
    assert rows["preparation"]["seconds"] == pytest.approx(5.0, abs=1e-6)
    assert rows["cleanup"]["status"] == "failed"
    assert rows["tests"]["percentage"] == pytest.approx(40.0, abs=1e-6)


def test_plugin_uses_observed_spans_without_replacing_report_duration(tmp_path: Path) -> None:
    """Retain different report and wall durations from controlled pytest events."""

    current = [10.0]
    output = tmp_path / "session.json"
    plugin = PytestTiming(output, clock=lambda: current[0])
    plugin.pytest_sessionstart()
    current[0] = 12.0
    plugin.pytest_runtest_logstart("a.py::only")
    plugin.pytest_runtest_logreport(
        pytest.TestReport(
            "a.py::only",
            ("a.py", 1, "only"),
            {},
            "passed",
            None,
            "call",
            duration=2.5,
        )
    )
    current[0] = 16.0
    plugin.pytest_runtest_logfinish("a.py::only")
    current[0] = 20.0
    plugin.pytest_sessionfinish(
        cast(pytest.Session, SimpleNamespace(testscollected=1, exitstatus=0))
    )
    summary = json.loads(output.read_text(encoding="utf-8"))

    assert summary["session_seconds"] == pytest.approx(10.0, abs=1e-6)
    assert summary["reported_phase_seconds"] == pytest.approx(2.5, abs=1e-6)
    assert summary["tests"][0]["wall_seconds"] == pytest.approx(4.0, abs=1e-6)
    assert summary["collection_seconds"] is None


def test_two_subtest_reports_do_not_add_to_the_enclosing_call_duration(tmp_path: Path) -> None:
    """Exclude nested durations and retain a nested failure in its enclosing item."""

    output = tmp_path / "subtests.json"
    plugin = PytestTiming(output, clock=lambda: 10.0)
    plugin.pytest_sessionstart()
    for outcome, duration, label in [("passed", 0.5, "first"), ("failed", 1.0, "second")]:
        plugin.pytest_runtest_logreport(
            pytest.TestReport(
                "a.py::only",
                ("a.py", 1, "only"),
                {},
                outcome,
                "nested failure" if outcome == "failed" else None,
                "call",
                duration=duration,
                context=SimpleNamespace(msg=label, kwargs={"case": label}),
            )
        )
    plugin.pytest_runtest_logreport(
        pytest.TestReport(
            "a.py::only", ("a.py", 1, "only"), {}, "passed", None, "call", duration=2.5
        )
    )
    plugin.pytest_sessionfinish(
        cast(pytest.Session, SimpleNamespace(testscollected=1, exitstatus=1))
    )
    summary = json.loads(output.read_text(encoding="utf-8"))

    assert summary["reported_phase_seconds"] == pytest.approx(2.5, abs=1e-6)
    assert summary["files"][0]["call_seconds"] == pytest.approx(2.5, abs=1e-6)
    assert summary["outcome_counts"].get("failed") == 1
    assert summary["subtest_outcome_counts"].get("passed") == 1
    assert summary["subtest_outcome_counts"].get("failed") == 1
    assert any("nested" in detail for detail in summary["tests"][0]["details"])


@pytest.mark.parametrize("return_code", [0, 3])
def test_parent_report_preserves_process_status_and_child_overhead(
    tmp_path: Path, return_code: int
) -> None:
    """Keep child timing and separate process overhead for passed and failed processes."""

    current = [0.0]
    output = tmp_path / "runner.json"

    def run_process(
        command: Sequence[str], *, cwd: Path, check: bool, env: dict[str, str]
    ) -> subprocess.CompletedProcess[bytes]:
        """Supply one child report and advance only the controlled process clock."""

        del cwd, check, env
        child_path = Path(
            next(
                value.split("=", 1)[1]
                for value in command
                if value.startswith("--designopt-timing")
            )
        )
        child = summarize_session(
            [PhaseTiming("a.py::only", "call", 2.0, "passed")],
            [ObservedSpan("a.py::only", 1.0, 3.0)],
            [CollectionTiming("a.py", 1.0, "passed")],
            collection_seconds=1.0,
            session_seconds=4.0,
            collected_tests=1,
            exit_code=return_code,
        )
        child_path.write_text(json.dumps(child), encoding="utf-8")
        current[0] = 8.0
        return subprocess.CompletedProcess(command, return_code)

    result = run_all_tests.main(
        ["--timing-file", str(output)], process_runner=run_process, clock=lambda: current[0]
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert result == return_code
    assert report["return_code"] == return_code
    assert report["runner"]["stage_seconds"] == pytest.approx(8.0, abs=1e-6)
    rows = {row["name"]: row for row in report["runner"]["entries"]}
    assert rows["Pytest process"]["status"] == ("passed" if return_code == 0 else "failed")
    assert report["child_process_overhead_seconds"] == pytest.approx(4.0, abs=1e-6)
    assert report["pytest"]["reported_phase_seconds"] == pytest.approx(2.0, abs=1e-6)


def test_failed_process_start_retains_parent_timing_and_missing_child_details(
    tmp_path: Path,
) -> None:
    """Preserve an execution exception while writing available parent measurements."""

    current = [0.0]
    output = tmp_path / "runner.json"

    def unavailable_process(
        command: Sequence[str], *, cwd: Path, check: bool, env: dict[str, str]
    ) -> subprocess.CompletedProcess[bytes]:
        """Advance the controlled clock and report a process startup error."""

        del command, cwd, check, env
        current[0] = 9.0
        raise OSError("startup unavailable")

    with pytest.raises(OSError, match="startup"):
        run_all_tests.main(
            ["--timing-file", str(output)],
            process_runner=unavailable_process,
            clock=lambda: current[0],
        )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["pytest"] is None
    assert report["child_process_overhead_seconds"] is None
    assert report["runner"]["stage_seconds"] == pytest.approx(9.0, abs=1e-6)
    rows = {row["name"]: row for row in report["runner"]["entries"]}
    assert rows["Pytest process"]["status"] == "failed"
    assert report["process_error"].startswith("OSError")
