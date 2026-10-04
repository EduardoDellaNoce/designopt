"""Record pytest collection and execution timing without changing test outcomes.

Each test report supplies setup, call, or teardown duration. Monotonic start and
finish samples provide observed test and file wall spans. Setup and teardown
include fixtures and hooks. Shared fixtures are charged to the requesting test,
so the file totals describe observed execution rather than exclusive ownership.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import pytest


@dataclass(frozen=True)
class PhaseTiming:
    """Describe one pytest setup, call, or teardown report and its outcome."""

    nodeid: str
    phase: str
    seconds: float
    outcome: str
    detail: str | None = None


@dataclass(frozen=True)
class TestSpan:
    """Describe one observed test interval measured by a monotonic clock."""

    nodeid: str
    started: float
    finished: float


@dataclass(frozen=True)
class CollectionTiming:
    """Describe one file or class collection interval and its outcome.

    Collection discovers tests before execution. Directory and session collector
    spans overlap their children, so they are excluded from file attribution.
    """

    nodeid: str
    seconds: float
    outcome: str
    detail: str | None = None


@dataclass(frozen=True)
class SubtestOutcome:
    """Retain a nested subtest outcome whose duration belongs to its parent call."""

    nodeid: str
    outcome: str
    context: str
    detail: str | None = None


class TestTimingRow(TypedDict):
    """Describe one test's cumulative phases, observed wall time, and outcome."""

    nodeid: str
    file: str
    setup_seconds: float
    call_seconds: float
    teardown_seconds: float
    phase_seconds: float
    wall_seconds: float | None
    outcome: str
    details: list[str]


class FileTimingRow(TypedDict):
    """Describe file phase totals and the span from its first to last test."""

    file: str
    test_count: int
    setup_seconds: float
    call_seconds: float
    teardown_seconds: float
    phase_seconds: float
    wall_span_seconds: float | None
    collection_seconds: float | None
    outcomes: dict[str, int]


class PytestTimingSummary(TypedDict):
    """Describe one pytest session with independent timing views.

    Phase totals are cumulative report durations. File spans can contain gaps or
    other files when execution interleaves. Collection, session, and process wall
    times have different boundaries and must not be added to those views.
    """

    session_seconds: float | None
    collection_seconds: float | None
    reported_phase_seconds: float
    setup_seconds: float
    call_seconds: float
    teardown_seconds: float
    unattributed_session_seconds: float | None
    collected_tests: int | None
    exit_code: int | None
    outcome_counts: dict[str, int]
    tests: list[TestTimingRow]
    files: list[FileTimingRow]
    collection_reports: list[dict[str, str | float | None]]
    subtest_outcome_counts: dict[str, int]
    subtest_reports: list[dict[str, str | None]]
    notes: list[str]


def summarize_pytest_timing(
    phases: Sequence[PhaseTiming],
    spans: Sequence[TestSpan],
    collection: Sequence[CollectionTiming],
    *,
    collection_seconds: float | None,
    session_seconds: float | None,
    collected_tests: int | None,
    exit_code: int | None,
    subtests: Sequence[SubtestOutcome] = (),
) -> PytestTimingSummary:
    """Aggregate controlled reports into per-test and per-file timing views.

    Parameters
    ----------
    phases : sequence of PhaseTiming
        Test report durations and outcomes from executed pytest phases.
    spans : sequence of TestSpan
        Observed test intervals from one monotonic clock.
    collection : sequence of CollectionTiming
        Nonoverlapping module and class collection durations and outcomes.
    collection_seconds, session_seconds : float or None
        Independently measured wall intervals. None means unavailable.
    collected_tests, exit_code : int or None
        Selected test count and final session status. None means unavailable.
    subtests : sequence of SubtestOutcome, optional
        Nested outcomes without durations. The enclosing call already measures
        their execution time.

    Returns
    -------
    PytestTimingSummary
        Sorted test and file timings, outcome details, and accounting notes.

    Notes
    -----
    A failed setup or teardown makes the test outcome failed. Otherwise a skipped
    or expected-failure phase takes precedence over a passed phase. Shared fixture
    costs remain in the setup and teardown reports supplied by pytest.
    """

    test_rows: dict[str, TestTimingRow] = {}
    span_rows: dict[str, TestSpan] = {span.nodeid: span for span in spans}
    precedence = {"passed": 0, "xpassed": 1, "xfailed": 2, "skipped": 3, "failed": 4}
    for phase in phases:
        row = test_rows.setdefault(
            phase.nodeid,
            {
                "nodeid": phase.nodeid,
                "file": phase.nodeid.split("::", 1)[0],
                "setup_seconds": 0.0,
                "call_seconds": 0.0,
                "teardown_seconds": 0.0,
                "phase_seconds": 0.0,
                "wall_seconds": None,
                "outcome": "passed",
                "details": [],
            },
        )
        if phase.phase == "setup":
            row["setup_seconds"] += phase.seconds
        elif phase.phase == "call":
            row["call_seconds"] += phase.seconds
        elif phase.phase == "teardown":
            row["teardown_seconds"] += phase.seconds
        row["phase_seconds"] += phase.seconds
        if precedence.get(phase.outcome, 0) > precedence.get(row["outcome"], 0):
            row["outcome"] = phase.outcome
        if phase.detail is not None:
            row["details"].append(f"{phase.phase}: {phase.detail}")
    for subtest in subtests:
        parent = test_rows.get(subtest.nodeid)
        if parent is not None:
            if subtest.outcome == "failed":
                parent["outcome"] = "failed"
            if subtest.detail is not None:
                parent["details"].append(f"subtest {subtest.context}: {subtest.detail}")

    file_rows: dict[str, FileTimingRow] = {}
    file_spans: dict[str, list[TestSpan]] = {}
    for row in test_rows.values():
        if row["nodeid"] in span_rows:
            span = span_rows[row["nodeid"]]
            row["wall_seconds"] = max(0.0, span.finished - span.started)
            file_spans.setdefault(row["file"], []).append(span)
        file_row = file_rows.setdefault(
            row["file"],
            {
                "file": row["file"],
                "test_count": 0,
                "setup_seconds": 0.0,
                "call_seconds": 0.0,
                "teardown_seconds": 0.0,
                "phase_seconds": 0.0,
                "wall_span_seconds": None,
                "collection_seconds": None,
                "outcomes": {},
            },
        )
        file_row["test_count"] += 1
        file_row["setup_seconds"] += row["setup_seconds"]
        file_row["call_seconds"] += row["call_seconds"]
        file_row["teardown_seconds"] += row["teardown_seconds"]
        file_row["phase_seconds"] += row["phase_seconds"]
        outcome = row["outcome"]
        file_row["outcomes"][outcome] = file_row["outcomes"].get(outcome, 0) + 1
    for file, intervals in file_spans.items():
        file_rows[file]["wall_span_seconds"] = max(span.finished for span in intervals) - min(
            span.started for span in intervals
        )
    for record in collection:
        file = record.nodeid.split("::", 1)[0]
        if file not in file_rows:
            file_rows[file] = {
                "file": file,
                "test_count": 0,
                "setup_seconds": 0.0,
                "call_seconds": 0.0,
                "teardown_seconds": 0.0,
                "phase_seconds": 0.0,
                "wall_span_seconds": None,
                "collection_seconds": None,
                "outcomes": {},
            }
        previous = file_rows[file]["collection_seconds"]
        file_rows[file]["collection_seconds"] = (previous or 0.0) + record.seconds
    setup = sum(row["setup_seconds"] for row in test_rows.values())
    calls = sum(row["call_seconds"] for row in test_rows.values())
    teardown = sum(row["teardown_seconds"] for row in test_rows.values())
    phase_total = setup + calls + teardown
    return {
        "session_seconds": session_seconds,
        "collection_seconds": collection_seconds,
        "reported_phase_seconds": phase_total,
        "setup_seconds": setup,
        "call_seconds": calls,
        "teardown_seconds": teardown,
        "unattributed_session_seconds": (
            None
            if session_seconds is None or collection_seconds is None
            else max(0.0, session_seconds - collection_seconds - phase_total)
        ),
        "collected_tests": collected_tests,
        "exit_code": exit_code,
        "outcome_counts": dict(Counter(row["outcome"] for row in test_rows.values())),
        "tests": sorted(test_rows.values(), key=lambda row: row["phase_seconds"], reverse=True),
        "files": sorted(file_rows.values(), key=lambda row: row["phase_seconds"], reverse=True),
        "collection_reports": [asdict(record) for record in collection],
        "subtest_outcome_counts": dict(Counter(record.outcome for record in subtests)),
        "subtest_reports": [asdict(record) for record in subtests],
        "notes": [
            "Phase durations are cumulative pytest report durations, not file wall time.",
            "Setup and teardown include fixtures and hooks; shared costs use the requesting test.",
            "File wall spans can include gaps or other files when tests interleave.",
            "Session wall time ends at the timing session-finish hook.",
            "Nested subtest time belongs to its enclosing call and is not added again.",
        ],
    }


class PytestTiming:
    """Collect reports and write one descriptive timing file at session finish.

    Parameters
    ----------
    output : pathlib.Path
        Destination for the child-session JSON (JavaScript Object Notation) report.
    clock : callable, optional
        Monotonic clock that returns seconds. Supply a controlled clock for tests.

    Notes
    -----
    Timing failures print a diagnostic and preserve pytest's execution status.
    The parent runner can still retain process and cleanup durations.
    """

    def __init__(self, output: Path, clock: Callable[[], float] = time.perf_counter) -> None:
        self.output = output
        self.clock = clock
        self.phases: list[PhaseTiming] = []
        self.spans: list[TestSpan] = []
        self.collection: list[CollectionTiming] = []
        self.subtests: list[SubtestOutcome] = []
        self._started: float | None = None
        self._test_starts: dict[str, float] = {}
        self._collection_seconds: float | None = None

    def pytest_sessionstart(self) -> None:
        """Start the session interval after pytest configuration and plugin startup."""

        self._started = self.clock()

    @pytest.hookimpl(wrapper=True)
    def pytest_collection(self) -> Generator[None, object, object]:
        """Measure collection wall time, including interrupted or failed collection."""

        started = self.clock()
        try:
            return (yield)
        finally:
            self._collection_seconds = self.clock() - started

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(
        self, collector: pytest.Collector
    ) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
        """Record module and class collection without overlapping directory spans."""

        started = self.clock()
        report = yield
        seconds = self.clock() - started
        if isinstance(collector, (pytest.Module, pytest.Class)) or report.failed or report.skipped:
            self.collection.append(
                CollectionTiming(
                    report.nodeid,
                    seconds,
                    report.outcome,
                    report.longreprtext if not report.passed else None,
                )
            )
        return report

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        """Start the observed wall interval before setup for one test."""

        self._test_starts[nodeid] = self.clock()

    def pytest_runtest_logfinish(self, nodeid: str) -> None:
        """Finish the observed wall interval after teardown and report hooks."""

        started = self._test_starts.pop(nodeid, None)
        if started is not None:
            self.spans.append(TestSpan(nodeid, started, self.clock()))

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Record each phase duration, including skip and failure details."""

        outcome: str = report.outcome
        expected_failure = getattr(report, "wasxfail", None)
        if expected_failure is not None:
            outcome = "xfailed" if report.skipped else "xpassed"
        context = getattr(report, "context", None)
        detail = report.longreprtext if not report.passed else expected_failure
        if context is not None and hasattr(context, "msg") and hasattr(context, "kwargs"):
            self.subtests.append(SubtestOutcome(report.nodeid, outcome, str(context), detail))
            return
        self.phases.append(
            PhaseTiming(
                report.nodeid,
                report.when,
                report.duration,
                outcome,
                detail,
            )
        )

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Retain completed and failed session timing after strict skip policy runs."""

        elapsed = None if self._started is None else self.clock() - self._started
        summary = summarize_pytest_timing(
            self.phases,
            self.spans,
            self.collection,
            collection_seconds=self._collection_seconds,
            session_seconds=elapsed,
            collected_tests=session.testscollected,
            exit_code=int(session.exitstatus),
            subtests=self.subtests,
        )
        try:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            print(f"Pytest timing report unavailable: {error}")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the private child-session timing destination used by the test runner."""

    parser.addoption(
        "--designopt-timing-file", type=Path, help="Write descriptive pytest timing JSON."
    )


def pytest_configure(config: pytest.Config) -> None:
    """Enable timing when the runner supplies a child-session report destination."""

    output = config.getoption("--designopt-timing-file")
    if output is not None:
        config.pluginmanager.register(PytestTiming(output))
