"""Reject incomplete test execution during strict qualification.

Record skips during collection and execution, and retain call-phase test outcomes.
Convert an otherwise successful incomplete run into a failure.
Collection can discover a test without executing its body. Call-phase outcomes establish execution.

Collection discovers test modules and test functions before execution. A pytest plugin
adds behavior through named functions called by pytest.
These hook functions are callbacks: supplied functions invoked when the matching test event occurs.
Selecting registered hooks for each event is dispatch.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import os

import pytest


class QualificationSkips:
    """Record skipped tests and reject qualification runs with incomplete test execution."""

    def __init__(self) -> None:
        self.skipped: list[str] = []
        self.executed: set[str] = set()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Record skips and the identifiers of tests with call-phase outcomes.

        A setup prerequisite can skip a test before its body runs.
        A call-phase report shows body execution; a skip still prevents strict success.
        """
        if report.skipped:
            self.skipped.append(report.nodeid)
        if report.when == "call":
            self.executed.add(report.nodeid)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        """Record modules skipped during test collection, before their tests can run.

        Collection discovers test modules and test functions before executing them.
        """
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Reject success when selected tests were skipped or never executed.

        Preserve an existing execution error so the original failure remains visible.
        Collection-only runs discover tests without producing call-phase outcomes.
        Require those outcomes for each selected test in a strict behavior run.
        """
        if self.skipped:
            if session.exitstatus in {pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED}:
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
            print("Qualification prerequisites unavailable (skipped): " + ", ".join(self.skipped))
        missing = {item.nodeid for item in session.items} - self.executed
        if session.exitstatus == pytest.ExitCode.OK and (missing or not self.executed):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
            print(
                "Qualification execution incomplete: "
                + (", ".join(sorted(missing)) if missing else "no test execution outcomes")
            )


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the command-line option that requires complete selected-test execution."""
    parser.addoption(
        "--fail-on-skips",
        action="store_true",
        help="Fail on skips or missing execution outcomes for selected tests.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Enable the skip policy for explicit strict runs or qualification environments.

    Use one plugin so both entry paths apply the same completeness rule.

    A pytest plugin adds test-run behavior through functions called by pytest. This
    plugin enforces complete test execution.
    """
    if config.getoption("--fail-on-skips") or os.environ.get("DESIGNOPT_QUALIFICATION") == "1":
        config.pluginmanager.register(QualificationSkips())
