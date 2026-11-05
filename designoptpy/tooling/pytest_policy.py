# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Reject incomplete test execution during strict qualification.

The plugin records skips during collection and execution, and retains call-phase test
outcomes. It converts an otherwise successful incomplete run into a failure.
Collection can discover a test without executing its body. Call-phase outcomes establish execution.

Collection discovers test modules and test functions before execution. A pytest plugin
adds behavior through named functions called by pytest.
These hook functions are callbacks: supplied functions invoked when the matching test event occurs.
Selecting registered hooks for each event is dispatch.
"""

from __future__ import annotations

import os

import pytest


class QualificationSkips:
    """Record skipped tests and reject qualification runs with incomplete test execution."""

    def __init__(self) -> None:
        """Initialize empty records for skipped tests and executed test identifiers.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self.skipped: list[str] = []
        self.executed: set[str] = set()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Record skips and the identifiers of tests with call-phase outcomes.

        A setup prerequisite can skip a test before its body runs.
        A call-phase report shows body execution; a skip still prevents strict success.

        Parameters
        ----------
        report : pytest.TestReport
            Pytest setup, call, or teardown outcome for one test.

        Returns
        -------
        None
            No return value.
        """
        if report.skipped:
            self.skipped.append(report.nodeid)
        if report.when == "call":
            self.executed.add(report.nodeid)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        """Record modules skipped during test collection, before their tests can run.

        Collection discovers test modules and test functions before executing them.

        Parameters
        ----------
        report : pytest.CollectReport
            Pytest module or collector outcome. A skip records its node identifier.

        Returns
        -------
        None
            No return value.
        """
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Reject success when selected tests were skipped or never executed.

        The method preserves an existing execution error, so the original failure remains
        visible. Collection-only runs discover tests without producing call-phase outcomes.
        A strict behavior run requires those outcomes for each selected test.

        Parameters
        ----------
        session : pytest.Session
            Finished pytest session. Its exitstatus can change to TESTS_FAILED.

        Returns
        -------
        None
            No return value.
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
    """Register the command-line option that requires complete selected-test execution.

    Parameters
    ----------
    parser : pytest.Parser
        Pytest command-line parser receiving the --fail-on-skips option.

    Returns
    -------
    None
        No return value.
    """
    parser.addoption(
        "--fail-on-skips",
        action="store_true",
        help="Fail on skips or missing execution outcomes for selected tests.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Enable the skip policy for explicit strict runs or qualification environments.

    One plugin lets both entry paths apply the same completeness rule.

    A pytest plugin adds test-run behavior through functions called by pytest. This
    plugin enforces complete test execution.

    Parameters
    ----------
    config : pytest.Config
        Active pytest configuration containing the --fail-on-skips setting and plugin
        manager.

    Returns
    -------
    None
        No return value.
    """
    if config.getoption("--fail-on-skips") or os.environ.get("DESIGNOPTPY_QUALIFICATION") == "1":
        config.pluginmanager.register(QualificationSkips())
