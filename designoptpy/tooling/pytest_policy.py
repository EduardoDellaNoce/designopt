# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fail a strict test run that skipped a test or did not run every selected test.

A pytest plugin adds behavior to pytest through hook functions, which pytest calls at each
test event. This plugin records each skip, both in collection, when pytest finds the test
modules and functions, and in execution. It also records each test that reached the call
phase, in which the test body runs. Collection alone runs no test body, so only a
call-phase report shows that a test ran.

The strict policy is on with ``--fail-on-skips``, or when the environment variable
``DESIGNOPTPY_QUALIFICATION`` is ``1``. One plugin serves both, so a direct strict run and a
qualification run apply the same rule.
"""

from __future__ import annotations

import os

import pytest


class QualificationSkips:
    """Record skips and call-phase reports, and fail an incomplete run at session end.

    Attributes
    ----------
    skipped : list of str
        Node identifiers of skipped tests and collectors, in report order.
    executed : set of str
        Node identifiers of the tests with a call-phase report.
    """

    def __init__(self) -> None:
        """Start with no skip and no executed test."""
        self.skipped: list[str] = []
        self.executed: set[str] = set()
        self._selected: set[str] = set()

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, ids: list[str]) -> None:
        """Record the selected tests on the controller, which has no local collection."""
        self._selected.update(ids)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Record a skip in any phase, and the test of each call-phase report.

        A setup step, such as a missing prerequisite, can skip a test before its body runs.

        Parameters
        ----------
        report : pytest.TestReport
            Setup, call, or teardown report of one test.
        """
        if report.skipped:
            self.skipped.append(report.nodeid)
        if report.when == "call":
            self.executed.add(report.nodeid)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        """Record a module or other collector that collection skipped.

        Parameters
        ----------
        report : pytest.CollectReport
            Collection report of one collector.
        """
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Change a successful exit status to ``TESTS_FAILED`` for an incomplete run.

        A skip changes the status ``OK`` or ``NO_TESTS_COLLECTED``. A selected test without a
        call-phase report, or a run without any call-phase report, such as ``--collect-only``,
        changes the status ``OK``. Another status, such as a test failure, is kept, so that the
        original failure stays visible. The method prints the skipped and the missing node
        identifiers.

        Parameters
        ----------
        session : pytest.Session
            Finished session. Its ``exitstatus`` can change.
        """
        if self.skipped:
            if session.exitstatus in {pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED}:
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
            print("Qualification prerequisites unavailable (skipped): " + ", ".join(self.skipped))
        self._selected.update(item.nodeid for item in session.items)
        missing = self._selected - self.executed
        if session.exitstatus == pytest.ExitCode.OK and (missing or not self.executed):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
            print(
                "Qualification execution incomplete: "
                + (", ".join(sorted(missing)) if missing else "no test execution outcomes")
            )


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the ``--fail-on-skips`` option.

    Parameters
    ----------
    parser : pytest.Parser
        Parser of the pytest command line.
    """
    parser.addoption(
        "--fail-on-skips",
        action="store_true",
        help="Fail on skips or missing execution outcomes for selected tests.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register :class:`QualificationSkips` when the strict policy is on (see the module docstring).

    Parameters
    ----------
    config : pytest.Config
        Active pytest configuration.
    """
    # Each worker collects all tests but runs only its share. The controller sees all reports.
    if hasattr(config, "workerinput"):
        return
    if config.getoption("--fail-on-skips") or os.environ.get("DESIGNOPTPY_QUALIFICATION") == "1":
        config.pluginmanager.register(QualificationSkips())
