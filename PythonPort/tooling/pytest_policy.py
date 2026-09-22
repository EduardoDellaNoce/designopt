"""Apply one explicit skip-completeness policy to local pytest invocations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import os

import pytest


class QualificationSkips:
    """Record collection/runtime skips and reject incomplete qualification."""

    def __init__(self) -> None:
        self.skipped: list[str] = []

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Retain skipped tests, including unavailable setup prerequisites."""
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        """Retain modules skipped before any test could run."""
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Fail incomplete runs without hiding an existing execution error."""
        if self.skipped:
            if session.exitstatus in {pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED}:
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
            print("Qualification prerequisites unavailable (skipped): " + ", ".join(self.skipped))


def pytest_addoption(parser: pytest.Parser) -> None:
    """Expose strict skip handling for runner and direct pytest callers."""
    parser.addoption(
        "--fail-on-skips", action="store_true", help="Fail on runtime or collection skips."
    )


def pytest_configure(config: pytest.Config) -> None:
    """Use the same policy for explicit strict runs and qualification lanes."""
    if config.getoption("--fail-on-skips") or os.environ.get("DESIGNOPT_QUALIFICATION") == "1":
        config.pluginmanager.register(QualificationSkips())
