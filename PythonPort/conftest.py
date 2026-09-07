"""Shared pytest fixtures for the DesignOpt workspace test suite.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import pytest


class _QualificationSkips:
    """Reject incomplete qualification while preserving ordinary developer skips."""

    def __init__(self) -> None:
        self.skipped: list[str] = []

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Retain the identities of tests whose prerequisites were unavailable."""
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        """Include collection-time skips in the completeness decision."""
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Fail qualification when a required capability has not been exercised."""
        if self.skipped:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
            print("Qualification prerequisites unavailable (skipped): " + ", ".join(self.skipped))


def pytest_configure(config: pytest.Config) -> None:
    """Install the strict completeness policy only in qualification subprocesses."""
    if os.environ.get("DESIGNOPT_QUALIFICATION") == "1":
        config.pluginmanager.register(_QualificationSkips())


@pytest.fixture
def seeded_rng() -> Callable[[int], np.random.Generator]:
    """Return a factory producing a fresh, seeded NumPy ``Generator``.

    Returns
    -------
    callable
        Function mapping an integer seed to a new ``numpy.random.Generator``,
        letting a test request several independently seeded generators without
        repeating ``numpy.random.default_rng`` boilerplate.
    """

    return np.random.default_rng
