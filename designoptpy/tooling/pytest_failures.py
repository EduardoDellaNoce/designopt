# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Record the node identifiers of the failed tests, so that a run can repeat only them.

``run_all_tests.py`` loads this pytest plugin with ``--designoptpy-failures-file PATH``.
Without that option, the plugin records nothing. At the end of the session, the plugin
writes one node identifier per line to ``PATH``: each test with a failed setup, call, or
teardown phase, and each test file that failed to collect, in the order of the failures.
Under the strict policy of ``tooling.pytest_policy``, a skip fails the run, so the plugin also
records each skipped test and each skipped test file.
Each identifier starts with an absolute file path, so it selects the same test from any
working folder. An empty file means that nothing failed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import pytest


class _Report(Protocol):
    """Name the two fields of a pytest report that the plugin reads."""

    nodeid: str
    failed: bool
    skipped: bool


class FailedTests:
    """Collect the node identifiers of failed tests and write them when the session finishes.

    Parameters
    ----------
    output : pathlib.Path
        Destination of the list. Its parent folder must exist.
    root : pathlib.Path
        Root folder of the session; pytest node identifiers are relative to it.
    strict : bool
        True records skips too, because they fail a strict run.

    Attributes
    ----------
    node_ids : dict of str to None
        Failed (and, if ``strict``, skipped) node identifiers with absolute file paths, in the
        order of the first failure.
        A dictionary keeps the order and drops repeated phases of one test.
    """

    def __init__(self, output: Path, root: Path, strict: bool) -> None:
        """Store the destination, the session root, and the policy, and start with no failure."""
        self.output = output
        self.root = root
        self.strict = strict
        self.node_ids: dict[str, None] = {}

    def _record(self, report: _Report) -> None:
        """Record the node identifier of a report that fails the run."""
        if (report.failed or (self.strict and report.skipped)) and report.nodeid:
            file, separator, rest = report.nodeid.partition("::")
            self.node_ids[f"{self.root / file}{separator}{rest}"] = None

    def pytest_runtest_logreport(self, report: _Report) -> None:
        """Record a test whose setup, call, or teardown failed. A subtest report is ignored."""
        if not isinstance(report, pytest.SubtestReport):
            self._record(report)

    def pytest_collectreport(self, report: _Report) -> None:
        """Record a test file or folder that failed to collect, or a strict-run skip of one."""
        self._record(report)

    def pytest_sessionfinish(self) -> None:
        """Write the list. A write failure prints a message and keeps the test result."""
        try:
            self.output.write_text("".join(f"{node}\n" for node in self.node_ids), "utf-8")
        except OSError as error:
            print(f"The list of failed tests was not saved: {error}")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the ``--designoptpy-failures-file`` option.

    Parameters
    ----------
    parser : pytest.Parser
        Parser of the pytest command line.
    """
    parser.addoption(
        "--designoptpy-failures-file",
        type=Path,
        help="Write the node identifiers of the failed tests, one per line.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register :class:`FailedTests` when ``--designoptpy-failures-file`` is given.

    Parameters
    ----------
    config : pytest.Config
        Active pytest configuration.
    """
    output = config.getoption("--designoptpy-failures-file")
    if output is not None and not hasattr(config, "workerinput"):
        # The same rule as the strict policy in ``tooling.pytest_policy``.
        strict = bool(config.getoption("--fail-on-skips", default=False)) or (
            os.environ.get("DESIGNOPTPY_QUALIFICATION") == "1"
        )
        config.pluginmanager.register(FailedTests(output, config.rootpath, strict))
