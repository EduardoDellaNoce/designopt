# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Record the duration of each test file and print the slowest files.

``run_all_tests.py`` loads this pytest plugin with ``--designoptpy-timing-file PATH``.
Without that option, the plugin records nothing. At the end of the session, the plugin
writes the file totals to ``PATH`` as JSON (JavaScript Object Notation), slowest file
first, and prints the slowest files in the terminal summary.

pytest measures the setup, call, and teardown phases of each test. The plugin adds the
three durations to the total of the test file. Setup and teardown include fixtures, so a
fixture that several tests share is charged to the test whose setup or teardown runs it. A
subtest also reports its duration, but the call report of its test already contains that
time, so the plugin skips subtest reports. A file total is a sum of report durations, so
it excludes collection, process startup, and time between tests. The totals describe cost;
they set no pass or fail limit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import pytest

# Number of files in the terminal summary.
SLOWEST_FILES_SHOWN = 10


class _Report(Protocol):
    """Name the two fields of a pytest test report that the plugin reads."""

    nodeid: str
    duration: float


class FileTiming:
    """Sum the phase durations per test file and write them when the session finishes.

    Parameters
    ----------
    output : pathlib.Path
        Destination of the JSON report. Its parent folder is created at session end.

    Attributes
    ----------
    seconds : dict of str to float
        Summed phase durations per test file path, in seconds.
    tests : dict of str to set of str
        Node identifiers of the tests seen per test file path.
    """

    def __init__(self, output: Path) -> None:
        """Store the report destination and start with empty totals."""
        self.output = output
        self.seconds: dict[str, float] = {}
        self.tests: dict[str, set[str]] = {}

    def pytest_runtest_logreport(self, report: _Report) -> None:
        """Add the duration of one phase report to the total of its test file.

        Parameters
        ----------
        report : _Report
            Report of one test phase, with its node identifier and duration in seconds. A subtest
            report is ignored.
        """
        if isinstance(report, pytest.SubtestReport):
            return
        file = report.nodeid.split("::", 1)[0]
        self.seconds[file] = self.seconds.get(file, 0.0) + report.duration
        self.tests.setdefault(file, set()).add(report.nodeid)

    def rows(self) -> list[dict[str, str | float | int]]:
        """Return one record per test file, slowest first.

        Returns
        -------
        list of dict
            Records with ``file``, ``seconds`` (summed phase durations), and ``tests`` (the
            number of distinct node identifiers, so the three phases of a test count once).
        """

        def descending_seconds(item: tuple[str, float]) -> float:
            """Return the negative total, so that an ascending sort puts the slowest file first."""
            return -item[1]

        return [
            {"file": file, "seconds": seconds, "tests": len(self.tests[file])}
            for file, seconds in sorted(self.seconds.items(), key=descending_seconds)
        ]

    def pytest_sessionfinish(self) -> None:
        """Write the timing report. A write failure prints a message and keeps the test result."""
        try:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(
                json.dumps({"files": self.rows()}, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as error:
            print(f"Test file timing was not saved: {error}")

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        """Print the slowest files and the report path after the test results.

        Parameters
        ----------
        terminalreporter : pytest.TerminalReporter
            Terminal writer of the session.
        """
        terminalreporter.section("slowest test files")
        for row in self.rows()[:SLOWEST_FILES_SHOWN]:
            terminalreporter.write_line(f"{row['seconds']:9.2f} s  {row['file']}")
        terminalreporter.write_line(f"Timing report: {self.output}")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the ``--designoptpy-timing-file`` option.

    Parameters
    ----------
    parser : pytest.Parser
        Parser of the pytest command line.
    """
    parser.addoption(
        "--designoptpy-timing-file", type=Path, help="Write the duration of each test file as JSON."
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register :class:`FileTiming` when ``--designoptpy-timing-file`` is given.

    Parameters
    ----------
    config : pytest.Config
        Active pytest configuration.
    """
    output = config.getoption("--designoptpy-timing-file")
    if output is not None and not hasattr(config, "workerinput"):
        config.pluginmanager.register(FileTiming(output))
