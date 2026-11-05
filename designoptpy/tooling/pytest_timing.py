# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Record the duration of each test file and print the slowest files.

``run_all_tests.py`` loads this pytest plugin and passes ``--designoptpy-timing-file PATH``.
The plugin adds the setup, call, and teardown durations of each test to the total of its
file. At the end of the session it writes the totals to ``PATH`` as JSON (JavaScript Object
Notation), slowest file first. It also prints the ten slowest files in the terminal summary.
Without the option, the plugin records nothing.

pytest measures each phase of a test and reports the duration. Setup and teardown include
fixtures, so a fixture that several tests share is charged to the test whose setup or
teardown runs it. A subtest also reports its duration, but the call report of its test
already contains that time, so the plugin skips subtest reports. A file total is therefore
a sum of report durations. It excludes collection, process startup, and time between tests.
The totals describe cost; they set no pass or fail limit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import pytest

SLOWEST_FILES_SHOWN = 10


class _Report(Protocol):
    """Name the two fields of a pytest test report that the plugin reads."""

    nodeid: str
    duration: float


class FileTiming:
    """Sum report durations per test file and write them when the session finishes.

    Parameters
    ----------
    output : pathlib.Path
        Destination of the JSON timing report. The parent directory is created.
    """

    def __init__(self, output: Path) -> None:
        """Store the timing destination and initialize empty per-file duration and test records.

        Parameters
        ----------
        output : Path
            JSON timing-report destination. Its parent is created when the session finishes.

        Returns
        -------
        None
            No return value.
        """
        self.output = output
        self.seconds: dict[str, float] = {}
        self.tests: dict[str, set[str]] = {}

    def pytest_runtest_logreport(self, report: _Report) -> None:
        """Add one phase duration to the total of the file that contains the test.

        Parameters
        ----------
        report : _Report
            One pytest phase outcome with a node identifier and duration in seconds. Subtest
            reports are ignored.

        Returns
        -------
        None
            No return value.
        """
        if isinstance(report, pytest.SubtestReport):
            return
        file = report.nodeid.split("::", 1)[0]
        self.seconds[file] = self.seconds.get(file, 0.0) + report.duration
        self.tests.setdefault(file, set()).add(report.nodeid)

    def rows(self) -> list[dict[str, str | float | int]]:
        """Return one record per file, slowest first: file, total seconds, and test count.

        No explicit inputs.

        Returns
        -------
        list[dict[str, str | float | int]]
            File records containing file, seconds, and tests, sorted by descending accumulated
            phase duration.
            The test count uses distinct node identifiers, so repeated phase reports do not
            increase it.
        """

        def descending_seconds(item: tuple[str, float]) -> float:
            """Return negative accumulated seconds so ascending sort lists the slowest files first.

            Parameters
            ----------
            item : tuple[str, float]
                Test-file path and accumulated phase duration in seconds.

            Returns
            -------
            float
                negative accumulated seconds so ascending sort lists the slowest files first.
            """
            return -item[1]

        return [
            {"file": file, "seconds": seconds, "tests": len(self.tests[file])}
            for file, seconds in sorted(self.seconds.items(), key=descending_seconds)
        ]

    def pytest_sessionfinish(self) -> None:
        """Write the timing report. A write failure prints a message and keeps the test result.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        try:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(
                json.dumps({"files": self.rows()}, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as error:
            print(f"Test file timing was not saved: {error}")

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        """Print the slowest files after the test results.

        Parameters
        ----------
        terminalreporter : pytest.TerminalReporter
            Pytest terminal writer receiving the slowest-file summary and report path.

        Returns
        -------
        None
            No return value.
        """
        terminalreporter.section("slowest test files")
        for row in self.rows()[:SLOWEST_FILES_SHOWN]:
            terminalreporter.write_line(f"{row['seconds']:9.2f} s  {row['file']}")
        terminalreporter.write_line(f"Timing report: {self.output}")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the option that names the timing report file.

    Parameters
    ----------
    parser : pytest.Parser
        Pytest command-line parser receiving the --designoptpy-timing-file option.

    Returns
    -------
    None
        No return value.
    """
    parser.addoption(
        "--designoptpy-timing-file", type=Path, help="Write the duration of each test file as JSON."
    )


def pytest_configure(config: pytest.Config) -> None:
    """Record file durations when the timing report option is given.

    Parameters
    ----------
    config : pytest.Config
        Active pytest configuration containing the --designoptpy-timing-file setting and
        plugin manager.

    Returns
    -------
    None
        No return value.
    """
    output = config.getoption("--designoptpy-timing-file")
    if output is not None:
        config.pluginmanager.register(FileTiming(output))
