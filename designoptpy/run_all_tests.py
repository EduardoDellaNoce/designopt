# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run selected DesignOptPy behavior tests.

The runner starts pytest in a separate process (a subprocess) with private temporary folders.
The root
``conftest.py`` loads the shared strict-skip policy and selects the noninteractive Agg
plotting backend. The ``tests/conftest.py`` of each component that makes pyplot figures closes
the figures that each test creates. The test output streams while the tests run.

With ``--fail-on-skips`` (strict execution), a skipped test or a selected test without a
call-phase outcome fails the run. Collection discovers tests; a call-phase outcome shows
that a test body ran. Strict runs also remove ambient pytest options and import
redirectors. Diagnostic runs keep ambient pytest options and do not establish strict
qualification.

The run records the duration of each test file in ``--timing-file`` and prints the slowest
files. Strict runs also write a JUnit report, an Extensible Markup Language (XML) file of
test outcomes. By default both files go to a new ``.artifacts/YYYY-MM-DD-HH-MM-SS_tests``
folder, so each run keeps its own evidence. The runner prints report paths before the tests.
Folder discovery skips generated RESULTS, reports, and artifacts folders in any letter case.
Optional coverage reports measure the
exercised source without a pass or fail threshold. ``--sample-profile`` samples the Python
stack of the test process and writes where the time goes (see ``tooling.sampling_profile``).
While it samples, the requested interpreter switch interval is 0.1 ms instead of 5 ms.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from tooling.process_tree import owned_process
from tooling.qualification import dated_artifact_root, qualification_environment

PYTHON_ROOT = Path(__file__).resolve().parent


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local test and coverage selection.

    No inputs.

    Returns
    -------
    argparse.ArgumentParser
        Argument parser for the runner's documented options. Construction does not parse
        arguments or start subprocesses.
    """

    parser = argparse.ArgumentParser(
        description="Run the strict DesignOptPy workspace tests locally.",
    )
    parser.add_argument(
        "test_paths",
        nargs="*",
        help="Optional designoptpy-relative test files or directories.",
    )
    parser.add_argument(
        "--junit-file",
        type=Path,
        help=(
            "Write JUnit XML to this path (default for strict runs: junit.xml in a new "
            ".artifacts/YYYY-MM-DD-HH-MM-SS_tests folder)."
        ),
    )
    parser.add_argument(
        "--timing-file",
        type=Path,
        help=(
            "Write the duration of each test file as JSON (default: test-timing.json in a new "
            ".artifacts/YYYY-MM-DD-HH-MM-SS_tests folder)."
        ),
    )
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Measure line and branch coverage without a pass/fail threshold.",
    )
    parser.add_argument(
        "--coverage-html",
        type=Path,
        help="Write an HTML coverage report to this directory.",
    )
    parser.add_argument(
        "--coverage-xml",
        type=Path,
        help="Write a Cobertura coverage report to this path.",
    )
    parser.add_argument(
        "--sample-profile",
        type=Path,
        help=(
            "Sample the Python stack of the test process and write the profile as JSON to "
            "this path (see tooling.sampling_profile)."
        ),
    )
    parser.add_argument(
        "--markers",
        help=(
            "Explicit marker expression, such as 'slow', for a dedicated lane. It replaces "
            "the default deselection of slow tests."
        ),
    )
    parser.add_argument(
        "--fail-on-skips",
        action="store_true",
        help="Fail on skips or missing execution outcomes for selected tests.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=1800,
        help="Operational deadline for the selected test suite (default: 1800 seconds).",
    )
    return parser


def _prepare_parent(path: Path) -> Path:
    """Create the output parent directory and return the absolute output path.

    Parameters
    ----------
    path : Path
        Desired output-file path. Missing parents are created recursively.

    Returns
    -------
    Path
        Resolved absolute output-file path. The file itself is not created.
    """

    absolute = path.resolve()
    absolute.parent.mkdir(parents=True, exist_ok=True)
    return absolute


def _select_outputs(options: argparse.Namespace, strict: bool) -> None:
    """Fill in the default timing and JUnit paths of this run in ``options``.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed options. ``timing_file`` becomes an absolute path; for a strict run without
        ``--junit-file``, ``junit_file`` is also set.
    strict : bool
        Whether the run is strict. Strict runs always write a JUnit report.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    FileExistsError
        If the new default run folder already exists, because another run of this lane
        started within the same second.

    Notes
    -----
    A default path lies in a new ``.artifacts/YYYY-MM-DD-HH-MM-SS_tests`` folder, created
    with ``exist_ok=False`` so that two runs never share one folder. The folder is created
    only when a default path is used, so explicit paths leave the workspace unchanged.
    """
    if options.timing_file is None or (strict and options.junit_file is None):
        folder = dated_artifact_root("tests")
        folder.mkdir(parents=True, exist_ok=False)
        if options.timing_file is None:
            options.timing_file = folder / "test-timing.json"
        if strict and options.junit_file is None:
            options.junit_file = folder / "junit.xml"
    options.timing_file = options.timing_file.resolve()


def _coverage_requested(options: argparse.Namespace) -> bool:
    """Return whether any parsed option requests coverage measurement or reporting.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed coverage, coverage_html, and coverage_xml runner options.

    Returns
    -------
    bool
        True when measurement or either optional coverage report was requested.
    """

    return bool(
        options.coverage or options.coverage_html is not None or options.coverage_xml is not None
    )


def _pytest_environment(options: argparse.Namespace, base_temp: Path) -> dict[str, str]:
    """Return child-process settings with private plotting caches and temporary files.

    Strict runs remove ambient selectors and import redirectors through the shared sanitizer.
    Diagnostic runs keep ambient settings for deliberate local selections.
    The root ``conftest.py`` selects the Agg plotting backend, so tests run without a display.
    Coverage data goes beside the first requested report: XML, HTML, JUnit, or timing.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed runner options after _select_outputs resolves the timing and default report
        paths.
    base_temp : Path
        Private temporary directory for this run's files and caches.

    Returns
    -------
    dict[str, str]
        Complete child environment, with private caches and optional coverage-data location.
        Strict runs remove ambient test selectors; diagnostic runs retain them.
    """

    environment: dict[str, str]
    if options.fail_on_skips or os.environ.get("DESIGNOPTPY_QUALIFICATION") == "1":
        environment = qualification_environment(base_temp, environment_root=base_temp)
    else:
        environment = os.environ.copy()
    environment["MPLCONFIGDIR"] = str(base_temp / "matplotlib")
    environment["TMPDIR"] = str(base_temp)
    environment["TEMP"] = str(base_temp)
    environment["TMP"] = str(base_temp)
    if not _coverage_requested(options):
        return environment
    if options.coverage_xml is not None:
        data_root = options.coverage_xml.resolve().parent
    elif options.coverage_html is not None:
        data_root = options.coverage_html.resolve().parent
    elif options.junit_file is not None:
        data_root = options.junit_file.resolve().parent
    else:
        data_root = options.timing_file.parent
    data_root.mkdir(parents=True, exist_ok=True)
    environment["COVERAGE_FILE"] = str(data_root / ".coverage")
    return environment


def _pytest_command(options: argparse.Namespace, base_temp: Path) -> tuple[str, ...]:
    """Return the pytest command for the parsed runner options.

    The function translates test paths, private caches, the timing report, the sampling
    profile, coverage outputs, and the skip policy into explicit arguments. JUnit is a
    test-report format in Extensible Markup Language (XML). The root ``conftest.py`` registers
    the skip policy, which defines ``--fail-on-skips``. The timing and profile plugins are
    registered here, so they also work in strict runs, which remove ambient pytest options.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed runner options after _select_outputs resolves the timing and default report
        paths.
    base_temp : Path
        Private temporary directory for this run's files and caches.

    Returns
    -------
    tuple[str, ...]
        Executable and pytest argument tokens for the selected tests, plugins, and reports.
        Report parent directories are prepared, but pytest does not start here.
    """

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "tooling.pytest_timing",
        f"--designoptpy-timing-file={options.timing_file}",
        f"--basetemp={base_temp}",
        "-o",
        f"cache_dir={base_temp / 'pytest-cache'}",
    ]
    if options.junit_file is not None:
        command.append(f"--junitxml={_prepare_parent(options.junit_file)}")
    if options.sample_profile is not None:
        command.extend(
            (
                "-p",
                "tooling.sampling_profile",
                f"--designoptpy-sample-profile={_prepare_parent(options.sample_profile)}",
            )
        )
    if options.fail_on_skips:
        command.append("--fail-on-skips")
    if options.markers is not None:
        command.extend(("-o", "addopts=--strict-config --strict-markers", "-m", options.markers))

    if _coverage_requested(options):
        command.extend(("--cov=designoptpy", "--cov-branch", "--cov-report=term-missing"))
        if options.coverage_html is not None:
            coverage_html = options.coverage_html.resolve()
            coverage_html.mkdir(parents=True, exist_ok=True)
            command.append(f"--cov-report=html:{coverage_html}")
        if options.coverage_xml is not None:
            command.append(f"--cov-report=xml:{_prepare_parent(options.coverage_xml)}")

    command.extend(options.test_paths)
    return tuple(command)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected tests and return their status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads :data:`sys.argv`.

    Returns
    -------
    int
        The pytest exit status: zero when every selected test passes. With
        ``--fail-on-skips``, skipped or unexecuted selected tests fail the run.
        124 means the suite deadline expired. 2 means that the new default run folder
        already exists.

    Notes
    -----
    pytest runs in its own process tree (see ``tooling.process_tree``). The tree is killed
    when pytest exits, when the deadline expires, and when the run is cancelled, so no test
    process outlives the run. The deadline bounds the operation; it does not assess
    algorithm speed or numerical quality. Coverage reports do not change test outcomes.
    """

    options = _parser().parse_args(argv)
    if options.timeout_seconds <= 0:
        _parser().error("--timeout-seconds must be positive")
    strict = options.fail_on_skips or os.environ.get("DESIGNOPTPY_QUALIFICATION") == "1"
    try:
        _select_outputs(options, strict)
    except FileExistsError as error:
        print(f"Run folder {error.filename} already exists; start the run again.", flush=True)
        return 2
    print(f"Timing report: {options.timing_file}", flush=True)
    if options.junit_file is not None:
        print(f"JUnit report: {options.junit_file.resolve()}", flush=True)
    with tempfile.TemporaryDirectory(prefix="designoptpy-pytest-") as storage:
        base_temp = Path(storage)
        command = _pytest_command(options, base_temp)
        environment = _pytest_environment(options, base_temp)
        print(
            "Strict behavior checks: selected tests must execute without skips."
            if strict
            else "Diagnostic behavior checks: ambient test options remain active.",
            flush=True,
        )
        try:
            with owned_process(command, cwd=PYTHON_ROOT, env=environment) as process:
                return process.wait(timeout=options.timeout_seconds)
        except subprocess.TimeoutExpired:
            print("Test suite deadline exceeded; its process tree was terminated.", flush=True)
            return 124


if __name__ == "__main__":
    raise SystemExit(main())
