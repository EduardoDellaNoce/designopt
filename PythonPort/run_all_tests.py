"""Run selected DesignOpt Python behavior tests.

Use a private subprocess (a separate process started by this program) environment and
the shared strict-skip policy for local qualification.

Optional coverage reports measure exercised source without a pass/fail threshold.
Strict execution policy rejects skips and selected tests without call-phase outcomes.
Collection discovers tests. Call-phase outcomes show that their bodies were executed.
Diagnostic runs retain ambient pytest options and do not establish strict qualification.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

from tooling.process_scope import ProcessScope
from tooling.pytest_timing import PytestTimingSummary
from tooling.qualification import qualification_environment
from tooling.timing import TimingRecorder, TimingSummary, print_timing_summary

PYTHON_ROOT = Path(__file__).resolve().parent
DEFAULT_TIMING_FILE = PYTHON_ROOT / "artifacts" / "test-timing.json"


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local test and coverage selection."""

    parser = argparse.ArgumentParser(
        description="Run the strict DesignOpt workspace tests locally.",
    )
    parser.add_argument(
        "test_paths",
        nargs="*",
        help="Optional PythonPort-relative test files or directories.",
    )
    parser.add_argument(
        "--junit-file",
        type=Path,
        help="Write JUnit XML to this path.",
    )
    parser.add_argument(
        "--timing-file",
        type=Path,
        default=DEFAULT_TIMING_FILE,
        help="Write descriptive process, collection, file, and test timing JSON.",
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
        "--markers",
        help="Explicit marker expression for a dedicated integration or diagnostic lane.",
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
    """Create the output parent directory and return the absolute output path."""

    absolute = path.resolve()
    absolute.parent.mkdir(parents=True, exist_ok=True)
    return absolute


def _coverage_requested(options: argparse.Namespace) -> bool:
    """Return whether any parsed option requests coverage measurement or reporting."""

    return bool(
        options.coverage or options.coverage_html is not None or options.coverage_xml is not None
    )


def _pytest_environment(options: argparse.Namespace, base_temp: Path) -> dict[str, str]:
    """Return child-process settings with private plotting caches and temporary files.

    Strict runs remove ambient selectors and import redirectors through the shared sanitizer.
    Diagnostic runs keep ambient settings for deliberate local selections.
    A subprocess is a separate process started by this program.
    Configure plotting before imports so tests can run without a display.
    """

    environment: dict[str, str]
    if options.fail_on_skips or os.environ.get("DESIGNOPT_QUALIFICATION") == "1":
        environment = qualification_environment(base_temp, environment_root=base_temp)
    else:
        environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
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
        data_root = base_temp
    data_root.mkdir(parents=True, exist_ok=True)
    environment["COVERAGE_FILE"] = str(data_root / ".coverage")
    return environment


def _junit_file(options: argparse.Namespace, base_temp: Path) -> Path:
    """Return the JUnit XML test-report path.

    If no path is supplied, place the report under the private base temporary directory.

    JUnit is a test-report format. Extensible Markup Language (XML) stores its
    structured test outcomes.
    """

    if options.junit_file is not None:
        return _prepare_parent(options.junit_file)
    return base_temp / "junit.xml"


def _pytest_command(options: argparse.Namespace, base_temp: Path) -> tuple[str, ...]:
    """Return a strict pytest command for the parsed runner options.

    Translate test paths, private caches, coverage outputs, and skip policy into
    explicit
    arguments.
    """

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "tooling.pytest_policy",
        "-p",
        "tooling.pytest_timing",
        f"--designopt-timing-file={base_temp / 'pytest-timing.json'}",
        f"--basetemp={base_temp}",
        "-o",
        f"cache_dir={base_temp / 'pytest-cache'}",
    ]
    if options.junit_file is not None or options.fail_on_skips:
        command.append(f"--junitxml={_junit_file(options, base_temp)}")
    if options.fail_on_skips:
        command.append("--fail-on-skips")
    if options.markers is not None:
        command.extend(("-o", "addopts=--strict-config --strict-markers", "-m", options.markers))

    if _coverage_requested(options):
        command.extend(
            (
                "--cov=designopt",
                "--cov-branch",
                "--cov-report=term-missing",
            )
        )
        if options.coverage_html is not None:
            coverage_html = options.coverage_html.resolve()
            coverage_html.mkdir(parents=True, exist_ok=True)
            command.append(f"--cov-report=html:{coverage_html}")
        if options.coverage_xml is not None:
            command.append(f"--cov-report=xml:{_prepare_parent(options.coverage_xml)}")

    command.extend(options.test_paths)
    return tuple(command)


def _read_pytest_timing(path: Path) -> tuple[PytestTimingSummary | None, str | None]:
    """Read available child timing without changing test qualification status.

    Failed startup or interrupted execution can prevent a child report. Preserve
    that absence instead of treating missing collection and test durations as zero.
    """

    try:
        return cast(PytestTimingSummary, json.loads(path.read_text(encoding="utf-8"))), None
    except (OSError, ValueError) as error:
        return None, str(error)


def _seconds_text(seconds: float | None) -> str:
    """Format an available duration or identify an unavailable measurement."""

    return "unavailable" if seconds is None else f"{seconds:.3f}s"


def _print_pytest_timing(summary: PytestTimingSummary) -> None:
    """Print collection, fixture-inclusive phases, slow files, and slow tests.

    Show cumulative phase duration beside the observed file wall span. The views
    have different boundaries and do not add to the runner wall total.
    """

    print(
        f"  Pytest session: {_seconds_text(summary['session_seconds'])}; "
        f"collection: {_seconds_text(summary['collection_seconds'])}"
    )
    outcomes = ", ".join(f"{name}={count}" for name, count in summary["outcome_counts"].items())
    print(
        f"  Selected tests: {summary['collected_tests']}; reported outcomes: {outcomes or 'none'}"
    )
    subtests = ", ".join(
        f"{name}={count}" for name, count in summary["subtest_outcome_counts"].items()
    )
    if subtests:
        print(f"  Nested subtests: {subtests}; their time is included in enclosing calls")
    print(
        f"  Cumulative phases: {summary['reported_phase_seconds']:.3f}s "
        f"(setup {summary['setup_seconds']:.3f}s, call {summary['call_seconds']:.3f}s, "
        f"teardown {summary['teardown_seconds']:.3f}s)"
    )
    print("  Setup and teardown include fixtures and hooks; shared costs use the requesting test.")
    print("  Slow files: cumulative phase seconds and observed first-to-last test wall spans")
    print(f"  {'Phase':>9} {'Wall span':>12} {'Setup':>9} {'Call':>9} {'Teardown':>9}  File")
    for row in summary["files"][:10]:
        print(
            f"  {row['phase_seconds']:9.3f} {_seconds_text(row['wall_span_seconds']):>12} "
            f"{row['setup_seconds']:9.3f} {row['call_seconds']:9.3f} "
            f"{row['teardown_seconds']:9.3f}  {row['file']}"
        )
    print("  Slow collection files (module and class report durations)")
    collection_files = sorted(
        (row for row in summary["files"] if row["collection_seconds"] is not None),
        key=lambda row: row["collection_seconds"] or 0.0,
        reverse=True,
    )
    for row in collection_files[:5]:
        print(f"  {_seconds_text(row['collection_seconds']):>12}  {row['file']}")
    print("  Slow tests (cumulative setup, call, and teardown report durations)")
    for test in summary["tests"][:10]:
        print(f"  {test['phase_seconds']:9.3f}s  {test['outcome']:8}  {test['nodeid']}")


def _finish_timing(
    output: Path,
    runner: TimingSummary,
    child: PytestTimingSummary | None,
    child_error: str | None,
    return_code: int | None,
    process_error: str | None,
    strict_execution: bool,
) -> None:
    """Persist and display available timing after private storage cleanup.

    Process time includes child startup, session execution, final hooks, and exit.
    The difference from session time is therefore child process overhead. Report
    writing is descriptive and does not replace a test or process failure.
    """

    process_seconds = runner["stage_seconds"]
    child_seconds = None if child is None else child["session_seconds"]
    child_overhead = None if child_seconds is None else max(0.0, process_seconds - child_seconds)
    report = {
        "return_code": return_code,
        "strict_execution": strict_execution,
        "process_error": process_error,
        "runner": runner,
        "pytest": child,
        "child_report_error": child_error,
        "child_process_overhead_seconds": child_overhead,
        "timing_boundary": (
            "Runner entry after imports through cleanup; final report output excluded."
        ),
    }
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        print(f"Timing report unavailable: {error}")
    print_timing_summary(runner, title="Python behavior test timing")
    print(f"  Child startup, final hooks, and exit: {_seconds_text(child_overhead)}")
    if child is None:
        print(f"  Child collection and test timing unavailable: {child_error}")
    else:
        _print_pytest_timing(child)
    print(f"  Timing report: {output}")


def _run_owned_tests(
    command: tuple[str, ...], environment: dict[str, str], timeout_seconds: int
) -> subprocess.CompletedProcess[bytes]:
    """Run the selected suite with bounded ownership of its child processes.

    Stream output while tests run. Return 124 after a deadline and 125 for abandoned work.
    ``ProcessScope`` owns the worker's Windows job or Portable Operating System Interface
    (POSIX) process group so cleanup survives parent exit. Children normally inherit the group.
    POSIX cleanup assumes workers do not detach descendants into another group or session.
    Status 125 identifies surviving owned members. Detached descendants are outside these checks.
    Terminate owned work on success, failure, timeout, or cancellation.
    The deadline bounds an operation; it does not measure scientific performance.
    """
    owner = ProcessScope(PYTHON_ROOT)
    process = owner.start(command, environment, sys.stdout)
    try:
        try:
            return_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            print("Test suite deadline exceeded; terminating owned processes.", flush=True)
            return subprocess.CompletedProcess(command, 124)
        if owner.finish(process):
            print(
                "Test suite left active descendants; owned processes were terminated.", flush=True
            )
            return_code = 125
        return subprocess.CompletedProcess(command, return_code)
    finally:
        owner.terminate(process)


def main(
    argv: Sequence[str] | None = None,
    *,
    process_runner: Callable[..., subprocess.CompletedProcess[bytes]] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> int:
    """Run selected tests and return their qualification status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads arguments from
        :data:`sys.argv`.
    process_runner : callable or None, optional
        Caller-supplied executor for controlled tests. None uses bounded process ownership.
    clock : callable, optional
        Monotonic clock for parent phases. Supply a controlled clock for tests.

    Returns
    -------
    int
        Zero when every selected test passes; otherwise return a nonzero status.
        With ``--fail-on-skips``, reject skipped or unexecuted selected tests.
        Return 124 after the suite deadline and 125 for surviving owned process members.

    Notes
    -----
    Run pytest in a private subprocess (a separate process started by this program)
    environment. Coverage reports remain optional measurements and do not alter test outcomes.
    Timing reports describe collection, test phases, and parent process overhead.
    They do not impose pass/fail limits. Missing child timing remains unavailable.
    Strict runs discard ambient test and import redirectors through the shared environment.
    Diagnostic runs retain ambient pytest selection. Explicit paths and markers remain supported.
    ``ProcessScope`` owns Windows job members or Portable Operating System Interface (POSIX)
    process-group members. On POSIX systems, children normally inherit the worker's group.
    Cleanup assumes workers do not detach descendants into another group or session.
    Status 125 detects surviving owned members; detached descendants are outside these checks.
    """

    timing = TimingRecorder(clock=clock)
    with timing.measure("Argument and output preparation"):
        options = _parser().parse_args(argv)
        if options.timeout_seconds <= 0:
            _parser().error("--timeout-seconds must be positive")
        timing_output = options.timing_file.resolve()
        strict_execution = options.fail_on_skips or os.environ.get("DESIGNOPT_QUALIFICATION") == "1"
    with timing.measure("Private storage preparation"):
        storage = tempfile.TemporaryDirectory(prefix="designopt-pytest-")
        base_temp_path = Path(storage.name)
    child: PytestTimingSummary | None = None
    child_error: str | None = None
    return_code: int | None = None
    process_error: str | None = None
    try:
        with timing.measure("Command and environment preparation"):
            command = _pytest_command(options, base_temp_path)
            environment = _pytest_environment(options, base_temp_path)
        with timing.measure("Pytest process", category="stage"):
            print(
                "Strict behavior checks: selected tests must execute without skips."
                if strict_execution
                else "Diagnostic behavior checks: ambient test options remain active.",
                flush=True,
            )
            if process_runner is None:
                completed = _run_owned_tests(command, environment, options.timeout_seconds)
            else:
                completed = process_runner(command, cwd=PYTHON_ROOT, check=False, env=environment)
            return_code = completed.returncode
        if return_code != 0:
            timing.record("Pytest process", 0.0, category="stage", status="failed")
    except BaseException as error:
        process_error = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            with timing.measure("Child timing report load"):
                child, child_error = _read_pytest_timing(base_temp_path / "pytest-timing.json")
        finally:
            try:
                with timing.measure("Private storage cleanup"):
                    storage.cleanup()
            finally:
                _finish_timing(
                    timing_output,
                    timing.summary(),
                    child,
                    child_error,
                    return_code,
                    process_error,
                    strict_execution,
                )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
