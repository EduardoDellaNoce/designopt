# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run selected DesignOptPy behavior tests and keep their timing and outcome reports.

Run it from the ``designoptpy`` folder: ``uv run python run_all_tests.py [test paths]``.
``--help`` lists the options. The runner starts pytest in a separate process tree with
private temporary folders. The test output streams while the tests run. A selected folder
is searched without its generated ``results``, ``reports``, and ``artifacts`` folders, in
any letter case (``norecursedirs`` in ``pyproject.toml``).

The full suite runs files on up to four workers. Each file stays on one worker to share its
fixtures. The slow suite distributes individual scripts. Paths, other marker selections and
reruns default to one process. Coverage and sampling profiles require one process.

``--method-examples`` selects the executable docstring examples of the point methods.
This separate run uses pytest's doctest collector to compare each example with its
expected output. Ordinary test runs keep their usual selection.

A strict run is a qualification run: its result counts as evidence that the selected tests
pass. ``--fail-on-skips`` or the environment variable ``DESIGNOPTPY_QUALIFICATION=1``
selects it. In a strict run, a skipped test fails the run, and so does a selected test
without a call-phase outcome. Collection only discovers a test; a call-phase outcome shows
that its body ran. A strict run also removes ambient pytest options and import redirectors
from the environment, so local settings cannot change what runs. A diagnostic run keeps
them, for deliberate local selections, and is not qualification evidence.

The run has no time limit. Each run records its exit status, its failed tests (in a strict run,
also its skipped tests), and its selection options in ``.artifacts/last-failed-tests.json``.
``--rerun-failed`` runs only those tests again, so a failure never needs a repeat of the full
suite. A passing run leaves no test to rerun. pytest reads the test list from a file
(``@file``), so no shell quoting of test names is involved.

The root ``conftest.py`` loads the skip policy and selects a noninteractive plotting
backend. The run writes the duration of each test file and prints the slowest files. A
strict run also writes a JUnit report, an Extensible Markup Language (XML) file of test
outcomes. The runner prints the report paths before the tests start. Coverage reports
measure the exercised source without a pass or fail threshold. ``--sample-profile`` samples
the Python stack of the test process to show where the time goes (see
``tooling.sampling_profile``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from tooling.process_tree import owned_process
from tooling.qualification import dated_artifact_root, qualification_environment

PYTHON_ROOT = Path(__file__).resolve().parent
METHODS_FOLDER = PYTHON_ROOT / "packages/designoptpy-point/src/designoptpy/point/methods"
# List of failed node identifiers that the pytest process writes in its private folder.
FAILURES_FILE_NAME = "failed-tests.txt"
# Exit status, failed tests, and selection options of the last run, which ``--rerun-failed``
# reads. Each run replaces the file, so it always describes the run that finished last.
LAST_FAILED_FILE = PYTHON_ROOT / ".artifacts" / "last-failed-tests.json"


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser of the runner."""

    parser = argparse.ArgumentParser(
        description="Run the DesignOptPy behavior tests locally.",
    )
    parser.add_argument(
        "test_paths",
        nargs="*",
        help="Optional designoptpy-relative test files, directories, or pytest node identifiers.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Number of pytest processes. Use 1 for a serial run.",
    )
    parser.add_argument(
        "--junit-file",
        type=Path,
        help=(
            "Write JUnit XML to this path (default for strict runs: junit.xml in a new "
            "run folder under .artifacts)."
        ),
    )
    parser.add_argument(
        "--timing-file",
        type=Path,
        help=(
            "Write the duration of each test file as JSON (default: test-timing.json in a new "
            "run folder under .artifacts)."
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
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--method-examples",
        action="store_true",
        help="Run the point method docstring examples only. This option takes no test paths.",
    )
    selection.add_argument(
        "--rerun-failed",
        action="store_true",
        help=(
            "Run only the failed tests of the last run. Restore its example collection, "
            "skip policy and marker selection. This option takes no test paths."
        ),
    )
    return parser


def _prepare_parent(path: Path) -> Path:
    """Create the parent folders of an output file and return its absolute path."""

    absolute = path.resolve()
    absolute.parent.mkdir(parents=True, exist_ok=True)
    return absolute


def _select_outputs(options: argparse.Namespace, strict: bool) -> None:
    """Set the default timing and JUnit report paths of this run in ``options``.

    A default path lies in a new dated folder for tests or method examples. The folder is
    created with ``exist_ok=False``, so two runs never share one folder. It is created only when
    a default path is used, so explicit paths leave the workspace unchanged.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed options, changed in place. ``timing_file`` becomes an absolute path. For a strict
        run without ``--junit-file``, ``junit_file`` is also set.
    strict : bool
        Whether the run is strict. A strict run always writes a JUnit report.

    Raises
    ------
    FileExistsError
        If the new default run folder already exists, because another run started within the
        same second.
    """
    if options.timing_file is None or (strict and options.junit_file is None):
        folder = dated_artifact_root("method-examples" if options.method_examples else "tests")
        folder.mkdir(parents=True, exist_ok=False)
        if options.timing_file is None:
            options.timing_file = folder / "test-timing.json"
        if strict and options.junit_file is None:
            options.junit_file = folder / "junit.xml"
    options.timing_file = options.timing_file.resolve()


def _coverage_requested(options: argparse.Namespace) -> bool:
    """Return whether any parsed option requests coverage measurement or a coverage report."""

    return bool(
        options.coverage or options.coverage_html is not None or options.coverage_xml is not None
    )


def _pytest_environment(options: argparse.Namespace, base_temp: Path) -> dict[str, str]:
    """Return the environment of the pytest process, with private caches and temporary files.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed options, after :func:`_select_outputs` has set the report paths.
    base_temp : pathlib.Path
        Private temporary folder of this run.

    Returns
    -------
    dict of str to str
        Complete environment of the pytest process. A strict run starts from the sanitized
        environment of ``tooling.qualification.qualification_environment``. A diagnostic run
        starts from the ambient environment. With coverage, ``COVERAGE_FILE`` lies beside the
        first requested output in this order: XML report, HTML report, JUnit report, timing file.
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


def worker_arguments(workers: int | None = None, *, slow: bool = False) -> tuple[str, ...]:
    """Limit concurrent copies of the numerical libraries.

    Parameters
    ----------
    workers : int or None
        Positive process count. None selects up to four available processors.
    slow : bool
        Distribute individual tests. Most slow cases are independent scripts in one file.

    Returns
    -------
    tuple of str
        Pytest arguments. One process needs no parallel plugin.
    """
    if workers is None:
        processors = os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
        workers = min(4, processors or 1)
    if workers == 1:
        return ()
    distribution = "load" if slow else "loadfile"
    return ("-n", str(workers), f"--dist={distribution}", "--max-worker-restart=0")


def _pytest_command(options: argparse.Namespace, base_temp: Path) -> tuple[str, ...]:
    """Return the pytest command for the parsed runner options.

    The timing, failure-list, and profile plugins are named in the command, not in ambient
    pytest options, so they also work in a strict run, which removes the ambient options. The
    root ``conftest.py`` registers the skip policy, which defines ``--fail-on-skips``.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed options, after :func:`_select_outputs` has set the report paths.
    base_temp : pathlib.Path
        Private temporary folder of this run.

    Returns
    -------
    tuple of str
        Executable and arguments. The parent folders of the reports exist after the call;
        pytest does not start.
    """

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        *worker_arguments(options.workers, slow=options.markers == "slow"),
        "-p",
        "tooling.pytest_timing",
        f"--designoptpy-timing-file={options.timing_file}",
        "-p",
        "tooling.pytest_failures",
        f"--designoptpy-failures-file={base_temp / FAILURES_FILE_NAME}",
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
    if options.method_examples:
        command.append("--doctest-modules")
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


def _load_last_failed(options: argparse.Namespace) -> tuple[list[str], int]:
    """Apply the selection of the last run to ``options`` and return its failures and status.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed options of a ``--rerun-failed`` run. The last run selects the example collector
        and supplies ``fail_on_skips`` and ``markers`` unless this run sets them.

    Returns
    -------
    node_ids : list of str
        Node identifiers that failed the last run, with absolute file paths. Empty when the
        last run had no failed test.
    status : int
        Exit status of the last run.

    Raises
    ------
    SystemExit
        If test paths are also given, or if no run has recorded its failures yet.
    """
    if options.test_paths:
        _parser().error("--rerun-failed does not take test paths")
    try:
        record = json.loads(LAST_FAILED_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _parser().error(f"no earlier run recorded its failed tests in {LAST_FAILED_FILE}")
    options.fail_on_skips = options.fail_on_skips or bool(record["fail_on_skips"])
    options.method_examples = bool(record.get("method_examples", False))
    if options.markers is None:
        options.markers = record["markers"]
    return [str(node) for node in record["node_ids"]], int(record["status"])


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected tests and return their status.

    pytest runs in its own process tree (see ``tooling.process_tree``). The tree is killed when
    pytest exits and when the run is cancelled, so no test process outlives the run. The run
    has no time limit. Coverage reports do not change test outcomes.

    Parameters
    ----------
    argv : sequence of str or None, default=None
        Command-line arguments without the executable name. None reads :data:`sys.argv`.

    Returns
    -------
    int
        The pytest exit status: zero when every selected test passes. In a strict run, skipped
        or unexecuted selected tests fail the run. 2 means that the new default run folder
        already exists. With ``--rerun-failed``, 1 means that the last run failed without a
        test to rerun.

    Raises
    ------
    SystemExit
        If the arguments are invalid.
    """

    options = _parser().parse_args(argv)
    if options.workers is not None and options.workers < 1:
        _parser().error("--workers must be positive")
    if _coverage_requested(options) or options.sample_profile is not None:
        if options.workers not in (None, 1):
            _parser().error("coverage and sampling profiles require --workers 1")
        options.workers = 1
    elif options.workers is None and (
        options.test_paths
        or options.markers not in (None, "slow")
        or options.method_examples
        or options.rerun_failed
    ):
        options.workers = 1
    if options.method_examples:
        if options.test_paths:
            _parser().error("--method-examples does not take test paths")
        options.test_paths = [str(METHODS_FOLDER)]
    rerun: list[str] | None = None
    if options.rerun_failed:
        rerun, last_status = _load_last_failed(options)
        if not rerun:
            if last_status == 0:
                print("The last run passed; no test to run again.", flush=True)
                return 0
            # For example, an interrupted run or a selected test without a call-phase outcome.
            print(
                f"The last run failed with exit status {last_status} but named no test that "
                "failed it. Repeat its test selection without --rerun-failed.",
                flush=True,
            )
            return 1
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
        if rerun is not None:
            # pytest reads one argument per line of an @file, so test names need no quoting.
            selection = base_temp / "rerun-tests.txt"
            selection.write_text("".join(f"{node}\n" for node in rerun), encoding="utf-8")
            options.test_paths = [f"@{selection}"]
        command = _pytest_command(options, base_temp)
        environment = _pytest_environment(options, base_temp)
        print(
            "Strict behavior checks: selected tests must execute without skips."
            if strict
            else "Diagnostic behavior checks: ambient test options remain active.",
            flush=True,
        )
        with owned_process(command, cwd=PYTHON_ROOT, env=environment) as process:
            status = process.wait()
        failures = base_temp / FAILURES_FILE_NAME
        failed = failures.read_text("utf-8").splitlines() if failures.is_file() else []
    record = {
        "status": status,
        "node_ids": failed,
        "fail_on_skips": strict,
        "method_examples": options.method_examples,
        "markers": options.markers,
    }
    LAST_FAILED_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAST_FAILED_FILE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if failed:
        print(
            f"{len(failed)} tests or files failed the run. Run only them again: "
            "uv run python run_all_tests.py --rerun-failed",
            flush=True,
        )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
