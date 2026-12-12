# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run selected DesignOptPy behavior tests and keep their timing and outcome reports.

Run it from the ``designoptpy`` folder: ``uv run python run_all_tests.py [test paths]``.
``--help`` lists the options. The runner starts pytest in a separate process tree with
private temporary folders. The test output streams while the tests run. A selected folder
is searched without its generated ``results``, ``reports``, and ``artifacts`` folders, in
any letter case (``norecursedirs`` in ``pyproject.toml``).

A strict run is a qualification run: its result counts as evidence that the selected tests
pass. ``--fail-on-skips`` or the environment variable ``DESIGNOPTPY_QUALIFICATION=1``
selects it. In a strict run, a skipped test fails the run, and so does a selected test
without a call-phase outcome. Collection only discovers a test; a call-phase outcome shows
that its body ran. A strict run also removes ambient pytest options and import redirectors
from the environment, so local settings cannot change what runs. A diagnostic run keeps
them, for deliberate local selections, and is not qualification evidence.

The run has no time limit. When tests fail, the runner prints the command that runs only the
failed tests again, so a failure never needs a repeat of the full suite.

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
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from tooling.process_tree import owned_process
from tooling.qualification import dated_artifact_root, qualification_environment

PYTHON_ROOT = Path(__file__).resolve().parent
# List of failed node identifiers that the pytest process writes in its private folder.
FAILURES_FILE_NAME = "failed-tests.txt"
# A rerun command names each failed test up to this count, and each failed test file above it,
# so the command stays short enough for every shell.
RERUN_NODE_LIMIT = 30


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
    return parser


def _prepare_parent(path: Path) -> Path:
    """Create the parent folders of an output file and return its absolute path."""

    absolute = path.resolve()
    absolute.parent.mkdir(parents=True, exist_ok=True)
    return absolute


def _select_outputs(options: argparse.Namespace, strict: bool) -> None:
    """Set the default timing and JUnit report paths of this run in ``options``.

    A default path lies in a new ``.artifacts/YYYY-MM-DD-HH-MM-SS_tests`` folder. The folder is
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
        folder = dated_artifact_root("tests")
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


def rerun_command(options: argparse.Namespace, failed: Sequence[str]) -> str:
    """Return the command that runs only the failed tests again, with the same selection options.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed options of the run. The command keeps ``--fail-on-skips`` and ``--markers``.
    failed : sequence of str
        pytest node identifiers of the failed tests, such as ``tests/test_a.py::test_b``.

    Returns
    -------
    str
        Command line to run from the ``designoptpy`` folder. Above ``RERUN_NODE_LIMIT``
        failures it names each failed test file once instead of each test.
    """
    targets = list(failed)
    if len(targets) > RERUN_NODE_LIMIT:
        targets = list(dict.fromkeys(node.split("::", 1)[0] for node in targets))
    words = ["uv run python run_all_tests.py"]
    if options.fail_on_skips:
        words.append("--fail-on-skips")
    if options.markers is not None:
        words.append(f'--markers "{options.markers}"')
    words.extend(f'"{target}"' for target in targets)
    return " ".join(words)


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
        already exists.

    Raises
    ------
    SystemExit
        If the arguments are invalid.
    """

    options = _parser().parse_args(argv)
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
        with owned_process(command, cwd=PYTHON_ROOT, env=environment) as process:
            status = process.wait()
        failures = base_temp / FAILURES_FILE_NAME
        failed = failures.read_text("utf-8").splitlines() if failures.is_file() else []
        if failed:
            print(f"Run only the failed tests again:\n{rerun_command(options, failed)}", flush=True)
        return status


if __name__ == "__main__":
    raise SystemExit(main())
