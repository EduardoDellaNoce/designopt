"""Run selected DesignOpt Python behavior tests.

Use a private subprocess (a separate process started by this program) environment and
the shared strict-skip policy for local qualification.

Optional coverage reports measure exercised source without a pass/fail threshold.
Strict skip policy rejects tests that did not run.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parent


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
        help="Fail if collection or execution skips a test.",
    )
    return parser


def _absolute_output(path: Path) -> Path:
    """Return an absolute output path while preserving relative test-selection paths."""

    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def _prepare_parent(path: Path) -> Path:
    """Create the output parent directory and return the absolute output path."""

    absolute = _absolute_output(path)
    absolute.parent.mkdir(parents=True, exist_ok=True)
    return absolute


def _coverage_requested(options: argparse.Namespace) -> bool:
    """Return whether any parsed option requests coverage measurement or reporting."""

    return bool(
        options.coverage or options.coverage_html is not None or options.coverage_xml is not None
    )


def _pytest_environment(options: argparse.Namespace, base_temp: Path) -> dict[str, str]:
    """Return a subprocess (a separate process started by this program) environment with
    private plotting caches and temporary files.

    Configure plotting before imports so tests can run without a display.
    """

    environment = os.environ.copy()
    if environment.get("DESIGNOPT_QUALIFICATION") == "1":
        for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD"):
            environment.pop(key, None)
    environment["MPLBACKEND"] = "Agg"
    environment["MPLCONFIGDIR"] = str(base_temp / "matplotlib")
    environment["TMPDIR"] = str(base_temp)
    environment["TEMP"] = str(base_temp)
    environment["TMP"] = str(base_temp)
    if not _coverage_requested(options):
        return environment
    if options.coverage_xml is not None:
        data_root = _absolute_output(options.coverage_xml).parent
    elif options.coverage_html is not None:
        data_root = _absolute_output(options.coverage_html).parent
    elif options.junit_file is not None:
        data_root = _absolute_output(options.junit_file).parent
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
            coverage_html = _absolute_output(options.coverage_html)
            coverage_html.mkdir(parents=True, exist_ok=True)
            command.append(f"--cov-report=html:{coverage_html}")
        if options.coverage_xml is not None:
            command.append(f"--cov-report=xml:{_prepare_parent(options.coverage_xml)}")

    command.extend(options.test_paths)
    return tuple(command)


def main(
    argv: Sequence[str] | None = None,
    *,
    process_runner: Callable[..., subprocess.CompletedProcess[bytes]] | None = None,
) -> int:
    """Run selected tests and return their qualification status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads arguments from
        :data:`sys.argv`.
    process_runner : callable or None, optional
        Caller-supplied subprocess executor. None runs pytest in a real child process.

    Returns
    -------
    int
        Zero when every selected test passes; otherwise return a nonzero status.
        With ``--fail-on-skips``, reject collection and runtime skips.

    Notes
    -----
    Run pytest in a private subprocess (a separate process started by this program)
    environment. Coverage reports remain optional measurements and do not alter test outcomes.
    """

    options = _parser().parse_args(argv)
    execute = subprocess.run if process_runner is None else process_runner
    with tempfile.TemporaryDirectory(prefix="designopt-pytest-") as base_temp:
        base_temp_path = Path(base_temp)
        completed = execute(
            _pytest_command(options, base_temp_path),
            cwd=PYTHON_ROOT,
            check=False,
            env=_pytest_environment(options, base_temp_path),
        )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
