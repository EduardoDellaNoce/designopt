"""Run the strict DesignOpt Python test suite from a local checkout.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parent


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the local test runner."""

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
        help="Measure branch coverage and enforce pyproject.toml's threshold.",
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
    return parser


def _absolute_output(path: Path) -> Path:
    """Resolve an output path without making test-selection paths absolute."""

    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def _prepare_parent(path: Path) -> Path:
    """Create an output file's parent directory and return its absolute path."""

    absolute = _absolute_output(path)
    absolute.parent.mkdir(parents=True, exist_ok=True)
    return absolute


def _coverage_requested(options: argparse.Namespace) -> bool:
    """Return whether parsed options request any form of coverage measurement."""

    return bool(
        options.coverage
        or options.coverage_html is not None
        or options.coverage_xml is not None
    )


def _pytest_environment(options: argparse.Namespace, base_temp: Path) -> dict[str, str]:
    """Build a subprocess environment with coverage data in an ignored folder."""

    environment = os.environ.copy()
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


def _pytest_command(options: argparse.Namespace, base_temp: Path) -> tuple[str, ...]:
    """Translate parsed local-runner options into a strict pytest command."""

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        f"--basetemp={base_temp}",
        "-o",
        f"cache_dir={base_temp / 'pytest-cache'}",
    ]
    if options.junit_file is not None:
        command.append(f"--junitxml={_prepare_parent(options.junit_file)}")

    if _coverage_requested(options):
        command.extend(
            (
                "--cov=designopt",
                "--cov=designopt_xray",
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run all selected tests and return pytest's process status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads
        arguments from :data:`sys.argv`.

    Returns
    -------
    int
        Zero when every selected test passes and all requested coverage gates
        are satisfied; otherwise pytest's nonzero process status.
    """

    options = _parser().parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="designopt-pytest-") as base_temp:
        completed = subprocess.run(
            _pytest_command(options, Path(base_temp)),
            cwd=PYTHON_ROOT,
            check=False,
            env=_pytest_environment(options, Path(base_temp)),
        )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
