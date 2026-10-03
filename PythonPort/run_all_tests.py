"""Run selected DesignOpt Python tests and enforce requested coverage requirements.

Use a private subprocess (a separate process started by this program) environment and
the shared strict-skip policy for local qualification.

Coverage measures how much executable source the tests exercise. Strict skip policy
rejects tests that did not run.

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
import tomllib
from collections.abc import Sequence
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
        help=(
            "Measure branch coverage and enforce pyproject.toml's combined and "
            "branch-only coverage thresholds."
        ),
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
        help=(
            "Fail if collection or execution skips a test, so a passing run has run every test."
        ),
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


def _coverage_json_file(base_temp: Path) -> Path:
    """Return the internal JavaScript Object Notation (JSON) coverage-report path.

    Use this report to check branch coverage (the fraction of tested decision outcomes)
    independently of combined coverage.
    """

    return base_temp / "coverage.json"


def _branch_fail_under() -> float:
    """Return the branch-only coverage minimum from ``pyproject.toml``.

    Returns
    -------
    float
        ``[tool.designopt.coverage] branch_fail_under``, or ``0.0`` when the workspace declares
        no branch-coverage minimum. A zero floor adds no minimum branch-coverage
        requirement.
    """

    document = tomllib.loads((PYTHON_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    coverage_section = document.get("tool", {}).get("designopt", {}).get("coverage", {})
    return float(coverage_section.get("branch_fail_under", 0.0))


def _module_line_fail_under() -> dict[str, float]:
    """Return normalized source-file paths and their required line-coverage minimums.

    Read the declared project policy so coverage checks apply to the configured risk
    modules.
    """

    document = tomllib.loads((PYTHON_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    coverage_section = document.get("tool", {}).get("designopt", {}).get("coverage", {})
    configured = coverage_section.get("module_line_fail_under", {})
    return {str(path).replace("\\", "/"): float(floor) for path, floor in configured.items()}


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
                f"--cov-report=json:{_coverage_json_file(base_temp)}",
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


def _branch_coverage_percent(coverage_json_file: Path) -> float | None:
    """Return the measured branch-only coverage percentage, or ``None``.

    Parameters
    ----------
    coverage_json_file : pathlib.Path
        JavaScript Object Notation (JSON) report written by pytest-cov with
        ``--cov-report=json``.

    Returns
    -------
    float or None
        ``100 * covered_branches / num_branches`` from the report totals, or ``None`` when the
        report is missing or the workspace has no branches to measure (coverage.py
        reports
        ``num_branches == 0`` in that case).

    Notes
    -----
    Use branch counts from the report totals instead of combined line and branch
    coverage (the fraction of tested decision outcomes).
    """

    if not coverage_json_file.is_file():
        return None
    totals = json.loads(coverage_json_file.read_text(encoding="utf-8"))["totals"]
    num_branches = int(totals.get("num_branches", 0))
    if not num_branches:
        return None
    return 100.0 * float(totals.get("covered_branches", 0)) / num_branches


def module_coverage_errors(coverage_json_file: Path) -> list[str]:
    """Return errors for missing module coverage or values below the declared line-coverage
    minimums.

    Match normalized report paths with the configured source-file policy.
    """

    policy = _module_line_fail_under()
    if not policy:
        return []
    if not coverage_json_file.is_file():
        return ["coverage JSON is missing; module ratchets could not be checked"]
    document = json.loads(coverage_json_file.read_text(encoding="utf-8"))
    files = {
        str(path).replace("\\", "/"): details for path, details in document.get("files", {}).items()
    }
    errors: list[str] = []
    for path, floor in policy.items():
        details = files.get(path)
        if details is None:
            errors.append(f"{path} is absent from the coverage report")
            continue
        summary = details.get("summary", {})
        statements = int(summary.get("num_statements", 0))
        covered = int(summary.get("covered_lines", 0))
        percent = 100.0 if not statements else 100.0 * covered / statements
        if percent < floor:
            errors.append(f"{path} line coverage {percent:.2f}% is below {floor:.1f}%")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """Run selected tests and return their qualification status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads arguments from
        :data:`sys.argv`.

    Returns
    -------
    int
        Zero when every selected test passes and all requested coverage required checks
        are satisfied;
        otherwise return a nonzero status. With ``--fail-on-skips``, reject collection and
        runtime skips using the qualification policy.

    Notes
    -----
    Run pytest in a private subprocess (a separate process started by this program)
    environment. After successful test execution, check
    requested branch and module coverage minimums.
    """

    options = _parser().parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="designopt-pytest-") as base_temp:
        base_temp_path = Path(base_temp)
        completed = subprocess.run(
            _pytest_command(options, base_temp_path),
            cwd=PYTHON_ROOT,
            check=False,
            env=_pytest_environment(options, base_temp_path),
        )
        if completed.returncode == 0 and _coverage_requested(options):
            coverage_json = _coverage_json_file(base_temp_path)
            branch_percent = _branch_coverage_percent(coverage_json)
            floor = _branch_fail_under()
            if branch_percent is not None and floor > 0.0 and branch_percent < floor:
                print(
                    f"FAIL Required branch coverage of {floor:.1f}% not reached. "
                    f"Total branch coverage: {branch_percent:.2f}%",
                    file=sys.stderr,
                )
                return 1
            module_errors = module_coverage_errors(coverage_json)
            if module_errors:
                for error in module_errors:
                    print(f"FAIL {error}", file=sys.stderr)
                return 1
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
