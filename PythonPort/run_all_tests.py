"""Run the strict DesignOpt Python test suite from a local checkout.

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

from defusedxml import ElementTree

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
            "Fail if any collected test is skipped, so a passing run has run every test. "
            "Requires a JUnit report; one is "
            "written to a temporary location when --junit-file is omitted."
        ),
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
        options.coverage or options.coverage_html is not None or options.coverage_xml is not None
    )


def _pytest_environment(options: argparse.Namespace, base_temp: Path) -> dict[str, str]:
    """Build a headless subprocess environment rooted in one private temp tree."""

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
    """Return the JUnit report path, defaulting to one under ``base_temp``."""

    if options.junit_file is not None:
        return _prepare_parent(options.junit_file)
    return base_temp / "junit.xml"


def _coverage_json_file(base_temp: Path) -> Path:
    """Return the internal JSON coverage report path used for the branch floor."""

    return base_temp / "coverage.json"


def _branch_fail_under() -> float:
    """Return the branch-only coverage floor from ``pyproject.toml``.

    Returns
    -------
    float
        ``[tool.designopt.coverage] branch_fail_under``, or ``0.0`` when the
        workspace configuration does not declare one (no floor is enforced).
    """

    document = tomllib.loads((PYTHON_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    coverage_section = document.get("tool", {}).get("designopt", {}).get("coverage", {})
    return float(coverage_section.get("branch_fail_under", 0.0))


def _module_line_fail_under() -> dict[str, float]:
    """Return normalized source-file line-coverage ratchets from project policy."""

    document = tomllib.loads((PYTHON_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    coverage_section = document.get("tool", {}).get("designopt", {}).get("coverage", {})
    configured = coverage_section.get("module_line_fail_under", {})
    return {str(path).replace("\\", "/"): float(floor) for path, floor in configured.items()}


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
    if options.junit_file is not None or options.fail_on_skips:
        command.append(f"--junitxml={_junit_file(options, base_temp)}")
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


def _skipped_test_count(junit_file: Path) -> int:
    """Return the number of skipped test cases recorded in a JUnit report.

    Parameters
    ----------
    junit_file : pathlib.Path
        JUnit XML report written by pytest's ``--junitxml`` flag.

    Returns
    -------
    int
        Sum of the ``skipped`` attribute across every ``<testsuite>`` element,
        or ``0`` when the report is missing (for example, a pytest crash that
        prevented any report from being written).
    """

    if not junit_file.is_file():
        return 0
    root = ElementTree.parse(junit_file).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    return sum(int(suite.get("skipped", 0)) for suite in suites)


def _branch_coverage_percent(coverage_json_file: Path) -> float | None:
    """Return the measured branch-only coverage percentage, or ``None``.

    Parameters
    ----------
    coverage_json_file : pathlib.Path
        JSON report written by pytest-cov's ``--cov-report=json`` flag.

    Returns
    -------
    float or None
        ``100 * covered_branches / num_branches`` from the report totals, or
        ``None`` when the report is missing or the workspace has no branches
        to measure (coverage.py reports ``num_branches == 0`` in that case).
    """

    if not coverage_json_file.is_file():
        return None
    totals = json.loads(coverage_json_file.read_text(encoding="utf-8"))["totals"]
    num_branches = int(totals.get("num_branches", 0))
    if not num_branches:
        return None
    return 100.0 * float(totals.get("covered_branches", 0)) / num_branches


def module_coverage_errors(coverage_json_file: Path) -> list[str]:
    """Return missing or regressed risk-module line-coverage diagnostics."""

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
        are satisfied; otherwise pytest's nonzero process status. With
        ``--fail-on-skips``, a nonzero status is also returned when pytest
        passed but the JUnit report recorded at least one skipped test.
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
        if completed.returncode == 0 and options.fail_on_skips:
            skipped = _skipped_test_count(_junit_file(options, base_temp_path))
            if skipped:
                print(
                    f"FAIL {skipped} test(s) skipped; --fail-on-skips requires zero skips.",
                    file=sys.stderr,
                )
                return 1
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
