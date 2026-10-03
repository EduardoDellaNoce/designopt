"""Run local tests and retain JUnit XML and coverage reports.

Delegate test selection and coverage enforcement to the shared DesignOpt test runner.

JUnit is a test-report format. Extensible Markup Language (XML) stores its structured
test outcomes.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from run_all_tests import main as run_tests

PYTHON_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_ROOT = PYTHON_ROOT / "artifacts"


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local test reports and coverage output."""

    parser = argparse.ArgumentParser(
        description="Run all DesignOpt tests with local quality artifacts.",
    )
    parser.add_argument(
        "artifact_root",
        nargs="?",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help="Artifact directory (default: PythonPort/artifacts).",
    )
    parser.add_argument(
        "--test-paths",
        nargs="+",
        default=(),
        metavar="PATH",
        help="Restrict the run to these PythonPort-relative test paths.",
    )
    parser.add_argument(
        "--fail-on-skips",
        action="store_true",
        help="Fail if any collected test is skipped.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the strict test suite and write JUnit, Cobertura, and Hypertext Markup Language
    (HTML)
    coverage reports.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. The positional argument
        selects the
        artifact (a generated file, such as an archive or report) root. Forward
        ``--test-paths`` and ``--fail-on-skips`` to :mod:`run_all_tests`.

    Returns
    -------
    int
        Zero when all tests pass and the configured coverage thresholds are met;
        otherwise
        pytest's nonzero process status.

    Notes
    -----
    Use the shared test runner so report-producing runs enforce the same coverage and
    skip
    requirements.

    JUnit stores test outcomes; Cobertura stores coverage data in an Extensible Markup
    Language (XML) report format.
    """

    options = _parser().parse_args(argv)
    artifact_root = options.artifact_root.resolve()
    return run_tests(
        (
            *options.test_paths,
            "--junit-file",
            str(artifact_root / "test-results.xml"),
            "--coverage",
            "--coverage-html",
            str(artifact_root / "coverage"),
            "--coverage-xml",
            str(artifact_root / "coverage.xml"),
            *(("--fail-on-skips",) if options.fail_on_skips else ()),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
