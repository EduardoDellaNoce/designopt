"""Run tutorials and examples as standalone Python scripts in the dedicated slow-test group.

Use the Agg plotting implementation and a temporary working directory.
Direct execution runs each module's main block, which import-based checks do not execute.
Capture process output to explain any failure.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

EXAMPLES_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXAMPLES_ROOT.parent

# Every script in the tutorials folder: the numbered lessons and starting_recipes.py.
TUTORIAL_SCRIPTS = sorted((EXAMPLES_ROOT / "tutorials").glob("*.py"))

# Discover walkthroughs in both problem categories for the dedicated slow-test group.
EXAMPLE_SCRIPTS = sorted(
    path
    for category in ("application_examples", "simple_examples")
    for path in (EXAMPLES_ROOT / category).rglob("*.py")
    if not path.name.startswith("_")
)


def _run_script(path: Path) -> subprocess.CompletedProcess[str]:
    """Run ``path`` in a separate process with a non-interactive plotting implementation.

    A process that this program starts is a subprocess.

    Parameters
    ----------
    path : Path
        Script to execute exactly as documented (``python <path>``).

    Returns
    -------
    subprocess.CompletedProcess[str]
        Completed process with captured standard output and standard error for failure reporting.
    """

    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    with TemporaryDirectory(prefix="designopt-example-") as working_directory:
        return subprocess.run(
            [sys.executable, str(path)],
            cwd=working_directory,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )


def _assert_runs_cleanly(script: Path) -> None:
    """Report captured standard output and standard error when ``script`` exits nonzero."""

    result = _run_script(script)
    assert result.returncode == 0, (
        f"{script.relative_to(REPO_ROOT)} exited with {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("script", TUTORIAL_SCRIPTS, ids=lambda path: path.stem)
def test_tutorial_runs_cleanly(script: Path) -> None:
    """Each tutorial lesson and the starting recipes complete without error when run directly."""

    _assert_runs_cleanly(script)


@pytest.mark.slow
@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=lambda path: path.stem)
def test_example_script_runs_cleanly(script: Path) -> None:
    """Each runnable example completes from an unrelated working directory."""

    _assert_runs_cleanly(script)
