# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run tutorials and examples as standalone Python scripts in the dedicated slow-test group.

Each script runs with the noninteractive Matplotlib Agg backend and a temporary working
directory. Direct execution runs each module's main block, which import-based checks do not
execute. The tests capture process output to explain any failure.

pytest.mark.parametrize runs a test once for each specified input case.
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

    Parameters
    ----------
    path : Path
        Existing discovered Python script to run directly with the current interpreter.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Completed process with captured standard output and standard error for failure reporting.

    Notes
    -----
    A process that this program starts is a subprocess.

    The child uses the current interpreter and Agg backend; its temporary working directory
    is removed on every exit.
    """

    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    with TemporaryDirectory(prefix="designoptpy-example-") as working_directory:
        return subprocess.run(
            [sys.executable, str(path)],
            cwd=working_directory,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )


def _assert_runs_cleanly(script: Path) -> None:
    """Report captured standard output and standard error when ``script`` exits nonzero.

    Parameters
    ----------
    script : Path
        Discovered standalone script path supplied by pytest parameterization.

    Returns
    -------
    None
        No value is returned; a nonzero exit status raises an assertion with captured stdout
        and stderr.

    Notes
    -----
    Executing the main block checks behavior that import-based tests do not exercise.
    """

    result = _run_script(script)
    assert result.returncode == 0, (
        f"{script.relative_to(REPO_ROOT)} exited with {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("script", TUTORIAL_SCRIPTS, ids=[path.stem for path in TUTORIAL_SCRIPTS])
def test_tutorial_runs_cleanly(script: Path) -> None:
    """Each tutorial lesson and the starting recipes complete without error when run directly.

    Parameters
    ----------
    script : Path
        Discovered standalone script path supplied by pytest parameterization.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each discovered lesson runs in an unrelated temporary working directory with the
    noninteractive Agg backend.

    Regression: tutorial main blocks failing when launched as standalone scripts.
    """

    _assert_runs_cleanly(script)


@pytest.mark.slow
@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=[path.stem for path in EXAMPLE_SCRIPTS])
def test_example_script_runs_cleanly(script: Path) -> None:
    """Each runnable example completes from an unrelated working directory.

    Parameters
    ----------
    script : Path
        Discovered standalone script path supplied by pytest parameterization.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each discovered application or simple example runs directly with captured subprocess
    diagnostics.

    Regression: example main blocks depending on the repository working directory.
    """

    _assert_runs_cleanly(script)
