# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run tutorials and examples as standalone Python scripts in the dedicated slow-test group.

Each script runs with the noninteractive Matplotlib Agg backend, the offscreen Qt platform,
and a temporary working directory. Direct execution runs each module's main block, which
import-based checks do not execute. The tests capture process output to explain any failure.
The offscreen platform draws Qt windows into memory, so a script that opens the X-Ray window
shows nothing on the desktop and does not wait for a user to close it.

A script whose default call runs a long study defines a module constant ``FAST_FIRST_RUN``
and accepts ``--fast-first-run``. The tests import each module to find this constant and then
pass the flag, so the check runs the small settings instead of the full study. Scripts that
record their runs write below the temporary working directory, never into the repository.

pytest.mark.parametrize runs a test once for each specified input case.
"""

from __future__ import annotations

import importlib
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


def _script_arguments(path: Path) -> list[str]:
    """Return the command-line arguments of a short run of the script at ``path``.

    Parameters
    ----------
    path : Path
        Discovered example or tutorial script below the examples folder.

    Returns
    -------
    list of str
        ``["--fast-first-run"]`` when the module of the script defines ``FAST_FIRST_RUN``, and
        an empty list otherwise.

    Notes
    -----
    The module is imported by its package name, for example
    ``examples.simple_examples.benchmarking_surrogate``. Importing an example runs no study,
    so the discovery needs no hand-kept list of long scripts.
    """
    module_name = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
    module = importlib.import_module(module_name)
    return ["--fast-first-run"] if hasattr(module, "FAST_FIRST_RUN") else []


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

    The child uses the current interpreter, the Agg backend, and the offscreen Qt platform;
    its temporary working directory is removed on every exit. The environment changes apply
    only to the child. A script with a ``FAST_FIRST_RUN`` constant runs its small settings
    (see :func:`_script_arguments`).
    """

    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["QT_QPA_PLATFORM"] = "offscreen"
    with TemporaryDirectory(prefix="designoptpy-example-") as working_directory:
        return subprocess.run(
            [sys.executable, str(path), *_script_arguments(path)],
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
