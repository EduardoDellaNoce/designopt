# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run tutorials and examples as standalone Python scripts in the dedicated slow-test group.

Direct execution runs each module's main block, which import-based checks do not execute.
By default, a script saves its run folder below ``RESULTS`` in the current folder and shows
its figures or its X-Ray window. Each test opts out of the windows explicitly and keeps the
saving:

- A script whose source declares ``--no-show`` receives that flag, so it opens no window.
- No test passes ``--no-save``. Each script runs in a new temporary working directory, so
  its default save path runs and writes below that directory, never into the repository.
- A script whose default call runs a long study defines a module constant ``FAST_FIRST_RUN``
  and accepts ``--fast-first-run``. The tests import each module to find this constant and
  then pass the flag, so the check runs the small settings instead of the full study.

The child process also uses the noninteractive Matplotlib Agg backend and the offscreen Qt
platform, as a second layer of protection. The offscreen platform draws Qt windows into
memory, so a script that opens the X-Ray window despite ``--no-show`` shows nothing on the
desktop and does not wait for a user to close it. The tests capture process output to
explain any failure.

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

# Every script in the tutorials folder: the numbered lessons and starting_recipes.py. A file
# whose name starts with "_", such as the shared lesson helpers, is a module, not a script.
TUTORIAL_SCRIPTS = sorted(
    path for path in (EXAMPLES_ROOT / "tutorials").glob("*.py") if not path.name.startswith("_")
)

# Discover walkthroughs in both problem categories and the research studies for the dedicated
# slow-test group.
EXAMPLE_SCRIPTS = sorted(
    path
    for category in ("application_examples", "research_studies", "simple_examples")
    for path in (EXAMPLES_ROOT / category).rglob("*.py")
    if not path.name.startswith("_")
)


def _script_arguments(path: Path) -> list[str]:
    """Return the command-line arguments of a short run without windows of the script at ``path``.

    Parameters
    ----------
    path : Path
        Discovered example or tutorial script below the examples folder.

    Returns
    -------
    list of str
        ``"--no-show"`` when the source text of the script contains ``"--no-show"``, then
        ``"--fast-first-run"`` when the module of the script defines ``FAST_FIRST_RUN``.
        The list is empty when neither applies.

    Notes
    -----
    A script that draws figures or opens a window declares ``--no-show``. A script without
    them does not accept the flag, so the test passes it only where the source declares it.
    A script that mentions the flag but does not accept it fails with a usage error, which
    the test reports.
    The module is imported by its package name, for example
    ``examples.simple_examples.benchmarking_surrogate``. Importing an example runs no study,
    so the discovery needs no hand-kept list of long scripts.
    """
    arguments = ["--no-show"] if "--no-show" in path.read_text(encoding="utf-8") else []
    module_name = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
    module = importlib.import_module(module_name)
    if hasattr(module, "FAST_FIRST_RUN"):
        arguments.append("--fast-first-run")
    return arguments


def _run_script(path: Path) -> subprocess.CompletedProcess[str]:
    """Run ``path`` in a separate process that saves its results and opens no window.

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

    The child receives the arguments of :func:`_script_arguments`: ``--no-show`` where the
    script declares it, and ``--fast-first-run`` where the module defines ``FAST_FIRST_RUN``.
    It writes its default run folder below a new temporary working directory, which is
    removed on every exit. The child also uses the current interpreter, the Agg backend, and
    the offscreen Qt platform. The environment changes apply only to the child.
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


def _assert_runs_cleanly(script: Path) -> subprocess.CompletedProcess[str]:
    """Report captured standard output and standard error when ``script`` exits nonzero.

    Parameters
    ----------
    script : Path
        Discovered standalone script path supplied by pytest parameterization.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The completed process of a successful run, for further checks of its output.
        A nonzero exit status raises an assertion with captured stdout and stderr instead.

    Notes
    -----
    Executing the main block checks behavior that import-based tests do not exercise.
    """

    result = _run_script(script)
    assert result.returncode == 0, (
        f"{script.relative_to(REPO_ROOT)} exited with {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
    return result


@pytest.mark.slow
@pytest.mark.parametrize("script", TUTORIAL_SCRIPTS, ids=[path.stem for path in TUTORIAL_SCRIPTS])
def test_tutorial_runs_cleanly(script: Path) -> None:
    """Each tutorial lesson and the starting recipes run directly and record their runs.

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
    Each discovered lesson runs in an unrelated temporary working directory with
    ``--no-show`` where it draws figures. Every tutorial saves its run by default and
    prints the created run folder first.

    Regression: tutorial main blocks failing when launched as standalone scripts, or no
    longer saving their run by default.
    """

    result = _assert_runs_cleanly(script)
    assert "Run folder: " in result.stdout, (
        f"{script.relative_to(REPO_ROOT)} recorded no run folder\n--- stdout ---\n{result.stdout}"
    )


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
    Each discovered application example, research study, or simple example runs directly
    with captured subprocess diagnostics.

    Regression: example main blocks depending on the repository working directory.
    """

    _assert_runs_cleanly(script)
