"""Subprocess smoke tests for the shipped tutorials and example scripts.

Every script under ``examples/tutorials``, ``examples/application_examples``,
and ``examples/simple_examples`` is run headlessly exactly as
``docs/examples.md`` instructs users to run it. This guards against
``__main__``-only regressions (such as the tutorial 05 crash this test was
added to catch) that an import-only test would miss, since importing a module
never executes its ``if __name__ == "__main__":`` block.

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

TUTORIAL_SCRIPTS = sorted((EXAMPLES_ROOT / "tutorials").glob("tutorial_*.py"))

# Discover walkthroughs in both problem categories for the dedicated slow lane.
EXAMPLE_SCRIPTS = sorted(
    path
    for category in ("application_examples", "simple_examples")
    for path in (EXAMPLES_ROOT / category).rglob("*.py")
    if not path.name.startswith("_")
)


def _run_script(path: Path) -> subprocess.CompletedProcess[str]:
    """Run ``path`` as a subprocess with a non-interactive plotting backend.

    Parameters
    ----------
    path : Path
        Script to execute exactly as documented (``python <path>``).

    Returns
    -------
    subprocess.CompletedProcess[str]
        Completed process with captured stdout/stderr for failure reporting.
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
    """Fail with captured stdout/stderr when ``script`` exits nonzero."""

    result = _run_script(script)
    assert result.returncode == 0, (
        f"{script.relative_to(REPO_ROOT)} exited with {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("script", TUTORIAL_SCRIPTS, ids=lambda path: path.stem)
def test_tutorial_runs_cleanly(script: Path) -> None:
    """Each of the nine tutorials completes without error when run directly."""

    _assert_runs_cleanly(script)


@pytest.mark.slow
@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=lambda path: path.stem)
def test_example_script_runs_cleanly(script: Path) -> None:
    """Each runnable example completes from an unrelated working directory."""

    _assert_runs_cleanly(script)
