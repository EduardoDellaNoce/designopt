# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run each tutorial and example script directly to execute its main block (slow-test group)."""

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

# Discover lessons in nested tiers as well as standalone examples.
EXAMPLE_SCRIPTS = sorted(
    path
    for category in (
        "application_examples",
        "simple_examples",
        "research_studies",
        "optimization_algorithms",
    )
    for path in (EXAMPLES_ROOT / category).rglob("*.py")
    if not path.name.startswith("_")
)


def _script_arguments(path: Path) -> list[str]:
    """Return the arguments of a short run without windows for the script at ``path``."""
    # A script without figures or windows does not accept --no-show, so it receives the flag only
    # where its source declares it.
    source = path.read_text(encoding="utf-8")
    arguments = [flag for flag in ("--no-show", "--no-gif") if flag in source]
    module_name = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
    # Importing an example runs no study. A script whose default call runs a long study defines
    # FAST_FIRST_RUN and accepts --fast-first-run, so no hand-kept list of long scripts is needed.
    module = importlib.import_module(module_name)
    if hasattr(module, "FAST_FIRST_RUN"):
        arguments.append("--fast-first-run")
    return arguments


def _run_script(path: Path) -> subprocess.CompletedProcess[str]:
    """Run ``path`` in a child process that saves its results and opens no window."""

    # No test passes --no-save. A new temporary working directory receives the default run folder,
    # so the default save path runs and never writes into the repository. The Agg backend and the
    # offscreen Qt platform are a second layer of protection: a window opened despite --no-show
    # draws into memory and does not wait for a user to close it.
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
        )


def _assert_runs_cleanly(script: Path) -> subprocess.CompletedProcess[str]:
    """Run ``script`` and return its process; report its output when it exits nonzero."""

    result = _run_script(script)
    assert result.returncode == 0, (
        f"{script.relative_to(REPO_ROOT)} exited with {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
    return result


@pytest.mark.slow
@pytest.mark.parametrize("script", TUTORIAL_SCRIPTS, ids=[path.stem for path in TUTORIAL_SCRIPTS])
def test_tutorial_runs_cleanly(script: Path) -> None:
    """Each tutorial script runs directly and records its run by default."""

    result = _assert_runs_cleanly(script)
    assert "Run folder: " in result.stdout, (
        f"{script.relative_to(REPO_ROOT)} recorded no run folder\n--- stdout ---\n{result.stdout}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=[path.stem for path in EXAMPLE_SCRIPTS])
def test_example_script_runs_cleanly(script: Path) -> None:
    """Each example script runs directly from an unrelated working directory."""

    _assert_runs_cleanly(script)
