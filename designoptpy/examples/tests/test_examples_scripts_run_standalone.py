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

# Support modules start with an underscore. Discover new topics and nested lessons together.
SCRIPTS = sorted(
    path
    for path in EXAMPLES_ROOT.rglob("*.py")
    if "tests" not in path.relative_to(EXAMPLES_ROOT).parts and not path.name.startswith("_")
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


@pytest.mark.slow
@pytest.mark.parametrize(
    "script", SCRIPTS, ids=[path.relative_to(EXAMPLES_ROOT).as_posix() for path in SCRIPTS]
)
def test_example_script_runs_cleanly(script: Path) -> None:
    """Each script records a run from an unrelated folder. A silent exit misses the lesson."""

    result = _run_script(script)
    assert result.returncode == 0, (
        f"{script.relative_to(REPO_ROOT)} exited with {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
    assert "Run folder: " in result.stdout, (
        f"{script.relative_to(REPO_ROOT)} recorded no run folder\n--- stdout ---\n{result.stdout}"
    )
