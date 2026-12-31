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

from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results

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
    arguments = [flag for flag in ("--no-show", "--no-gif", "--no-figures") if flag in source]
    module_name = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
    # Importing an example runs no study. A script whose default call runs a long study defines
    # FAST_FIRST_RUN and accepts --fast-first-run, so no hand-kept list of long scripts is needed.
    module = importlib.import_module(module_name)
    if hasattr(module, "FAST_FIRST_RUN"):
        arguments.append("--fast-first-run")
    return arguments


def _check_saved_lesson(name: str, root: Path) -> None:
    """Check lesson exports here so the numerical tests need no second image export."""
    if name not in {
        "bayesian_feasibility_search",
        "programming_solver_demos",
        "tutorial_05_compensation",
        "tutorial_07_batch_analysis",
        "tutorial_08_requirement_spaces",
        "tutorial_09_component_solution_space",
    }:
        return
    (folder,) = (root / name).iterdir()
    document = read_run_results(folder / RUN_RESULTS_FILE)
    assert document["run_name"] == name
    settings, results = document["settings"], document["results"]
    assert isinstance(settings, dict) and isinstance(results, dict)

    def check_png(filename: str) -> None:
        with (folder / filename).open("rb") as image:
            assert image.read(4) == b"\x89PNG"

    if name == "bayesian_feasibility_search":
        check_png("bayesian_observations.png")
        kinds = results["acquisition_kinds"]
        assert isinstance(kinds, list) and kinds[0] == "feasibility"
        assert settings["trial_batch_size"] == 100
    elif name == "programming_solver_demos":
        assert "Linear program" in (folder / "Console Output.txt").read_text(encoding="utf-8")
        for method in (
            "linear_programming",
            "quadratic_programming",
            "sequential_linear_programming",
            "sequential_quadratic_programming",
            "moving_asymptotes",
        ):
            check_png(f"{method}.png")
        assert len(results) == 10
        linear = results["linear_programming"]
        assert isinstance(linear, dict) and linear["useful_completion"] is True
        stopped = results["linear_programming_one_pivot"]
        assert isinstance(stopped, dict) and stopped["useful_completion"] is False
    elif name == "tutorial_05_compensation":
        check_png("a_space_boxes.png")
    elif name == "tutorial_07_batch_analysis":
        assert (folder / "batch_tutorial_sphere.xlsx").is_file()
        assert any((folder / "batch_metrics").glob("*.png"))
        assert settings["case_table"] == "batch_tutorial_sphere.xlsx"
        cases = results["cases"]
        assert isinstance(cases, list)
        assert [case["id"] for case in cases if isinstance(case, dict)] == [
            f"S00{index}" for index in range(1, 7)
        ]
    elif name == "tutorial_08_requirement_spaces":
        check_png("requirement_space_boxes.png")
        for rule in ("Omega0", "Omega1", "Omega2", "Omega3"):
            assert any((folder / "metrics" / rule).glob("*.png"))
    elif name == "tutorial_09_component_solution_space":
        check_png("components.png")
        assert any((folder / "evolution").rglob("*.png"))


@pytest.mark.slow
@pytest.mark.parametrize(
    "script", SCRIPTS, ids=[path.relative_to(EXAMPLES_ROOT).as_posix() for path in SCRIPTS]
)
def test_example_script_runs_cleanly(script: Path) -> None:
    """Each script records a run from an unrelated folder. A silent exit misses the lesson."""

    # No test passes --no-save. A new temporary working directory receives the default run folder,
    # so the default save path runs and never writes into the repository. The Agg backend and the
    # offscreen Qt platform are a second layer of protection: a window opened despite --no-show
    # draws into memory and does not wait for a user to close it.
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["QT_QPA_PLATFORM"] = "offscreen"
    arguments = _script_arguments(script)
    with TemporaryDirectory(prefix="designoptpy-example-") as working_directory:
        result = subprocess.run(
            [sys.executable, str(script), *arguments],
            cwd=working_directory,
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"{script.relative_to(REPO_ROOT)} exited with {result.returncode}\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
        assert "Run folder: " in result.stdout, (
            f"{script.relative_to(REPO_ROOT)} recorded no run folder\n"
            f"--- stdout ---\n{result.stdout}"
        )
        _check_saved_lesson(script.stem, Path(working_directory) / "RESULTS")
        # The product family study keeps the data for a later redraw. Its own tests
        # check the rendered files.
        if script.name == "uav_product_family.py":
            assert "--no-figures" in arguments
            folder = Path(working_directory) / "RESULTS"
            assert not any(
                path.name.endswith((".png", ".pdf", ".svg", ".pickle.gz"))
                for path in folder.rglob("*")
            )
            (record,) = folder.rglob("Results.json")
            saved = read_run_results(record)["results"]
            assert isinstance(saved, dict)
            assert saved["status"] == "complete"
            assert saved["products"] == ["Indoor", "Cinematic", "Racer", "Surveyor", "Spot-sprayer"]
            for number in range(1, 6):
                checkpoint = record.with_name(f"checkpoint-product-{number}.json")
                values = read_run_results(checkpoint)["results"]
                assert isinstance(values, dict) and values["status"] == "checkpoint"
                assert values["product_number"] == number
            assert isinstance(saved["figure_data"], dict)
            timings = saved["step_seconds"]
            assert isinstance(timings, dict) and "figures" not in timings
            # Direct execution imports the plotting module through a different path.
            # Redraw the saved data without another optimization or image export.
            redraw = subprocess.run(
                [sys.executable, str(script), "--redraw", str(record), "--no-show", "--no-save"],
                cwd=working_directory,
                env=env,
                capture_output=True,
                text=True,
            )
            assert redraw.returncode == 0, redraw.stdout + redraw.stderr
            assert "Redrawing the figures" in redraw.stdout
