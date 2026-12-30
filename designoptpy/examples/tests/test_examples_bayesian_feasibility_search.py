# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the Bayesian feasibility lesson on a problem with a forbidden interval."""

from __future__ import annotations

import json
from pathlib import Path

from examples.optimization_algorithms.tier_14_expensive_evaluations import (
    bayesian_feasibility_search,
)


def test_bayesian_feasibility_lesson_finds_a_feasible_observation(tmp_path: Path) -> None:
    """The lesson seeks feasibility first, ends feasible near an optimum, and saves its run."""
    # The lesson minimizes (x - 0.5)^2 on [0, 1] outside (0.3, 0.7); the exact optima have 0.04.
    # Both initial designs lie in the forbidden interval, so iteration 0 scores feasibility alone.
    result = bayesian_feasibility_search.run(
        trial_batch_size=10, results_folder=tmp_path, show_figures=False, save_gifs=False
    )
    assert result.feasible is True
    # The bound 0.05 admits x in [0.2764, 0.3] or [0.7, 0.7236].
    assert result.objective_value <= 0.05
    assert result.history[0].acquisition_kind == "feasibility"  # type: ignore[attr-defined]
    (run_folder,) = (tmp_path / "bayesian_feasibility_search").iterdir()
    assert (run_folder / "bayesian_observations.png").is_file()
    document = json.loads((run_folder / "Results.json").read_text(encoding="utf-8"))
    assert document["run_name"] == "bayesian_feasibility_search"
    assert document["results"]["acquisition_kinds"][0] == "feasibility"
    assert document["settings"]["trial_batch_size"] == 10
