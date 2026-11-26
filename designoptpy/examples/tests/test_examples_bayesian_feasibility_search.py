# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the Bayesian feasibility lesson on the problem with a forbidden interval.

The lesson minimizes ``(x - 0.5)^2`` on ``[0, 1]`` outside the open interval ``(0.3, 0.7)``. Its
exact feasible optima have the objective ``0.04``.
"""

from __future__ import annotations

import json
from pathlib import Path

from examples.simple_examples.bayesian_feasibility_search import run


def test_bayesian_feasibility_lesson_finds_a_feasible_observation(tmp_path: Path) -> None:
    """The lesson seeks feasibility first and ends at a feasible design near an optimum.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary parent of the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Both initial designs lie in the forbidden interval, so the first iteration has no feasible
    observation and scores the probability of feasibility alone. With ten acquisition starts the
    search still reaches the feasible set; the bound ``0.05`` admits ``x`` in ``[0.2764, 0.3]``
    or ``[0.7, 0.7236]``. The run folder holds the figure and ``Results.json`` with the score
    kind of each iteration.

    Regression: the lesson does not reach the feasible set, it no longer shows the
    feasibility-seeking iteration, or its saved run lacks a file.
    """
    result = run(trial_batch_size=10, results_folder=tmp_path, show_figures=False)
    assert result.feasible is True
    assert result.objective_value <= 0.05
    assert result.history[0].acquisition_kind == "feasibility"  # type: ignore[attr-defined]
    (run_folder,) = (tmp_path / "bayesian_feasibility_search").iterdir()
    assert (run_folder / "bayesian_observations.png").is_file()
    document = json.loads((run_folder / "Results.json").read_text(encoding="utf-8"))
    assert document["run_name"] == "bayesian_feasibility_search"
    assert document["results"]["acquisition_kinds"][0] == "feasibility"
    assert document["settings"]["trial_batch_size"] == 10
