# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the drone compensation campaign: stage costs, policy starts, and the results file.

The shared stages count their model rows apart from the policies. Every policy starts from the
projection of the initial design onto the sampling box, which bounds every search. The three
policies differ only in their reuse and stopping rules. A saved run holds the figure and a
complete results file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from designoptpy.core import coerce_evaluation
from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from examples.application_examples.uav_seed_search import uav_problem, uav_variant_evaluator
from examples.research_studies.uav_compensation_benchmark import (
    A_SPACE_MASK,
    FAST_FIRST_RUN,
    SAMPLING_BOX_LOWER,
    SAMPLING_BOX_UPPER,
    run,
    uav_policy_evaluators,
)
from examples.simple_examples.benchmarking_solution_compensation_spaces import (
    DEFAULT_TOLERANCE,
    POLICY_NAMES,
    REUSE_TOLERANCE,
)

_LOWER = np.array(SAMPLING_BOX_LOWER)
_UPPER = np.array(SAMPLING_BOX_UPPER)
_MASK = np.array(A_SPACE_MASK)


def test_uav_compensation_fast_run_records_every_stage() -> None:
    """Run the fast settings and check the budgets, the stage rows, the start, and the run.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The limits of ``FAST_FIRST_RUN`` reach each stage: 13 variables for the initialization and
    the preparation, 3 for the compensation. The shared rows are the initialization rows, one
    center-check row, and the preparation rows. The policy start is the clipped initial design,
    so the run completes although the optimized design can lie outside the box. A witness, if
    any, keeps the A-space values of its row and is valid under a new evaluator.

    Regression: lost stage costs, limits not forwarded, samples outside the sampling box, or a
    policy start outside the box (the evaluator error of an unprojected start).
    """
    study = run(**FAST_FIRST_RUN, results_folder=None, show_figures=False)
    budgets = study.solver_budgets
    for limits, expected in (
        (budgets.initialization, (1, 30, 13)),
        (budgets.preparation, (1, 30, 13)),
        (budgets.compensation, (1, 12, 3)),
    ):
        assert (limits.max_iterations, limits.max_evaluations, limits.number_of_variables) == (
            expected
        )
    assert budgets.preparation_starts == 1
    assert budgets.policy_maximum_optimizations == (1, 1, 1)

    shared = study.shared_work
    assert shared.initialization_evaluations <= 30
    assert shared.center_check_evaluations == 1
    assert shared.number_of_evaluations == (
        shared.initialization_evaluations + 1 + study.benchmark.preparation.number_of_evaluations
    )
    assert (shared.initial_design_source == "center") == shared.center_valid
    assert np.all(shared.policy_start >= _LOWER) and np.all(shared.policy_start <= _UPPER)
    np.testing.assert_array_equal(
        shared.policy_start, np.clip(shared.initial_design, _LOWER, _UPPER)
    )
    np.testing.assert_array_equal(
        np.flatnonzero(shared.policy_start != shared.initial_design), shared.projected_columns
    )

    assert len(study.benchmark.runs) == 1
    first = study.benchmark.runs[0]
    assert tuple(item.policy for item in first.policies) == POLICY_NAMES
    for item in first.policies:
        assert item.valid_count + item.failed_search_count == 1
    samples = first.a_space_samples
    assert np.all(samples >= _LOWER[_MASK]) and np.all(samples <= _UPPER[_MASK])
    assert int(first.witness_search.number_of_evaluations.sum()) <= 2
    evaluator = uav_variant_evaluator(uav_problem(), 1)
    for row, witness in enumerate(first.witness_search.witnesses):
        if witness is None:
            continue
        np.testing.assert_array_equal(witness.design[_MASK], samples[row])
        evaluation = coerce_evaluation(evaluator.evaluate(witness.design[None, :]), 1)
        assert np.all(evaluation.performance_deficit <= 0)
        assert np.all(evaluation.physical_feasibility_deficit <= 0)


def test_uav_policies_follow_the_reference_start_rules() -> None:
    """Build the three policy evaluators and check their starts, reuse, and stopping rules.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Old reuses no evaluated design, starts from the B-space columns of the prepared designs,
    and stops at the objective limit 0 with the default score. ModeA reuses one stored valid
    design and ModeB every stored design; both use the looser tolerance. All three are bounded
    by the sampling box and start from the B-space columns of the given start. Without prepared
    designs, no policy gets stored designs or additional starts.

    Regression: a policy with another start, reuse, or stopping rule.
    """
    base = uav_variant_evaluator(uav_problem(), 1)
    center = _LOWER / 2 + _UPPER / 2
    prepared = np.vstack([center, center + 0.1 * (_UPPER - center)])
    evaluators = uav_policy_evaluators(base, prepared, center)
    assert tuple(evaluators) == POLICY_NAMES
    old, mode_a, mode_b = (evaluators[name] for name in POLICY_NAMES)
    assert old.use_closest_evaluated is False
    assert old.additional_initial_designs is not None
    np.testing.assert_array_equal(old.additional_initial_designs, prepared[:, 10:])
    assert old.maximum_optimizations is None
    assert old.optimizer.objective_limit == 0.0  # type: ignore[attr-defined]
    assert old.optimizer.tolerance == DEFAULT_TOLERANCE  # type: ignore[attr-defined]
    assert old.scoring.score_good is None
    assert mode_a.maximum_closest_evaluated == 1
    assert mode_a.include_invalid_in_closest is False
    assert mode_a.precomputed_optimal_sample is not None
    np.testing.assert_array_equal(mode_a.precomputed_optimal_sample, prepared)
    assert mode_a.optimizer.tolerance == REUSE_TOLERANCE  # type: ignore[attr-defined]
    assert mode_b.maximum_closest_evaluated is None
    assert mode_b.include_invalid_in_closest is True
    assert mode_b.maximum_optimizations == 3
    for evaluator in evaluators.values():
        np.testing.assert_array_equal(evaluator.design_space_lower, _LOWER)
        np.testing.assert_array_equal(evaluator.design_space_upper, _UPPER)
        assert evaluator.append_new_closest is False
        assert evaluator.b_space_initial_design is not None
        np.testing.assert_array_equal(evaluator.b_space_initial_design, center[10:])

    empty = uav_policy_evaluators(base, np.empty((0, 13)), center)
    assert empty["Old"].additional_initial_designs is None
    assert empty["ModeA"].precomputed_optimal_sample is None
    assert empty["ModeB"].precomputed_optimal_sample is None


def test_uav_compensation_run_folder_holds_the_figure_and_results(tmp_path: Path) -> None:
    """Save two fast runs and read back the figure files and the complete results file.

    Parameters
    ----------
    tmp_path : Path
        Folder that receives the run folder.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The final write of ``Results.json`` holds both runs, the facets of the five catalogue
    hulls, and the caps as integers.

    Regression: a missing record part or an incomplete final ``Results.json``.
    """
    study = run(**{**FAST_FIRST_RUN, "n_runs": 2}, results_folder=tmp_path, show_figures=False)
    assert study.run_folder is not None
    names = {path.name for path in study.run_folder.iterdir()}
    assert {
        "Console Output.txt",
        "Cinematic-ModelEvaluations.png",
        "Cinematic-ModelEvaluations.pdf",
        RUN_RESULTS_FILE,
    } <= names
    document = read_run_results(study.run_folder / RUN_RESULTS_FILE)
    results = document["results"]
    settings = document["settings"]
    assert isinstance(results, dict) and isinstance(settings, dict)
    assert results["complete"] is True
    benchmark = results["benchmark"]
    problem = results["problem"]
    budgets = results["solver_budgets"]
    assert isinstance(benchmark, dict) and isinstance(problem, dict) and isinstance(budgets, dict)
    runs = benchmark["runs"]
    facets = problem["catalogue_facets"]
    compensation = budgets["compensation"]
    assert isinstance(runs, list) and isinstance(facets, dict) and isinstance(compensation, dict)
    assert len(runs) == 2
    assert set(facets) == {"motor", "frame", "esc", "battery", "propeller"}
    assert compensation["number_of_variables"] == 3
    assert settings["policy_maximum_optimizations"] == [1, 1, 1]


@pytest.mark.parametrize(
    "keywords",
    [
        {"n_runs": 0},
        {"n_witness_samples": -1},
        {"seed": 2**32},
        {"compensation_max_evaluations": 0},
        {"policy_maximum_optimizations": (1, 1)},
        {"policy_maximum_optimizations": (-1, None, 3)},
        {"n_preparation_starts": True},
        {"feasibility_data_folder": "missing"},
        {"show_figures": "yes"},
    ],
)
def test_uav_compensation_rejects_invalid_settings_before_the_run_folder(
    tmp_path: Path, keywords: dict[str, object]
) -> None:
    """Reject each invalid setting before the run folder exists and before model work.

    Parameters
    ----------
    tmp_path : Path
        Empty folder; the missing catalogue folder name is resolved inside it.
    keywords : dict
        One invalid keyword of :func:`run`.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Counts and limits are positive integers, the witness budget is nonnegative, the seed lies
    below ``2**32``, the caps are a tuple of three nonnegative integers or ``None``, a Boolean
    is not a count, and the catalogue folder must exist.

    Regression: invalid input that creates a run folder or starts model work.
    """
    if "feasibility_data_folder" in keywords:
        keywords = {"feasibility_data_folder": tmp_path / "missing"}
    with pytest.raises((TypeError, ValueError, FileNotFoundError)):
        run(results_folder=tmp_path / "results", show_figures=False, **keywords)  # type: ignore[arg-type]
    assert not (tmp_path / "results").exists()
