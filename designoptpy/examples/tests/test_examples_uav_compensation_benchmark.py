# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the drone compensation campaign: stage costs, policy starts, and the results file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from designoptpy.core import coerce_evaluation
from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from examples.application_examples.uav_seed_search import uav_problem, uav_variant_evaluator
from examples.research_studies.benchmarking_solution_compensation_spaces import (
    DEFAULT_TOLERANCE,
    POLICY_NAMES,
    REUSE_TOLERANCE,
)
from examples.research_studies.uav_compensation_benchmark import (
    A_SPACE_MASK,
    FAST_FIRST_RUN,
    SAMPLING_BOX_LOWER,
    SAMPLING_BOX_UPPER,
    run,
    uav_policy_evaluators,
)

_LOWER = np.array(SAMPLING_BOX_LOWER)
_UPPER = np.array(SAMPLING_BOX_UPPER)
_MASK = np.array(A_SPACE_MASK)


def test_uav_compensation_fast_run_records_every_stage() -> None:
    """The fast run records its budgets, stage rows, clipped policy start, and valid witnesses."""
    study = run(**FAST_FIRST_RUN, results_folder=None, show_figures=False)
    budgets = study.solver_budgets
    for limits, expected in (
        # 13 variables for the initialization and the preparation, 3 for the compensation.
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
    # The clipped start lets the run complete although the optimized design can lie outside the box.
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
        # A witness keeps the A-space values of its row and is valid under a new evaluator.
        np.testing.assert_array_equal(witness.design[_MASK], samples[row])
        evaluation = coerce_evaluation(evaluator.evaluate(witness.design[None, :]), 1)
        assert np.all(evaluation.performance_deficit <= 0)
        assert np.all(evaluation.physical_feasibility_deficit <= 0)


def test_uav_policies_follow_the_reference_start_rules() -> None:
    """The three policy evaluators get their reference starts, reuse, and stopping rules."""
    base = uav_variant_evaluator(uav_problem(), 1)
    center = _LOWER / 2 + _UPPER / 2
    prepared = np.vstack([center, center + 0.1 * (_UPPER - center)])
    evaluators = uav_policy_evaluators(base, prepared, center)
    assert tuple(evaluators) == POLICY_NAMES
    old, mode_a, mode_b = (evaluators[name] for name in POLICY_NAMES)
    # Old reuses no design and stops at the objective limit 0; ModeA reuses one valid design and
    # ModeB every design, both with the looser tolerance.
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

    # Without prepared designs, no policy gets stored designs or additional starts.
    empty = uav_policy_evaluators(base, np.empty((0, 13)), center)
    assert empty["Old"].additional_initial_designs is None
    assert empty["ModeA"].precomputed_optimal_sample is None
    assert empty["ModeB"].precomputed_optimal_sample is None


def test_uav_compensation_run_folder_holds_the_figure_and_results(tmp_path: Path) -> None:
    """A saved two-run study holds the figure files and a complete ``Results.json``."""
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
    "keywords,error,match",
    [
        ({"n_runs": 0}, ValueError, r"^n_runs must"),
        ({"n_witness_samples": -1}, ValueError, r"^n_witness_samples must"),
        ({"seed": 2**32}, ValueError, r"^seed must"),
        ({"compensation_max_evaluations": 0}, ValueError, r"^compensation_max_evaluations must"),
        (
            {"policy_maximum_optimizations": (1, 1)},
            TypeError,
            r"^policy_maximum_optimizations must",
        ),
        (
            {"policy_maximum_optimizations": (-1, None, 3)},
            ValueError,
            r"^policy_maximum_optimizations\[0\] must",
        ),
        ({"n_preparation_starts": True}, TypeError, r"^n_preparation_starts must"),
        ({"feasibility_data_folder": "missing"}, FileNotFoundError, r"^feasibility_data_folder is"),
        ({"show_figures": "yes"}, TypeError, r"^show_figures must"),
    ],
)
def test_uav_compensation_rejects_invalid_settings_before_the_run_folder(
    tmp_path: Path, keywords: dict[str, object], error: type[Exception], match: str
) -> None:
    """Each invalid setting raises its own named error before the run folder exists."""
    if "feasibility_data_folder" in keywords:
        keywords = {"feasibility_data_folder": tmp_path / "missing"}
    with pytest.raises(error, match=match):
        # The invalid setting replaces show_figures=False, so no keyword repeats.
        settings = {"show_figures": False, **keywords}
        run(results_folder=tmp_path / "results", **settings)  # type: ignore[arg-type]
    assert not (tmp_path / "results").exists()
