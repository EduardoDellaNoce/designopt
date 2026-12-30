# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the tradeoff geometry and the distinction between predictions and measurements."""

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.point import pareto_hypervolume
from examples.optimization_algorithms.tier_13_multiple_objectives import (
    adaptive_geometry,
    decomposition_evolution,
    hypervolume_evolution,
    pareto_survival,
    scalarized_pareto_front,
    strength_pareto_evolution,
)
from examples.optimization_algorithms.tier_14_expensive_evaluations import (
    bayesian_optimization,
    multiobjective_bayesian_optimization,
    parego,
    radial_basis_optimization,
    random_forest_optimization,
    successive_halving,
    tree_parzen_estimator,
)


def test_front_searches_cover_the_segment_between_targets() -> None:
    """An archive near just one endpoint must fail the area check."""
    for lesson in (
        pareto_survival,
        adaptive_geometry,
        decomposition_evolution,
        hypervolume_evolution,
        strength_pareto_evolution,
    ):
        result = lesson.run(results_folder=None, show_figures=False)
        area = pareto_hypervolume(result.pareto_objectives, np.ones(2))
        assert area is not None and 0.75 < area <= 5 / 6
        assert_allclose(np.sqrt(result.pareto_objectives).sum(axis=1), 1, atol=0.1)


def test_scalarizations_select_distinct_tradeoffs() -> None:
    """Changing the aspiration point must shift the equal-weight solution."""
    limited, balanced, shifted = scalarized_pareto_front.run(
        results_folder=None, show_figures=False
    )
    for result, first_cost in (
        (limited, 0.25),
        (balanced, (3 - np.sqrt(5)) / 2),
        (shifted, ((np.sqrt(6) - 1) / 2) ** 2),
    ):
        expected = [first_cost, 1 - np.sqrt(first_cost)]
        assert np.any(np.all(np.isclose(result.pareto_objectives, expected), axis=1))


def test_surrogates_return_the_best_measurement() -> None:
    """The best predicted score must never replace a measured cost."""
    for lesson in (radial_basis_optimization, random_forest_optimization, tree_parzen_estimator):
        result = lesson.run(results_folder=None, show_figures=False)
        measured = (2 * result.observed_points[:, 0] - 1.25) ** 2
        assert_allclose(result.observed_values, measured)
        assert_allclose(result.objective_value, measured.min())
        assert result.objective_value < measured[:3].min()
    for search in bayesian_optimization.run(results_folder=None, show_figures=False):
        assert search.acquisition_rows > search.counts.objective
        assert_allclose(search.objective_value, (2 * search.point[0] - 1.25) ** 2)
        assert search.objective_value < 0.01


def test_archive_uses_only_measured_pairs() -> None:
    """A Bayesian trial must enter the front only after evaluation."""
    for lesson in (multiobjective_bayesian_optimization, parego):
        result = lesson.run(results_folder=None, show_figures=False)
        x = result.pareto_designs[:, 0]
        assert len(x) == result.counts.objective
        assert_allclose(result.pareto_objectives, np.column_stack((1 + x, 10 - x**2 / 9)))
        assert result.acquisition_rows > len(x)


def test_halving_compares_full_resource_measurements() -> None:
    """A cheap evaluation must not win the full-resource comparison."""
    result = successive_halving.run(results_folder=None, show_figures=False)
    full = np.concatenate([rung.values for rung in result.rungs if rung.resource == 4])
    assert_allclose(result.objective_value, full.min())
    assert_allclose(result.objective_value, (result.point[0] - 1) ** 2)
