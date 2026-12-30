# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the first search decisions and the final bowl designs."""

from numpy.testing import assert_allclose

from designoptpy.point import BrentSearchResult, GradientOptimizationResult, LineSearchResult
from designoptpy.point.results import GradientIteration
from examples.optimization_algorithms.line_searches import (
    armijo,
    brent,
    golden_section,
    hager_zhang,
    more_thuente,
)


def _first_search(result: GradientOptimizationResult) -> LineSearchResult:
    """Check the complete descent and return its first line search."""
    assert result.success
    assert_allclose(result.point, [1.0, 2.0], atol=1e-5)
    first = result.history[0]
    assert isinstance(first, GradientIteration)
    assert_allclose(first.search_direction, [8, 8])
    search = first.line_search
    assert search is not None and search.accepted_trial is not None
    assert_allclose(search.accepted_trial.point, first.point)
    return search


def test_interval_searches_find_the_line_minimum() -> None:
    """Both interval searches must show how they combine sampling and a fitted parabola."""
    golden = _first_search(golden_section.run(results_folder=None, show_figures=False))
    assert_allclose(golden.step_size, 0.2)
    phases = {trial.search_type for trial in golden.iterations}
    assert {"bracketing", "sectioning", "quadratic_interpolation"} <= phases

    fitted = _first_search(brent.run(results_folder=None, show_figures=False))
    assert isinstance(fitted, BrentSearchResult) and fitted.interval_converged
    assert_allclose(fitted.step_size, 0.2)
    phases = {trial.search_type for trial in fitted.iterations}
    assert {"golden_section", "quadratic_interpolation"} <= phases


def test_armijo_rejects_an_improving_trial() -> None:
    """The first descent must show why a lower cost can fail the decrease test."""
    search = _first_search(armijo.run(results_folder=None, show_figures=False))
    assert any(
        trial.objective is not None and trial.objective < 20 for trial in search.iterations[1:-1]
    )
    assert search.step_size > 0.2


def test_wolfe_searches_refine_the_first_interval() -> None:
    """The two Wolfe lessons must reach their respective acceptance conditions."""
    strong = _first_search(more_thuente.run(results_folder=None, show_figures=False))
    assert strong.acceptance_condition == "strong-wolfe"
    assert any(trial.search_type == "interpolation" for trial in strong.iterations)
    ordinary = _first_search(hager_zhang.run(results_folder=None, show_figures=False))
    assert ordinary.acceptance_condition == "wolfe"
    assert any(trial.search_type == "secant" for trial in ordinary.iterations)


def test_hidden_decrease_passes_approximate_wolfe() -> None:
    """The second Hager-Zhang example must exercise the relaxed test."""
    search = hager_zhang.rounded_search()
    assert search.acceptance_condition == "approximate-wolfe"
    assert search.accepted_trial is not None
    assert search.accepted_trial.objective == search.iterations[0].objective
    assert search.accepted_trial.directional_derivative == 0.0
