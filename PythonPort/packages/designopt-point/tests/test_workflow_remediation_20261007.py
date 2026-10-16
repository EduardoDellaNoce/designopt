"""Check exact observation reuse, combined histories, plot views, and solver discovery.

Literal records keep objectives and constraints attached to known designs.
Analytic quadratics verify solver behavior.
All figure resources created by a test are released even when its assertion fails.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError, replace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from designopt.point import describe_solver, list_solvers, solve
from designopt.point.methods.pattern_search import PatternSearchOptions
from designopt.point.plotting import (
    AnimationController,
    PlotResult,
    plot_constraint_optimization_progress,
    plot_objective_value_progress_nd,
    plot_point_multiobjective_optimization_results,
    plot_point_optimization_contour_2d,
)
from designopt.point.problem import (
    ConstraintValues,
    OptimizationProblem,
)
from designopt.point.results import (
    ConstrainedIteration,
    EvaluationCounts,
    IterationRecord,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)
from designopt.point.workflow_mapping import _ResponseCache
from designopt.point.workflow_wrappers import optimization_pattern_search_local_wrapper


@pytest.fixture(autouse=True)
def owned_figures() -> Iterator[None]:
    """Release new figures after each test while preserving existing caller figures."""
    existing = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def _result(dimension: int = 1) -> OptimizationResult:
    """Make one literal sphere step from coordinate 0.5 to coordinate 0.25."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.full(dimension, 0.5),
        np.zeros(dimension),
        np.ones(dimension),
    )
    return OptimizationResult(
        problem=problem,
        point=np.full(dimension, 0.25),
        objective_value=dimension * 0.0625,
        status=OptimizationStatus.STOPPED,
        success=False,
        message="controlled trace",
        n_iterations=5,
        counts=EvaluationCounts(),
        initial_point=np.full(dimension, 0.5),
        initial_objective_value=dimension * 0.25,
        history=(
            IterationRecord(
                iteration=5, point=np.full(dimension, 0.25), objective_value=dimension * 0.0625
            ),
        ),
    )


def _constrained_result(dimension: int) -> OptimizationResult:
    """Mix an ordinary record with constrained records at sparse iteration identifiers."""
    result = _result(dimension)
    return replace(
        result,
        history=(
            IterationRecord(iteration=1, point=np.full(dimension, 0.7), objective_value=49.0),
            ConstrainedIteration(
                iteration=5,
                point=np.full(dimension, 0.5),
                objective_value=25.0,
                constraints=ConstraintValues(np.array([[0.2]]), np.empty((1, 0))),
            ),
            ConstrainedIteration(
                iteration=9,
                point=np.full(dimension, 0.25),
                objective_value=6.25,
                constraints=ConstraintValues(np.array([[-0.1]]), np.empty((1, 0))),
            ),
        ),
        n_iterations=9,
    )


def _pareto_result() -> MultiobjectiveOptimizationResult:
    """Provide two literal tradeoffs and a larger visible population."""
    return MultiobjectiveOptimizationResult(
        problem=_result().problem,
        pareto_designs=np.array([[0.75], [0.25]]),
        pareto_objectives=np.array([[0.75, 0.25], [0.25, 0.75]]),
        status=OptimizationStatus.STOPPED,
        success=False,
        message="controlled tradeoffs",
        n_iterations=0,
        counts=EvaluationCounts(),
        final_population=np.array([[0.0], [0.5], [1.0]]),
        final_population_objectives=np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]),
        final_population_constraints=ConstraintValues.empty(3),
    )


def test_indexed_cache_reuses_reordered_observations_with_equal_signed_zero() -> None:
    """Reordering unique rows preserves their original measurements and completed model count."""
    cache = _ResponseCache(
        lambda points: (np.array([[11.0], [12.0], [13.0]]), np.empty((3, 0)), None),
        np.array([[0.0, 0.0]]),
        np.array([False, False]),
        "none",
        None,
    )
    cache.evaluate([[0.0, 2.0], [1.0, 3.0], [2.0, 4.0]])
    selected = cache.evaluate([[2.0, 4.0], [-0.0, 2.0], [1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_allclose(selected.performance, [[13.0], [11.0], [12.0], [13.0]], atol=1e-12)
    assert cache.number_of_evaluations == 3
    assert not cache.history


def test_sequential_history_uses_completed_search_work_after_retention_cap() -> None:
    """A capped search history cannot restart or shorten the refinement time coordinate."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.37) ** 2, [0.9], [0.0], [1.0]
    )
    result = optimization_pattern_search_local_wrapper(
        problem,
        pattern_search_options=PatternSearchOptions(max_iterations=4, history_limit=1),
        find_feasible_initial_point=False,
        return_best_feasible=False,
    )
    assert result.search_result.n_iterations > len(result.search_result.history)
    assert result.refinement_result.history
    combined = result.history[len(result.search_result.history) :]
    for joined, local in zip(combined, result.refinement_result.history, strict=True):
        assert joined.iteration - local.iteration == result.search_result.n_iterations
        np.testing.assert_allclose(joined.point, local.point, atol=1e-12)
    assert np.all(np.diff([item.iteration for item in result.history]) > 0)
    np.testing.assert_allclose(result.point, [0.37], atol=1e-5)


@pytest.mark.parametrize("dimension", [1, 3])
def test_constraint_fallback_pairs_both_channels_with_sparse_records(dimension: int) -> None:
    """Filtering whole records keeps each objective and violation on its own iteration."""
    plotted = plot_constraint_optimization_progress(_constrained_result(dimension))
    assert isinstance(plotted, PlotResult)
    objective = plotted.axes[0].lines[0]
    violation = plotted.axes[1].lines[0]
    np.testing.assert_allclose(objective.get_xdata(), [5, 9], atol=1e-12)
    np.testing.assert_allclose(objective.get_ydata(), [25.0, 6.25], atol=1e-12)
    np.testing.assert_allclose(violation.get_xdata(), [5, 9], atol=1e-12)
    np.testing.assert_allclose(violation.get_ydata(), [0.2, 0.0], atol=1e-12)


def test_animated_constraint_history_keeps_mixed_record_alignment() -> None:
    """An ordinary frame has no violation; later constrained frames retain their stored IDs."""
    controller = plot_constraint_optimization_progress(
        _constrained_result(2), show_contour=False, show_constraint_boundaries=False, animate=True
    )
    assert isinstance(controller, AnimationController)
    controller.set_frame(1)
    violation = controller.figure.axes[1].lines[1]
    assert np.asarray(violation.get_xdata()).size == 0
    controller.set_frame(2)
    np.testing.assert_allclose(violation.get_xdata(), [5], atol=1e-12)
    np.testing.assert_allclose(violation.get_ydata(), [0.2], atol=1e-12)


def test_hidden_pareto_population_keeps_sorted_archive_front() -> None:
    """Without the population, the first line is the archive front sorted by objective one."""
    plotted = plot_point_multiobjective_optimization_results(
        _pareto_result(), show_population=False
    )
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_xdata(), [0.25, 0.75], atol=1e-12)
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_ydata(), [0.75, 0.25], atol=1e-12)


def test_panel_budget_selects_one_projection_for_high_dimensional_progress() -> None:
    """A two-panel budget keeps the objective history of a 34-variable result."""
    plotted = plot_objective_value_progress_nd(_result(34), show_contour=False, panel_budget=2)
    assert isinstance(plotted, PlotResult)
    np.testing.assert_allclose(plotted.axes[-1].lines[0].get_xdata(), [0, 5], atol=1e-12)
    np.testing.assert_allclose(plotted.axes[-1].lines[0].get_ydata(), [8.5, 2.125], atol=1e-12)


def test_history_only_panel_budget_performs_no_objective_queries() -> None:
    """Keep recorded objective history available when every projection is omitted."""

    def forbidden(points: np.ndarray) -> np.ndarray:
        """Reject unintended scientific work for omitted backgrounds."""
        raise AssertionError("history-only display must not query the objective")

    result = _result(34)
    plotted = plot_objective_value_progress_nd(
        replace(result, problem=replace(result.problem, objective=forbidden)),
        panel_budget=1,
    )
    assert isinstance(plotted, PlotResult)
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_ydata(), [8.5, 2.125], atol=1e-12)


@pytest.mark.parametrize("resolution,error", [(True, TypeError), (2.5, TypeError), (1, ValueError)])
def test_contour_background_rejects_invalid_resolution(
    resolution: object, error: type[Exception]
) -> None:
    """Invalid square-grid sizes fail before the objective background is evaluated."""
    with pytest.raises(error, match="contour_resolution"):
        plot_objective_value_progress_nd(_result(2), contour_resolution=resolution)


@pytest.mark.parametrize("object_array", [False, True])
@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("direct", [False, True])
def test_contour_boundaries_reject_original_complex_values(
    object_array: bool, imaginary: float, direct: bool
) -> None:
    """Complex representations cannot silently define a different real diagnostic function."""

    def objective(points: np.ndarray) -> np.ndarray:
        """Return a quadratic with the requested complex representation."""
        return np.asarray(
            np.sum(points**2, axis=1) + imaginary * 1j, dtype=object if object_array else complex
        )

    result = _result(2)
    with pytest.raises(ValueError, match="objective"):
        if direct:
            plot_point_optimization_contour_2d(
                objective, result.problem.bounds, grid_relative_step_size=0.5
            )
        else:
            plot_objective_value_progress_nd(
                replace(result, problem=replace(result.problem, objective=objective)),
                contour_resolution=3,
            )


def test_solver_descriptions_resolve_aliases_and_drive_a_bounded_solve() -> None:
    """Read-only discovery exposes usable option references without an attempted solve."""
    description = describe_solver("OPTIMIZATION_PATTERN_SEARCH_WRAPPER")
    assert description.name == "pattern-search"
    assert "optimization-pattern-search-wrapper" in description.aliases
    assert description.problem_family == "scalar"
    assert description.options_type is not None
    function, options_type = description.load()
    assert callable(function)
    assert options_type is not None
    options = options_type(max_iterations=0)
    result = solve(_result().problem, description, options=options)
    assert isinstance(result, OptimizationResult)
    assert result.n_iterations == 0
    with pytest.raises(FrozenInstanceError):
        description.name = "changed"
    scalar = list_solvers(problem_family="scalar")
    assert description.name in {item.name for item in scalar}
    assert all(item.problem_family == "scalar" for item in scalar)
    assert {"gauss-newton", "levenberg-marquardt"} <= {
        item.name for item in list_solvers(problem_family="residual")
    }


def test_discovery_rejects_unknown_names_and_problem_families() -> None:
    """Malformed discovery requests fail before any solver execution."""
    with pytest.raises(ValueError, match="solver"):
        describe_solver("missing-solver")
    with pytest.raises(ValueError, match="problem_family"):
        list_solvers(problem_family="unknown")
