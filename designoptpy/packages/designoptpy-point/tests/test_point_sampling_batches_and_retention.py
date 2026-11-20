# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check lazy batch generation, the zero row budget, and dropped arrays of direct sampling.

Lazy sampling generates the rows of a batch just before the batch is evaluated, so a stop leaves
later rows ungenerated. A zero row budget evaluates nothing and reports a budget stop.
``retain_populations=False`` drops the evaluated arrays but keeps the selected observation.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest
from numpy.random import Generator
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    SamplingOptions,
    SamplingResult,
    sampling_optimization,
)

# Rows of the deterministic sampler of the lazy-batch case, in the order of the sampler calls.
_SAMPLER_ROWS = (1.5, 1.0, 0.5, 0.2, 0.1, 0.0, -0.5, -1.0, 3.0)


def _sampled_run(*, lazy_sampling: bool) -> tuple[list[int], FloatArray, SamplingResult]:
    """Run the lazy-batch case with a sampler that returns the next rows of a fixed list.

    Parameters
    ----------
    lazy_sampling : bool
        Value of ``SamplingOptions.lazy_sampling``.

    Returns
    -------
    tuple[list[int], FloatArray, SamplingResult]
        The row count of each sampler request, the evaluated objective batches stacked in call
        order with shape (n_rows, 1), and the sampling result.
    """
    requests: list[int] = []
    evaluated: list[FloatArray] = []
    rows = iter(_SAMPLER_ROWS)

    def sampler(
        _problem: OptimizationProblem,
        count: int,
        _generator: Generator,
        _options: Mapping[str, object],
    ) -> FloatArray:
        """Record the requested row count and return the next rows of the fixed list.

        Parameters
        ----------
        _problem : OptimizationProblem
            Sampled problem; this deterministic sampler does not read it.
        count : int
            Requested row count.
        _generator : Generator
            Running generator; this sampler draws nothing from it.
        _options : Mapping[str, object]
            Sampler options; empty here.

        Returns
        -------
        FloatArray
            The next ``count`` values of the fixed list, shape (count, 1).
        """
        requests.append(count)
        return np.array([[next(rows)] for _ in range(count)])

    def objective(points: FloatArray) -> FloatArray:
        """Record one evaluated batch and return ``x0**2``.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 1).

        Returns
        -------
        FloatArray
            Squared coordinate of each row, shape (n_rows,).
        """
        evaluated.append(points.copy())
        return points[:, 0] ** 2

    problem = OptimizationProblem.from_bounds(objective, [[2.0]], [-1.0], [3.0])
    result = sampling_optimization(
        problem,
        options=SamplingOptions(
            max_evaluations=10,
            batch_size=4,
            objective_threshold=0.05,
            lazy_sampling=lazy_sampling,
        ),
        sampling_function=sampler,
    )
    return requests, np.vstack(evaluated), result


def test_lazy_sampling_calls_the_sampler_only_for_evaluated_batches() -> None:
    """Lazy sampling asks the sampler only for the missing rows of each evaluated batch.

    No explicit inputs. The case is also the cross-implementation reference vector
    ``G096-lazy-sampling-batches.json``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The initial design ``[2.0]`` fills one row of the first batch of four, so the lazy sampler
    receives a request for three rows, ``[1.5, 1.0, 0.5]``. Their best value 0.25 is above the
    threshold 0.05. The second batch requests four rows, ``[0.2, 0.1, 0.0, -0.5]``, and ``0.0``
    reaches the threshold, so the run stops before a third batch exists. The eager run asks for
    all nine generated rows at once and evaluates the same eight rows. The selected row 0.0 is the
    seventh processed row, index 6.

    Regression: lazy sampling generates rows of batches that never run.
    """
    expected_rows = [[2.0], [1.5], [1.0], [0.5], [0.2], [0.1], [0.0], [-0.5]]
    for lazy, expected_requests in ((True, [3, 4]), (False, [9])):
        requests, evaluated, result = _sampled_run(lazy_sampling=lazy)
        assert requests == expected_requests
        assert_array_equal(evaluated, expected_rows)
        assert_array_equal(result.evaluated_points, expected_rows)
        assert_array_equal(
            result.evaluated_objectives,
            np.square(expected_rows)[:, 0],
        )
        assert result.n_iterations == 2
        assert result.status is OptimizationStatus.OBJECTIVE_THRESHOLD
        assert_array_equal(result.point, [0.0])
        assert result.selected_observation_index == 6


def test_lazy_default_sampler_evaluates_the_eager_rows() -> None:
    """The default uniform sampler gives the same rows in per-batch calls and in one call.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    ``Generator.uniform`` with per-coordinate bounds draws one value per coordinate in row order.
    Ten rows in batches of 4, 4, and 2 therefore consume the stream exactly as one call for ten
    rows does, so the evaluated rows are bit-identical.

    Regression: the default sampler changes its draws in lazy mode.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), np.empty((0, 2)), [-1.0, 0.0], [1.0, 5.0]
    )
    results = [
        sampling_optimization(
            problem,
            options=SamplingOptions(max_evaluations=10, batch_size=4, rng=3, lazy_sampling=lazy),
        )
        for lazy in (False, True)
    ]
    assert results[0].evaluated_points is not None
    assert results[0].evaluated_points.shape == (10, 2)
    assert_array_equal(results[1].evaluated_points, results[0].evaluated_points)
    assert_array_equal(results[1].point, results[0].point)


def test_lazy_sampling_rejects_explicit_points() -> None:
    """Lazy sampling with explicit points is an input error.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Explicit points supply every row, so lazy sampling would have no effect.

    Regression: an option with no effect is accepted.
    """
    with pytest.raises(ValueError, match="lazy_sampling applies to generated rows"):
        SamplingOptions(points=[[0.0]], lazy_sampling=True)


def test_zero_sampling_budget_calls_no_model_and_reports_a_budget_stop() -> None:
    """A zero row budget calls no model and no sampler and returns a placeholder design.

    No explicit inputs. The cases are also the reference vector
    ``G097-zero-budget-sampling.json``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    With explicit points the placeholder is the first supplied point, 0.5. With generated rows
    it is the projected bound midpoint ``0.5 * 0 + 0.5 * 2 = 1``. Both have a NaN objective, so
    the accounting boundary reports ``feasible=None`` without a constraint query.

    Regression: a zero budget runs a model or a sampler, or is rejected.
    """
    calls: list[str] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the call and return ``x0``.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 1).

        Returns
        -------
        FloatArray
            First coordinate of each row, shape (n_rows,).
        """
        calls.append("objective")
        return points[:, 0]

    def inequality(points: FloatArray) -> FloatArray:
        """Record the call and return ``x0 - 1.5``.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 1).

        Returns
        -------
        FloatArray
            Inequality residual of each row, shape (n_rows,).
        """
        calls.append("constraint")
        return points[:, 0] - 1.5

    def sampler(
        _problem: OptimizationProblem,
        count: int,
        _generator: Generator,
        _options: Mapping[str, object],
    ) -> FloatArray:
        """Record the call and return zero rows of the requested count.

        Parameters
        ----------
        _problem : OptimizationProblem
            Sampled problem; not read.
        count : int
            Requested row count.
        _generator : Generator
            Running generator; not read.
        _options : Mapping[str, object]
            Sampler options; not read.

        Returns
        -------
        FloatArray
            Zeros, shape (count, 1).
        """
        calls.append("sampler")
        return np.zeros((count, 1))

    constraints = NonlinearConstraints(inequality=inequality)
    explicit_problem = OptimizationProblem.from_bounds(
        objective, [[0.5]], [0.0], [2.0], constraints=constraints
    )
    generated_problem = OptimizationProblem.from_bounds(
        objective, np.empty((0, 1)), [0.0], [2.0], constraints=constraints
    )
    explicit = sampling_optimization(
        explicit_problem,
        options=SamplingOptions(points=[[0.5], [1.0]], max_evaluations=0),
        sampling_function=sampler,
    )
    generated = sampling_optimization(
        generated_problem, options=SamplingOptions(max_evaluations=0), sampling_function=sampler
    )
    assert calls == []
    for result, placeholder in ((explicit, [0.5]), (generated, [1.0])):
        assert result.status is OptimizationStatus.MAX_EVALUATIONS
        assert result.success is False
        assert result.feasible is None
        assert result.n_iterations == 0
        assert np.isnan(result.objective_value)
        assert np.isnan(result.initial_objective_value)
        assert result.selected_observation_index is None
        assert result.selected_constraints.sample_count == 0
        assert result.counts.objective == 0 and result.counts.constraints == 0
        assert result.history == ()
        assert_array_equal(result.point, placeholder)
        assert result.evaluated_points is not None
        assert result.evaluated_points.shape == (0, 1)
    assert explicit.initial_rng_state is None
    assert generated.initial_rng_state is not None
    with pytest.raises(ValueError, match="initial designs cannot exceed max_evaluations"):
        sampling_optimization(explicit_problem, options=SamplingOptions(max_evaluations=0))


def test_unretained_sampling_keeps_the_incumbent_counts_and_qualification() -> None:
    """Dropping the evaluated arrays keeps the selected observation and every result signal.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    ``(x - 1)**2`` at the points 0, 0.5, 1, and 1.5 gives 1, 0.25, 0, and 0.25. The constraint
    ``x - 1.2 <= 0`` holds at the first three points, so the selected observation is the point 1,
    processing index 2, in the second batch of two. The accounting boundary qualifies it from
    ``selected_constraints`` also without the arrays, so ``feasible`` and the counts agree.

    Regression: dropping the arrays changes the result or breaks final qualification.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.2),
    )
    retained, dropped = (
        sampling_optimization(
            problem,
            options=SamplingOptions(
                points=[[0.0], [0.5], [1.0], [1.5]], batch_size=2, retain_populations=keep
            ),
        )
        for keep in (True, False)
    )
    assert dropped.evaluated_points is None
    assert dropped.evaluated_objectives is None
    assert dropped.evaluated_constraints is None
    assert retained.evaluated_points is not None
    assert_array_equal(dropped.point, retained.point)
    assert_array_equal(dropped.point, [1.0])
    assert dropped.objective_value == retained.objective_value == 0.0
    assert dropped.status is retained.status is OptimizationStatus.EVALUATIONS_COMPLETED
    assert dropped.feasible is retained.feasible is True
    assert dropped.counts == retained.counts
    assert dropped.n_iterations == retained.n_iterations == 2
    assert dropped.selected_observation_index == retained.selected_observation_index == 2
    assert_allclose(dropped.selected_constraints.inequality, [[-0.2]], rtol=1e-12)
    assert_array_equal(
        dropped.selected_constraints.inequality, retained.selected_constraints.inequality
    )
    assert_array_equal(dropped.initial_point, retained.initial_point)
    assert dropped.initial_objective_value == retained.initial_objective_value == 1.0
