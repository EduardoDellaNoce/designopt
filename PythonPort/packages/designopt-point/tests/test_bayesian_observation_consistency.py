"""Keep Bayesian objective and feasibility evidence in the same observation row.

Repeated coordinates can have different objective values and constraint residuals.
The selected result must retain one complete observation rather than combining
its objective with another row or a fresh constraint-only measurement.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable

import numpy as np
import pytest

from designopt.point.methods.bayesian_optimization import BayesianOptions, bayesian_optimization
from designopt.point.problem import (
    Bounds,
    EvaluationBudget,
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.results import OptimizationStatus


def _observation_stream(
    values: list[float], later_value: float
) -> Callable[[FloatArray], FloatArray]:
    """Return successive noisy measurements for each actual evaluated row.

    Use a local cursor and repeat later_value after the supplied observations.
    Coordinate equality does not imply observation equality for this stream.
    """
    offset = 0

    def evaluate(points: FloatArray) -> FloatArray:
        """Return the next supplied measurement for every requested design row."""
        nonlocal offset
        result = np.array(
            [
                values[index] if index < len(values) else later_value
                for index in range(offset, offset + len(points))
            ],
            dtype=float,
        )
        offset += len(points)
        return result

    return evaluate


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("threshold,successful", [(3.0, True), (0.5, False)])
@pytest.mark.parametrize("budgeted", [False, True])
def test_duplicate_coordinates_retain_the_selected_feasible_observation(
    reverse: bool, threshold: float, successful: bool, budgeted: bool
) -> None:
    """Select objective one with its feasible residual in either observation order.

    A later constraint-only measurement would reject the same coordinate.
    Final qualification must therefore use the selected row's original evidence.
    """
    objectives = [2.0, 1.0] if reverse else [1.0, 2.0]
    inequalities = [1.0, -1.0] if reverse else [-1.0, 1.0]
    problem = OptimizationProblem(
        _observation_stream(objectives, 100.0),
        [[0.0], [0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=_observation_stream(inequalities, 1.0)),
        evaluation_budget=EvaluationBudget(objective=2, constraints=2) if budgeted else None,
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            initial_evaluations=2,
            max_iterations=0,
            allow_repeated_evaluations=True,
            objective_threshold=threshold,
            history_limit=0,
        ),
    )
    np.testing.assert_allclose(result.point, [0.0], atol=1e-12)
    assert result.objective_value == pytest.approx(1.0, abs=1e-12)
    assert result.feasible
    assert result.success is successful
    assert result.converged is successful
    assert result.useful_completion
    assert result.status is (
        OptimizationStatus.OBJECTIVE_THRESHOLD if successful else OptimizationStatus.MAX_ITERATIONS
    )
    assert result.selected_observation_index == (1 if reverse else 0)
    np.testing.assert_allclose(result.selected_constraints.inequality, [[-1.0]], atol=1e-12)
    assert result.counts.objective == 2
    assert result.counts.constraints == 2


@pytest.mark.parametrize("history_limit", [None, 0])
def test_noisy_acquisition_repeat_preserves_an_earlier_feasible_incumbent(
    history_limit: int | None,
) -> None:
    """An infeasible later observation cannot replace an earlier feasible record.

    History retention changes saved acquisition records, not observation selection.
    """
    result = bayesian_optimization(
        OptimizationProblem(
            _observation_stream([1.0, 2.0], 100.0),
            [[0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(inequality=_observation_stream([-1.0, 1.0], 1.0)),
        ),
        options=BayesianOptions(
            initial_evaluations=1,
            max_iterations=1,
            trial_batch_size=1,
            allow_repeated_evaluations=True,
            history_limit=history_limit,
        ),
        sampling_function=lambda bounds, count, generator, phase: np.zeros((count, 1)),
        acquisition_optimizer=lambda objective, start, bounds, constraints: start,
    )
    assert result.objective_value == pytest.approx(1.0, abs=1e-12)
    assert result.feasible and result.useful_completion
    assert not result.success
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.selected_observation_index == 0
    np.testing.assert_allclose(result.selected_constraints.inequality, [[-1.0]], atol=1e-12)
    assert result.counts.objective == 2
    assert result.counts.constraints == 2
    assert result.n_iterations == 1


def test_infeasible_observation_is_not_certified_by_a_later_measurement() -> None:
    """Preserve infeasible evidence when a hypothetical later observation would pass.

    Feasibility belongs to the recorded objective and constraint observation.
    A constraint-only later measurement cannot certify its historical objective.
    """
    result = bayesian_optimization(
        OptimizationProblem(
            _observation_stream([1.0, 2.0], 100.0),
            [[0.0], [0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(inequality=_observation_stream([1.0, 2.0], -1.0)),
        ),
        options=BayesianOptions(
            initial_evaluations=2,
            max_iterations=0,
            allow_repeated_evaluations=True,
            objective_threshold=3.0,
        ),
    )
    assert result.objective_value == pytest.approx(1.0, abs=1e-12)
    assert not result.feasible
    assert not result.success and not result.useful_completion
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    np.testing.assert_allclose(result.selected_constraints.inequality, [[1.0]], atol=1e-12)


@pytest.mark.parametrize("override", [None, 1e-6])
def test_selected_observation_preserves_source_tolerance_or_explicit_override(
    override: float | None,
) -> None:
    """A configured global tolerance applies to selection and final qualification.

    Without an override, a residual of 5e-7 fails its source tolerance of 1e-10.
    With an explicit 1e-6 override, the same recorded observation is feasible.
    """
    result = bayesian_optimization(
        OptimizationProblem(
            lambda points: points[:, 0] ** 2,
            [[0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(
                inequality=lambda points: np.full(len(points), 5e-7), tolerance=1e-10
            ),
        ),
        options=BayesianOptions(
            initial_evaluations=1,
            max_iterations=0,
            objective_threshold=0.0,
            constraint_tolerance=override,
        ),
    )
    expected = override is not None
    assert result.feasible is expected
    assert result.success is expected
    assert result.useful_completion is expected


def test_duplicate_observations_keep_combined_equality_evidence() -> None:
    """Select the feasible equality row even when the infeasible row has lower objective.

    Equal coordinates do not permit swapping equality residuals between observations.
    """
    residuals = _observation_stream([0.0, 1.0], 1.0)

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return no inequalities and one noisy equality for every observation."""
        return np.empty((len(points), 0)), residuals(points)

    result = bayesian_optimization(
        OptimizationProblem(
            _observation_stream([2.0, 1.0], 100.0),
            [[0.0], [0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(combined=combined),
        ),
        options=BayesianOptions(
            initial_evaluations=2,
            max_iterations=0,
            allow_repeated_evaluations=True,
            objective_threshold=3.0,
        ),
    )
    assert result.objective_value == pytest.approx(2.0, abs=1e-12)
    assert result.feasible and result.success
    assert result.selected_constraints.inequality.shape == (1, 0)
    np.testing.assert_allclose(result.selected_constraints.equality, [[0.0]], atol=1e-12)
