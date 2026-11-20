# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the decomposition records that population methods and Nelder-Mead retain on request.

``retain_evaluations=True`` keeps one ``ObjectiveEvaluation`` per evaluated row. Each record must
explain the value at the same index, and retention must not change the search.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    CovarianceMatrixAdaptationOptions,
    DifferentialEvolutionOptions,
    EvaluationOptions,
    GeneticAlgorithmOptions,
    NelderMeadIteration,
    NelderMeadOptions,
    NonlinearConstraints,
    OptimizationProblem,
    ParticleSwarmOptions,
    PopulationOptimizationResult,
    covariance_matrix_adaptation,
    differential_evolution,
    genetic_algorithm,
    nelder_mead,
    particle_swarm,
)
from designoptpy.point.methods.differential_evolution import DifferentialEvolutionIteration
from designoptpy.point.results import ObjectiveEvaluation, PopulationIteration


def _constrained_sphere(initial_design: FloatArray) -> OptimizationProblem:
    """Return the bounded two-variable sphere with the constraint ``x0 + x1 - 1 <= 0``.

    Parameters
    ----------
    initial_design : FloatArray
        Initial design rows, shape (n_rows, 2).

    Returns
    -------
    OptimizationProblem
        Problem on ``[-2, 2]^2`` with objective ``x0**2 + x1**2``.
    """
    return OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        initial_design,
        [-2.0, -2.0],
        [2.0, 2.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: points[:, 0] + points[:, 1] - 1.0
        ),
    )


def _run(method: str, retain: bool) -> PopulationOptimizationResult:
    """Run one population method on the constrained sphere with a scalar merit.

    Parameters
    ----------
    method : str
        ``"differential-evolution"``, ``"particle-swarm"``, ``"genetic-algorithm"``, or
        ``"cma-es"``.
    retain : bool
        Value of ``retain_evaluations``.

    Returns
    -------
    PopulationOptimizationResult
        Result of a seeded run of three iterations with ``rng=8``.
    """
    evaluation = EvaluationOptions(penalty_constant=0.5)
    if method == "cma-es":
        return covariance_matrix_adaptation(
            _constrained_sphere(np.array([[1.5, 1.5]])),
            options=CovarianceMatrixAdaptationOptions(
                population_size=6,
                max_iterations=3,
                rng=8,
                constraint_selection="scalar-merit",
                evaluation=evaluation,
                retain_evaluations=retain,
            ),
        )
    problem = _constrained_sphere(np.empty((0, 2)))
    if method == "differential-evolution":
        return differential_evolution(
            problem,
            options=DifferentialEvolutionOptions(
                population_size=6,
                max_iterations=3,
                rng=8,
                constraint_selection="scalar-merit",
                evaluation=evaluation,
                retain_evaluations=retain,
            ),
        )
    if method == "particle-swarm":
        return particle_swarm(
            problem,
            options=ParticleSwarmOptions(
                population_size=6,
                max_iterations=3,
                rng=8,
                constraint_selection="scalar-merit",
                evaluation=evaluation,
                retain_evaluations=retain,
            ),
        )
    return genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            population_size=6,
            max_iterations=3,
            rng=8,
            constraint_selection="scalar-merit",
            evaluation=evaluation,
            retain_evaluations=retain,
        ),
    )


_METHODS = ("differential-evolution", "particle-swarm", "genetic-algorithm", "cma-es")


def _assert_record_explains(
    record: ObjectiveEvaluation | None, point: FloatArray, value: float
) -> None:
    """Assert that one record belongs to a design and explains its value exactly.

    Parameters
    ----------
    record : ObjectiveEvaluation | None
        Retained record.
    point : FloatArray
        Aligned design, shape (n_variables,).
    value : float
        Aligned merit value.

    Returns
    -------
    None
        No return value. Assertions raise when the record does not explain the value.
    """
    assert record is not None
    assert_array_equal(record.point, point)
    assert record.objective == value


@pytest.mark.parametrize("method", _METHODS)
def test_population_records_explain_each_population_value(method: str) -> None:
    """Every retained record explains the population value, incumbent, or result at its index.

    Parameters
    ----------
    method : str
        Population method of the case.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The merit is ``x0**2 + x1**2 + max(x0 + x1 - 1, 0)**2 / 0.5`` under scalar-merit selection.
    A record is the decomposition of the observation behind the aligned value, so its ``point``
    is the aligned design and its ``objective`` is the aligned merit, bit for bit. Each record
    also holds the inequality row of its design and its squared penalty sum.

    Regression: a record does not explain its aligned value.
    """
    result = _run(method, True)
    assert result.initial_population_evaluations is not None
    assert len(result.initial_population_evaluations) == result.initial_population.shape[0]
    for record, point, value in zip(
        result.initial_population_evaluations,
        result.initial_population,
        result.initial_population_objectives,
        strict=True,
    ):
        _assert_record_explains(record, point, float(value))
        assert record is not None and record.constraints is not None
        excess = float(point[0] + point[1] - 1.0)
        assert record.constraints.inequality[0, 0] == pytest.approx(excess, abs=1e-15)
        assert record.inequality_penalty == pytest.approx(max(excess, 0.0) ** 2, rel=1e-14)
    _assert_record_explains(result.final_evaluation, result.point, result.objective_value)
    assert result.history
    for iteration in result.history:
        assert isinstance(iteration, PopulationIteration)
        _assert_record_explains(iteration.evaluation, iteration.point, iteration.objective_value)
        assert iteration.population_evaluations is not None
        for record, point, value in zip(
            iteration.population_evaluations,
            iteration.population,
            iteration.population_objectives,
            strict=True,
        ):
            _assert_record_explains(record, point, float(value))
        if isinstance(iteration, DifferentialEvolutionIteration):
            assert iteration.trial_evaluations is not None
            for record, trial in zip(
                iteration.trial_evaluations, iteration.trial_vectors, strict=True
            ):
                assert record is not None
                assert_array_equal(record.point, trial)


@pytest.mark.parametrize("method", _METHODS)
def test_retained_evaluations_change_no_search_result(method: str) -> None:
    """Retaining the records changes no design, value, status, count, or population.

    Parameters
    ----------
    method : str
        Population method of the case.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The records come from the same callback batches, and the record path computes the same merit
    formula, so the two seeded runs are bit-identical. Without retention every record field is
    None.

    Regression: retention changes the search or its cost.
    """
    retained, plain = _run(method, True), _run(method, False)
    assert_array_equal(retained.point, plain.point)
    assert retained.objective_value == plain.objective_value
    assert retained.status is plain.status
    assert retained.counts == plain.counts
    assert_array_equal(retained.final_population, plain.final_population)
    assert_array_equal(retained.final_population_objectives, plain.final_population_objectives)
    assert plain.initial_population_evaluations is None
    assert plain.final_evaluation is None
    for iteration in plain.history:
        assert isinstance(iteration, PopulationIteration)
        assert iteration.evaluation is None
        assert iteration.population_evaluations is None
        if isinstance(iteration, DifferentialEvolutionIteration):
            assert iteration.trial_evaluations is None


def test_nelder_mead_trial_records_align_with_trials() -> None:
    """Each Nelder-Mead trial record explains the trial at the same index.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The quadratic ``(x0 - 0.3)**2 + 2 * (x1 - 0.6)**2`` on the unit square runs five updates.
    Every evaluated trial of an update has one record, whose design and value are the trial
    point and its objective. The incumbent record of each update explains its best vertex, and
    the last one explains the value of the result.

    Regression: a trial record does not explain its trial, or the incumbent record is missing.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.3) ** 2 + 2.0 * (points[:, 1] - 0.6) ** 2,
        [[0.9, 0.1]],
        [0.0, 0.0],
        [1.0, 1.0],
    )
    result = nelder_mead(
        problem, options=NelderMeadOptions(max_iterations=5, retain_evaluations=True)
    )
    assert len(result.history) == 5
    for iteration in result.history:
        assert isinstance(iteration, NelderMeadIteration)
        assert iteration.trial_evaluations is not None
        assert len(iteration.trial_evaluations) == iteration.trial_points.shape[0]
        for record, point, value in zip(
            iteration.trial_evaluations,
            iteration.trial_points,
            iteration.trial_objectives,
            strict=True,
        ):
            _assert_record_explains(record, point, float(value))
        _assert_record_explains(iteration.evaluation, iteration.point, iteration.objective_value)
    last = result.history[-1].evaluation
    assert last is not None
    assert last.objective == result.objective_value


def test_skipped_objectives_have_no_record() -> None:
    """A design whose objective was skipped has no record; the evaluated designs have one.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The initial row ``[1.5, 1.5]`` violates ``x0 + x1 - 1 <= 0``, so
    ``skip_infeasible_objectives`` evaluates no objective there and its entry is None. The other
    initial rows are feasible and have records with their values.

    Regression: a skipped objective gets a record, or an evaluated one loses it.
    """
    problem = _constrained_sphere(np.array([[1.5, 1.5], [0.0, 0.0], [0.5, -0.5], [-1.0, 0.25]]))
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(
            population_size=4,
            max_iterations=2,
            rng=3,
            skip_infeasible_objectives=True,
            retain_evaluations=True,
        ),
    )
    records = result.initial_population_evaluations
    assert records is not None
    assert records[0] is None
    assert np.isposinf(result.initial_population_objectives[0])
    for record, point, value in zip(
        records[1:],
        result.initial_population[1:],
        result.initial_population_objectives[1:],
        strict=True,
    ):
        _assert_record_explains(record, point, float(value))
