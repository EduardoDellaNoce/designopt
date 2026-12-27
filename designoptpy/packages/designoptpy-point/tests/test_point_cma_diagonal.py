# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Separable covariance matrix adaptation evolution strategy (CMA-ES)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.point import (
    CovarianceMatrixAdaptationIteration,
    CovarianceMatrixAdaptationOptions,
    OptimizationProblem,
    OptimizationStatus,
    covariance_matrix_adaptation,
)
from designoptpy.point.benchmarks import sphere


def _scaled_sphere() -> OptimizationProblem:
    """Make the free coordinate widths span two orders of magnitude."""
    return OptimizationProblem.from_bounds(
        objective=sphere,
        initial_design=[0.8, 0, 8, 80],
        lower=[-1, 0, -10, -100],
        upper=[1, 0, 10, 100],
    )


def test_diagonal_covariance_learns_coordinate_scales() -> None:
    """The first variance changes scale the full update by (d + 2) / 3 for d free axes."""
    problem = _scaled_sphere()
    options = CovarianceMatrixAdaptationOptions(covariance="diagonal", rng=0)
    result = covariance_matrix_adaptation(problem, options=options)
    full = covariance_matrix_adaptation(
        problem, options=replace(options, covariance="full", max_iterations=1)
    )
    first, second = result.history[:2]
    reference = full.history[0]
    assert isinstance(first, CovarianceMatrixAdaptationIteration)
    assert isinstance(second, CovarianceMatrixAdaptationIteration)
    assert isinstance(reference, CovarianceMatrixAdaptationIteration)
    np.testing.assert_array_equal(first.free_indices, [0, 2, 3])
    np.testing.assert_array_equal(first.starting_covariance, np.ones(3))
    np.testing.assert_allclose(first.covariance, 1 + (5 / 3) * (np.diag(reference.covariance) - 1))
    np.testing.assert_array_equal(second.starting_covariance, first.covariance)
    assert not first.covariance.flags.writeable
    assert result.status is OptimizationStatus.CONVERGED
    np.testing.assert_allclose(result.point, np.zeros(4), atol=1e-6)
    for record in result.history:
        assert isinstance(record, CovarianceMatrixAdaptationIteration)
        assert np.all(record.covariance > 0)
        assert np.all(problem.bounds.contains(record.population))


def test_diagonal_convergence_uses_the_widest_axis() -> None:
    """A narrow last coordinate cannot stop sampling while the first is too wide."""
    options = CovarianceMatrixAdaptationOptions(
        covariance="diagonal",
        rng=0,
        point_tolerance=0.25,
        objective_tolerance=1e5,
        max_evaluations=8,
    )
    result = covariance_matrix_adaptation(_scaled_sphere(), options=options)
    record = result.history[0]
    assert isinstance(record, CovarianceMatrixAdaptationIteration)
    scales = record.step_size * np.sqrt(record.covariance)
    assert scales[-1] < options.point_tolerance < scales[0]
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == 8


def test_diagonal_restarts_reset_variances_and_limit_learning_rates() -> None:
    """A large restart population keeps a nonnegative weight on the previous variances."""
    options = CovarianceMatrixAdaptationOptions(
        covariance="diagonal",
        rng=2,
        restarts="ipop",
        max_restarts=1,
        population_size=64,
        point_tolerance=10,
        objective_tolerance=1e5,
    )
    result = covariance_matrix_adaptation(_scaled_sphere(), options=options)
    assert result.counts.objective == 1 + 64 + 128
    _, restart = result.history
    assert isinstance(restart, CovarianceMatrixAdaptationIteration)
    np.testing.assert_array_equal(restart.starting_covariance, np.ones(3))
    # With 128 offspring even the full rates sum to one. Both modes start the
    # restart from the identity, so their first updated variances must agree.
    full = covariance_matrix_adaptation(
        _scaled_sphere(), options=replace(options, covariance="full")
    )
    reference = full.history[-1]
    assert isinstance(reference, CovarianceMatrixAdaptationIteration)
    np.testing.assert_allclose(restart.covariance, np.diag(reference.covariance))


def test_diagonal_covariance_options() -> None:
    """Reject unknown covariance modes and reuse of nonexistent eigenpairs."""
    with pytest.raises(ValueError, match="covariance"):
        CovarianceMatrixAdaptationOptions(covariance="sparse")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reuse_eigendecomposition"):
        CovarianceMatrixAdaptationOptions(covariance="diagonal", reuse_eigendecomposition=True)
