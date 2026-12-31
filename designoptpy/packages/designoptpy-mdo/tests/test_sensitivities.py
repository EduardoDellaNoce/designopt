# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare numerical sensitivities with independent analyses and optimizations."""

import numpy as np
import pytest

from designoptpy import point
from designoptpy.core.arrays import FloatArray
from designoptpy.mdo.analysis import AnalysisOptions, analyze
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, Term
from designoptpy.mdo.sensitivities import optimal_sensitivity, total_derivatives
from designoptpy.point.adapters import ScipyMinimizeOptions


def test_coupled_derivatives_include_indirect_response_changes() -> None:
    """Compare direct and adjoint derivatives with new equilibria after each design perturbation."""
    x = Design("x", [2.0, 0.5])
    a, b = Output("a"), Output("b")
    model = Problem(
        (x,),
        (
            Discipline("first", lambda u: u[:, 0] ** 2 + u[:, 1] / 5, (x[0], b), (a,)),
            Discipline("second", lambda u: u[:, 0] * u[:, 1], (x[1], a), (b,)),
        ),
        objectives=(Term(lambda u: u.sum(axis=1), (a, b, x[0])),),
        inequalities=(Term(lambda u: -u, (b,)),),
        equalities=(Term(lambda u: u, (a,)),),
    )
    delta = 1e-4 * np.eye(2)
    designs = np.vstack((x.initial, x.initial + delta, x.initial - delta))
    equilibrium = analyze(
        model, designs, initial_couplings={a: 0, b: 0}, options=AnalysisOptions(tolerance=1e-13)
    )
    plus, minus = np.split(equilibrium.values[1:], 2)
    expected = ((plus - minus) / 2e-4).T
    for method in ("direct", "adjoint"):
        total = total_derivatives(equilibrium, method=method)
        assert total.outputs is not None
        np.testing.assert_allclose(total.outputs, expected[2:])
        np.testing.assert_allclose(total.objective, expected[[0, 2, 3]].sum(axis=0))
        np.testing.assert_allclose(total.inequalities, -expected[[3]])
        np.testing.assert_allclose(total.equalities, expected[[2]])
    short = total_derivatives(equilibrium, method="adjoint", include_outputs=False)
    assert short.outputs is None
    np.testing.assert_allclose(short.objective, expected[[0, 2, 3]].sum(axis=0))


def test_optimal_design_changes_with_a_moving_active_constraint() -> None:
    """A fixed lower bound and a moving constraint must contribute different derivatives."""

    def evaluate(x: FloatArray, p: FloatArray) -> tuple[float, FloatArray, FloatArray]:
        """Minimize a quadratic with one active constraint of each kind."""
        shifted = x - [2 * p[0], 0, -1, p[0] ** 2]
        return float(shifted @ shifted), x[:1] - p, x[:2].sum() - p

    lower = np.array([-np.inf, -np.inf, 0, -np.inf])

    def resolve(value: float) -> FloatArray:
        """Reoptimize the perturbed quadratic without sensitivity information."""
        problem = point.OptimizationProblem(
            objective=lambda u: np.sum((u - [2 * value, 0, -1, value**2]) ** 2, axis=1),
            bounds=point.Bounds(lower, np.full(4, np.inf)),
            constraints=point.NonlinearConstraints(
                inequality=lambda u: u[:, 0] - value,
                equality=lambda u: u[:, 0] + u[:, 1] - value,
            ),
            initial_design=np.array([1.0, 0.0, 0.0, 1.0]),
        )
        options = ScipyMinimizeOptions(scipy_options={"ftol": 1e-12})
        result = point.solve(problem, options=options)
        assert isinstance(result, point.OptimizationResult) and result.success
        return np.concatenate((result.point, [result.objective_value]))

    total = optimal_sensitivity(evaluate, [1, 0, 0, 1], [1], bounds=(lower, np.inf))
    expected = (resolve(1.001) - resolve(0.999)) / 0.002
    np.testing.assert_allclose(total.dx_dp[:, 0], expected[:-1], atol=2e-5)
    np.testing.assert_allclose(total.df_dp, expected[-1:], atol=2e-5)
    np.testing.assert_allclose(total.multipliers, [0.0, 2.0, 2.0], atol=1e-7)


def test_refuse_unresolved_derivatives() -> None:
    """A converged equation and a weakly active optimum need not define smooth branches."""
    x, y = Design("x", 0.0), Output("y")
    model = Problem((x,), (Discipline("identity", lambda u: u, (y,), (y,)),))
    equilibrium = analyze(model, [0], initial_couplings={y: 0})
    assert equilibrium.converged[0]
    with pytest.raises(ValueError, match="Singular"):
        total_derivatives(equilibrium)
    with pytest.raises(ValueError, match="weak"):
        optimal_sensitivity(
            lambda x, p: (float((x - p) @ (x - p)), [], []), [0], [0], bounds=(0, 1)
        )
