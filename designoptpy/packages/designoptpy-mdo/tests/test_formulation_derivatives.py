# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check analytical objective and constraint derivatives in solver coordinates."""

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray

type Architecture = mdo.MDF | mdo.IDF | mdo.SAND | mdo.AAO

_METHODS = (
    mdo.MDF(gradient="direct"),
    mdo.MDF(gradient="adjoint"),
    mdo.IDF(gradient="analytical"),
    mdo.SAND(gradient="analytical"),
    mdo.AAO(gradient="analytical"),
)


@pytest.mark.parametrize("architecture", _METHODS)
def test_packed_jacobians_match_perturbations(architecture: Architecture) -> None:
    """Discipline partials must use targets while term partials use actual or proposed responses."""
    x = mdo.Design("x", [1, 2])
    y = mdo.Output("y", width=2, scale=[4, 5])

    def response(u: FloatArray) -> FloatArray:
        a, b, c = u.T
        return np.column_stack((a + b**2 + c, 0.2 * b + a * c))

    def jacobian(u: FloatArray) -> FloatArray:
        a, b, c = u[0]
        return np.array([[1, 2 * b, 1], [c, 0.2, a]])

    loop = mdo.Discipline(
        "loop",
        response,
        (x[1], y[1], x[1]),
        (y,),
        algebraic=True,
        jacobian=jacobian,
        residual_scale=[2, 3],
    )
    model = mdo.Problem(
        (x,),
        (loop,),
        objectives=(
            mdo.Term(lambda u: u**2, (y[0],), jacobian=lambda u: 2 * u),
            mdo.Term(lambda u: u.prod(axis=1), (x[0], y[1]), jacobian=lambda u: u[:, ::-1]),
        ),
        inequalities=(mdo.Term(lambda u: -u, (y,), width=2, jacobian=lambda u: -np.eye(2)),),
        equalities=(mdo.Term(lambda u: u.sum(axis=1), (x[0], y[0]), jacobian=lambda u: [[1, 1]]),),
    )
    form = mdo.formulate(model, architecture, initial_couplings={y: [2, 3]})
    z = form.point_problem.initial_design[0].copy()
    if isinstance(architecture, (mdo.IDF, mdo.AAO)):
        z[-1] = 4.0
    constraints = form.point_problem.constraints
    assert constraints is not None and constraints.combined_jacobian is not None
    jac = np.vstack((form.gradient(z), *constraints.combined_jacobian(z)))

    step = 1e-5
    delta = step * np.eye(z.size)
    trial = form.evaluate(np.vstack((z + delta, z - delta)))
    rows = np.column_stack(
        (
            trial.objectives,
            trial.inequalities,
            trial.equalities,
            trial.scaled_governing,
            trial.scaled_consistency,
        )
    )
    probes = (rows[: z.size] - rows[z.size :]).T / (2 * step)
    np.testing.assert_allclose(jac, probes, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("architecture", _METHODS)
@pytest.mark.parametrize("unit", [1e-4, 1e4])
def test_solver_uses_scaled_derivatives(architecture: Architecture, unit: float) -> None:
    """Scaling the design must preserve the physical optimum at the active response limit."""
    x = mdo.Design("x", unit, bounds=(0, 5 * unit), scale=unit)
    y = mdo.Output("y")
    loop = mdo.Discipline(
        "loop",
        lambda u: u[:, 0] / unit + u[:, 1] / 2,
        (x, y),
        (y,),
        algebraic=True,
        jacobian=lambda u: [[1 / unit, 0.5]],
    )
    model = mdo.Problem(
        (x,),
        (loop,),
        objectives=(
            mdo.Term(lambda u: (u - 4) ** 2, (y,), jacobian=lambda u: 2 * (u - 4)),
            mdo.Term(lambda u: u / (4 * unit), (x,), jacobian=lambda u: [[0.25 / unit]]),
        ),
        inequalities=(mdo.Term(lambda u: u - 3, (y,), jacobian=lambda u: [[1]]),),
    )
    form = mdo.formulate(model, architecture, initial_couplings={y: 2.0})
    initial = form.to_physical(form.point_problem.initial_design)[0]
    slope = 0
    if isinstance(architecture, mdo.MDF):
        slope = -8
    elif isinstance(architecture, mdo.IDF):
        slope = -4
    assert form.gradient(initial)[0] == pytest.approx((slope + 0.25) / unit)
    if isinstance(architecture, mdo.MDF):
        np.testing.assert_allclose(mdo.mdf_gradient(form)(form.to_solver(initial)), [-7.75])
    run = mdo.solve(model, architecture, initial_couplings={y: 2.0})
    assert run.success and run.design is not None
    assert run.point_result is not None and run.point_result.counts.constraint_jacobians > 0
    assert run.point_result.point[0] == pytest.approx(1.5)
    assert run.point_result.problem.bounds.upper[0] == pytest.approx(5.0)
    assert run.packed_bounds.upper[0] == 5 * unit
    assert run.history[0].packed[0, 0] == unit
    assert run.design[0] / unit == pytest.approx(1.5)
    assert run.best_feasible is not None
    assert run.best_feasible.design[0] / unit == pytest.approx(1.5)


def test_point_restores_exact_physical_bounds() -> None:
    """Rounding in a scaled endpoint must not put a valid trial outside the callback domain."""
    x = mdo.Design("x", 0.1, bounds=(0.1, 0.2), scale=11)
    y = mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("copy", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u[:, 0], (y,)),),
    )
    form = mdo.formulate(model, mdo.MDF())
    bounds = form.point_problem.bounds
    points = np.vstack((bounds.lower, bounds.upper))
    np.testing.assert_array_equal(form.to_physical(points), [[0.1], [0.2]])
    np.testing.assert_array_equal(form.point_problem.objective(points), [0.1, 0.2])


def test_solved_output_jacobian_cannot_differentiate_governing_equations() -> None:
    """The derivative of the solved branch cannot replace the derivative of an implicit residual."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    implicit = mdo.Discipline(
        "implicit",
        lambda u: u,
        (x,),
        (y,),
        residual=lambda u: u[:, 1] ** 2 - u[:, 0] ** 2,
        jacobian=lambda u: [[1]],
    )
    model = mdo.Problem(
        (x,), (implicit,), objectives=(mdo.Term(lambda u: u, (y,), jacobian=lambda u: [[1]]),)
    )
    with pytest.raises(ValueError, match="algebraic=True"):
        mdo.formulate(model, mdo.SAND(gradient="analytical"), initial_couplings={y: 1.0})
