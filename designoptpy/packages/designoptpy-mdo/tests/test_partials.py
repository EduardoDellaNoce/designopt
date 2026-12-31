# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Verify local Jacobians, differentiation of feedback and solver integration."""

from typing import Literal

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray
from designoptpy.mdo.formulation import mdf_gradient


@pytest.mark.parametrize("method", ["direct", "adjoint"])
@pytest.mark.parametrize("sparse", [True, False])
def test_local_columns_accumulate_at_the_correct_source(
    method: Literal["direct", "adjoint"], sparse: bool
) -> None:
    """Repeated inputs and multiple costs must accumulate before the feedback solve."""
    x = mdo.Design("x", [2, 3])
    y = mdo.Output("y", width=2)

    def evaluate(u: FloatArray) -> FloatArray:
        return np.column_stack((u[:, 0] + 2 * u[:, 1] + u[:, 2] / 2, u[:, 3] * 4))

    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline(
                "loop",
                evaluate,
                (x[1], x[1], y[0], x[0]),
                (y,),
                jacobian=lambda u: csr_matrix([[1, 2, 0.5, 0], [0, 0, 0, 4]]),
            ),
        ),
        objectives=(
            mdo.Term(lambda u: u.sum(axis=1), (y,), jacobian=lambda u: [[[1, 1]]]),
            mdo.Term(lambda u: u**2, (x[0],), jacobian=lambda u: 2 * u),
        ),
        inequalities=(mdo.Term(lambda u: -u, (y,), width=2, jacobian=lambda u: -np.eye(2)),),
    )
    analysis = mdo.analyze(model, [[1, 2], [2, 3]], initial_couplings={y: [0, 0]})
    total = mdo.total_derivatives(
        analysis, row=1, method=method, differentiation="analytical", sparse=sparse
    )
    assert total.outputs is not None
    np.testing.assert_array_equal(total.outputs, [[0, 6], [4, 0]])
    np.testing.assert_array_equal(total.inequalities, -total.outputs)
    np.testing.assert_array_equal(total.objective, [8, 6])
    assert total.probe_rows == 0
    check = mdo.total_derivatives(analysis, row=1, differentiation="finite-difference")
    np.testing.assert_allclose(check.objective, total.objective)
    assert check.discipline_rows == (7,)


def test_partial_fallback_respects_dependencies_and_bounds() -> None:
    """Only unprovided partials need probes, and unused fixed columns need none."""
    x = mdo.Design("x", [2, 0], bounds=([2, 0], [2, 3]))
    y, z = mdo.Output("y"), mdo.Output("z")

    def bounded(u: FloatArray) -> FloatArray:
        assert np.all(u >= 0)
        return 2 * u + u**2

    problem = mdo.Problem(
        (x,),
        (
            mdo.Discipline("first", bounded, (x[1],), (y,)),
            mdo.Discipline("second", lambda u: 3 * u, (y,), (z,), jacobian=lambda u: [[3]]),
        ),
        objectives=(mdo.Term(lambda u: u, (z,), jacobian=lambda u: [[1]]),),
    )
    analysis = mdo.analyze(problem, x.initial)
    auto = mdo.total_derivatives(analysis)
    assert auto.discipline_rows == (3, 0)
    np.testing.assert_allclose(auto.objective, [0, 6])
    with pytest.raises(ValueError, match="first"):
        mdo.total_derivatives(analysis, differentiation="analytical")


def test_optimizer_uses_the_coupled_objective_gradient() -> None:
    """The analytical solver callback must include the feedback contribution."""
    x, y = mdo.Design("x", 1.0, bounds=(0, 5)), mdo.Output("y")
    seen: list[float] = []

    def partials(u: FloatArray) -> FloatArray:
        seen.append(float(u[0, 0]))
        return np.array([[1.0, 0.5]])

    problem = mdo.Problem(
        (x,),
        (mdo.Discipline("loop", lambda u: u[:, 0] + u[:, 1] / 2, (x, y), (y,), jacobian=partials),),
        objectives=(mdo.Term(lambda u: (u - 4) ** 2, (y,), jacobian=lambda u: 2 * (u - 4)),),
        inequalities=(mdo.Term(lambda u: u - 5, (y,)),),
    )
    form = mdo.formulate(problem, mdo.MDF(), initial_couplings={y: 2.0})
    np.testing.assert_allclose(mdf_gradient(form)(np.array([1.0])), [-8])
    seen.clear()
    result = mdo.solve(problem, mdo.MDF(gradient="direct"), initial_couplings={y: 2.0})
    assert result.success and seen
    assert result.design is not None
    np.testing.assert_allclose(result.design, [2.0], atol=1e-5)


def test_sparse_feedback_rejects_singular_matrix() -> None:
    """Exact agreement alone does not imply a differentiable equilibrium."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    d = mdo.Discipline("loop", lambda u: u, (y,), (y,), jacobian=lambda u: [[1]])
    analysis = mdo.analyze(mdo.Problem((x,), (d,)), [1], initial_couplings={y: 0.0})
    with pytest.raises(ValueError, match="Singular"):
        mdo.total_derivatives(analysis, sparse=True)


def test_analytical_gradient_respects_the_shared_row_cap() -> None:
    """A consumed model budget must stop the solve before the Jacobian callback."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")

    def forbidden(u: FloatArray) -> FloatArray:
        raise AssertionError("The initial evaluation spent the only available row.")

    problem = mdo.Problem(
        (x,),
        (mdo.Discipline("copy", lambda u: u, (x,), (y,), jacobian=forbidden),),
        objectives=(mdo.Term(lambda u: u**2, (y,), jacobian=lambda u: 2 * u),),
    )
    run = mdo.solve(problem, mdo.MDF(gradient="adjoint"), max_discipline_rows=1)
    assert not run.success and run.status == "max_discipline_rows"
    assert run.rows == {"copy": 1}
