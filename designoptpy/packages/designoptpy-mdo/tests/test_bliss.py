# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check bilevel integrated system synthesis (BLISS) against a reduced problem."""

import numpy as np
import pytest
from scipy.optimize import linprog

from designoptpy import mdo
from designoptpy.mdo.analysis import AnalysisOptions
from designoptpy.mdo.bliss import BLISS, run
from designoptpy.mdo.coordination import CoordinationOptions, CoordinationStop, Session
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, Term


def _coupled(*, duplicate: bool = False) -> Session:
    """At equilibrium, 0.95 y = u + t/2, so the local requirement is u >= 2t."""
    t = Design("t", 1.5, (0.0, 2.0))
    u = Design("u", 3.0, (-1.0, 5.0), owner="local")
    y, w = Output("y"), Output("w")
    requirement = Term(lambda a: 2.5 * a[:, 0] - 0.95 * a[:, 1], (t, y), owner="local")
    problem = Problem(
        (t, u),
        (
            Discipline("local", lambda a: a[:, 0] + 0.25 * a[:, 1], (u, w), (y,)),
            Discipline("other", lambda a: 2 * a[:, 0] + 0.2 * a[:, 1], (t, y), (w,)),
        ),
        objectives=(Term(lambda a: 0.95 * a[:, 0] - 1.5 * a[:, 1], (y, t)),),
        inequalities=(requirement, requirement) if duplicate else (requirement,),
    )
    return Session(
        problem,
        initial_couplings={y: 0.0, w: 0.0},
        options=CoordinationOptions(analysis=AnalysisOptions(tolerance=1e-13)),
    )


def test_local_optimum_reverses_the_preferred_shared_step() -> None:
    """Ignoring the local sensitivity would increase t and move away from the solution."""
    session = _coupled()
    run(session, BLISS())
    first = session.history[0]
    h = 1e-3
    costs = []
    for t in (1.5 - h, 1.5 + h):
        local = linprog([1.0], A_ub=[[-1.0]], b_ub=[-2.0 * t], bounds=(2.0, 4.0))
        assert local.success
        costs.append(local.fun - t)
    slope = (costs[1] - costs[0]) / (2 * h)
    np.testing.assert_allclose(first.metrics["shared_gradient"], [-1.0], atol=1e-6)
    np.testing.assert_allclose(first.metrics["optimized_gradient"], [slope], atol=1e-6)
    np.testing.assert_allclose(first.design, [1.0, 2.0], atol=1e-6)
    assert session.status == "converged" and session.final is not None
    np.testing.assert_allclose(session.final.design, [0.0, 0.0], atol=1e-6)


def test_degenerate_basis_cannot_supply_a_system_gradient() -> None:
    """Dependent active rows must stop coordination before the shared step."""
    session = _coupled(duplicate=True)
    with pytest.raises(CoordinationStop, match="sensitivity_unavailable"):
        run(session, BLISS())
    assert session.final is None


@pytest.mark.parametrize(("weight", "stationary"), [(2.0, True), (0.5, False)])
@pytest.mark.parametrize(("start_t", "start_u"), [(1.5, 0.25), (1.0, 0.0)])
def test_corner_requires_nonnegative_multipliers(
    weight: float, stationary: bool, start_t: float, start_u: float
) -> None:
    """Only a stationary corner can pass when a local bound and a requirement coincide."""
    t = Design("t", start_t, (0.0, 2.0))
    u = Design("u", start_u, (0.0, 2.0), owner="local")
    y = Output("y")
    # On t + u = 1, the cost is 1 + (weight - 1) u.
    model = Problem(
        (t, u),
        (Discipline("local", lambda a: a[:, 0] + a[:, 1], (t, u), (y,)),),
        objectives=(Term(lambda a: a[:, 0] + weight * a[:, 1], (t, u)),),
        inequalities=(Term(lambda a: 1 - a, (y,)),),
    )
    result = mdo.solve(model, BLISS(stationarity_tolerance=1e-7))
    assert result.feasible and result.design is not None
    np.testing.assert_allclose(result.design, [1.0, 0.0], atol=1e-7)
    assert result.success is stationary
    if stationary:
        fit = result.pending[-1]
        assert fit.label == "stationarity"
        np.testing.assert_allclose(fit.metrics["multipliers"], [1.0, 1.0], atol=1e-7)
    else:
        assert result.status == "sensitivity_unavailable"
