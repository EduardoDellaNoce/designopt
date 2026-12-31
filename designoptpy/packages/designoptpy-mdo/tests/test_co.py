# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect the two consistency constraints in collaborative optimization (CO)."""

import numpy as np
import pytest

from designoptpy.mdo.co import CO1, CO2, run
from designoptpy.mdo.coordination import CoordinationOptions, CoordinationStop, Session
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, Term


@pytest.mark.parametrize("method", [CO1(), CO2()])
def test_system_cost_selects_among_feasible_local_projections(method: CO1 | CO2) -> None:
    """The nearest feasible copies differ at the start and agree at the cost minimum."""
    x = Design("x", -1.0, bounds=(-2.0, 4.0))
    a, b = Output("a"), Output("b")
    model = Problem(
        (x,),
        (
            Discipline("first", lambda u: u, (x,), (a,)),
            Discipline("second", lambda u: 2 * u, (x,), (b,)),
        ),
        objectives=(Term(lambda u: (u - 2) ** 2, (x,)),),
        inequalities=(
            Term(lambda u: 1 - u, (a,), owner="first"),
            Term(lambda u: u - 6, (b,), owner="second"),
        ),
    )
    s = Session(model, options=CoordinationOptions(max_system_evaluations=100))
    run(s, method)
    result = s.result(type(method).__name__.lower(), method)
    assert result.success and result.feasible and result.design is not None
    np.testing.assert_allclose(result.history[0].mismatch, [2.0, 0.0], atol=1e-8)
    np.testing.assert_allclose(
        result.history[0].metrics["squared_distances"], [4.0, 0.0], atol=1e-8
    )
    np.testing.assert_allclose(result.design, [2.0], atol=1e-6)


def test_discipline_cannot_read_other_local_design() -> None:
    """A cross-discipline design read cannot use a stale local iterate."""
    x = Design("x", -1.0, owner="first")
    a, b = Output("a"), Output("b")
    model = Problem(
        (x,),
        (
            Discipline("first", lambda u: u, (x,), (a,)),
            Discipline("second", lambda u: u, (x,), (b,)),
        ),
        objectives=(Term(lambda u: u, (x,)),),
    )
    with pytest.raises(ValueError, match="another discipline"):
        run(Session(model), CO1())


@pytest.mark.parametrize("method, expected", [(CO1(), [-1.0, 1.0]), (CO2(), [2.0, 0.0])])
def test_system_receives_projected_copy_and_target(
    method: CO1 | CO2, expected: list[float]
) -> None:
    """The first local optimum minimizes (u - 2)^2 + u^2 at u = 1.

    This protects against omitting a local design copy or passing a computed
    response to another discipline in place of its target.
    """
    x = Design("x", 2.0, owner="producer")
    a, b = Output("a", scale=2.0), Output("b")
    model = Problem(
        (x,),
        (
            Discipline("producer", lambda u: 2 * u, (x,), (a,)),
            Discipline("receiver", lambda u: u + 1, (a,), (b,)),
        ),
        objectives=(Term(lambda u: u.sum(axis=1), (x, a)),),
    )
    s = Session(
        model, initial_couplings={a: 0.0}, options=CoordinationOptions(max_system_evaluations=1)
    )
    with pytest.raises(CoordinationStop, match="max_system_evaluations"):
        run(s, method)
    assert s.final is not None
    np.testing.assert_allclose(s.final.mismatch, [-1.0, 1.0], atol=1e-7)
    np.testing.assert_allclose(s.final.metrics["agreement"], expected, atol=1e-7)
    np.testing.assert_allclose(s.final.outputs, [0.0, 1.0])


def test_relaxed_squared_distance_does_not_certify_agreement() -> None:
    """A squared gap below 1e-6 must not certify a copy difference of 5e-4."""
    x, a = Design("x", -5e-4), Output("a")
    model = Problem(
        (x,),
        (Discipline("first", lambda u: u, (x,), (a,)),),
        objectives=(Term(lambda u: (u + 5e-4) ** 2, (x,)),),
        inequalities=(Term(lambda u: -u, (a,), owner="first"),),
    )
    s = Session(model, tolerance=1e-6)
    method = CO2(relaxation=1e-6)
    run(s, method)
    result = s.result("co2", method)
    assert result.status == "verification_failed" and not result.success and not result.consistent
    assert result.final is not None
    np.testing.assert_allclose(result.final.mismatch, [5e-4], atol=1e-8)


def test_continuation_tightens_the_bound_and_rechecks_the_proposal() -> None:
    """A loose projection optimum must not replace the requested final solve."""
    x, a = Design("x", 0.0, bounds=(0.0, 0.0), owner="first"), Output("a")
    model = Problem(
        (x,),
        (Discipline("first", lambda u: u, (x,), (a,)),),
        objectives=(Term(lambda u: (u + 1) ** 2, (a,)),),
    )
    session = Session(
        model, initial_couplings={a: -0.75}, options=CoordinationOptions(max_system_evaluations=100)
    )
    method = CO1(relaxation_schedule=(0.5, 0.1))
    run(session, method)
    result = session.result("co1", method)
    assert result.success and result.final is not None
    bounds = [step.metrics["relaxation"] for step in result.history]
    assert list(dict.fromkeys(bounds)) == [0.5, 0.1, 0.0]
    np.testing.assert_allclose(result.history[bounds.index(0.1)].outputs, [-0.5], atol=1e-6)
    np.testing.assert_allclose(result.history[bounds.index(0.0)].outputs, [-0.1], atol=1e-6)
    np.testing.assert_allclose(result.final.outputs, [0.0], atol=1e-6)
