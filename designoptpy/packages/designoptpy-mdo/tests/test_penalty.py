# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check exact and inexact penalty decomposition on hand-solvable models."""

import numpy as np
import pytest

from designoptpy import mdo


def _shared_problem(offset: float = 0.0) -> mdo.Problem:
    """Two quadratic preferences give opposing slopes of magnitude two at agreement."""
    x = mdo.Design("x", offset + 2.5, (offset, offset + 4.0))
    a, b = mdo.Output("a"), mdo.Output("b")
    return mdo.Problem(
        (x,),
        (
            mdo.Discipline("left", lambda u: u, (x,), (a,)),
            mdo.Discipline("right", lambda u: u, (x,), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: (u - offset - 1) ** 2, (a,), owner="left"),
            mdo.Term(lambda u: (u - offset - 3) ** 2, (b,), owner="right"),
        ),
    )


def test_stiff_penalty_resolves_physical_steps_at_large_offsets() -> None:
    """Probes that rounded to the initial design once led to false convergence."""
    method = mdo.IPD(weight=1e8)
    result = mdo.solve(_shared_problem(1e6), method)
    assert result.success and result.final is not None
    np.testing.assert_allclose(result.final.design - 1e6, [2.0], rtol=0, atol=1e-6)
    unresolved = mdo.solve(_shared_problem(1e9), method)
    assert not unresolved.success and unresolved.status == "unresolved_derivative"


# Keep the first local mismatch and reach agreement in two penalty updates.
@pytest.mark.parametrize(
    "method", [mdo.IPD(copy_inputs=True, growth=1e4), mdo.EPD(copy_inputs=True, decay=1e-3)]
)
def test_incoming_copy_can_satisfy_a_local_limit_before_agreement(
    method: mdo.IPD | mdo.EPD,
) -> None:
    """The discipline and its term must share one copy of the initially infeasible target."""
    x = mdo.Design("x", 2.5, (0.0, 4.0), owner="source")
    a, b = mdo.Output("a", bounds=(0, 4), scale=2), mdo.Output("b")
    problem = mdo.Problem(
        (x,),
        (
            mdo.Discipline("source", lambda u: u, (x,), (a,)),
            mdo.Discipline("sink", lambda u: u, (a,), (b,)),
        ),
        objectives=(mdo.Term(lambda u: (u - 2) ** 2, (a,), owner="source"),),
        inequalities=(mdo.Term(lambda u: u[:, 0] + u[:, 1] - 2, (a, b), owner="sink"),),
    )
    result = mdo.solve(problem, method, initial_couplings={a: 2.5})
    assert result.success and result.final is not None
    np.testing.assert_allclose(result.final.design, [1.0], atol=1e-6)
    first = result.history[0]
    target = first.outputs[0]
    # The sink reads the same copy twice, so it must be at most one.
    assert target > 1 and not first.feasible
    expected = [(target - first.design[0]) / 2, (1 - target) / 2]
    np.testing.assert_allclose(first.mismatch, expected, atol=1e-6)


def test_exact_penalty_uses_positive_elastic_variables() -> None:
    """The first barrier solution must keep a gap even at the optimal shared design."""
    result = mdo.solve(
        _shared_problem(),
        mdo.EPD(weight=3, barrier=0.16),
        coordination_options=mdo.CoordinationOptions(max_iterations=1),
    )
    assert result.status == "max_iterations" and not result.success
    step = result.history[0]
    np.testing.assert_allclose(step.design, [2.0], atol=1e-5)
    np.testing.assert_allclose(step.mismatch, [-0.1, 0.1], atol=1e-5)
    # The first copy has s = 2/15, t = 1/30. The second swaps these values.
    elastic = [d for d in step.decisions if "slack" in d.metrics]
    np.testing.assert_allclose(
        np.array([d.metrics["slack"] for d in elastic]), [[2 / 15], [1 / 30]], atol=1e-5
    )
    np.testing.assert_allclose(
        np.array([d.metrics["excess"] for d in elastic]), [[1 / 30], [2 / 15]], atol=1e-5
    )
    assert step.metrics["penalty"] == pytest.approx(1.0 + 0.32 * np.log(225), abs=1e-5)


def test_small_barrier_alone_does_not_certify_an_insufficient_weight() -> None:
    """A tiny barrier must not mask a resolvable local slope at the shared design."""
    result = mdo.solve(
        _shared_problem(),
        mdo.EPD(weight=0.1, barrier=1e-15),
        coordination_options=mdo.CoordinationOptions(max_iterations=1),
    )
    assert not result.success and result.final is not None
    assert result.final.scaled_error > 0.1


def test_quadratic_penalty_reoptimizes_local_design_as_the_target_moves() -> None:
    """The master must include the optimized cost even when a target can agree exactly."""
    x = mdo.Design("x", 2.5, (0.0, 4.0), owner="source")
    a, b = mdo.Output("a", bounds=(0, 4), scale=2), mdo.Output("b")
    problem = mdo.Problem(
        (x,),
        (
            mdo.Discipline("source", lambda u: u, (x,), (a,)),
            mdo.Discipline("sink", lambda u: u, (a,), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: (u - 1) ** 2, (a,), owner="source"),
            mdo.Term(lambda u: (u - 3) ** 2, (b,), owner="sink"),
        ),
    )
    result = mdo.solve(problem, mdo.IPD(weight=4, growth=12), initial_couplings={a: 2.5})
    # Weight 4 and scale 2 give a penalty (target - x)^2.
    first = result.history[0]
    np.testing.assert_allclose(first.design, [5 / 3], atol=1e-5)
    np.testing.assert_allclose(first.outputs[0], 7 / 3, atol=1e-5)
    np.testing.assert_allclose(first.mismatch, [1 / 3], atol=1e-5)
    assert first.metrics["master_value"] == pytest.approx(4 / 3, abs=1e-5)
    assert not first.feasible
    assert result.success and result.feasible
    assert result.objective_value == pytest.approx(2, abs=1e-5)


@pytest.mark.parametrize("method", [mdo.IPD(weight=1e7), mdo.EPD(barrier=1e-7)])
def test_stiff_master_matches_the_fixed_response(method: mdo.IPD | mdo.EPD) -> None:
    """Unscaled master probes used to reject the solution at a stiff penalty."""
    x = mdo.Design("x", 1.0, (0.0, 2.0), owner="sink")
    a, b = mdo.Output("a", bounds=(0.0, 4.0)), mdo.Output("b")
    problem = mdo.Problem(
        (x,),
        (
            mdo.Discipline("source", lambda u: np.ones((len(u), 1)), (), (a,)),
            mdo.Discipline("sink", lambda u: u[:, 0] + u[:, 1], (x, a), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: (u[:, 0] - 1) ** 2 + (u[:, 1] - 3) ** 2, (x, b), owner="sink"),
        ),
    )
    result = mdo.solve(problem, method, initial_couplings={a: 1.75})
    # At agreement a = 1 and b = x + 1. The minimum of (x - 1)² + (x - 2)² is 1/2.
    assert result.success and result.final is not None
    np.testing.assert_allclose(result.final.design, [1.5], atol=1e-6)
    assert result.objective_value == pytest.approx(0.5, abs=1e-6)


def test_penalty_decomposition_rejects_system_terms() -> None:
    """A system cost cannot silently vanish when splitting local objectives."""
    x, y = mdo.Design("x", 0), mdo.Output("y")
    problem = mdo.Problem(
        (x,),
        (mdo.Discipline("model", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u, (y,)),),
    )
    with pytest.raises(ValueError, match="local terms"):
        mdo.solve(problem, mdo.IPD())
