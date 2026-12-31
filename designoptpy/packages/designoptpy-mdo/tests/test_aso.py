# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Verify coupled post-optimality derivatives for asymmetric subspace optimization."""

import numpy as np
import pytest

from designoptpy.mdo import ASO, MDF, CoordinationOptions, CoordinationResult, solve
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, Term


def _solve(
    start: float, *, weak: bool = False, controls: CoordinationOptions | None = None
) -> CoordinationResult:
    x = Design("x", start, bounds=(0.25, 4.0))
    z = Design("z", 1.0, bounds=(-4.0, 4.0), owner="local")
    a, b = Output("a"), Output("b")
    model = Problem(
        (x, z),
        (
            Discipline("peer", lambda u: u[:, 0] + u[:, 1] / 4, (x, b), (a,)),
            Discipline("local", lambda u: u, (z,), (b,)),
        ),
        objectives=(Term(lambda u: (u[:, 0] - 2) ** 2 + u[:, 1] ** 2, (a, b)),),
        inequalities=(
            Term(lambda u: u[:, 0] / 2 - u[:, 1], (a, b), owner="local"),
            Term(lambda u: u[:, 0] - 1.5, (a,)),
        )
        if not weak
        else (Term(lambda u: -u, (b,), owner="local"),),
    )
    return solve(
        model, ASO(embedded="local"), initial_couplings={b: 0.0}, coordination_options=controls
    )


def test_system_limit_preserves_the_last_linearization() -> None:
    """The first outer point can share its responses across objective and constraint probes."""
    result = _solve(7 / 8, controls=CoordinationOptions(max_system_evaluations=1))
    assert result.status == "max_system_evaluations" and not result.success
    assert result.final is not None and result.final.number == 1


def test_coupled_slope_matches_reoptimized_perturbation() -> None:
    """Freezing the local optimum would give a slope of -2 instead of -12/7."""
    start, h = 7 / 8, 1e-4
    result = _solve(start)
    assert result.success and result.design is not None
    # The outer constraint binds at a=1.5. Then b=0.75 and x=a-b/4.
    np.testing.assert_allclose(result.design, [1.3125, 0.75], atol=1e-5)
    reference = solve(result.problem, MDF(), initial_couplings={result.problem.outputs[1]: 0.0})
    assert reference.success
    assert reference.objective_value == pytest.approx(result.objective_value, abs=1e-5)
    before, after = (_solve(start + delta).history[0] for delta in (-h, h))
    slope = (after.objective_value - before.objective_value) / (2 * h)
    local = (after.design[1] - before.design[1]) / (2 * h)
    assert slope == pytest.approx(-12 / 7, abs=1e-5)
    assert local == pytest.approx(4 / 7, abs=1e-5)
    first = result.history[0]
    np.testing.assert_allclose(first.metrics["gradient"], [slope], atol=1e-5)
    np.testing.assert_allclose(first.metrics["local_derivative"], [[local]], atol=1e-5)


def test_weak_local_activity_does_not_claim_success() -> None:
    """A zero multiplier cannot certify a stable local active set."""
    result = _solve(1.0, weak=True)
    assert not result.success and result.status == "sensitivity_unavailable"
