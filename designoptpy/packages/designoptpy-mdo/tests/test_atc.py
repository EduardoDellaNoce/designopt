# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check exchanges in two-level analytical target cascading (ATC)."""

import numpy as np
import pytest

from designoptpy.mdo.atc import ATC, run
from designoptpy.mdo.coordination import CoordinationOptions, Session
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, Term


def test_copies_return_a_consumer_preference_to_its_producer() -> None:
    """Opposing local preferences must yield equal and opposite price updates."""
    x = Design("x", 0.0, owner="producer")
    a, b = Output("a"), Output("b")
    problem = Problem(
        (x,),
        (
            Discipline("producer", lambda u: u, (x,), (a,)),
            Discipline("consumer", lambda u: u, (a,), (b,)),
        ),
        (
            Term(lambda u: (u - 1) ** 2 / 2, (a,), owner="producer"),
            Term(lambda u: (u - 3) ** 2 / 2, (b,), owner="consumer"),
        ),
    )
    s = Session(problem, initial_couplings={a: 0.0})
    run(s, ATC())
    first = s.history[0]
    np.testing.assert_allclose(first.design, [0.5], atol=1e-7)
    np.testing.assert_allclose(first.outputs, [1.0, 1.5], atol=1e-7)
    np.testing.assert_allclose(first.mismatch, [-0.5, 0.5], atol=1e-7)
    np.testing.assert_allclose(first.metrics["multipliers"], [-0.5, 0.5], atol=1e-7)
    assert not first.feasible and first.objective_value == pytest.approx(2.125)
    assert s.status == "converged" and s.final is not None
    np.testing.assert_allclose(s.final.design, [2.0], atol=2e-6)
    assert s.final.objective_value == pytest.approx(1.0, abs=2e-6)


def test_system_inequality_updates_prices_before_penalties() -> None:
    """A fixed target can violate the system constraint and require another sweep."""
    x, a = Design("x", 0.0), Output("a")
    problem = Problem(
        (x,),
        (Discipline("first", lambda u: u, (x,), (a,)),),
        (Term(lambda u: (u - 2) ** 2 / 2, (a,), owner="first"),),
        inequalities=(Term(lambda u: u - 1, (x,)),),
    )
    s = Session(problem, options=CoordinationOptions(max_iterations=4))
    run(s, ATC())
    # The third branch optimum is 1.5. Its parent balances two equal penalties at 1.25.
    sweep = s.history[2]
    assert sweep.violation == pytest.approx(0.25, abs=1e-6)
    np.testing.assert_allclose(sweep.metrics["multipliers"], [0.5, 0.5], atol=1e-6)
    assert sweep.metrics["next_penalty"] == s.history[3].metrics["penalty"]
    assert s.status == "max_iterations" and not sweep.feasible


def test_unconnected_branches_need_no_target_solve() -> None:
    """A wholly local problem must fail before optimization starts."""
    x, a = Design("x", 1.0, owner="local"), Output("a")
    model = Problem(
        (x,),
        (Discipline("local", lambda u: u, (x,), (a,)),),
        (Term(lambda u: u**2, (a,), owner="local"),),
    )
    s = Session(model)
    with pytest.raises(ValueError, match="target"):
        run(s, ATC())
    assert s.rows == {"local": 0}
