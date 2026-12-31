# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check governing equations, target agreement and local root evidence."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.mdo.analysis import analyze
from designoptpy.mdo.formulation import AAO, IDF, MDF, SAND, formulate, solve
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, State, Term
from designoptpy.mdo.states import LocalSolveOptions


def _equations(rows: FloatArray) -> FloatArray:
    """Return equations for a positive square root and its squared response."""
    x, b, state, a = rows.T
    return np.column_stack((state**2 - x - b / 5, a - state**2))


def _model() -> tuple[Problem, Output, Output, State]:
    """Build a model with a nonlinear state and one explicit discipline."""
    x = Design("x", 4.0, bounds=(0, 6))
    a, b = Output("a", bounds=(0, 12)), Output("b", bounds=(0, 12))
    s = State("s", 2.0, bounds=(0, 12))
    first = Discipline(
        "first",
        None,
        (x, b),
        (a,),
        states=(s,),
        residual=_equations,
        residual_scale=[2.0, 1.0],
        local_solve=LocalSolveOptions(initial_outputs=4.0),
    )
    second = Discipline("second", lambda u: u[:, 0] + u[:, 1] / 2, (x, a), (b,), algebraic=True)
    model = Problem(
        (x,),
        (first, second),
        objectives=(Term(lambda u: u[:, 0] ** 2 + (u[:, 1] / 2) ** 2, (x, a)),),
        inequalities=(Term(lambda u: 5.0 - u, (b,)),),
    )
    return model, a, b, s


@pytest.mark.parametrize(
    ("architecture", "reference"),
    [
        (MDF(), [3.0]),
        (IDF(), [3.0, 4.0, 5.0]),
        (SAND(), [3.0, 4.0, 5.0, 2.0]),
        (AAO(), [3.0, 4.0, 5.0, 2.0, 4.0, 5.0]),
    ],
)
def test_four_layouts_recover_the_same_design(
    architecture: MDF | IDF | SAND | AAO, reference: list[float]
) -> None:
    """Eliminating equations must preserve the physical optimum and positive state branch."""
    model, a, b, s = _model()
    result = solve(model, architecture, initial_couplings={a: 4.0, b: 5.0})
    assert result.success and result.consistent and result.feasible
    assert result.final is not None
    np.testing.assert_allclose(result.final.packed[0], reference, atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.final.values[0], [3, 4, 5], atol=1e-5, rtol=0)
    assert result.objective_value == pytest.approx(13.0)
    if isinstance(architecture, MDF):
        assert sum(a.rows["first"] for a in result.analyses) == result.rows["first"]
    if isinstance(architecture, (SAND, AAO)):
        np.testing.assert_allclose(result.states[s], [2.0], atol=1e-5)


def test_governing_and_target_residuals_are_independent() -> None:
    """A target-only perturbation must change incoming data without changing the cost inputs."""
    model, a, b, _ = _model()
    form = formulate(model, AAO(), initial_couplings={a: 4.0, b: 5.0})
    trial = form.evaluate([[3, 4, 5, 2, 2, 0], [3, 4, 5, 1, 4, 5]])
    np.testing.assert_allclose(trial.governing, [[1, 0, 1], [-3, 3, 0]])
    np.testing.assert_array_equal(trial.consistency, [[-2, -5], [0, 0]])
    np.testing.assert_allclose(trial.objectives, [13, 13])
    solver = form.point_problem.evaluate_constraints(trial.packed)
    np.testing.assert_allclose(solver.equality, [[0.5, 0, 1, -2, -5], [-1.5, 3, 0, 0, 0]])
    assert form.evaluate(np.empty((0, 6))).governing.shape == (0, 3)


def test_reject_hidden_states_without_evaluating_a_discipline() -> None:
    """A response callback alone cannot describe hidden governing equations."""
    x, y = Design("x", 0), Output("y")

    def unexpected(rows: FloatArray) -> FloatArray:
        """Fail if model setup runs a function."""
        pytest.fail(f"Unexpected model call at {rows}")

    model = Problem(
        (x,),
        (Discipline("opaque", unexpected, (x,), (y,)),),
        objectives=(Term(lambda u: u, (y,)),),
    )
    with pytest.raises(ValueError, match="opaque"):
        formulate(model, SAND(), initial_couplings={y: 0.0})


def test_unresolved_equation_never_qualifies_as_a_design() -> None:
    """An unsolvable governing equation must fail in both reduced and full formulations."""
    x, y = Design("x", 0), Output("y")
    discipline = Discipline(
        "impossible",
        None,
        (x,),
        (y,),
        residual=lambda u: u[:, 1] ** 2 + 1,
        local_solve=LocalSolveOptions(initial_outputs=0.0),
    )
    model = Problem((x,), (discipline,), objectives=(Term(lambda u: u**2, (x,)),))
    reduced = solve(model, MDF())
    assert not reduced.success and reduced.status == "local_solve_failed"
    assert reduced.local_failure is not None
    assert reduced.rows["impossible"] == reduced.local_failure.result.counts.objective
    full = solve(model, SAND(), initial_couplings={y: 0.0})
    assert not full.success and full.consistent is False
    assert full.constraints_satisfied and full.feasible is False
    assert full.final is not None
    np.testing.assert_array_equal(full.final.governing, [[1.0]])


@pytest.mark.parametrize("architecture", [MDF(), IDF()])
def test_local_acceptance_does_not_override_verification(architecture: MDF | IDF) -> None:
    """A loose inner tolerance must not qualify an unsolved governing equation."""
    x, y = Design("x", 0, bounds=(0, 0)), Output("y")
    discipline = Discipline(
        "loose",
        None,
        (x,),
        (y,),
        residual=lambda u: u[:, 1] ** 2 + 0.01,
        residual_scale=2.0,
        local_solve=LocalSolveOptions(0.0, tolerance=0.1),
    )
    model = Problem((x,), (discipline,), objectives=(Term(lambda u: u**2, (y,)),))
    result = solve(model, architecture, tolerance=1e-6)
    assert result.final is not None and result.local_failure is None
    np.testing.assert_allclose(result.final.local_error, [0.005])
    assert result.status == "verification_failed" and not result.success
    assert result.constraints_satisfied and not result.consistent and not result.feasible
    assert result.first_feasible is None and result.best_feasible is None
    accepted = solve(model, architecture, tolerance=0.01)
    assert accepted.success and accepted.best_feasible is not None
    assert accepted.best_feasible.scaled_error == pytest.approx(0.005)


def test_feedback_retains_only_the_local_errors_at_each_final_row() -> None:
    """Rows finish at different sweeps and the first row starts with a larger error."""
    x, a, b = Design("x", 0.0), Output("a"), Output("b")
    implicit = Discipline(
        "loose",
        None,
        (b,),
        (a,),
        residual=lambda u: u[:, 1] + u[:, 0] ** 2,
        local_solve=LocalSolveOptions(0.0, tolerance=0.1),
    )
    update = Discipline("feedback", lambda u: u[:, 0] + (u[:, 1] + u[:, 2]) / 2, (a, x, b), (b,))
    result = analyze(
        Problem((x,), (implicit, update)), [[0.0], [0.1], [0.2]], initial_couplings={a: 0.0, b: 0.1}
    )
    assert result.converged.all() and result.sweeps[1] == 1 < result.sweeps[0]
    np.testing.assert_allclose(result.local_error, result.outputs[b][:, 0] ** 2, atol=1e-15)


def test_direct_response_cannot_certify_private_bounds() -> None:
    """A public response can be feasible while the hidden state violates a bound."""
    x = Design("x", 1.0, bounds=(-2.0, 2.0))
    y = Output("y")
    state = State("s", 1.0, bounds=(0, 2))
    d = Discipline(
        "hidden",
        lambda u: u,
        (x,),
        (y,),
        states=(state,),
        residual=lambda u: np.diff(u, axis=1),
    )
    model = Problem((x,), (d,), objectives=(Term(lambda u: (u + 1) ** 2, (y,)),))
    with pytest.raises(ValueError, match="state bounds"):
        formulate(model, MDF())
    full = solve(model, SAND(), initial_couplings={y: 1.0})
    assert full.success and full.design is not None
    np.testing.assert_allclose(full.design, [0.0], atol=1e-6)
