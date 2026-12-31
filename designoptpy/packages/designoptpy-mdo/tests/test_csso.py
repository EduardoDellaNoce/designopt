# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check what concurrent subspace optimization (CSSO) fits and verifies."""

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.mdo.coordination import CoordinationOptions, Session
from designoptpy.mdo.csso import CSSO, run
from designoptpy.mdo.fitting import Predictor, fit_quadratic, sample_stencil
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, Term


def _session() -> Session:
    """Set up a feedback pair with minimum zero at x = z = 0.75."""
    x = Design("x", 0.0, bounds=(-2.0, 2.0), owner="first")
    z = Design("z", 0.0, bounds=(-2.0, 2.0), owner="second")
    a, b = Output("a"), Output("b")

    def response(u: FloatArray) -> FloatArray:
        return u[:, 0] + u[:, 1] / 4

    problem = Problem(
        (x, z),
        (Discipline("first", response, (x, b), (a,)), Discipline("second", response, (z, a), (b,))),
        objectives=(Term(lambda u: ((u - 1) ** 2).sum(axis=1), (a, b)),),
    )
    return Session(
        problem, initial_couplings={a: 0.0, b: 0.0}, options=CoordinationOptions(max_iterations=3)
    )


def test_trains_on_coupled_samples_and_local_proposals() -> None:
    """The training set must include verified responses at the two independent optima."""
    session = _session()
    run(session, CSSO())
    assert session.status == "converged"
    np.testing.assert_allclose(session.x, [0.75, 0.75], atol=1e-5)
    np.testing.assert_allclose(session.y, [1.0, 1.0], atol=1e-5)
    first, refit = [
        decision.metrics["training"]
        for decision in session.history[0].decisions
        if decision.label == "coupled samples"
    ]
    assert isinstance(first, np.ndarray) and isinstance(refit, np.ndarray)
    np.testing.assert_array_equal(refit[:-2], first)
    x, z, a, b = refit.T
    np.testing.assert_allclose(a, x + b / 4, atol=1e-9)
    np.testing.assert_allclose(b, z + a / 4, atol=1e-9)
    # With z fixed at zero, b = a/4. The local minimum occurs at a = 20/17.
    np.testing.assert_allclose(refit[-2:, :2], np.eye(2) * (15 / 16) * (20 / 17), atol=1e-5)


def test_poor_model_cannot_certify_a_stationary_design() -> None:
    """An unchanged system design with a prediction error must fail the stop test."""

    def wrong(_inputs: FloatArray, outputs: FloatArray) -> Predictor:
        return lambda u: np.ones((len(u), outputs.shape[1]))

    session = _session()
    run(session, CSSO(fitter=wrong))
    assert session.status == "max_iterations"
    assert session.final is not None
    assert session.final.metrics["predicted_cost"] == 0
    assert session.final.metrics["prediction_error"] == 1
    assert session.final.objective_value == 2


def test_quadratic_stencil_identifies_interactions_at_a_bound() -> None:
    """One-sided perturbations must distinguish squares and cross products."""

    def terms(x: FloatArray) -> FloatArray:
        return np.column_stack((x[:, 0] ** 2 - x[:, 1], x[:, 0] * x[:, 1]))

    samples = sample_stencil(np.array([1.0, 0.0]), np.zeros(2), np.ones(2), step=1.0)
    assert np.all((samples >= 0.0) & (samples <= 1.0))
    predict = fit_quadratic(samples, terms(samples))
    query = np.array([[0.7, 0.4], [0.25, 0.55]])
    np.testing.assert_allclose(predict(query), terms(query), atol=1e-14)
    assert predict(query[:0]).shape == (0, 2)
