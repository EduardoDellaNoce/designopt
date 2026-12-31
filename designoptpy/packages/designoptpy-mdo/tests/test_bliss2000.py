# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check optimized discipline sampling in bi-level integrated system synthesis 2000."""

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray


def _loop() -> tuple[mdo.Problem, mdo.Output]:
    """The constrained minimum has x = 1 and a = 1 + a/4."""
    x = mdo.Design("x", 1.75, bounds=(0, 2), owner="local")
    a = mdo.Output("a")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("local", lambda u: u[:, 0] ** 2 + u[:, 1] / 4, (x, a), (a,)),),
        objectives=(mdo.Term(lambda u: u, (a,)),),
        inequalities=(mdo.Term(lambda u: 1 - u, (x,), owner="local"),),
    )
    return model, a


def test_training_responses_are_local_optima() -> None:
    """The fitted response must come from the constrained optimum at each frozen target."""
    problem, a = _loop()
    result = mdo.solve(problem, mdo.BLISS2000(), initial_couplings={a: 1.6})
    assert result.success and result.final is not None
    fit = next(d.metrics for d in result.history[0].decisions if d.label == "fit:local")
    samples = np.asarray(fit["inputs"])
    assert np.ptp(samples[:, 0]) > 0 and np.ptp(samples[:, 1]) > 0
    np.testing.assert_allclose(fit["responses"], 1 + samples[:, [0]] / 4, atol=1e-6)
    np.testing.assert_allclose(result.final.design, [1], atol=1e-6)
    assert result.objective_value == pytest.approx(4 / 3)


def test_wrong_surrogate_cannot_certify_consistency() -> None:
    """An inaccurate predictor can agree with its own targets while the actual model fails."""
    problem, a = _loop()

    def biased(inputs: FloatArray, outputs: FloatArray) -> mdo.Predictor:
        """Shift the fitted responses upward by one quarter."""
        predictor = mdo.fit_linear(inputs, outputs)
        return lambda u: predictor(u) + 0.25

    result = mdo.solve(
        problem,
        mdo.BLISS2000(fitter=biased),
        initial_couplings={a: 5 / 3},
        coordination_options=mdo.CoordinationOptions(max_iterations=2),
    )
    assert not result.success and not result.consistent and result.final is not None
    assert result.final.metrics["model_error"] == pytest.approx(0.25)
    np.testing.assert_allclose(result.final.consistency, [0.25], atol=1e-6)
