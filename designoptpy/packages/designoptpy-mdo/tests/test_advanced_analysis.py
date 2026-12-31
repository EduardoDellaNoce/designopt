# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check stronger feedback iterations and independent model execution."""

from threading import get_ident

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray


@pytest.mark.parametrize(
    "options",
    [
        mdo.AnalysisOptions(method="anderson"),
        mdo.AnalysisOptions(method="broyden"),
        mdo.AnalysisOptions(method="newton"),
        mdo.AnalysisOptions(method="jacobi", adaptive_relaxation=True),
        mdo.AnalysisOptions(adaptive_relaxation=True),
    ],
)
def test_acceleration_keeps_rows_independent(options: mdo.AnalysisOptions) -> None:
    """The first row starts at its root. The others have divergent fixed-point iterations."""
    x, y = mdo.Design("x", 3.0), mdo.Output("y", scale=2)
    d = mdo.Discipline("loop", lambda u: u[:, 0] - 2 * u[:, 1], (x, y), (y,))
    result = mdo.analyze(
        mdo.Problem((x,), (d,)), [[0], [3], [-6]], initial_couplings={y: 0}, options=options
    )
    assert np.all(result.converged)
    np.testing.assert_allclose(result.outputs[y], [[0], [1], [-2]])
    assert result.sweeps[0] == 1
    assert all(0 not in sweep.rows for sweep in result.history[1:])


def test_newton_uses_local_derivatives_and_charges_the_work() -> None:
    """Reordered inputs and unequal scales must produce one exact Newton step."""
    x = mdo.Design("x", 3.0)
    a, b = mdo.Output("a", scale=2), mdo.Output("b", scale=5)
    first = mdo.Discipline(
        "first", lambda u: u[:, 0] + 2 * u[:, 1], (x, b), (a,), jacobian=lambda u: [[1.0, 2.0]]
    )
    second = mdo.Discipline(
        "second", lambda u: u[:, 1] - u[:, 0], (a, x), (b,), jacobian=lambda u: [[-1.0, 1.0]]
    )
    model = mdo.Problem((x,), (first, second))
    options = mdo.AnalysisOptions(method="newton", differentiation="analytical", max_sweeps=1)
    result = mdo.analyze(model, [3.0], initial_couplings={a: 0, b: 0}, options=options)
    assert result.converged[0]
    np.testing.assert_allclose(result.values, [[3, 3, 0]], atol=1e-12)
    assert result.rows == {"first": 3, "second": 3}


def test_singular_newton_step_uses_the_relaxed_update() -> None:
    """Roundoff in a unit response slope must not generate a huge Newton correction."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    d = mdo.Discipline("shift", lambda u: u + 1, (y,), (y,))
    result = mdo.analyze(
        mdo.Problem((x,), (d,)),
        [1.0],
        initial_couplings={y: 0.0},
        options=mdo.AnalysisOptions(method="newton", max_sweeps=1, relaxation=0.5),
    )
    assert not result.converged[0]
    np.testing.assert_array_equal(result.outputs[y], [[0.5]])


def test_parallel_jacobi_observes_frozen_inputs_and_the_shared_cap() -> None:
    """One budget slot can start only one callback, even with multiple workers."""
    x, a, b = mdo.Design("x", 1.0), mdo.Output("a"), mdo.Output("b")
    workers: list[int] = []

    def average(inputs: FloatArray) -> FloatArray:
        workers.append(get_ident())
        return inputs.mean(axis=1)

    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("first", average, (x, b), (a,)),
            mdo.Discipline("second", average, (x, a), (b,)),
        ),
        objectives=(mdo.Term(lambda u: u**2, (a,)),),
    )
    start = {a: 0.0, b: 0.0}
    options = mdo.AnalysisOptions(method="jacobi", workers=2)
    limited = mdo.solve(model, mdo.MDF(options), initial_couplings=start, max_discipline_rows=1)
    assert limited.status == "max_discipline_rows" and not limited.success
    assert sum(limited.rows.values()) == len(workers) == 1
    assert get_ident() not in workers
    run = mdo.analyze(model, [1.0], initial_couplings=start, options=options)
    np.testing.assert_allclose(run.history[0].outgoing, [[0.5, 0.5]])
    assert run.converged[0]
    assert sum(run.rows.values()) == len(workers) - 1
