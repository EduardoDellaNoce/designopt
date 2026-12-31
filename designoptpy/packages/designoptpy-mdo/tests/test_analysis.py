# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check feedback analysis and its evidence for individual design rows."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.mdo import (
    AnalysisOptions,
    Design,
    Discipline,
    HistoryOptions,
    Output,
    Problem,
    analyze,
)


def test_update_order_and_residuals() -> None:
    """Check both update orders against the same hand-solved equations.

    This catches a residual check at mixed inputs from a sequential sweep.
    """
    x, a, b = Design("x", 3.0), Output("a", scale=2.0), Output("b")
    first = Discipline("first", lambda u: u[:, 0] + 0.2 * u[:, 1], (x, b), (a,))
    second = Discipline("second", lambda u: u[:, 0] + 0.5 * u[:, 1], (x, a), (b,))
    problem = Problem((x,), (first, second))
    start = {a: 0.0, b: 0.0}
    sequential = analyze(problem, [3.0], initial_couplings=start)
    simultaneous = analyze(
        problem, [3.0], initial_couplings=start, options=AnalysisOptions(method="jacobi")
    )
    sweep = sequential.history[0]
    np.testing.assert_allclose(sweep.outgoing, [[3.0, 4.5]])
    np.testing.assert_allclose(sweep.residuals, [[-0.9, 0.0]])
    np.testing.assert_allclose(sweep.scaled_error, [0.45])
    np.testing.assert_allclose(simultaneous.history[0].outgoing, [[3.0, 3.0]])
    np.testing.assert_allclose(simultaneous.history[0].residuals, [[-0.6, -1.5]])
    for result in (sequential, simultaneous):
        assert result.converged[0]
        np.testing.assert_allclose(result.values, [[3.0, 4.0, 5.0]], atol=1e-9, rtol=0)


def test_only_unresolved_rows_reenter_the_loop() -> None:
    """Trace two rows through an upstream model, a self-loop and a downstream model.

    This protects against forwarding a stale value after nonconvergence.
    """
    x, drive, pair, cost = Design("x", 0), Output("drive"), Output("pair", 2), Output("cost")
    rows_seen: list[int] = []

    def step(u: FloatArray) -> FloatArray:
        """Return the input and the input shifted by the drive."""
        rows_seen.append(len(u))
        return np.column_stack((u[:, 0], u[:, 0] + u[:, 1]))

    model = Problem(
        (x,),
        (
            Discipline("sink", lambda u: u, (pair[0],), (cost,)),
            Discipline("loop", step, (pair[1], drive), (pair,)),
            Discipline("source", lambda u: u, (x,), (drive,)),
        ),
    )
    settings = AnalysisOptions(max_sweeps=2)
    result = analyze(model, [[1.0], [0.0]], initial_couplings={pair: [0, 0]}, options=settings)
    np.testing.assert_array_equal(result.converged, [False, True])
    np.testing.assert_array_equal(result.sweeps, [2, 1])
    np.testing.assert_array_equal(result.history[1].rows, [0])
    np.testing.assert_array_equal(result.outputs[pair], [[2, 2], [0, 0]])
    np.testing.assert_array_equal(result.outputs[cost], [[np.nan], [0]])
    assert result.rows == {"source": 2, "loop": sum(rows_seen), "sink": 1}
    assert result.calls == {"source": 1, "loop": len(rows_seen), "sink": 1}
    assert not result.outputs[pair].flags.writeable
    assert rows_seen[-1] == 1


def test_small_relaxed_step_does_not_certify_an_equilibrium() -> None:
    """Check the true residual for an equation with no root.

    A convergence test based on the step size alone would incorrectly pass.
    """
    x, y = Design("x", 0), Output("y")
    model = Problem((x,), (Discipline("shift", lambda u: u + 1, (y,), (y,)),))
    controls = AnalysisOptions(relaxation=1e-12, max_sweeps=5)
    result = analyze(model, [0], initial_couplings={y: 0}, options=controls)
    assert not result.converged[0]
    np.testing.assert_allclose(result.scaled_error, [1.0])
    reduced = analyze(
        model,
        [0],
        initial_couplings={y: 0},
        options=controls,
        history_options=HistoryOptions(history_stride=3, history_limit=2),
    )
    assert [s.number for s in reduced.history] == [3, 5]
    assert reduced.rows == result.rows
    np.testing.assert_array_equal(reduced.values, result.values)
    np.testing.assert_array_equal(reduced.converged, result.converged)


def test_relaxation_preserves_an_exact_solution() -> None:
    """Keep the original root under damping.

    Separately rounded weights can move an exact root by one floating-point step.
    """
    x, y = Design("x", 0.3), Output("y")
    model = Problem((x,), (Discipline("midpoint", lambda u: u.mean(axis=1), (x, y), (y,)),))
    result = analyze(
        model,
        [0.3],
        initial_couplings={y: 0.3},
        options=AnalysisOptions(tolerance=0.0, relaxation=0.1, max_sweeps=1),
    )
    assert result.converged[0]
    assert result.outputs[y][0, 0] == 0.3


def test_empty_batch_validates_only_the_declarations() -> None:
    """Preserve response widths without probing a model.

    A missing feedback value must still fail before the first callback.
    """
    x, y = Design("x", 0), Output("y")
    model = Problem((x,), (Discipline("copy", lambda u: u, (y,), (y,)),))
    empty = np.empty((0, 1))
    with pytest.raises(ValueError, match="y"):
        analyze(model, empty)
    result = analyze(model, empty, initial_couplings={y: 1})
    assert result.values.shape == (0, 2)
    assert result.calls == {"copy": 0}
