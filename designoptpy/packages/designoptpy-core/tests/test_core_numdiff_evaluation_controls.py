# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the evaluation controls of ``gradient`` and ``hessian``.

The controls are the row budget, the row cap per call, the known base value, and the call records.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.core.numdiff import (
    DerivativeBudgetExceededError,
    DerivativeResult,
    FunctionEvaluation,
    gradient,
    hessian,
)


def _quadratic(points: FloatArray) -> FloatArray:
    """Return ``x0**2 + x1**2 + x2**2 + x0*x1`` for each design row."""
    return points[:, 0] ** 2 + points[:, 1] ** 2 + points[:, 2] ** 2 + points[:, 0] * points[:, 1]


def _single(result: DerivativeResult | tuple[DerivativeResult, ...]) -> DerivativeResult:
    """Return the only result of a function with one output group."""
    assert isinstance(result, DerivativeResult)
    return result


def test_base_value_replaces_the_base_row_with_the_same_derivative() -> None:
    """A known base value saves the base row and keeps every derivative bit for bit."""
    # f(1, 2, 3) = 1 + 4 + 9 + 2 = 16.
    sample = np.array([[1.0, 2.0, 3.0]])
    # The forward stencil (0, 1) has the weight -1 at offset zero, so it lists the base row:
    # four rows without the known value and three with it.
    controls = {"relative_points": (0, 1), "step_size": 1e-3, "use_relative_step_size": False}
    plain = _single(gradient(_quadratic, sample, **controls))
    known = _single(gradient(_quadratic, sample, base_value=16.0, **controls))
    assert_array_equal(known.values, plain.values)
    assert (plain.evaluations, known.evaluations) == (4, 3)
    assert not np.any(np.all(known.evaluation_points == sample, axis=1))

    # The default Hessian stencil has the weight -2 at offset zero: nineteen rows (base,
    # six axial, twelve corners) without the known value and eighteen with it.
    plain_hessian = _single(hessian(_quadratic, sample))
    known_hessian = _single(hessian(_quadratic, sample, base_value=16.0))
    assert_array_equal(known_hessian.values, plain_hessian.values)
    assert known_hessian.gradient_values is not None
    assert plain_hessian.gradient_values is not None
    assert_array_equal(known_hessian.gradient_values, plain_hessian.gradient_values)
    assert (plain_hessian.evaluations, known_hessian.evaluations) == (19, 18)


@pytest.mark.parametrize(
    ("sample", "base_value", "relative_points"),
    [
        # _quadratic has one output column and one output group, so a known row holds one value
        # and a tuple holds one row. The central stencil (-1, 0, 1) lists no base row.
        (np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]), 16.0, (0, 1)),
        (np.array([[1.0, 2.0, 3.0]]), np.nan, (0, 1)),
        (np.array([[1.0, 2.0, 3.0]]), [16.0, 1.0], (0, 1)),
        (np.array([[1.0, 2.0, 3.0]]), [16.0, 1.0], (-1, 0, 1)),
        (np.array([[1.0, 2.0, 3.0]]), (16.0, 1.0), (0, 1)),
    ],
    ids=["two-samples", "nan-entry", "wrong-width", "wrong-width-unused", "tuple-length"],
)
def test_base_value_contract_is_checked(
    sample: FloatArray, base_value: object, relative_points: tuple[int, ...]
) -> None:
    """A malformed known base value raises ValueError, also for a stencil without a base row."""
    with pytest.raises(ValueError, match="base_value"):
        gradient(_quadratic, sample, relative_points=relative_points, base_value=base_value)


def test_max_evaluations_rejects_before_any_callback_call() -> None:
    """The row budget raises before the first call and admits an exact fit and no rows."""
    calls: list[int] = []

    def counting(points: FloatArray) -> FloatArray:
        """Record the rows of each call and return the row sums."""
        calls.append(points.shape[0])
        return np.sum(points, axis=1)

    # The central gradient in two coordinates needs 2 * 2 = 4 rows.
    with pytest.raises(DerivativeBudgetExceededError) as error:
        gradient(counting, np.zeros((1, 2)), max_evaluations=3)
    assert error.value.requested_rows == 4
    assert error.value.max_evaluations == 3
    assert calls == []
    assert _single(gradient(counting, np.zeros((1, 2)), max_evaluations=4)).evaluations == 4
    assert _single(gradient(counting, np.zeros((0, 2)), max_evaluations=0)).evaluations == 0


def test_evaluation_batch_size_splits_calls_and_keeps_values() -> None:
    """The row cap splits the calls, keeps the values bit for bit, and rejects unstable widths."""
    calls: list[int] = []

    def pair(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return ``(x0*x1, x0 - x1**2)`` and record the rows of each call."""
        calls.append(points.shape[0])
        return points[:, 0] * points[:, 1], points[:, 0] - points[:, 1] ** 2

    adapter_calls: list[int] = []

    def adapter(function: Callable[[FloatArray], object], points: FloatArray) -> object:
        """Record one adapter call and evaluate the function."""
        adapter_calls.append(points.shape[0])
        return function(points)

    # The central gradient in two coordinates has four rows: a cap of three gives 3 + 1.
    sample = np.array([[0.5, -1.5]])
    controls = {"step_size": 1e-4, "use_relative_step_size": False}
    unbatched = gradient(pair, sample, **controls)
    calls.clear()
    batched = gradient(
        pair, sample, evaluation_batch_size=3, evaluation_adapter=adapter, **controls
    )
    assert calls == [3, 1]
    assert adapter_calls == [3, 1]
    assert isinstance(unbatched, tuple)
    assert isinstance(batched, tuple)
    # The rows are independent, so each batched value equals the unbatched value.
    for plain, split in zip(unbatched, batched, strict=True):
        assert_array_equal(split.values, plain.values)
        assert split.evaluations == 4

    widths = iter((1, 2))

    def unstable(points: FloatArray) -> FloatArray:
        """Return one column in the first call and two columns in the second call."""
        return np.zeros((points.shape[0], next(widths)))

    with pytest.raises(ValueError, match="stable between evaluation batches"):
        gradient(unstable, sample, evaluation_batch_size=2)


def test_batched_calls_keep_the_outputs_of_a_reused_buffer() -> None:
    """Batched calls into one reused output buffer keep each value in the derivative and trace."""
    buffer = np.empty(2)

    def linear_in_place(points: FloatArray) -> FloatArray:
        """Write ``x0 + 3*x1`` of each row into one reused buffer and return that buffer."""
        answer = buffer[: points.shape[0]]
        answer[:] = points[:, 0] + 3.0 * points[:, 1]
        return answer

    result = _single(
        gradient(
            linear_in_place,
            np.array([[1.0, 2.0]]),
            step_size=1e-3,
            use_relative_step_size=False,
            evaluation_batch_size=2,
            retain_evaluation_trace=True,
        )
    )
    # x0 + 3*x1 has the gradient (1, 3). Four rows with a cap of two give two calls into one
    # buffer, so the values of the first call must be kept before the second call.
    assert_allclose(result.values, [[[1.0, 3.0]]], atol=1e-9)
    points = result.evaluation_points
    assert_allclose(result.function_values[:, 0], points[:, 0] + 3.0 * points[:, 1], atol=1e-12)


def test_callback_metadata_is_kept_once_per_call() -> None:
    """The metadata of each call is kept once, in call order, and only with the trace."""

    def quadratic_in_x0(points: FloatArray) -> FloatArray:
        """Return ``x0**2 + 3*x1`` for each design row."""
        return points[:, 0] ** 2 + 3.0 * points[:, 1]

    labels: list[int] = []

    def labelled(
        function: Callable[[FloatArray], object], points: FloatArray
    ) -> FunctionEvaluation:
        """Evaluate one batch and label it with its call index."""
        labels.append(len(labels))
        return FunctionEvaluation(function(points), {"call": str(labels[-1])})

    sample = np.array([[2.0, 4.0]])
    controls = {"step_size": 1e-3, "use_relative_step_size": False, "evaluation_batch_size": 2}
    result = _single(gradient(quadratic_in_x0, sample, evaluation_adapter=labelled, **controls))
    # The gradient of x0**2 + 3*x1 at (2, 4) is (4, 3).
    # Four rows with a cap of two give two calls, labelled 0 and 1.
    assert_allclose(result.values, [[[4.0, 3.0]]], atol=1e-9)
    assert [dict(entry) for entry in result.batch_metadata] == [{"call": "0"}, {"call": "1"}]
    labels.clear()
    untraced = _single(
        gradient(
            quadratic_in_x0,
            sample,
            evaluation_adapter=labelled,
            retain_evaluation_trace=False,
            **controls,
        )
    )
    assert untraced.batch_metadata == ()
    # A plain-array function makes one call without metadata.
    assert _single(gradient(quadratic_in_x0, sample)).batch_metadata == (None,)


def test_evaluation_count_survives_without_the_trace() -> None:
    """The row count is kept when the evaluation trace is not retained."""
    result = _single(
        hessian(
            lambda points: points[:, 0] ** 2 * points[:, 1],
            np.array([[1.0, 2.0]]),
            retain_evaluation_trace=False,
        )
    )
    # One base row, four axial rows, and four corner rows in two coordinates.
    assert result.evaluations == 9
    assert result.evaluation_points.shape == (0, 2)
    assert result.function_values.shape == (0, 1)
    traced = _single(
        gradient(lambda points: np.sum(points**2, axis=1), np.array([[1.0, 2.0, 3.0]]))
    )
    # The central gradient in three coordinates has 2 * 3 rows.
    assert traced.evaluations == 6
    assert traced.evaluation_points.shape[0] == 6
