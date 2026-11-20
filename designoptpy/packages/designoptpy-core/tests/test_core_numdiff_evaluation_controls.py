# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the row budget, the row cap per call, the known base value, and the call evidence.

The general finite-difference functions ``gradient`` and ``hessian`` decide which rows reach the
supplied function and in which calls. These tests count the rows and the calls of small
polynomial functions, whose derivatives are known, and compare the derivatives with and without
each control.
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
    """Return ``x0**2 + x1**2 + x2**2 + x0*x1`` for each design row.

    Parameters
    ----------
    points : FloatArray
        Design rows, shape ``(n_rows, 3)``.

    Returns
    -------
    FloatArray
        One value per row, shape ``(n_rows,)``.
    """
    return points[:, 0] ** 2 + points[:, 1] ** 2 + points[:, 2] ** 2 + points[:, 0] * points[:, 1]


def _single(result: DerivativeResult | tuple[DerivativeResult, ...]) -> DerivativeResult:
    """Return the result of a function with one output group.

    Parameters
    ----------
    result : DerivativeResult | tuple[DerivativeResult, ...]
        Result of ``gradient`` or ``hessian``.

    Returns
    -------
    DerivativeResult
        The single result.
    """
    assert isinstance(result, DerivativeResult)
    return result


def test_base_value_replaces_the_base_row_with_the_same_derivative() -> None:
    """Check that a known base value saves the base row and keeps the derivative.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    At ``(1, 2, 3)`` the function value is ``1 + 4 + 9 + 2 = 16``. The forward stencil ``(0, 1)``
    has the weight ``-1`` at offset zero, so it lists the base row: four rows without the known
    value and three with it. The default Hessian stencil has the second-derivative weight ``-2``
    at offset zero: nineteen rows (base, six axial, twelve corners) without and eighteen with
    the value. The replaced row is exactly the known value, so every derivative is equal bit
    for bit.

    Regression: a known base value adds a row or changes the derivative.
    """
    sample = np.array([[1.0, 2.0, 3.0]])
    controls = {"relative_points": (0, 1), "step_size": 1e-3, "use_relative_step_size": False}
    plain = _single(gradient(_quadratic, sample, **controls))
    known = _single(gradient(_quadratic, sample, base_value=16.0, **controls))
    assert_array_equal(known.values, plain.values)
    assert (plain.evaluations, known.evaluations) == (4, 3)
    assert not np.any(np.all(known.evaluation_points == sample, axis=1))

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
    """Check that a malformed known base value raises ValueError.

    Parameters
    ----------
    sample : FloatArray
        Design samples of the call.
    base_value : object
        Malformed known value: for two samples, with a NaN entry, with two columns for a
        one-column function, or as two groups for a one-group function.
    relative_points : tuple[int, ...]
        Stencil offsets. The central stencil lists no base row, so the width check must run
        without the replacement.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The one-output function has one column, so a known row must hold one value, and a tuple
    must hold one row per output group.

    Regression: a malformed known value passes silently.
    """
    with pytest.raises(ValueError, match="base_value"):
        gradient(_quadratic, sample, relative_points=relative_points, base_value=base_value)


def test_max_evaluations_rejects_before_any_callback_call() -> None:
    """Check that the row budget raises before the first call and admits an exact fit.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The central gradient in two coordinates needs ``2 * 2 = 4`` rows. A limit of three raises
    with ``requested_rows == 4`` and no call. A limit of four succeeds. An empty sample set
    plans zero rows, so the limit zero admits it.

    Regression: a budget is bypassed or rows are evaluated before the error.
    """
    calls: list[int] = []

    def counting(points: FloatArray) -> FloatArray:
        """Record the rows of each call and return the row sums.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape ``(n_rows, 2)``.

        Returns
        -------
        FloatArray
            Row sums, shape ``(n_rows,)``.
        """
        calls.append(points.shape[0])
        return np.sum(points, axis=1)

    with pytest.raises(DerivativeBudgetExceededError) as error:
        gradient(counting, np.zeros((1, 2)), max_evaluations=3)
    assert error.value.requested_rows == 4
    assert error.value.max_evaluations == 3
    assert calls == []
    assert _single(gradient(counting, np.zeros((1, 2)), max_evaluations=4)).evaluations == 4
    assert _single(gradient(counting, np.zeros((0, 2)), max_evaluations=0)).evaluations == 0


def test_evaluation_batch_size_splits_calls_and_keeps_values() -> None:
    """Check that the row cap splits the calls and keeps the derivative bit for bit.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The central gradient of a two-output function in two coordinates has four rows. A cap of
    three gives calls of three and one rows, and one adapter call per batch. The function
    treats its rows independently, so each value equals the value of the unbatched call. A
    function whose output width changes between calls cannot be assembled and raises.

    Regression: batching changes values or accepts unstable outputs.
    """
    calls: list[int] = []

    def pair(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return ``(x0*x1, x0 - x1**2)`` and record the rows of each call.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape ``(n_rows, 2)``.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Two output groups, each with one value per row.
        """
        calls.append(points.shape[0])
        return points[:, 0] * points[:, 1], points[:, 0] - points[:, 1] ** 2

    adapter_calls: list[int] = []

    def adapter(function: Callable[[FloatArray], object], points: FloatArray) -> object:
        """Record one adapter call and evaluate the function.

        Parameters
        ----------
        function : Callable[[FloatArray], object]
            Supplied function.
        points : FloatArray
            Rows of the batch.

        Returns
        -------
        object
            The function output.
        """
        adapter_calls.append(points.shape[0])
        return function(points)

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
    for plain, split in zip(unbatched, batched, strict=True):
        assert_array_equal(split.values, plain.values)
        assert split.evaluations == 4

    widths = iter((1, 2))

    def unstable(points: FloatArray) -> FloatArray:
        """Return one column in the first call and two columns in the second call.

        Parameters
        ----------
        points : FloatArray
            Design rows.

        Returns
        -------
        FloatArray
            Zero matrix with a changing width.
        """
        return np.zeros((points.shape[0], next(widths)))

    with pytest.raises(ValueError, match="stable between evaluation batches"):
        gradient(unstable, sample, evaluation_batch_size=2)


def test_batched_calls_keep_the_outputs_of_a_reused_buffer() -> None:
    """Check that a function which reuses one output buffer gives the correct derivative.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``f(x) = x0 + 3*x1`` has the gradient ``(1, 3)``. The central gradient at ``(1, 2)`` has
    four rows, so a cap of two makes two calls. The function writes each answer into the same
    two-element buffer. The engine must keep the values of the first call before the second
    call overwrites them.

    Regression: batched outputs alias the buffer of the function, so the last call replaces the
    values of the earlier calls in the derivative and in the retained trace.
    """
    buffer = np.empty(2)

    def linear_in_place(points: FloatArray) -> FloatArray:
        """Write ``x0 + 3*x1`` of each row into one reused buffer and return that buffer.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape ``(n_rows, 2)`` with at most two rows.

        Returns
        -------
        FloatArray
            A view of the shared buffer with one value per row, shape ``(n_rows,)``.
        """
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
    assert_allclose(result.values, [[[1.0, 3.0]]], atol=1e-9)
    points = result.evaluation_points
    assert_allclose(result.function_values[:, 0], points[:, 0] + 3.0 * points[:, 1], atol=1e-12)


def test_callback_metadata_is_kept_once_per_call() -> None:
    """Check that the metadata of each call is kept in call order with the trace.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``f(x) = x0**2 + 3*x1`` has the gradient ``(2 * x0, 3) = (4, 3)`` at ``(2, 4)``. The central
    gradient has four rows, so a cap of two makes two calls, and the adapter labels them
    ``"0"`` and ``"1"``. Without the trace no metadata is kept. A plain-array function makes one
    call without metadata, which gives one None entry.

    Regression: metadata is lost, merged across calls, or kept without the trace.
    """

    def linear(points: FloatArray) -> FloatArray:
        """Return ``x0**2 + 3*x1`` for each design row.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape ``(n_rows, 2)``.

        Returns
        -------
        FloatArray
            One value per row.
        """
        return points[:, 0] ** 2 + 3.0 * points[:, 1]

    labels: list[int] = []

    def labelled(
        function: Callable[[FloatArray], object], points: FloatArray
    ) -> FunctionEvaluation:
        """Evaluate one batch and label it with its call index.

        Parameters
        ----------
        function : Callable[[FloatArray], object]
            Supplied function.
        points : FloatArray
            Rows of the batch.

        Returns
        -------
        FunctionEvaluation
            The values and the metadata ``{"call": "<index>"}``.
        """
        labels.append(len(labels))
        return FunctionEvaluation(function(points), {"call": str(labels[-1])})

    sample = np.array([[2.0, 4.0]])
    controls = {"step_size": 1e-3, "use_relative_step_size": False, "evaluation_batch_size": 2}
    result = _single(gradient(linear, sample, evaluation_adapter=labelled, **controls))
    assert_allclose(result.values, [[[4.0, 3.0]]], atol=1e-9)
    assert [dict(entry) for entry in result.batch_metadata] == [{"call": "0"}, {"call": "1"}]
    labels.clear()
    untraced = _single(
        gradient(
            linear,
            sample,
            evaluation_adapter=labelled,
            retain_evaluation_trace=False,
            **controls,
        )
    )
    assert untraced.batch_metadata == ()
    assert _single(gradient(linear, sample)).batch_metadata == (None,)


def test_evaluation_count_survives_without_the_trace() -> None:
    """Check that the row count does not depend on the retained trace.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The default Hessian in two coordinates evaluates one base row, four axial rows, and four
    corner rows: nine rows. The trace matrices are then empty with known widths. The central
    gradient in three coordinates evaluates six rows.

    Regression: the count is lost or depends on the trace.
    """
    result = _single(
        hessian(
            lambda points: points[:, 0] ** 2 * points[:, 1],
            np.array([[1.0, 2.0]]),
            retain_evaluation_trace=False,
        )
    )
    assert result.evaluations == 9
    assert result.evaluation_points.shape == (0, 2)
    assert result.function_values.shape == (0, 1)
    traced = _single(
        gradient(lambda points: np.sum(points**2, axis=1), np.array([[1.0, 2.0, 3.0]]))
    )
    assert traced.evaluations == 6
    assert traced.evaluation_points.shape[0] == 6
