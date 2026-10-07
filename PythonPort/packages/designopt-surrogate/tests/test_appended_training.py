"""Test model predictions after appending paired observations.

Retain valid previous rows and filter invalid new pairs without changing column widths.
Formula-based linear responses and weights reveal whether updates keep observations aligned.
A weighted coordinate sum plus a constant is an affine response; it gives a known
prediction independent of the fitting implementation.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from designopt.surrogate.linear_models import LinearSurrogate
from designopt.surrogate.model_protocols import _appended_training_matrices
from designopt.surrogate.polynomial_models import PolynomialSurrogate


def test_appended_training_filters_new_rows_and_preserves_previous_observations() -> None:
    """Only finite new pairs are appended, preserving previous rows and output widths."""
    designs, measures = _appended_training_matrices(
        np.array([[2.0], [np.nan], [3.0]]),
        np.array([[5.0, 7.0], [8.0, 9.0], [np.inf, 10.0]]),
        np.array([[0.0], [1.0]]),
        np.array([[1.0, 3.0], [3.0, 5.0]]),
    )
    np.testing.assert_allclose(designs, [[0.0], [1.0], [2.0]], atol=1e-12)
    np.testing.assert_allclose(measures, [[1.0, 3.0], [3.0, 5.0], [5.0, 7.0]], atol=1e-12)


def test_appended_training_requires_a_finite_new_observation() -> None:
    """Existing data does not turn an entirely invalid new batch into a successful update."""
    with pytest.raises(ValueError, match="finite"):
        _appended_training_matrices(
            np.array([[np.nan]]), np.array([1.0]), np.array([[0.0]]), np.array([[0.0]])
        )


@pytest.mark.parametrize("output_mismatch", [False, True])
def test_appended_training_rejects_incompatible_widths(output_mismatch: bool) -> None:
    """Both design and measure widths must agree with retained observations."""
    with pytest.raises(ValueError, match="dimensions"):
        _appended_training_matrices(
            np.ones((1, 1 if output_mismatch else 2)),
            np.ones((1, 2 if output_mismatch else 1)),
            np.zeros((1, 1)),
            np.zeros((1, 1)),
        )


@pytest.mark.parametrize("model_factory", [LinearSurrogate, lambda: PolynomialSurrogate(degree=1)])
def test_update_before_and_after_fit_preserves_linear_predictions(
    model_factory: Callable[[], LinearSurrogate | PolynomialSurrogate],
) -> None:
    """The first update fits a model and later updates retain its formula-based response."""
    model = model_factory()
    model.update(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
    model.update(np.array([[2.0]]), np.array([5.0]))
    np.testing.assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


def test_linear_update_forwards_combined_sample_weights() -> None:
    """Weights for the combined observations can exclude an appended outlier."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
    model.update(np.array([[2.0]]), np.array([100.0]), sample_weights=np.array([1.0, 1.0, 0.0]))
    np.testing.assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)
