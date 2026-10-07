"""Exercise fitting and prediction through deferred surrogate public exports.

An affine response has a constant term and a coefficient for each input.
Least squares recovers this exact response from consistent observations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import designopt.surrogate as surrogate


def test_public_linear_fit_predicts_an_affine_response() -> None:
    """The package facade preserves the fitted response 2*x + 1."""
    model = surrogate.LinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [3.0], [5.0]])
    )
    prediction = surrogate.predict_measures(model, np.array([[0.5], [1.5]]))
    assert_allclose(prediction.mean, [[2.0], [4.0]], atol=1e-12)
    assert prediction.standard_deviation is None


def test_interactive_discovery_lists_prediction_and_plotting_capabilities() -> None:
    """Completion exposes useful names without requesting their values."""
    assert {"Prediction", "LinearSurrogate", "plot_surrogate_sections"}.issubset(dir(surrogate))


def test_unknown_public_export_reports_the_requested_name() -> None:
    """An unavailable capability raises AttributeError with its stable name token."""
    name = "unavailable_export"
    with pytest.raises(AttributeError, match="unavailable_export"):
        getattr(surrogate, name)
