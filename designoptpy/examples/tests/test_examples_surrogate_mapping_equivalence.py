# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that a fitted surrogate used as a mapping returns the model's own predictions."""

from __future__ import annotations

import numpy as np

from examples.surrogate_models.surrogate_mapping_equivalence import run


def test_mapping_returns_the_direct_predictions_and_recovers_the_affine_model() -> None:
    """Without noise, the mapping equals the predictions, and the fit recovers ``C`` and ``b``."""
    result = run(results_folder=None, show_figures=False)
    assert result.maximum_difference == 0.0
    assert np.array_equal(result.predictions, result.mapping_response)
    # Twelve designs of an affine model with four coefficients per output fit exactly up to
    # rounding; values of order 1 to 200 allow an absolute 1e-9.
    np.testing.assert_allclose(
        result.fitted_coefficients, result.analytic_coefficients, rtol=0.0, atol=1e-9
    )
    np.testing.assert_allclose(
        result.fitted_intercept, result.analytic_intercept, rtol=0.0, atol=1e-9
    )


def test_noise_changes_the_fit_but_not_the_equivalence() -> None:
    """With noise, the mapping still equals the predictions, while the fit moves away from ``b``."""
    result = run(noise_scale=(1.0, 5.0), results_folder=None, show_figures=False)
    assert result.maximum_difference == 0.0
    # The designs lie far from the origin, so the intercept, an extrapolation to x = 0, moves most.
    assert np.max(np.abs(result.fitted_intercept - result.analytic_intercept)) > 1e-3
