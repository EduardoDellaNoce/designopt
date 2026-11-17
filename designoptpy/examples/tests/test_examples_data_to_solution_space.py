# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the complete noisy-data, surrogate, and solution-box example.

The example fits a surrogate to noisy observations of an affine system, optimizes a solution
box on the surrogate, and validates the box on independent noise-free samples. The validation
fraction (purity) is the share of validation samples that satisfy the requirements. The
complete workflow is slow, so it runs in the dedicated slow-test group. Every call passes
``results_folder=None``, so the tests write no file.
"""

from __future__ import annotations

import numpy as np
import pytest

from examples.simple_examples.data_to_model_to_solution_space import noise_free_system, run


@pytest.mark.slow
def test_complete_seeded_workflow_returns_a_validated_box() -> None:
    """The affine noise-free system and small training noise yield a high-purity region.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The purity threshold 0.9 allows sampling and model error.

    Regression: the noisy-data workflow returning an unvalidated or low-purity solution box.
    """
    result = run(
        rng=4, sso_iterations=4, sso_samples=80, validation_samples=500, results_folder=None
    )
    assert len(result.cross_validation.folds) == 5
    assert np.all(np.isfinite(result.cross_validation.metrics.rmse))
    assert result.optimum.design.shape == (3,)
    assert result.solution_space.candidate_box.dimension == 3
    assert result.validation.in_region_count == 500
    purity = result.validation.empirical_purity
    assert purity is not None and 0.9 <= purity <= 1.0
    assert result.validation.purity_interval is not None
    measures = noise_free_system(result.optimum.design.reshape(1, -1))
    assert np.all((measures >= 0.70) & (measures <= 1.30))


@pytest.mark.parametrize("count", [0, -1, True, 1.5, np.nan])
def test_independent_validation_requires_positive_integer_count(count: int | float) -> None:
    """Invalid validation requests fail at the workflow boundary.

    Parameters
    ----------
    count : int | float
        Invalid independent-validation sample count: zero, negative, Boolean, fractional, or
        NaN.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Zero, negative, Boolean, fractional, and nonfinite counts cannot specify independent
    draws.

    Regression: invalid validation counts reaching the expensive model-to-region workflow.
    """
    with pytest.raises((TypeError, ValueError), match="validation_samples"):
        run(validation_samples=count, results_folder=None)  # type: ignore[arg-type]
