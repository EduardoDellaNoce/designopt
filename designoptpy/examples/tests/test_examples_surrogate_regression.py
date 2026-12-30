# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the polynomial and Gaussian-process regression example on one oscillating response."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from examples.surrogate_models.surrogate_regression import run as surrogate_regression

PNG_SIGNATURE = b"\x89PNG"


def test_surrogate_regression_gaussian_process_follows_the_oscillation(tmp_path: Path) -> None:
    """Both validation errors are finite, and the Gaussian process beats a constant prediction."""
    errors = surrogate_regression(results_folder=tmp_path, show_figures=False)
    assert np.isfinite(errors["polynomial"]) and errors["polynomial"] >= 0.0
    # Predicting the training mean everywhere gives a validation RMSE of about 0.31.
    assert errors["gaussian_process"] < 0.05
    (figure_path,) = tmp_path.rglob("figure.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
