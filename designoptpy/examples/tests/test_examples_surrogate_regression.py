# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the polynomial and Gaussian-process regression example on one oscillating response.

The example records its run in a temporary folder and passes ``show_figures=False``: the
figure is saved there as a Portable Network Graphics (PNG) file and closed, and no window
opens.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from examples.simple_examples.surrogate_regression import run as surrogate_regression

PNG_SIGNATURE = b"\x89PNG"


def test_surrogate_regression_gaussian_process_follows_the_oscillation(tmp_path: Path) -> None:
    """Both validation errors are finite, and the Gaussian process beats a constant prediction.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the figure.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Predicting the training mean everywhere gives a validation RMSE of about 0.31. The
    fitted Gaussian process must do much better than that collapse.

    Root mean square error (RMSE) compares predictions with independent validation
    observations.

    Regression: the regression example collapsing its oscillatory fit to a near-constant
    prediction, or no longer saving its figure into the run folder.
    """
    errors = surrogate_regression(results_folder=tmp_path, show_figures=False)
    assert np.isfinite(errors["polynomial"]) and errors["polynomial"] >= 0.0
    assert errors["gaussian_process"] < 0.05
    (figure_path,) = tmp_path.rglob("figure.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
