"""Tutorial 03: compare polynomial and Gaussian-process prediction errors.

Both approximations learn the same observations and are checked at withheld interval midpoints.

A Gaussian process models unknown responses through covariance between observed and queried designs.
A polynomial model combines variables raised to integer powers.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from designopt.core.arrays import FloatArray
from designopt.surrogate import GaussianProcessSurrogate, PolynomialSurrogate
from designopt.surrogate.plotting import plot_surrogate_sections


def true_response(designs: FloatArray) -> FloatArray:
    """Return the known response that the surrogates learn.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, 1)
        One design coordinate per row, normally in ``[-1, 1]``.

    Returns
    -------
    ndarray of shape (n_samples, 1)
        ``x**2 + 0.1 * sin(8 * x)``: a quadratic trend with a small oscillation.
    """
    return designs**2 + 0.1 * np.sin(8.0 * designs)


def run(*, figure_path: str | Path | None = None) -> dict[str, float]:
    """Return prediction errors for polynomial and Gaussian-process models.

    Fit both to nine samples of the same oscillatory quadratic, :func:`true_response`.
    Check them on the eight withheld interval midpoints, so validation uses points absent
    from training.

    Parameters
    ----------
    figure_path : str or pathlib.Path, optional
        Save a Portable Network Graphics (PNG) figure at this path. It shows the
        Gaussian-process prediction with the training points (the library view
        ``plot_surrogate_sections``), the polynomial prediction, and the true response.
        Omitted draws no figure. The figure is closed after saving, also after an error.

    Returns
    -------
    dict[str, float]
        Root-mean-square validation error (RMSE) under the keys ``"polynomial"`` and
        ``"gaussian_process"``. Lower values indicate better predictions on this validation
        grid, which gives the same result on every run. ``"constant_prediction"`` holds the
        reference RMSE of predicting the training mean everywhere.
        ``"gaussian_process_length_scale"`` and ``"gaussian_process_noise"`` hold the
        fitted covariance settings in standardized input and output units.

    Notes
    -----
    A Gaussian process predicts from covariance between designs. A polynomial model fits
    coefficients of variable powers.
    The RMSE is ``sqrt(mean((prediction - truth) ** 2))``: the square root of the mean
    squared prediction error, in the units of the response.
    The constant prediction of the training mean ignores the design. Its RMSE, about 0.31
    here, is the reference that a useful surrogate must clearly beat.
    The length scale sets how far apart two designs can be and still have correlated
    responses. Fitting chooses it by maximizing the marginal likelihood of the data.
    That likelihood can have several local optima. With one start, this example stops at a
    length scale near zero and predicts a constant. The default five starts find a larger
    length scale that follows the oscillation.
    """
    training = np.linspace(-1.0, 1.0, 9)[:, None]
    measures = true_response(training)
    validation = (training[:-1] + training[1:]) / 2.0
    truth = true_response(validation)
    polynomial = PolynomialSurrogate(4).fit(training, measures)
    gaussian = GaussianProcessSurrogate().fit(training, measures)
    polynomial_prediction = polynomial.predict(validation).mean
    gaussian_prediction = gaussian.predict(validation).mean
    length_scale, noise = gaussian.fitted_length_scale, gaussian.fitted_noise
    if length_scale is None or noise is None:
        raise RuntimeError("the fitted Gaussian process must report its covariance settings")

    if figure_path is not None:
        figure = plot_surrogate_sections(
            gaussian, design_variable_names=["x"], measure_names=["response"]
        )
        try:
            # The library view draws one prediction line and one set of training points.
            axes = figure.axes[0]
            (gaussian_line,) = axes.get_lines()
            (training_points,) = axes.collections
            gaussian_line.set_label("Gaussian-process prediction")
            training_points.set_label("Training data")
            grid = np.linspace(-1.0, 1.0, 200)[:, None]
            axes.plot(grid[:, 0], true_response(grid)[:, 0], "k--", label="True response")
            axes.plot(
                grid[:, 0], polynomial.predict(grid).mean[:, 0], label="Polynomial prediction"
            )
            axes.legend()
            figure.savefig(figure_path, dpi=150)
        finally:
            plt.close(figure)

    return {
        "polynomial": float(np.sqrt(np.mean((polynomial_prediction - truth) ** 2))),
        "gaussian_process": float(np.sqrt(np.mean((gaussian_prediction - truth) ** 2))),
        "constant_prediction": float(np.sqrt(np.mean((np.mean(measures) - truth) ** 2))),
        "gaussian_process_length_scale": float(length_scale[0]),
        "gaussian_process_noise": noise,
    }


if __name__ == "__main__":
    errors = run()
    print(f"polynomial RMSE:       {errors['polynomial']:.4f}")
    print(f"Gaussian-process RMSE: {errors['gaussian_process']:.4f}")
    print(f"constant-prediction RMSE (reference): {errors['constant_prediction']:.4f}")
    print(
        f"Gaussian-process length scale {errors['gaussian_process_length_scale']:.3g}, "
        f"noise {errors['gaussian_process_noise']:.3g} (standardized units)"
    )
