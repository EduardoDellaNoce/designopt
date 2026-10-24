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
        ``"gaussian_process_length_scale"`` holds the fitted length scale in standardized
        input units. ``"gaussian_process_noise"`` holds the fitted observation-noise
        standard deviation in response units.

    Notes
    -----
    A Gaussian process predicts from covariance between designs. A polynomial model fits
    coefficients of variable powers.
    The RMSE is ``sqrt(mean((prediction - truth) ** 2))``: the square root of the mean
    squared prediction error, in the units of the response.
    The constant prediction of the training mean ignores the design. Its RMSE, about 0.31
    here, is the reference that a useful surrogate must clearly beat.
    The default Gaussian-process fit has two stages. First, it compares five kernel
    families and four trend (mean-basis) families by 5-fold cross-validation and keeps
    the pair with the smallest held-out error. Second, it fits the continuous settings of
    that pair by maximizing the marginal likelihood of the data.
    This lesson fixes one pair instead: the squared-exponential kernel and the constant
    trend (``kernel_candidates=None`` and ``basis_candidates=None``). Only the second stage
    runs, so the lesson makes one fit instead of 101. The reason is the small sample.
    Each fold withholds two of the nine designs, which leaves gaps of 0.5 in an oscillation
    with a period of about 0.79. The held-out error then favors the quadratic trend, and
    the final fit treats the oscillation as noise: its validation RMSE is about 0.073,
    close to the polynomial. The fixed pair follows the oscillation, with an RMSE of about
    0.009. To see the default selection, remove the two arguments; ``selected_kernel`` and
    ``selected_basis`` report the chosen families.
    The length scale sets how far apart two designs can be and still have correlated
    responses. The marginal likelihood can have several local optima; the
    ``optimizer_starts`` option adds starting points at extra cost.
    """
    training = np.linspace(-1.0, 1.0, 9)[:, None]
    measures = true_response(training)
    validation = (training[:-1] + training[1:]) / 2.0
    truth = true_response(validation)
    polynomial = PolynomialSurrogate(4).fit(training, measures)
    # One fixed family: the default "squared_exponential" kernel and "constant" trend.
    gaussian = GaussianProcessSurrogate(kernel_candidates=None, basis_candidates=None).fit(
        training, measures
    )
    polynomial_prediction = polynomial.predict(validation).mean
    gaussian_prediction = gaussian.predict(validation).mean
    # Each output has its own fitted settings; this lesson has one output.
    length_scale = gaussian.fitted_length_scale
    noise = gaussian.fitted_noise_standard_deviation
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
        "gaussian_process_length_scale": float(length_scale[0, 0]),
        "gaussian_process_noise": float(noise[0]),
    }


if __name__ == "__main__":
    errors = run()
    print(f"polynomial RMSE:       {errors['polynomial']:.4f}")
    print(f"Gaussian-process RMSE: {errors['gaussian_process']:.4f}")
    print(f"constant-prediction RMSE (reference): {errors['constant_prediction']:.4f}")
    print(
        f"Gaussian-process length scale {errors['gaussian_process_length_scale']:.3g} "
        f"(standardized input units), noise standard deviation "
        f"{errors['gaussian_process_noise']:.3g} (response units)"
    )
