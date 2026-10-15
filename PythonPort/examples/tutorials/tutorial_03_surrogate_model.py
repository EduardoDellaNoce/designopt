"""Tutorial 03: compare polynomial and Gaussian-process prediction errors.

Both approximations learn the same observations and are checked at withheld interval
midpoints.

A Gaussian process models unknown responses through covariance between observed and
queried designs.
A polynomial model combines variables raised to integer powers.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.surrogate import GaussianProcessSurrogate, PolynomialSurrogate, regression_metrics


def run() -> dict[str, float]:
    """Return prediction errors for polynomial and Gaussian-process models.

    Fit both to nine samples of the same oscillatory quadratic.
    Check them on eight withheld interval midpoints so validation uses points absent
    from training.

    Returns
    -------
    dict[str, float]
        Root-mean-square validation error under the keys ``"polynomial"`` and
        ``"gaussian_process"``. Lower values indicate better predictions on
        this deterministic (reproducible for the same inputs) validation grid.
        ``"gaussian_process_length_scale"`` and ``"gaussian_process_noise"`` hold the
        fitted covariance settings in standardized input and output units.

    Notes
    -----
    A Gaussian process predicts from covariance between designs. A polynomial model fits
    coefficients of variable powers.
    Root-mean-square error is the square root of the mean squared prediction error.
    The length scale sets how far apart two designs can be and still have correlated
    responses. Fitting chooses it by maximizing the marginal likelihood of the data.
    That likelihood can have several local optima. With one start, this example stops
    at a length scale near zero and predicts a constant. The default five starts find a
    length scale near 0.5, which follows the oscillation.
    """
    training = np.linspace(-1.0, 1.0, 9)[:, None]
    measures = (training[:, 0] ** 2 + 0.1 * np.sin(8 * training[:, 0]))[:, None]
    validation = ((training[:-1, 0] + training[1:, 0]) / 2.0)[:, None]
    truth = (validation[:, 0] ** 2 + 0.1 * np.sin(8 * validation[:, 0]))[:, None]
    polynomial = PolynomialSurrogate(4).fit(training, measures)
    gaussian = GaussianProcessSurrogate().fit(training, measures)
    length_scale, noise = gaussian.fitted_length_scale, gaussian.fitted_noise
    assert length_scale is not None and noise is not None
    return {
        "polynomial": float(regression_metrics(truth, polynomial.predict(validation).mean).rmse[0]),
        "gaussian_process": float(
            regression_metrics(truth, gaussian.predict(validation).mean).rmse[0]
        ),
        "gaussian_process_length_scale": float(length_scale[0]),
        "gaussian_process_noise": noise,
    }


if __name__ == "__main__":
    print(run())
