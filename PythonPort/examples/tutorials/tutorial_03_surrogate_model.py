"""Tutorial 03: compare polynomial and Gaussian-process prediction errors.

Both approximations learn the same observations and are checked at withheld interval midpoints.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.surrogate import GaussianProcessSurrogate, PolynomialSurrogate, regression_metrics


def run() -> dict[str, float]:
    """Return prediction errors for polynomial and Gaussian-process models.

    Fit both to nine samples of the same oscillatory quadratic.
    Check them on eight withheld interval midpoints so validation uses points absent from training.

    Returns
    -------
    dict[str, float]
        Root-mean-square validation error under the keys ``"polynomial"`` and
        ``"gaussian_process"``. Lower values indicate better predictions on
        this deterministic validation grid.
    """
    training = np.linspace(-1.0, 1.0, 9)[:, None]
    measures = (training[:, 0] ** 2 + 0.1 * np.sin(8 * training[:, 0]))[:, None]
    validation = ((training[:-1, 0] + training[1:, 0]) / 2.0)[:, None]
    truth = (validation[:, 0] ** 2 + 0.1 * np.sin(8 * validation[:, 0]))[:, None]
    polynomial = PolynomialSurrogate(4).fit(training, measures)
    gaussian = GaussianProcessSurrogate().fit(training, measures)
    return {
        "polynomial": float(regression_metrics(truth, polynomial.predict(validation).mean).rmse[0]),
        "gaussian_process": float(
            regression_metrics(truth, gaussian.predict(validation).mean).rmse[0]
        ),
    }


if __name__ == "__main__":
    print(run())
