"""Tutorial 03: compare polynomial and Gaussian-process surrogates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.surrogates import GaussianProcessSurrogate, PolynomialSurrogate, regression_metrics


def run() -> dict[str, float]:
    """Fit two models and return their root-mean-squared validation errors."""
    training = np.linspace(-1.0, 1.0, 9)[:, None]
    measures = (training[:, 0] ** 2 + 0.1 * np.sin(8 * training[:, 0]))[:, None]
    validation = np.linspace(-0.95, 0.95, 31)[:, None]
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
