# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Does high uncertainty coincide with a large prediction error?

A Gaussian process estimates the response between training points. Its
latent standard deviation describes uncertainty about the fitted function.
A future observation also includes noise. Compare both with held-out data.

Try adding a training point at 0.55. Inspect uncertainty near the gap.
"""

import numpy as np

from designoptrs import Prediction, Surrogate


def run() -> tuple[Surrogate, Prediction]:
    """Fit a response curve and return the model and its latent predictions."""
    training = np.array([0, 0.1, 0.2, 0.35, 0.8, 0.9, 1.0])[:, None]
    model = Surrogate("gaussian-process")
    model.fit(training, np.sin(5 * training))

    query = np.array([[0.15], [0.5], [0.7]])
    latent = model.predict(query, latent=True)
    observed = model.predict(query, latent=False)
    uncertainty = latent.standard_deviation
    total = observed.standard_deviation
    if uncertainty is None or total is None:
        raise RuntimeError("The fitted model returned no uncertainty.")
    if not np.all((0 <= uncertainty) & (uncertainty <= total) & np.isfinite(total)):
        raise ArithmeticError("The uncertainty estimates disagree with additive observation noise.")
    error = abs(latent.mean - np.sin(5 * query))
    print("Position, absolute error, latent deviation, observation deviation")
    print(np.column_stack((query, error, uncertainty, total)))
    return model, latent


if __name__ == "__main__":
    run()
