# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can we learn a requirement boundary from just two initial labels?

The true response equals the design coordinate. The performance limit
splits the interval into good and bad designs. Active learning uses the
current classifier to choose new rows. Check its labels on a separate grid.

Try increasing iterations to 6. Which rows does the classifier request?
"""

import numpy as np

from designoptrs import Classifier, DesignBox, ResponseLimits, train_classifier_active
from designoptrs.contracts import ClassifierActiveLearningResult, FloatArray


def run() -> ClassifierActiveLearningResult:
    """Learn a threshold and return the training rows, fitted classifier and work counts."""

    def measure(rows: FloatArray) -> FloatArray:
        return rows.copy()

    limit = 0.6
    initial = np.array([[0.0], [1.0]])
    result = train_classifier_active(
        Classifier("logistic"),
        measure,
        DesignBox([0], [1]),
        ResponseLimits([-np.inf], [limit]),
        initial_designs=initial,
        initial_measures=measure(initial),
        options={"iterations": 3, "retain_history": True},
        seed=4,
    )
    model = result["model"]
    if model is None:
        raise RuntimeError(result["stop_reason"])
    np.testing.assert_array_equal(result["labels"], result["design_samples"][:, 0] <= limit)
    grid = np.linspace(0, 1, 101)[:, None]
    predicted = model.classify(grid)["labels"]
    print(
        result["stop_reason"],
        "rows evaluated",
        result["evaluated_rows"],
        "fits",
        result["model_fits"],
    )
    print("Training positions", result["design_samples"][:, 0])
    print("Grid errors", np.count_nonzero(predicted != (grid[:, 0] <= limit)), "of", len(grid))
    return result


if __name__ == "__main__":
    run()
