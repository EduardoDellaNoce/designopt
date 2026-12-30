# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can a later setting compensate for an early decision?

The A-space holds a fixed offset a. The B-space holds an adjustable
correction b between 0 and 1. A full design is good when |a + b - 1| <= 0.05.
A failed search alone cannot exclude a correction. For a > 1.05, even
the smallest b leaves the sum too large.

Try replacing the last offset with 0.9. Inspect the selected correction.
"""

from typing import cast

import numpy as np

from designoptrs import DesignEvaluation, NativeEvaluator
from designoptrs.contracts import CompensationDiagnostics, FloatArray


def run() -> CompensationDiagnostics:
    """Evaluate the A-space and return the selected B-space designs and search costs."""

    def evaluate(rows: FloatArray) -> DesignEvaluation:
        return DesignEvaluation(abs(rows.sum(axis=1, keepdims=True) - 1) - 0.05)

    # True marks the A-space coordinate. The bounds apply to the B-space.
    compensate = NativeEvaluator.compensation(
        NativeEvaluator.leaf(evaluate),
        [True, False],
        [0.0],
        [1.0],
        options={"retention": {"designs": True}},
    )
    offsets = np.array([[0.25], [0.5], [1.2]])
    result = compensate(offsets)
    evidence = cast(CompensationDiagnostics, compensate.diagnostics)
    for index, row in enumerate(evidence["samples"]):
        correction = row["b_space_selected"]
        if correction is None:
            raise RuntimeError("The search selected no correction.")
        a, b = offsets[index, 0], correction[0]
        deficit = result.performance_deficit[index, 0]
        np.testing.assert_allclose(deficit, abs(a + b - 1) - 0.05, atol=1e-12)
        print(f"a = {a:g}, b = {b:.5g}, good = {deficit <= 0}, stop = {row['termination']}")
    print("Full designs evaluated", evidence["number_of_evaluations"])
    return evidence


if __name__ == "__main__":
    run()
