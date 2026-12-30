# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""When can we skip an expensive model call?

The cheap model uses x <= 0.5. The reference model requires x² <= 0.3
on [0, 1]. Check rows near the cheap boundary with the reference model.
A separate audit uses every reference value to reveal any missed labels.

Try run(band=0.01). Compare work and missed labels.
"""

from typing import cast

import numpy as np

from designoptrs import DesignEvaluation, NativeEvaluator
from designoptrs.contracts import BoolArray, FloatArray, MultiFidelityDiagnostics


def run(*, band: float = 0.08) -> tuple[DesignEvaluation, MultiFidelityDiagnostics]:
    """Return combined deficits and work counts. A half-width outside [0, 0.5] raises ValueError."""
    if not 0 <= band <= 0.5:
        raise ValueError("The half-width must lie in [0, 0.5].")

    def cheap(rows: FloatArray) -> DesignEvaluation:
        return DesignEvaluation(rows - 0.5)

    def reference(rows: FloatArray) -> DesignEvaluation:
        return DesignEvaluation(rows**2 - 0.3)

    def uncertain(rows: FloatArray, low: DesignEvaluation) -> BoolArray:
        return abs(low.performance_deficit[:, 0]) <= band

    combined = NativeEvaluator.multi_fidelity(
        NativeEvaluator.leaf(cheap),
        NativeEvaluator.leaf(reference),
        uncertain,
    )
    rows = np.linspace(0, 1, 101)[:, None]
    result = combined(rows)
    work = cast(MultiFidelityDiagnostics, combined.diagnostics)
    selected = uncertain(rows, cheap(rows))
    np.testing.assert_equal(work["high_rows"], int(selected.sum()))
    exact = reference(rows).performance_deficit
    np.testing.assert_allclose(result.performance_deficit[selected], exact[selected])
    print("Reference rows in combined evaluation", work["high_rows"], "of", len(rows))
    print(
        "Disagreements in full audit",
        np.count_nonzero((result.performance_deficit <= 0) != (exact <= 0)),
    )
    return result, work


if __name__ == "__main__":
    run()
