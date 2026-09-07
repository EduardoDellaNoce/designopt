"""Tutorial 04: combine low- and high-fidelity design evaluators.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso import (
    DesignEvaluation,
    MappingEvaluator,
    MultiFidelityEvaluator,
    score_threshold_decision,
)


def run() -> DesignEvaluation:
    """Correct uncertain low-fidelity samples with a high-fidelity model.

    The low-fidelity model underestimates squared radius by ten percent. The
    decision policy forwards samples whose performance score lies within 0.15
    of the feasibility boundary to the exact high-fidelity model.

    Returns
    -------
    DesignEvaluation
        Combined evaluation for three two-dimensional designs. Its metadata
        records fidelity selection, and its performance deficits use the
        high-fidelity result where the decision policy requested correction.
    """
    low = MappingEvaluator(
        lambda designs: (0.9 * np.sum(designs**2, axis=1))[:, None],
        performance_upper=1.0,
    )
    high = MappingEvaluator(
        lambda designs: np.sum(designs**2, axis=1, keepdims=True),
        performance_upper=1.0,
    )
    evaluator = MultiFidelityEvaluator(
        low,
        high,
        lambda samples, evaluation: score_threshold_decision(
            evaluation, performance_threshold=0.15
        ),
    )
    return evaluator.evaluate(np.array([[0.0, 0.0], [1.02, 0.0], [2.0, 0.0]]))


if __name__ == "__main__":
    print(run().performance_deficit)
