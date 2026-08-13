"""Tutorial 04: combine low- and high-fidelity design evaluators.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.solution_spaces import (
    EvaluationData,
    MappingEvaluator,
    MultiFidelityEvaluator,
    score_threshold_decision,
)


def run() -> EvaluationData:
    """Correct uncertain low-fidelity samples with a high-fidelity model."""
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
        lambda evaluation: score_threshold_decision(evaluation, performance_threshold=0.15),
    )
    return evaluator.evaluate(np.array([[0.0, 0.0], [0.95, 0.0], [2.0, 0.0]]))


if __name__ == "__main__":
    print(run().performance_deficit)
