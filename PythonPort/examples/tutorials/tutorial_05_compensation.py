"""Tutorial 05: optimize late variables for every early-variable design.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso import (
    CompensationEvaluationOutput,
    CompensationEvaluator,
    DesignEvaluation,
    MappingEvaluator,
)


def run() -> DesignEvaluation:
    """Compensate ``b`` so each early-variable design approaches ``a + b = 1``.

    Four values of the early variable ``a`` are evaluated. For each row, the
    compensation evaluator optimizes the late variable ``b`` within ``[0, 1]``
    and appends the closest optimized full design to its working set.

    Returns
    -------
    DesignEvaluation
        Performance deficits for the compensated designs. ``metadata`` is a
        :class:`CompensationEvaluationOutput` containing each row's optimal
        B-space value, full design, and nested optimization result.
    """

    base_evaluator = MappingEvaluator(
        lambda designs: (designs[:, 0] + designs[:, 1] - 1.0)[:, None] ** 2,
        performance_upper=1e-2,
    )
    evaluator = CompensationEvaluator(
        base_evaluator=base_evaluator,
        a_space_mask=np.array([True, False]),
        design_space_lower=np.array([0.0, 0.0]),
        design_space_upper=np.array([1.0, 1.0]),
        b_space_initial_design=np.array([0.5]),
        append_new_closest=True,
        save_b_space_optimal=True,
    )
    return evaluator.evaluate(np.array([[0.0], [0.25], [0.75], [1.0]]))


if __name__ == "__main__":
    evaluation = run()
    output = evaluation.metadata
    if not isinstance(output, CompensationEvaluationOutput):
        raise TypeError("compensation evaluator returned unexpected metadata")
    print("B-space optima:")
    optima = [
        optimal for sample in output.samples if (optimal := sample.b_space_optimal) is not None
    ]
    print(np.vstack(optima))
    print("Performance deficits:")
    print(evaluation.performance_deficit)
