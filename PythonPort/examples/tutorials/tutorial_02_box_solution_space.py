"""Tutorial 02: search a candidate box inside a circular feasible region.

Solution Space Optimization (SSO) grows and trims the box using finite sampled labels.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso import (
    Box,
    BoxOptimizationResult,
    BoxSsoOptions,
    MappingEvaluator,
    optimize_box,
)


def run() -> BoxOptimizationResult:
    """Return a sampled box-search result for designs inside the unit circle.

    Squared distance from the origin must be no greater than one.
    A seeded (using a specified random-generator initial value) Solution Space
    Optimization (SSO) run grows from the origin inside
    ``[-1.5, 1.5] ** 2``.
    Finite sampled labels guide growth and trimming; they do not prove feasibility
    throughout the
    returned box.

    Returns
    -------
    BoxOptimizationResult
        Final candidate box, convergence information, phase history, and saved
        samples from the reproducible optimization run.

    Notes
    -----
    The intentionally small iteration count is suitable for a tutorial, not a
    production convergence recommendation.
    """
    radius = 1.0
    evaluator = MappingEvaluator(
        lambda designs: np.sum(designs**2, axis=1, keepdims=True),
        performance_upper=radius**2,
    )
    design_space = Box(np.array([-1.5, -1.5]), np.array([1.5, 1.5]))
    options = BoxSsoOptions(
        number_samples=200,
        maximum_iterations=12,
        maximum_exploration_iterations=8,
        maximum_consolidation_iterations=4,
        save_samples=True,
    )
    return optimize_box(
        evaluator,
        np.array([0.0, 0.0]),
        design_space,
        options=options,
        rng=np.random.default_rng(7),
    )


if __name__ == "__main__":
    result = run()
    print(result.candidate_box.as_array())
