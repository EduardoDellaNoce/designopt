"""Tutorial 02: find an empirical box inside a circular feasible region.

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
    """Find an empirical box inside a circular feasible region.

    The mapping returns squared distance from the origin and accepts values no
    greater than one. A seeded SSO run grows a box from the origin inside the
    square ``[-1.5, 1.5] ** 2`` while retaining evaluated samples.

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
