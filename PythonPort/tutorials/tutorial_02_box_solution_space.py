"""Tutorial 02: find an empirical box inside a circular feasible region.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.solution_spaces import (
    Box,
    BoxOptimizationResult,
    BoxSsoOptions,
    MappingEvaluator,
    optimize_box,
)


def run() -> BoxOptimizationResult:
    """Run a short, seeded box optimization and return its typed result."""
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
