"""Tutorial 09: optimize two component candidate regions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.solution_spaces import (
    Box,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    MappingEvaluator,
    optimize_components,
)


def run() -> ComponentOptimizationResult:
    """Find component regions for a separable two-variable requirement."""
    evaluator = MappingEvaluator(
        lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
        performance_upper=np.array([1.0, 0.25]),
    )
    domain = Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0]))
    layout = ComponentLayout((np.array([0]), np.array([1])), dimension=2)
    options = ComponentSsoOptions(
        number_samples=100,
        maximum_iterations=8,
        maximum_exploration_iterations=5,
        maximum_consolidation_iterations=3,
    )
    return optimize_components(
        evaluator,
        np.array([0.0, 0.0]),
        domain,
        layout,
        options=options,
        rng=np.random.default_rng(19),
    )


if __name__ == "__main__":
    result = run()
    print([region.measure for region in result.candidate_regions])
