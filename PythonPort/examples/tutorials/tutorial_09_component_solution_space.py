"""Tutorial 09: optimize two component candidate regions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from functools import partial
from typing import cast

import numpy as np

from designopt.sso import (
    Box,
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    CornerRemovalRegion,
    MappingEvaluator,
    PlanarRegion,
    PlanarTrimmingOptions,
    optimize_components,
)


def run() -> ComponentOptimizationResult:
    """Find separate candidate regions for two separable design variables.

    The system reports ``x[0] ** 2`` and ``x[1] ** 2`` with upper limits one
    and 0.25. A :class:`ComponentLayout` assigns each design variable to its
    own one-dimensional component while SSO assesses their Cartesian product.
    Each factory creates a region configured to own its trimming geometry;
    the optimizer initializes it from the corresponding local seed box.

    Returns
    -------
    ComponentOptimizationResult
        Candidate region for each component, combined feasibility estimates,
        phase history, and termination information from the seeded run.
    """
    evaluator = MappingEvaluator(
        lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
        performance_upper=np.array([1.0, 0.25]),
    )
    domain = Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0]))
    layout = ComponentLayout((np.array([0]), np.array([1])), dimension=2)
    options = ComponentSsoOptions(
        candidate_factories=(
            partial(PlanarRegion, trimming_options=PlanarTrimmingOptions(trimming_slack=0.5)),
            CornerRemovalRegion,
        ),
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
    print([cast(CandidateRegion, region).measure for region in result.candidate_regions])
