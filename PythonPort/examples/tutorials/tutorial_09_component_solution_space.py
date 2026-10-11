"""Tutorial 09: search separate candidate regions for two groups of design variables.

Solution Space Optimization (SSO) evaluates the combined Cartesian product (all
combinations of one value from each set) while retaining each
component's geometry.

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
    """Return two component regions for a system with separable squared-variable measures.

    Require ``x[0] ** 2`` no greater than one and ``x[1] ** 2`` no greater than 0.25.
    ComponentLayout places each variable in its own group.
    Solution Space Optimization (SSO) assesses their Cartesian product while each region
    uses its
    own trimming geometry.
    Factories initialize those geometries from local seed boxes.

    Returns
    -------
    ComponentOptimizationResult
        Candidate region for each component, combined feasibility estimates,
        phase history, and termination information from the seeded (using a specified
        random-generator initial value) run.

    Notes
    -----
    A factory is a function or object that creates a new geometry. The Cartesian product
    combines one design from each component region.
    Planar trimming retains the side of a plane supported by kept samples.
    Its slack of 0.5 places the cut halfway through the displacement allowed by the evidence.
    Corner removal excludes an axis-aligned corner beyond its anchor in every coordinate.
    In one dimension, both geometries trim interval ends. Their difference becomes clearer
    in a two-variable component, where an oblique plane differs from an axis-aligned corner.
    To explore that difference interactively, group two variables in one component and
    define the corresponding system measures before comparing factories.
    The sample and iteration limits keep this first lesson small. Returned feasibility
    fractions describe sampled combinations; they do not certify the full Cartesian product.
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
