"""Find a candidate box inside a spherical region and validate it with independent samples.

Optimization and validation use separate random generators.
The validation purity describes sampled feasibility, with a 95 percent Wilson interval.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging

import numpy as np

from designopt.core.geometry import Box
from designopt.sso import (
    BoxSsoOptions,
    MappingEvaluator,
    SolutionSpacePurityEstimate,
    estimate_solution_space_purity,
    optimize_box,
)


def run() -> tuple[Box, SolutionSpacePurityEstimate]:
    """Search for a box inside the unit sphere and validate it with independent samples.

    Squared distance from the origin defines acceptable designs by ``sum(x**2) <= 1``.
    Solution Space Optimization (SSO) searches inside ``[-1.25, 1.25] ** 3``.
    Its random generator starts from a fixed seed, the initial generator value, so the box repeats.
    A second generator draws validation samples from the returned box.
    Finite samples support an empirical result; they cannot prove that every point is feasible.

    Returns
    -------
    solution : Box
        Candidate three-dimensional axis-aligned solution box.
    validation : SolutionSpacePurityEstimate
        Evidence of 10,000 independent uniform box samples: ``empirical_purity`` is the
        fraction inside the unit sphere, and ``purity_interval`` its 95 percent Wilson
        interval.

    Notes
    -----
    The validation purity is a Monte Carlo estimate rather than a geometric
    guarantee that every point in the box is feasible. The Wilson interval states how
    much the estimate can vary with a finite number of samples.
    """

    evaluator = MappingEvaluator(
        lambda designs: np.sum(designs**2, axis=1, keepdims=True),
        performance_upper=1.0,
    )
    design_space = Box(np.full(3, -1.25), np.full(3, 1.25))
    result = optimize_box(
        evaluator,
        np.zeros(3),
        design_space,
        options=BoxSsoOptions(
            number_samples=300,
            maximum_iterations=16,
            maximum_exploration_iterations=10,
            maximum_consolidation_iterations=6,
        ),
        rng=np.random.default_rng(11),
    )
    # Draw fresh samples from the returned box with a separate generator, evaluate them, and
    # count the accepted fraction with its finite-sample uncertainty.
    validation = estimate_solution_space_purity(
        evaluator,
        result.candidate_box,
        result.candidate_box,
        10_000,
        rng=np.random.default_rng(23),
    )
    assert validation is not None
    return result.candidate_box, validation


if __name__ == "__main__":
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the search runs.
    logging.basicConfig(level=logging.INFO)
    solution, validation = run()
    print(solution.as_array())
    print(f"validation purity: {validation.empirical_purity:.4f}")
    print(f"95 percent Wilson interval: {validation.purity_interval}")
