"""Find and independently validate a box inside a spherical feasible region.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso import Box, BoxSsoOptions, MappingEvaluator, optimize_box


def run() -> tuple[Box, float]:
    """Optimize and independently validate a box inside the unit sphere.

    The performance mapping is squared distance from the origin, so good
    designs satisfy ``sum(x**2) <= 1``. Box SSO searches inside
    ``[-1.25, 1.25] ** 3`` using a reproducible generator. A second generator
    samples the returned box to keep validation independent of optimization.

    Returns
    -------
    solution : Box
        Candidate three-dimensional axis-aligned solution box.
    validation_purity : float
        Fraction of 10,000 independent uniform box samples inside the unit
        sphere.

    Notes
    -----
    ``validation_purity`` is a Monte Carlo estimate rather than a geometric
    guarantee that every point in the box is feasible.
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
    validation = np.random.default_rng(23).uniform(
        result.candidate_box.lower,
        result.candidate_box.upper,
        size=(10_000, 3),
    )
    purity = float(np.mean(np.sum(validation**2, axis=1) <= 1.0))
    return result.candidate_box, purity


if __name__ == "__main__":
    solution, validation_purity = run()
    print(solution.as_array())
    print(f"validation purity: {validation_purity:.4f}")
