"""Check the point-optimization example objectives, constraints, and workflows.

Known minima give zero objective values. Nonpositive constraint residuals identify feasible
designs. Problem-family names select the study, so an unrecognized name must fail.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose

from examples.simple_examples.point_optimization import (
    ProblemFamily,
    himmelblau,
    make_problem,
    run_constrained_workflows,
    weighted_paraboloid,
)


def test_all_objective_families_have_their_known_minimum() -> None:
    """Known minima give zero. A displaced paraboloid design gives a positive response."""
    assert float(himmelblau(np.array([[3.0, 2.0]]))[0]) == pytest.approx(0.0, abs=1e-12)
    assert_allclose(weighted_paraboloid(np.array([[1.5, 2.0], [0.5, 1.5]])), [0.0, 2.25])
    assert float(weighted_paraboloid(np.array([[1.5, 2.0, 3.0, 4.0]]))[0]) == pytest.approx(
        0.0, abs=1e-12
    )


def test_constrained_problem_factories_preserve_residual_signs() -> None:
    """Nonpositive constraint residuals identify feasible designs."""
    rosenbrock = make_problem("rosenbrock_constrained")
    assert rosenbrock.constraints is not None
    assert_allclose(rosenbrock.constraints.evaluate([[0.25, 1.0]]).inequality, [[-0.25]])
    constrained_himmelblau = make_problem("himmelblau_constrained")
    assert constrained_himmelblau.constraints is not None
    assert_allclose(
        constrained_himmelblau.constraints.evaluate([[-1.0, 1.0]]).inequality, [[-1.0, -1.0]]
    )


@pytest.mark.parametrize("family", ["typo", "rosenbrock_typo", "himmelblau_typo"])
def test_problem_family_rejects_unrecognized_names(family: str) -> None:
    """Typos cannot silently select a different optimization study."""
    with pytest.raises(ValueError, match="family"):
        make_problem(cast(ProblemFamily, family))


def test_constrained_example_returns_phase_outcomes() -> None:
    """The hybrid example exposes both statuses and independent final feasibility."""
    hybrid, population = run_constrained_workflows()
    assert hybrid.search_result is not None and hybrid.refinement_result is not None
    assert np.sum(hybrid.point) <= 0.75 + 1e-6
    assert_allclose(hybrid.point, [0.25, 0.25], atol=1e-4)
    assert abs(population.point[0] - round(population.point[0])) <= 1e-12
