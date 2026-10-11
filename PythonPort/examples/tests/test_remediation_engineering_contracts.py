"""Check engineering examples and benchmark responses against formula-based values.

Verify bead integration, cycloid refinement, validation counts, and physical input
domains.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.point.benchmarks import (
    electrostatic_parallel_plate_micro_actuator_model,
    get_benchmark,
    hartman4,
    hartman6,
    shekel,
)
from designopt.sso import MappingEvaluator
from examples.application_examples.engineering_applications import (
    bead_slide_time,
    solve_brachistochrone,
)
from examples.simple_examples.data_to_model_to_solution_space import run


@pytest.mark.parametrize("count", [2, 5, 17, 101])
def test_straight_bead_descent_is_grid_independent(count: int) -> None:
    """The launch singularity integrates to the formula-based straight-slope time."""
    value = bead_slide_time([lambda x: 1 - x], [1, 1, count])
    np.testing.assert_allclose(value, [2 / np.sqrt(9.8)], rtol=2e-14)


def test_bead_requires_consistent_endpoints_and_respects_rest() -> None:
    """Endpoint mismatches fail; a flat launch cannot supply initial energy."""
    with pytest.raises(ValueError, match="endpoints"):
        bead_slide_time([lambda x: 1 - x], [1, 2, 17])
    with pytest.raises(ValueError, match="endpoints"):
        bead_slide_time([lambda x: 1 - x / 2], [1, 1, 17])
    value = bead_slide_time([lambda x: np.where(x <= 0.25, 1.0, (1 - x) / 0.75)], [1, 1, 5])
    assert np.isposinf(value[0])


def test_cycloid_refinement_approaches_analytic_time() -> None:
    """Refining the sampled polyline converges toward the independent cycloid solution."""
    curve = solve_brachistochrone(1, 1)
    coarse = bead_slide_time([curve.absolute_height], [1, 1, 21])[0]
    fine = bead_slide_time([curve.absolute_height], [1, 1, 1001])[0]
    assert abs(fine - curve.travel_time) < abs(coarse - curve.travel_time)
    assert abs(fine - curve.travel_time) < 2e-5


@pytest.mark.parametrize("count", [0, -1, True, 1.5, np.nan])
def test_independent_validation_requires_positive_integer_count(count: object) -> None:
    """Invalid validation requests fail at the workflow boundary."""
    with pytest.raises((TypeError, ValueError), match="validation_samples"):
        run(validation_samples=count)  # type: ignore[arg-type]


def test_five_well_shekel_has_meaningful_signed_feasibility() -> None:
    """Analytic anchors lie below, inside, and above the negative requirement band."""
    designs = np.array([[4, 4, 4, 4], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=float)
    values = shekel(designs)
    np.testing.assert_allclose(
        values, [-10.153195850979, -5.055195641291981, -0.27311533579304], rtol=1e-13, atol=2e-13
    )
    benchmark = get_benchmark("Shekel")
    evaluation = MappingEvaluator(
        benchmark.function,
        performance_lower=benchmark.desired_output_lower_limit,
        performance_upper=benchmark.desired_output_upper_limit,
    ).evaluate(designs)
    np.testing.assert_array_equal(
        np.all(evaluation.performance_deficit <= 0, axis=1), [False, True, False]
    )


def test_hartman_variants_retain_their_declared_normalization() -> None:
    """Separated zero coordinates detect altered centers and output transforms."""
    np.testing.assert_allclose(hartman6(np.zeros((1, 6))), [-0.00508911288366444], atol=2e-15)
    np.testing.assert_allclose(
        hartman4(np.zeros((1, 4))), [0.31329145594344693], rtol=1e-13, atol=2e-14
    )


@pytest.mark.parametrize("points", [[0, 1000, 1], [3, -1000, 1], [3, 1000, 0], [3, 1000, 1, -1]])
def test_micro_actuator_rejects_nonpositive_physical_inputs(points: list[float]) -> None:
    """Gap, area, stiffness, and explicit permittivity have positive physical domains."""
    with pytest.raises(ValueError, match="positive physical"):
        electrostatic_parallel_plate_micro_actuator_model(np.asarray(points, dtype=float))


def test_micro_actuator_positive_fixture_has_analytic_pull_in_response() -> None:
    """Verify pull-in gap and voltage with an independent micrometer fixture.

    This fixture supplies controlled physical inputs with a formula-based expected result.
    Preserve the stated units when comparing both responses."""
    actual = electrostatic_parallel_plate_micro_actuator_model(np.array([[3, 1000, 1]]))
    np.testing.assert_allclose(actual, [[1, 30.0587300779393]], rtol=1e-12, atol=1e-12)
