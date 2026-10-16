"""Check the crash, bead-slide, and fastest-descent examples against hand calculations.

The crash models balance kinetic energy against the work of two deforming sections. The bead
slide integrates travel time along a sampled curve. The brachistochrone (fastest-descent curve)
is a cycloid that joins the endpoints; its analytic travel time is the reference for the
numerical slide.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from examples.application_examples.engineering_applications import (
    bead_slide_time,
    brachistochrone_endpoint_squared_error,
    car_crash_2d,
    car_crash_5d,
    solve_brachistochrone,
)


@pytest.mark.parametrize("five_variables", [False, True])
def test_crash_energy_balance_sign_and_force_order_match_hand_calculation(
    five_variables: bool,
) -> None:
    """Kinetic energy is 0.5 * 2000 kg * (15.6 m/s)**2 = 243360 J for every row.

    With 0.3 m strokes, absorption work is 0.3 * (F1 + F2): 240000, 330000, and 300000 J.
    The balances are 3360 J (deficit), -86640 J (margin), and -56640 J (margin).
    The peak acceleration is max(F1, F2) / 2000 kg. Rows one and two have F1 <= F2, so it is
    F2 / 2000 kg: 250 and 300 m/s**2. Row three has F1 > F2, so it is 600000 N / 2000 kg =
    300 m/s**2. The order signal F1 - F2 is positive only in row three.
    """
    forces = np.array([[300e3, 500e3], [500e3, 600e3], [600e3, 400e3]])
    if five_variables:
        designs = np.column_stack((forces, np.tile([2000.0, 0.3, 0.3], (3, 1))))
        response = car_crash_5d(designs, 15.6)
    else:
        response = car_crash_2d(forces, [2000.0, 0.3, 0.3, 15.6])
    # Each balance carries a rounding error near 1e-16 times 243360 J.
    assert_allclose(
        response,
        [[3360.0, 250.0, -200e3], [-86640.0, 300.0, -100e3], [-56640.0, 300.0, 200e3]],
        rtol=1e-12,
        atol=0.0,
    )


def test_five_variable_crash_uses_its_own_mass_and_strokes() -> None:
    """Kinetic energy is 0.5 * 1500 kg * (15.6 m/s)**2 = 182520 J.

    Absorption work is 300000 N * 0.2 m + 400000 N * 0.4 m = 220000 J, so the balance is
    -37480 J. The peak acceleration is 400000 N / 1500 kg, and the order signal F1 - F2 is
    -100000 N.
    """
    response = car_crash_5d([[300e3, 400e3, 1500.0, 0.2, 0.4]], 15.6)
    assert_allclose(response, [[-37_480.0, 400e3 / 1500.0, -100e3]], rtol=1e-12)


def test_five_variable_crash_with_zero_stroke_keeps_its_force_in_the_peak_acceleration() -> None:
    """A zero first stroke absorbs no work: 0.5 * 2000 * 10**2 - 400000 * 0.5 = -100000 J.

    The first force is still the larger one, so the peak acceleration is 500000 N / 2000 kg =
    250 m/s**2, and the order signal is 100000 N.
    """
    response = car_crash_5d([[500e3, 400e3, 2000.0, 0.0, 0.5]], 10.0)
    assert_allclose(response, [[-100e3, 250.0, 100e3]], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("five_variables", [False, True])
def test_empty_crash_batch_returns_three_response_columns(five_variables: bool) -> None:
    if five_variables:
        response = car_crash_5d(np.empty((0, 5)), 15.6)
    else:
        response = car_crash_2d(np.empty((0, 2)), [2000.0, 0.3, 0.3, 15.6])
    assert response.shape == (0, 3)


@pytest.mark.parametrize(
    "forces,parameters,token",
    [
        ([[-1.0, 2.0]], [2000.0, 0.3, 0.3, 15.6], "forces"),
        ([[1.0, -2.0]], [2000.0, 0.3, 0.3, 15.6], "forces"),
        ([[1.0, 2.0]], [0.0, 0.3, 0.3, 15.6], "vehicle mass"),
        ([[1.0, 2.0]], [2000.0, 0.0, 0.3, 15.6], "critical displacements"),
        ([[1.0, 2.0]], [2000.0, 0.3, -0.3, 15.6], "critical displacements"),
        ([[1.0, 2.0]], [2000.0, 0.3, 0.3, -15.6], "initial speed"),
    ],
)
def test_two_variable_crash_rejects_inputs_outside_the_physical_ranges(
    forces: list[list[float]],
    parameters: list[float],
    token: str,
) -> None:
    """Forces and speed must be nonnegative; mass and both critical displacements positive."""
    with pytest.raises(ValueError, match=token):
        car_crash_2d(forces, parameters)


@pytest.mark.parametrize(
    "design,speed,token",
    [
        ([-1.0, 2.0, 2000.0, 0.3, 0.3], 15.6, "forces"),
        ([1.0, -2.0, 2000.0, 0.3, 0.3], 15.6, "forces"),
        ([1.0, 2.0, 0.0, 0.3, 0.3], 15.6, "vehicle masses"),
        ([1.0, 2.0, 2000.0, -0.3, 0.3], 15.6, "critical displacements"),
        ([1.0, 2.0, 2000.0, 0.3, -0.3], 15.6, "critical displacements"),
        ([1.0, 2.0, 2000.0, 0.3, 0.3], -15.6, "initial_vehicle_speed"),
    ],
)
def test_five_variable_crash_rejects_inputs_outside_the_physical_ranges(
    design: list[float],
    speed: float,
    token: str,
) -> None:
    """Forces, critical displacements, and speed must be nonnegative; mass must be positive."""
    with pytest.raises(ValueError, match=token):
        car_crash_5d([design], speed)


@pytest.mark.parametrize(
    "design,speed,quantity",
    [
        # 0.5 * 2000 kg * (1e160 m/s)**2 = 1e323 J exceeds the largest double, about 1.8e308.
        ([1e5, 1e5, 2000.0, 0.3, 0.3], 1e160, "energy balance"),
        # max(1e5 N, 1e10 N) / 1e-300 kg = 1e310 m/s**2.
        ([1e5, 1e10, 1e-300, 0.3, 0.3], 15.6, "peak acceleration"),
    ],
)
def test_crash_response_that_is_not_finite_raises_error_naming_it(
    design: list[float],
    speed: float,
    quantity: str,
) -> None:
    with pytest.raises(ValueError, match=quantity):
        car_crash_5d([design], speed)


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


@pytest.mark.parametrize("endpoint", [(1.0, 0.01), (0.01, 1.0), (10.0, 5.0)])
def test_bracketed_cycloid_joins_shallow_and_steep_endpoints(endpoint: tuple[float, float]) -> None:
    """Physical angle and radius solve the endpoint equations without a guess."""
    result = solve_brachistochrone(*endpoint)
    assert result.radius > 0.0
    assert 0.0 < result.terminal_angle < 2.0 * np.pi
    assert_allclose(
        [
            result.radius * (result.terminal_angle - np.sin(result.terminal_angle)),
            result.radius * (1.0 - np.cos(result.terminal_angle)),
        ],
        endpoint,
        rtol=1e-9,
        atol=1e-12,
    )
    assert_allclose(
        result.absolute_height(np.array([0.0, endpoint[0]])), [endpoint[1], 0.0], atol=1e-10
    )


def test_fastest_descent_stays_on_first_arch_for_multiple_arch_endpoint() -> None:
    """The physical reference beats the radius-one, three-pi cycloid to the same endpoint.

    A later arch also joins this endpoint. Its extra rotation takes additional time.
    """
    result = solve_brachistochrone(3.0 * np.pi, 2.0)
    assert 0.0 < result.terminal_angle < 2.0 * np.pi
    assert result.travel_time < 3.0 * np.pi / np.sqrt(9.8)
    np.testing.assert_allclose(
        [
            result.radius * (result.terminal_angle - np.sin(result.terminal_angle)),
            result.radius * (1.0 - np.cos(result.terminal_angle)),
        ],
        [3.0 * np.pi, 2.0],
        atol=1e-10,
    )


@pytest.mark.parametrize("horizontal_distance", [1e-5, 1e-6])
def test_steep_cycloid_height_and_slide_follow_vertical_limit(horizontal_distance: float) -> None:
    """Near-vertical cycloids interpolate finite heights and approach vertical free fall.

    Small-angle cycloids have drop proportional to horizontal position to power 2/3.
    Corrections scale with the squared endpoint aspect ratio. The height tolerance
    also allows cubic interpolation error. Travel time approaches sqrt(2*height/gravity).
    """
    solution = solve_brachistochrone(horizontal_distance, 1.0)
    positions = horizontal_distance * np.array([[0.0, 0.5, 1.0]])
    heights = solution.absolute_height(positions)
    assert np.all(np.isfinite(heights))
    assert np.all(np.diff(heights, axis=1) < 0.0)
    np.testing.assert_allclose(heights, [[1.0, 1.0 - 0.5 ** (2.0 / 3.0), 0.0]], atol=2e-9)
    numerical = bead_slide_time([solution.absolute_height], [horizontal_distance, 1.0, 1001])
    np.testing.assert_allclose(numerical, [np.sqrt(2.0 / 9.8)], rtol=2e-8)
    np.testing.assert_allclose(solution.travel_time, np.sqrt(2.0 / 9.8), rtol=2e-9)


def test_small_angle_endpoint_residual_matches_analytic_cycloid() -> None:
    """A radius of 1e12 metres and angle of 1e-6 radians retain the analytic endpoint.

    The literals evaluate the analytic cycloid equations at high precision.
    The squared-error tolerance allows an endpoint rounding error of 1e-13 metres.
    """
    residual = brachistochrone_endpoint_squared_error(
        [1e12, 1e-6], [1.6666666666665833e-7, 0.4999999999999583]
    )
    np.testing.assert_allclose(residual, [0.0, 0.0], atol=1e-26)


def test_brachistochrone_rejects_nonfinite_endpoints() -> None:
    """The endpoint solve requires finite positive distances."""
    with pytest.raises(ValueError, match="endpoint"):
        solve_brachistochrone(np.inf, 1.0)
