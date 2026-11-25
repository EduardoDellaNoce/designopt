# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the crash, bead-slide, and fastest-descent examples against hand calculations.

The crash models balance kinetic energy against the work of two deforming sections. The bead
slide integrates travel time along a sampled curve. The brachistochrone (fastest-descent curve)
is a cycloid that joins the endpoints; its analytic travel time is the reference for the
numerical slide.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from examples.application_examples.engineering_applications import (
    CycloidSolveStep,
    UnqualifiedCycloidError,
    bead_slide_time,
    brachistochrone_endpoint_error,
    car_crash_2d,
    car_crash_5d,
    car_crash_good_geometry,
    solve_brachistochrone,
)
from examples.application_examples.engineering_applications import (
    run as run_engineering_study,
)


def _straight_descent_height(x: np.ndarray) -> np.ndarray:
    """Return the unit straight-descent height 1-x.

    Parameters
    ----------
    x : np.ndarray
        Finite real horizontal positions in [0,1], in metres, supplied as a NumPy array.

    Returns
    -------
    np.ndarray
        One absolute height per supplied horizontal position, preserving the input array
        shape.

    Notes
    -----
    Positions in [0,1] join height one to zero; the exact slide time is independent of grid
    resolution.
    """
    return 1 - x


@pytest.mark.parametrize("five_variables", [False, True])
def test_crash_energy_balance_sign_and_force_order_match_hand_calculation(
    five_variables: bool,
) -> None:
    """Check both crash variants against independent energy and force calculations.

    Parameters
    ----------
    five_variables : bool
        Whether to evaluate the five-variable crash model instead of the two-force model.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Kinetic energy is 0.5 * 2000 kg * (15.6 m/s)**2 = 243360 J for every row.

    With 0.3 m strokes, absorption work is 0.3 * (F1 + F2): 240000, 330000, and 300000 J.
    The balances are 3360 J (deficit), -86640 J (margin), and -56640 J (margin). The peak
    acceleration is max(F1, F2) / 2000 kg. Rows one and two have F1 <= F2, so it is F2 /
    2000 kg: 250 and 300 m/s**2. Row three has F1 > F2, so it is 600000 N / 2000 kg = 300
    m/s**2. The order signal F1 - F2 is positive only in row three.

    Regression: crash variants disagreeing on response signs or peak-force selection.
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
    """Check that each five-variable crash row supplies its own mass and strokes.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Kinetic energy is 0.5 * 1500 kg * (15.6 m/s)**2 = 182520 J.

    Absorption work is 300000 N * 0.2 m + 400000 N * 0.4 m = 220000 J, so the balance is
    -37480 J. The peak acceleration is 400000 N / 1500 kg, and the order signal F1 - F2 is
    -100000 N.

    Regression: five-variable crash rows using fixed mass or stroke parameters.
    """
    response = car_crash_5d([[300e3, 400e3, 1500.0, 0.2, 0.4]], 15.6)
    assert_allclose(response, [[-37_480.0, 400e3 / 1500.0, -100e3]], rtol=1e-12)


def test_five_variable_crash_with_zero_stroke_keeps_its_force_in_the_peak_acceleration() -> None:
    """Keep a zero-stroke section's load in the peak-acceleration calculation.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A zero first stroke absorbs no work: 0.5 * 2000 * 10**2 - 400000 * 0.5 = -100000 J.

    The first force is still the larger one, so the peak acceleration is 500000 N / 2000 kg
    = 250 m/s**2, and the order signal is 100000 N.

    Regression: zero-stroke loads disappearing from peak acceleration.
    """
    response = car_crash_5d([[500e3, 400e3, 2000.0, 0.0, 0.5]], 10.0)
    assert_allclose(response, [[-100e3, 250.0, 100e3]], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("five_variables", [False, True])
def test_empty_crash_batch_returns_three_response_columns(five_variables: bool) -> None:
    """Keep the response-column contract for empty crash batches.

    Parameters
    ----------
    five_variables : bool
        Whether to evaluate the five-variable crash model instead of the two-force model.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Zero input rows still require energy, acceleration, and force-order output columns.

    Regression: empty crash batches losing their three response columns.
    """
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
    """Forces and speed must be nonnegative; mass and both critical displacements positive.

    Parameters
    ----------
    forces : list[list[float]]
        Two-force design rows containing the selected invalid load, or valid loads for an
        invalid parameter case.
    parameters : list[float]
        Crash parameters [mass,stroke1,stroke2,speed], with one invalid physical value in
        the selected case.
    token : str
        Expected identifying text in the input-specific error message.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Positive mass keeps acceleration defined. Nonnegative forces and speed, with positive
    section strokes, define the two-section crash model.

    Regression: nonphysical forces, mass, strokes, or speed reaching the two-variable crash model.
    """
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
    """Forces, critical displacements, and speed must be nonnegative; mass must be positive.

    Parameters
    ----------
    design : list[float]
        Five-variable crash row [F1,F2,mass,stroke1,stroke2] for the selected physical-range
        or overflow case.
    speed : float
        Initial speed in metres per second, valid or deliberately invalid for the selected
        case.
    token : str
        Expected identifying text in the input-specific error message.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Mass is the acceleration divisor and must be positive. A zero stroke is permitted here
    because it absorbs zero work.

    Regression: nonphysical row variables or speed reaching the five-variable crash model.
    """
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
    """Name the crash response that exceeds the finite double range.

    Parameters
    ----------
    design : list[float]
        Five-variable crash row [F1,F2,mass,stroke1,stroke2] for the selected physical-range
        or overflow case.
    speed : float
        Initial speed in metres per second, valid or deliberately invalid for the selected
        case.
    quantity : str
        Expected response name in the overflow diagnostic: energy balance or peak
        acceleration.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The controlled energy and acceleration cases exceed float64 capacity despite finite
    inputs. Energy 0.5*2000*(1e160)**2 is 1e323 joules, beyond float64. Acceleration 1e10/1e-300 is
    1e310 metres per second squared.

    Regression: overflowing crash responses returning infinity without a quantity-specific error.
    """
    with pytest.raises(ValueError, match=quantity):
        car_crash_5d([design], speed)


def test_crash_good_box_matches_the_hand_calculation() -> None:
    """Check the analytic box of good crash designs against a hand calculation.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Parameters [2, 1, 1, 2] and limit 10 give E = 4 J, M = 20 N, and the box [0, 10; 10,
    20].

    The first area quadratic stops at u = E/d2 = 4 with area (4 - 0)*(20 - 4) = 64. The
    second quadratic u*(20 - u) peaks at u = 10 with area 100, so the box spans F1 in [0,
    10] and F2 in [10, 20]. The caller chooses its center as a good starting design.

    Regression: analytic crash geometry choosing a force box that violates a requirement.
    """
    geometry = car_crash_good_geometry([2.0, 1.0, 1.0, 2.0], 10.0)
    assert_allclose(geometry.box, [[0.0, 10.0], [10.0, 20.0]], atol=1e-12)
    assert np.all(geometry.polygon >= 0.0)
    initial_design = geometry.box.mean(axis=0)
    response = car_crash_2d(initial_design[None, :], [2.0, 1.0, 1.0, 2.0])
    assert response[0, 0] <= 0.0
    assert response[0, 1] <= 10.0
    assert response[0, 2] <= 0.0


def test_crash_good_vertices_and_box_corners_satisfy_every_requirement() -> None:
    """Every polygon vertex and box corner meet the three crash performance requirements.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The requirements are energy balance <= 0, peak acceleration <= 32 g, and F1 - F2 <= 0.
    Vertices and corners lie on the boundary, so the tolerance allows rounding.

    Regression: reported crash geometry including boundary points that violate requirements.
    """
    parameters = [2000.0, 0.3, 0.3, 15.6]
    geometry = car_crash_good_geometry(parameters, 32.0 * 9.81)
    lower, upper = geometry.box
    corners = [lower, upper, [lower[0], upper[1]], [upper[0], lower[1]]]
    response = car_crash_2d(np.vstack((geometry.polygon, corners)), parameters)
    assert np.all(response[:, 0] <= 1e-8)
    assert np.all(response[:, 1] <= 32.0 * 9.81 + 1e-10)
    assert np.all(response[:, 2] <= 1e-8)


def test_unreachable_crash_acceleration_limit_raises() -> None:
    """A limit of 1 m/s**2 permits 2000 N, less than the equal force 243360 J / 0.6 m.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The acceleration cap limits both loads to 2000 newtons. Their maximum absorbed work is
    less than the initial kinetic energy.

    Regression: incompatible crash requirements returning a nonempty region of good designs.
    """
    with pytest.raises(ValueError, match="empty"):
        car_crash_good_geometry([2000.0, 0.3, 0.3, 15.6], 1.0)


@pytest.mark.parametrize("count", [2, 5, 20, 101])
def test_straight_bead_descent_is_grid_independent(count: int) -> None:
    """The launch singularity integrates to the formula-based straight-slope time.

    Parameters
    ----------
    count : int
        Supported straight-descent integration point count, one of 2, 5, 17, or 101.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Conservation of energy gives 2/sqrt(9.8) seconds on the unit straight descent.

    Regression: launch-point integration making straight-slope travel time depend on grid size.
    """
    value = bead_slide_time([_straight_descent_height], [1, 1, count])
    np.testing.assert_allclose(value, [2 / np.sqrt(9.8)], rtol=2e-14)


def test_bead_requires_consistent_endpoints_and_respects_rest() -> None:
    """Endpoint mismatches fail; a flat launch cannot supply initial energy.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A bead released from rest has zero speed until height decreases.

    Regression: inconsistent endpoints being accepted or a flat launch producing finite travel time.
    """

    def shallow_height(x: np.ndarray) -> np.ndarray:
        """Return the straight height 1-x/2 with the wrong final endpoint.

        Parameters
        ----------
        x : np.ndarray
            Finite real horizontal positions in [0,1], in metres, supplied as a NumPy array.

        Returns
        -------
        np.ndarray
            One absolute height per input position, preserving the input shape.

        Notes
        -----
        At x=1 the height is 0.5, so this curve cannot satisfy the requested zero terminal
        height.
        """
        return 1 - x / 2

    def flat_launch_height(x: np.ndarray) -> np.ndarray:
        """Return a curve with an initial flat segment followed by a linear drop.

        Parameters
        ----------
        x : np.ndarray
            Finite real horizontal positions in [0,1], in metres, supplied as a NumPy array.

        Returns
        -------
        np.ndarray
            Heights one for x at most 0.25, followed by (1-x)/0.75.

        Notes
        -----
        A bead released from rest cannot cross the initial constant-height segment, so total
        travel time is infinite.
        """
        return np.where(x <= 0.25, 1.0, (1 - x) / 0.75)

    with pytest.raises(ValueError, match="endpoints"):
        bead_slide_time([_straight_descent_height], [1, 2, 17])
    with pytest.raises(ValueError, match="endpoints"):
        bead_slide_time([shallow_height], [1, 1, 17])
    value = bead_slide_time([flat_launch_height], [1, 1, 5])
    assert np.isposinf(value[0])


def test_cycloid_refinement_approaches_analytic_time() -> None:
    """Refining the sampled polyline converges toward the independent cycloid solution.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A sampled curve is integrated as straight segments. Adding segments reduces its
    geometric approximation error against the analytic travel time.

    Regression: bead-time refinement diverging from the analytic cycloid reference.
    """
    curve = solve_brachistochrone(1, 1)
    coarse = bead_slide_time([curve.absolute_height], [1, 1, 21])[0]
    fine = bead_slide_time([curve.absolute_height], [1, 1, 1001])[0]
    assert abs(fine - curve.travel_time) < abs(coarse - curve.travel_time)
    assert abs(fine - curve.travel_time) < 2e-5


@pytest.mark.parametrize("endpoint", [(1.0, 0.01), (0.01, 1.0), (10.0, 5.0)])
def test_bracketed_cycloid_joins_shallow_and_steep_endpoints(endpoint: tuple[float, float]) -> None:
    """Physical angle and radius solve the endpoint equations without a guess.

    Parameters
    ----------
    endpoint : tuple[float, float]
        Positive finite horizontal distance and vertical drop, in metres.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The endpoint equations require positive radius and a terminal angle in the first arch.

    Regression: cycloid solving missing endpoints or using nonphysical parameters.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A later arch also joins this endpoint. Its extra rotation takes additional time.

    Regression: the fastest-descent solver selecting a slower later cycloid arch.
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

    Parameters
    ----------
    horizontal_distance : float
        Near-vertical horizontal distance, either 1e-5 or 1e-6 metres, for a one-metre drop.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Small-angle cycloids have drop proportional to horizontal position to power 2/3.
    Corrections scale with the squared endpoint aspect ratio. The height tolerance also
    allows cubic interpolation error. Travel time approaches sqrt(2*height/gravity).

    Regression: small-angle cancellation corrupting near-vertical heights or travel times.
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

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The literals evaluate the analytic cycloid equations at high precision. The tolerance
    allows an endpoint rounding error of 1e-13 metres.

    Regression: small-angle subtraction losing the analytic cycloid endpoint.
    """
    residual = brachistochrone_endpoint_error(
        [1e12, 1e-6], [1.6666666666665833e-7, 0.4999999999999583]
    )
    np.testing.assert_allclose(residual, [0.0, 0.0], atol=1e-13)


@pytest.mark.parametrize(
    ("angle", "reference"),
    [
        (2e-3, 1.333333066666692e-09),
        (0.999, 0.1580697381433786),
        (1.0, 0.1585290151921035),
        (1.5, 0.5025050133959456),
    ],
)
def test_horizontal_factor_is_accurate_across_the_series_threshold(
    angle: float, reference: float
) -> None:
    """Check horizontal cycloid accuracy across the series-to-subtraction threshold.

    Parameters
    ----------
    angle : float
        Positive cycloid angle in radians, selected on either side of the numerical series
        threshold.
    reference : float
        Independent high-precision value of angle minus sin(angle), rounded to double
        precision.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    With radius one, the horizontal residual is ``(theta - sin(theta)) - x``.

    The references are ``theta - sin(theta)`` from 50-digit arithmetic, rounded to double.
    Angle 2e-3 lay just above the former 1e-3 threshold, where direct subtraction kept only
    9 to 10 digits. Angle 0.999 uses the series, and angles 1 and 1.5 use direct
    subtraction.

    Regression: the series-to-subtraction transition losing significant horizontal endpoint digits.
    """
    residual = brachistochrone_endpoint_error([1.0, angle], [reference, 0.0])
    assert abs(residual[0]) <= 4.0 * np.finfo(float).eps * reference


def test_endpoint_residuals_are_signed() -> None:
    """Retain the direction of both cycloid endpoint errors.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Radius one and angle one end at (1 - sin 1, 1 - cos 1), short of the endpoint (4, 2).

    The horizontal residual (1 - sin 1) - 4 is negative. The vertical residual 2 - (1 - cos
    1) = 1 + cos 1 is positive. Squared residuals would lose both signs.

    Regression: squared endpoint residuals erasing the direction of cycloid errors.
    """
    residual = brachistochrone_endpoint_error([1.0, 1.0], [4.0, 2.0])
    np.testing.assert_allclose(
        residual, [-3.8414709848078967, 1.5403023058681398], rtol=1e-15, atol=0.0
    )


def test_brachistochrone_rejects_nonfinite_endpoints() -> None:
    """The endpoint solve requires finite positive distances.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The bracketed endpoint equations require finite positive distances. An infinite endpoint
    cannot define a finite cycloid reference.

    Regression: nonfinite endpoint distances entering the bracketed cycloid solve.
    """
    with pytest.raises(ValueError, match="endpoint"):
        solve_brachistochrone(np.inf, 1.0)


def test_cycloid_solver_budget_and_endpoint_check_remain_separate() -> None:
    """A root budget limits work, while endpoint tolerance certifies the returned geometry.

    No inputs. No return value.
    Regression: configurable solver tolerances bypassing the independent endpoint check.
    A loose angle solve can finish while its reconstructed coordinates remain inaccurate.
    """
    with pytest.raises(RuntimeError, match="converge"):
        solve_brachistochrone(1.0, 1.0, max_iterations=1)
    with pytest.raises(RuntimeError, match="endpoint residual"):
        solve_brachistochrone(
            1.0,
            1.0,
            root_absolute_tolerance=0.5,
            root_relative_tolerance=0.5,
            endpoint_tolerance=1e-8,
        )
    result = solve_brachistochrone(
        1.0,
        1.0,
        root_absolute_tolerance=0.5,
        root_relative_tolerance=0.5,
        endpoint_tolerance=0.5,
    )
    error = brachistochrone_endpoint_error([result.radius, result.terminal_angle], [1.0, 1.0])
    assert np.all(np.abs(error) <= 0.5)


def test_cycloid_solve_returns_evidence_that_meets_its_endpoint_check() -> None:
    """A qualified cycloid solve returns evidence that agrees with the returned geometry.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The end point ``(4, 2)`` lies on the first arch. A converged solve fails no check, so its
    signed endpoint errors lie within ``1e-8`` times each distance. Brent's method evaluates
    both bracket ends, so it counts at least two residual evaluations. The returned radius and
    angle rebuild the end point through ``r*(theta - sin(theta))`` and ``r*(1 - cos(theta))``.

    Regression: a qualified reference without consistent evidence.
    """
    solution = solve_brachistochrone(4.0, 2.0)
    evidence = solution.evidence
    assert evidence is not None
    assert evidence.termination == "converged"
    assert evidence.failed_checks == ()
    assert evidence.endpoint_residual is not None
    assert np.all(np.abs(evidence.endpoint_residual) <= 1e-8 * np.array([4.0, 2.0]))
    assert evidence.function_evaluations >= 2
    assert evidence.max_function_evaluations is None
    assert evidence.radius == solution.radius
    assert evidence.angle == solution.terminal_angle
    theta = solution.terminal_angle
    assert_allclose(
        solution.radius * np.array([theta - np.sin(theta), 1.0 - np.cos(theta)]),
        [4.0, 2.0],
        rtol=0.0,
        atol=1e-7,
    )


def test_cycloid_solve_stops_at_the_evaluation_allowance() -> None:
    """An evaluation allowance stops the solve without qualifying it and changes no solved geometry.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Brent's method evaluates the bracket ends 0 and ``2*pi`` first, so an allowance of two
    stops before the first interior evaluation. The last evaluated angle is ``2*pi``, which is
    not on the first arch. A stopped solve never qualifies, so the error carries the evidence.
    An allowance far above the needed evaluations stops nothing, so the solve is the same
    floating-point computation and returns the same radius and angle bit for bit.

    Regression: an allowance that changes a converged solve or lets a stopped solve qualify.
    """
    with pytest.raises(UnqualifiedCycloidError, match="evaluation allowance of 2") as caught:
        solve_brachistochrone(4.0, 2.0, max_function_evaluations=2)
    assert isinstance(caught.value, RuntimeError)
    evidence = caught.value.evidence
    assert evidence.termination == "evaluation-limit"
    assert evidence.function_evaluations == 2
    assert evidence.iterations is None
    assert evidence.angle == 2.0 * np.pi
    assert "termination" in evidence.failed_checks
    assert "first-arch" in evidence.failed_checks
    free = solve_brachistochrone(4.0, 2.0)
    capped = solve_brachistochrone(4.0, 2.0, max_function_evaluations=1000)
    assert capped.radius == free.radius
    assert capped.terminal_angle == free.terminal_angle


def test_cycloid_solve_callback_sees_every_evaluation_and_can_stop() -> None:
    """The callback receives every residual evaluation in order and a true return stops the solve.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A recording callback that returns False changes nothing, so it sees the evaluations
    ``1..n`` of the converged solve, with ``n`` the counted evaluations. The first two
    evaluations are the bracket ends 0 and ``2*pi``. A callback that returns True at the third
    evaluation stops the solve, which then raises with the termination ``"callback-stop"``.

    Regression: skipped evaluations or an ignored stop request.
    """
    steps: list[CycloidSolveStep] = []

    def record(step: CycloidSolveStep) -> bool:
        """Keep each step and continue the solve.

        Parameters
        ----------
        step : CycloidSolveStep
            One residual evaluation of the solve.

        Returns
        -------
        bool
            False, so the solve continues.
        """
        steps.append(step)
        return False

    solution = solve_brachistochrone(4.0, 2.0, callback=record)
    assert solution.evidence is not None
    count = solution.evidence.function_evaluations
    assert [step.evaluation for step in steps] == list(range(1, count + 1))
    assert steps[0].angle == 0.0
    assert steps[1].angle == 2.0 * np.pi
    with pytest.raises(UnqualifiedCycloidError, match="callback stopped") as caught:
        solve_brachistochrone(4.0, 2.0, callback=lambda step: step.evaluation == 3)
    assert caught.value.evidence.termination == "callback-stop"
    assert caught.value.evidence.function_evaluations == 3


def test_engineering_run_records_outputs_and_rejects_invalid_input_without_a_folder(
    tmp_path: Path,
) -> None:
    """A run folder records the bead comparison; an invalid input raises and creates no folder.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary parent of the requested run folder.

    Returns
    -------
    None
        No return value. Assertions protect inspectable results and isolated run output.

    Notes
    -----
    A negative horizontal distance is outside the input domain. The input check runs before
    the run folder opens, so the call raises, writes no second run folder, and leaves the
    console streams unchanged.

    Regression: example archives copying executable source, leaving console capture active,
    or creating a run folder for an invalid call.
    """
    stdout, stderr = sys.stdout, sys.stderr
    solution, numerical_time = run_engineering_study(results_folder=tmp_path)
    assert sys.stdout is stdout
    assert sys.stderr is stderr
    np.testing.assert_allclose(numerical_time, solution.travel_time, rtol=1e-4)
    run_folder = next((tmp_path / "engineering_applications").iterdir())
    log = (run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert "brachistochrone" in log
    assert "sampled-polyline time" in log
    assert not list(run_folder.rglob("*.py"))
    with pytest.raises(ValueError, match="endpoint distances"):
        run_engineering_study(horizontal_distance=-1.0, results_folder=tmp_path)
    assert list((tmp_path / "engineering_applications").iterdir()) == [run_folder]
    assert sys.stdout is stdout
    assert sys.stderr is stderr
