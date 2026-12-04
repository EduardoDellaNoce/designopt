# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the crash, bead-slide, and brachistochrone examples against hand calculations."""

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
    """Return the unit straight-descent height ``1 - x`` for positions ``x`` in ``[0, 1]``."""
    return 1 - x


@pytest.mark.parametrize("five_variables", [False, True])
def test_crash_energy_balance_sign_and_force_order_match_hand_calculation(
    five_variables: bool,
) -> None:
    """Both crash variants give the hand-calculated energy balance, peak acceleration, and order."""
    # Kinetic energy 0.5*2000*15.6**2 = 243360 J; work 0.3*(F1 + F2) = 240000, 330000, 300000 J.
    # Peak acceleration max(F1, F2)/2000 kg. Only row three has F1 > F2.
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
    """Each five-variable crash row uses its own mass and strokes."""
    # 0.5*1500*15.6**2 - (300000*0.2 + 400000*0.4) = 182520 - 220000 = -37480 J.
    response = car_crash_5d([[300e3, 400e3, 1500.0, 0.2, 0.4]], 15.6)
    assert_allclose(response, [[-37_480.0, 400e3 / 1500.0, -100e3]], rtol=1e-12)


def test_five_variable_crash_with_zero_stroke_keeps_its_force_in_the_peak_acceleration() -> None:
    """A zero-stroke section keeps its force in the peak acceleration."""
    # 0.5*2000*10**2 - 400000*0.5 = -100000 J; the larger F1 still sets 500000/2000 = 250 m/s**2.
    response = car_crash_5d([[500e3, 400e3, 2000.0, 0.0, 0.5]], 10.0)
    assert_allclose(response, [[-100e3, 250.0, 100e3]], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("five_variables", [False, True])
def test_empty_crash_batch_returns_three_response_columns(five_variables: bool) -> None:
    """An empty crash batch returns its three response columns."""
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
    """Negative forces or speed, or a nonpositive mass or stroke, raise ``ValueError``."""
    with pytest.raises(ValueError, match=token):
        car_crash_2d(forces, parameters)


@pytest.mark.parametrize(
    "design,speed,token",
    [
        ([-1.0, 2.0, 2000.0, 0.3, 0.3], 15.6, "forces"),
        ([1.0, -2.0, 2000.0, 0.3, 0.3], 15.6, "forces"),
        ([1.0, 2.0, 0.0, 0.3, 0.3], 15.6, "vehicle masses"),
        # A zero stroke absorbs zero work, so only a negative stroke is invalid here.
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
    """Negative forces, strokes, or speed, or a nonpositive mass, raise ``ValueError``."""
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
    """A crash response beyond the finite double range raises an error that names it."""
    with pytest.raises(ValueError, match=quantity):
        car_crash_5d([design], speed)


def test_crash_good_box_matches_the_hand_calculation() -> None:
    """The analytic box of good crash designs equals the hand calculation; its center is good."""
    # E = 4 J and M = 20 N. The first area quadratic stops at u = E/d2 = 4 with area 4*16 = 64;
    # the second, u*(20 - u), peaks at u = 10 with area 100.
    geometry = car_crash_good_geometry([2.0, 1.0, 1.0, 2.0], 10.0)
    assert_allclose(geometry.box, [[0.0, 10.0], [10.0, 20.0]], atol=1e-12)
    assert np.all(geometry.polygon >= 0.0)
    initial_design = geometry.box.mean(axis=0)
    response = car_crash_2d(initial_design[None, :], [2.0, 1.0, 1.0, 2.0])
    assert response[0, 0] <= 0.0
    assert response[0, 1] <= 10.0
    assert response[0, 2] <= 0.0


def test_crash_good_vertices_and_box_corners_satisfy_every_requirement() -> None:
    """Every polygon vertex and box corner meets the three crash performance requirements."""
    parameters = [2000.0, 0.3, 0.3, 15.6]
    geometry = car_crash_good_geometry(parameters, 32.0 * 9.81)
    lower, upper = geometry.box
    corners = [lower, upper, [lower[0], upper[1]], [upper[0], lower[1]]]
    response = car_crash_2d(np.vstack((geometry.polygon, corners)), parameters)
    # Vertices and corners lie on the boundary, so the tolerances allow rounding.
    assert np.all(response[:, 0] <= 1e-8)
    assert np.all(response[:, 1] <= 32.0 * 9.81 + 1e-10)
    assert np.all(response[:, 2] <= 1e-8)


def test_unreachable_crash_acceleration_limit_raises() -> None:
    """An acceleration limit that cannot absorb the kinetic energy raises ``ValueError``."""
    with pytest.raises(ValueError, match="empty"):
        # 1 m/s**2 permits 2000 N per load, less than the equal force 243360 J / 0.6 m.
        car_crash_good_geometry([2000.0, 0.3, 0.3, 15.6], 1.0)


def test_crash_acceleration_limit_at_the_equal_force_raises_zero_area() -> None:
    """A limit force equal to ``E/(d1 + d2)`` leaves one good point and raises a zero-area error."""
    with pytest.raises(ValueError, match="zero area"):
        # E = 0.5 * 2 * 2**2 = 4 J and M = 2 * 1 = 2 N = E / (1 + 1): the good point is (2, 2).
        car_crash_good_geometry([2.0, 1.0, 1.0, 2.0], 1.0)


@pytest.mark.parametrize("count", [2, 5, 20, 101])
def test_straight_bead_descent_is_grid_independent(count: int) -> None:
    """The straight-descent travel time is exact on every grid, despite the launch singularity."""
    # Conservation of energy gives 2/sqrt(9.8) s on the unit straight descent.
    value = bead_slide_time([_straight_descent_height], [1, 1, count])
    np.testing.assert_allclose(value, [2 / np.sqrt(9.8)], rtol=2e-14)


def test_bead_requires_consistent_endpoints_and_respects_rest() -> None:
    """Endpoint mismatches raise, and a flat launch from rest gives an infinite travel time."""

    def shallow_height(x: np.ndarray) -> np.ndarray:
        """Return the straight height ``1 - x/2``, which ends at 0.5 instead of zero."""
        return 1 - x / 2

    def flat_launch_height(x: np.ndarray) -> np.ndarray:
        """Return height one for ``x <= 0.25``, then the linear drop ``(1 - x)/0.75``."""
        return np.where(x <= 0.25, 1.0, (1 - x) / 0.75)

    with pytest.raises(ValueError, match="endpoints"):
        bead_slide_time([_straight_descent_height], [1, 2, 17])
    with pytest.raises(ValueError, match="endpoints"):
        bead_slide_time([shallow_height], [1, 1, 17])
    # A bead released from rest has zero speed until its height decreases.
    value = bead_slide_time([flat_launch_height], [1, 1, 5])
    assert np.isposinf(value[0])


def test_cycloid_refinement_approaches_analytic_time() -> None:
    """A finer sampled cycloid comes closer to the analytic travel time."""
    curve = solve_brachistochrone(1, 1)
    coarse = bead_slide_time([curve.absolute_height], [1, 1, 21])[0]
    fine = bead_slide_time([curve.absolute_height], [1, 1, 1001])[0]
    assert abs(fine - curve.travel_time) < abs(coarse - curve.travel_time)
    assert abs(fine - curve.travel_time) < 2e-5


@pytest.mark.parametrize("endpoint", [(1.0, 0.01), (0.01, 1.0), (10.0, 5.0)])
def test_bracketed_cycloid_joins_shallow_and_steep_endpoints(endpoint: tuple[float, float]) -> None:
    """The bracketed solve finds a first-arch cycloid that joins shallow and steep endpoints."""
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
    """The solve keeps the first arch when a slower later arch also joins the endpoint."""
    result = solve_brachistochrone(3.0 * np.pi, 2.0)
    assert 0.0 < result.terminal_angle < 2.0 * np.pi
    # The radius-one cycloid with angle 3*pi also joins (3*pi, 2), but its extra rotation is slower.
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
    """Near-vertical cycloids give finite heights and approach the vertical free-fall time."""
    solution = solve_brachistochrone(horizontal_distance, 1.0)
    positions = horizontal_distance * np.array([[0.0, 0.5, 1.0]])
    heights = solution.absolute_height(positions)
    assert np.all(np.isfinite(heights))
    assert np.all(np.diff(heights, axis=1) < 0.0)
    # Small-angle cycloids drop as x**(2/3); the tolerance allows cubic interpolation error.
    np.testing.assert_allclose(heights, [[1.0, 1.0 - 0.5 ** (2.0 / 3.0), 0.0]], atol=2e-9)
    numerical = bead_slide_time([solution.absolute_height], [horizontal_distance, 1.0, 1001])
    np.testing.assert_allclose(numerical, [np.sqrt(2.0 / 9.8)], rtol=2e-8)
    np.testing.assert_allclose(solution.travel_time, np.sqrt(2.0 / 9.8), rtol=2e-9)


def test_small_angle_endpoint_residual_matches_analytic_cycloid() -> None:
    """A radius of 1e12 m and an angle of 1e-6 rad keep the analytic endpoint."""
    # High-precision values of the analytic cycloid equations.
    residual = brachistochrone_endpoint_error(
        [1e12, 1e-6], [1.6666666666665833e-7, 0.4999999999999583]
    )
    np.testing.assert_allclose(residual, [0.0, 0.0], atol=1e-13)


@pytest.mark.parametrize(
    ("angle", "reference"),
    [
        # References: theta - sin(theta) in 50-digit arithmetic. At 2e-3, direct subtraction keeps
        # only 9 to 10 digits. 0.999 uses the series; 1 and 1.5 use direct subtraction.
        (2e-3, 1.333333066666692e-09),
        (0.999, 0.1580697381433786),
        (1.0, 0.1585290151921035),
        (1.5, 0.5025050133959456),
    ],
)
def test_horizontal_factor_is_accurate_across_the_series_threshold(
    angle: float, reference: float
) -> None:
    """``theta - sin(theta)`` stays accurate on both sides of the series threshold."""
    residual = brachistochrone_endpoint_error([1.0, angle], [reference, 0.0])
    assert abs(residual[0]) <= 4.0 * np.finfo(float).eps * reference


def test_endpoint_residuals_are_signed() -> None:
    """Both cycloid endpoint residuals keep their sign."""
    # The arc ends at (1 - sin 1, 1 - cos 1), short of (4, 2): x is negative, y is positive.
    residual = brachistochrone_endpoint_error([1.0, 1.0], [4.0, 2.0])
    np.testing.assert_allclose(
        residual, [-3.8414709848078967, 1.5403023058681398], rtol=1e-15, atol=0.0
    )


def test_brachistochrone_rejects_nonfinite_endpoints() -> None:
    """A nonfinite endpoint distance raises ``ValueError``."""
    with pytest.raises(ValueError, match="endpoint"):
        solve_brachistochrone(np.inf, 1.0)


def test_cycloid_solver_budget_and_endpoint_check_remain_separate() -> None:
    """Loose root tolerances cannot bypass the independent endpoint check."""
    with pytest.raises(RuntimeError, match="converge"):
        solve_brachistochrone(1.0, 1.0, max_iterations=1)
    # A loose angle solve can finish while its rebuilt coordinates stay inaccurate.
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
    """A qualified cycloid solve returns evidence that agrees with the returned geometry."""
    solution = solve_brachistochrone(4.0, 2.0)
    evidence = solution.evidence
    assert evidence is not None
    assert evidence.termination == "converged"
    assert evidence.failed_checks == ()
    assert evidence.endpoint_residual is not None
    assert np.all(np.abs(evidence.endpoint_residual) <= 1e-8 * np.array([4.0, 2.0]))
    # Brent's method evaluates both bracket ends.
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
    """An evaluation allowance stops a solve unqualified and changes no converged solve."""
    with pytest.raises(UnqualifiedCycloidError, match="evaluation allowance of 2") as caught:
        # Brent's method evaluates the bracket ends 0 and 2*pi first; 2*pi is not on the first arch.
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
    # A large allowance stops nothing, so the result is the same bit for bit.
    capped = solve_brachistochrone(4.0, 2.0, max_function_evaluations=1000)
    assert capped.radius == free.radius
    assert capped.terminal_angle == free.terminal_angle


def test_cycloid_solve_callback_sees_every_evaluation_and_can_stop() -> None:
    """The callback sees every residual evaluation in order, and a True return stops the solve."""
    steps: list[CycloidSolveStep] = []

    def record(step: CycloidSolveStep) -> bool:
        """Keep each step and continue the solve."""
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
    """A run records the bead comparison; an invalid input raises and creates no run folder."""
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
    # The input check runs before the run folder opens.
    with pytest.raises(ValueError, match="endpoint distances"):
        run_engineering_study(horizontal_distance=-1.0, results_folder=tmp_path)
    assert list((tmp_path / "engineering_applications").iterdir()) == [run_folder]
    assert sys.stdout is stdout
    assert sys.stderr is stderr
