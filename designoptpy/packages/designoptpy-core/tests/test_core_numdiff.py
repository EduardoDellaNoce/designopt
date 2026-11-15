# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check finite-difference coefficients, gradients, Hessians, and signal derivatives.

Derivative arrays use the axes sample, output, and variable. Polynomials with known derivatives
supply the expected values. Sequential division by each step keeps steps usable whose products
leave the normal float64 range. Unrepresentable stencil nodes must raise before the callback.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.numdiff import (
    DerivativeResult,
    finite_difference_coefficients,
    gradient,
    gradient_from_function_values,
    hessian,
    signal_derivative,
)


def test_centered_first_derivative_coefficients() -> None:
    """Check centered first derivative coefficients.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Unit offsets [-1, 0, 1] give (f(1) - f(-1)) / 2, hence weights [-0.5, 0, 0.5].

    Regression: Centered differentiation must retain the correct sign and scale of its weights.
    """
    assert_allclose(finite_difference_coefficients([-1, 0, 1], 1), [-0.5, 0.0, 0.5])


@pytest.mark.parametrize(
    ("points", "threshold"),
    [(np.array([-1, 0, 1]), 1.0), (np.arange(-7, 8), 1e-12)],
    ids=["threshold-one", "wide-stencil"],
)
def test_ill_conditioned_stencil_warns(points: np.ndarray, threshold: float) -> None:
    """Check ill conditioned stencil warns.

    Parameters
    ----------
    points : numpy.ndarray
        Finite-difference stencil offsets selected for the conditioning-warning case.
    threshold : float
        Reciprocal-conditioning warning threshold for the selected stencil.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A large condition number of the coefficient solve can amplify rounding in the weights.

    Regression: Ill-conditioned coefficient solves must emit their diagnostic warning.
    """
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        finite_difference_coefficients(points, 1, threshold)


def test_disabled_conditioning_threshold_is_warning_free() -> None:
    """Check disabled conditioning threshold is warning free.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The centered first-derivative moment equations still give [-0.5, 0, 0.5] when warning checks are
    disabled.

    Regression: A zero conditioning threshold must disable only the warning, not change the weights.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*ill-conditioned", category=RuntimeWarning)
        coefficients = finite_difference_coefficients([-1, 0, 1], 1, 0.0)
    assert_allclose(coefficients, [-0.5, 0.0, 0.5])


def test_extreme_stencil_retains_linear_derivative_support() -> None:
    """Check extreme stencil retains linear derivative support.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Small weights on the offsets +-1e16 still differentiate f(x) = x exactly.

    Regression: Extreme stencil spacing must not erase the linear derivative.
    """
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        result = gradient(
            lambda rows: rows[:, :1], [[1]], relative_points=[-1e16, 0, 1e16], step_size=1
        )
    assert_allclose(result.values, [[[1]]], rtol=1e-12)


def test_gradient_keeps_a_small_far_weight_for_polynomial_exactness() -> None:
    """Check gradient keeps a small far weight for polynomial exactness.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The offsets (0, 1, 1e8) have the weights (-1.00000001, 1.00000001, -1.00000001e-16).

    The far weight is small, but it cancels the term 1e16 of x**2 at the far node. The slope of x**2
    at 0 is therefore 0; without the far node it would be 1.00000001.

    Regression: Small far-node weights must not be discarded when they cancel polynomial terms.
    """
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        result = gradient(
            lambda rows: rows[:, 0] ** 2, [[0.0]], step_size=1.0, relative_points=[0, 1, 1e8]
        )
    assert not isinstance(result, tuple)
    assert_allclose(result.evaluation_points[:, 0], [0.0, 1.0, 1e8])
    assert_allclose(result.values, [[[0.0]]], atol=1e-6)


def test_bounded_five_point_stencil_recovers_derivatives_at_the_lower_bound() -> None:
    """Check bounded five point stencil recovers derivatives at the lower bound.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    At the bound x = 0, the stencil (-2, ..., 2) shifts to (0, ..., 4) and stays inside.

    The shifted weights reproduce the slope 0 and the curvature 2 of x**2.

    Regression: Bounded stencils must shift inward and retain the correct slope and curvature.
    """
    relative_points = (-2, -1, 0, 1, 2)
    first = gradient(
        lambda rows: rows[:, 0] ** 2, [[0.0]], relative_points=relative_points, lower_bound=0.0
    )
    second = hessian(
        lambda rows: rows[:, 0] ** 2, [[0.0]], relative_points=relative_points, lower_bound=0.0
    )
    assert not isinstance(first, tuple)
    assert not isinstance(second, tuple)
    assert np.all(first.evaluation_points >= 0.0)
    assert np.all(second.evaluation_points >= 0.0)
    assert_allclose(first.values, [[[0.0]]], atol=1e-10)
    assert second.gradient_values is not None
    assert_allclose(second.gradient_values, [[[0.0]]], atol=1e-10)
    assert_allclose(second.values, [[[[2.0]]]], rtol=1e-6)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_fixed_coordinate_has_zero_derivatives_without_probes(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Check fixed coordinate has zero derivatives without probes.

    Parameters
    ----------
    differentiate : Callable[..., DerivativeResult | tuple[DerivativeResult, ...]]
        Gradient, Hessian, or zero-argument derivative operation under test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Equal bounds fix x; y**2 + x*y keeps the slope 2*y + x = 5 and curvature 2 along y.

    Regression: Fixed coordinates must have zero derivatives without off-bound probes.
    """
    result = differentiate(
        lambda rows: rows[:, 0] * rows[:, 1] + rows[:, 1] ** 2,
        [[1.0, 2.0]],
        lower_bound=[1.0, -np.inf],
        upper_bound=[1.0, np.inf],
    )
    assert_array_equal(result.evaluation_points[:, 0], 1.0)
    if differentiate is gradient:
        assert_allclose(result.values, [[[0.0, 5.0]]], atol=1e-8)
    else:
        assert_allclose(result.values, [[[[0.0, 0.0], [0.0, 2.0]]]], atol=1e-6)
        assert_allclose(result.gradient_values, [[[0.0, 5.0]]], atol=1e-6)


def test_fixed_coordinates_apply_no_stencil() -> None:
    """Check fixed coordinates apply no stencil.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Equal bounds fix both coordinates, so no stencil is fitted and no weight is checked.

    The stencil (0, 1) is too short for a second derivative. A fixed coordinate applies no weights,
    so the call returns the exact zero Hessian and evaluates no rows.

    Regression: All-fixed Hessians must not fit an unused, otherwise-too-short stencil.
    """
    result = hessian(
        lambda rows: rows[:, 0] ** 2,
        [[1.0, 2.0]],
        relative_points=(0, 1),
        lower_bound=[1.0, 2.0],
        upper_bound=[1.0, 2.0],
    )
    assert not isinstance(result, tuple)
    assert_array_equal(result.values, np.zeros((1, 1, 2, 2)))
    assert result.evaluation_points.shape[0] == 0


def test_gradient_vector_outputs() -> None:
    """Check gradient vector outputs.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    For f1 = x**2 + y the gradient is [2x, 1]; for f2 = x*y it is [y, x].

    Substitution at (2, 3) and (1, -2) gives the two literal output-gradient blocks.

    Regression: Gradient tensors must keep sample, output, and variable axes aligned.
    """

    def function(points: np.ndarray) -> np.ndarray:
        """Evaluate two polynomial response outputs for each design row.

        Parameters
        ----------
        points : numpy.ndarray
            Finite real design matrix with two coordinates per row.

        Returns
        -------
        numpy.ndarray
            Matrix with columns x**2+y and x*y.

        Notes
        -----
        Their gradients are [2*x, 1] and [y, x], which distinguish output and variable axes.
        """
        return np.column_stack((points[:, 0] ** 2 + points[:, 1], points[:, 0] * points[:, 1]))

    result = gradient(function, [[2.0, 3.0], [1.0, -2.0]], step_size=1e-5)
    assert not isinstance(result, tuple)
    expected = np.array([[[4.0, 1.0], [3.0, 2.0]], [[2.0, 1.0], [-2.0, 1.0]]])
    assert_allclose(result.values, expected, rtol=1e-8, atol=1e-8)


def test_gradient_values_can_be_reused() -> None:
    """Check gradient values can be reused.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The forward difference of x + y with weights [-1, 1] gives the gradient [1, 1].

    The default relative step 0.1 * max(abs(x), 1) is 0.2 and 0.3 at (2, 3).

    Regression: Recorded steps and values must reproduce the computed gradient.
    """
    result = gradient(
        lambda points: np.sum(points, axis=1), [[2.0, 3.0]], step_size=0.1, relative_points=[0, 1]
    )
    assert not isinstance(result, tuple)
    assert_allclose(result.values, [[[1.0, 1.0]]])
    assert_allclose(result.step_sizes, [[0.2, 0.3]])
    reused = gradient_from_function_values(
        result.function_values, True, [-1.0, 1.0], result.step_sizes
    )
    assert_allclose(reused, result.values)


def test_typical_x_sets_the_relative_step_below_its_magnitude() -> None:
    """Check typical x sets the relative step below its magnitude.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The relative step is h * max(abs(x), typical_x): 1e-2 * 1e-3 at 0 and 1e-2 * 5 at 5.

    Regression: Relative steps must use typical_x below its magnitude floor.
    """
    result = gradient(lambda rows: rows[:, 0] ** 2, [[0.0, 5.0]], step_size=1e-2, typical_x=1e-3)
    assert not isinstance(result, tuple)
    assert_allclose(result.step_sizes, [[1e-5, 5e-2]], rtol=1e-15)


def test_reused_nonzero_sum_weights_keep_the_constant_contribution() -> None:
    """Check reused nonzero sum weights keep the constant contribution.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The weights [1, 2] on the values [2, 3] with unit step give 1 * 2 + 2 * 3 = 8.

    Regression: Reused weights with a nonzero sum must retain constant contributions.
    """
    result = gradient_from_function_values([[2.0], [3.0]], False, [1.0, 2.0], [[1.0]])
    assert_allclose(result, [[[8.0]]], rtol=1e-12, atol=1e-12)


def test_gradient_evaluation_adapter_preserves_empty_constraint_output() -> None:
    """Check gradient evaluation adapter preserves empty constraint output.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The objective x**2 + y**2 has gradient [2, 4] at (1, 2).

    Regression: Derivative adapters must retain empty constraint outputs.
    """

    def adapter(
        function: Callable[[np.ndarray], np.ndarray], points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate an objective and attach an empty constraint output.

        Parameters
        ----------
        function : Callable[[numpy.ndarray], numpy.ndarray]
            Real batched objective callback used by the derivative test.
        points : numpy.ndarray
            Finite stencil evaluation matrix passed to the callback.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Objective values and a zero-column array with the same row count as points.

        Notes
        -----
        An empty constraint schema still carries the sample count through derivative assembly.
        """
        return np.asarray(function(points)), np.empty((points.shape[0], 0))

    result = gradient(
        lambda points: np.sum(points**2, axis=1),
        [[1.0, 2.0]],
        step_size=1e-5,
        evaluation_adapter=adapter,
    )
    assert isinstance(result, tuple)
    assert_allclose(result[0].values, [[[2.0, 4.0]]], atol=1e-8)
    assert result[1].values.shape == (1, 0, 2)


def test_hessian_of_a_quadratic_form() -> None:
    """Check hessian of a quadratic form.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    For symmetric A, the quadratic x^T A x has gradient 2Ax and Hessian 2A.

    Regression: Quadratic differentiation must return both the analytic Hessian and gradient.
    """
    matrix = np.array([[2.0, 0.5], [0.5, 3.0]])

    def function(points: np.ndarray) -> np.ndarray:
        """Evaluate the captured symmetric quadratic form at each point.

        Parameters
        ----------
        points : numpy.ndarray
            Finite real design matrix with two coordinates per row.

        Returns
        -------
        numpy.ndarray
            Vector of values x.T @ matrix @ x, one per design row.

        Notes
        -----
        For symmetric matrix A, the gradient is 2*A*x and the Hessian is 2*A.
        """
        return np.einsum("ni,ij,nj->n", points, matrix, points)

    result = hessian(function, [[0.5, -0.2], [2.0, 3.0]], step_size=1e-3)
    assert not isinstance(result, tuple)
    assert_allclose(
        result.values[:, 0], np.repeat((2.0 * matrix)[None, :, :], 2, axis=0), atol=1e-8
    )
    expected_gradient = 2.0 * np.asarray([[0.5, -0.2], [2.0, 3.0]]) @ matrix
    assert_allclose(result.gradient_values[:, 0], expected_gradient, atol=1e-8)


def test_hessian_returns_analytic_result_for_each_tuple_output() -> None:
    """Check hessian returns analytic result for each tuple output.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The Hessians of x**2 + y**2 and 3 * (x**2 + y**2) are 2I and 6I.

    Regression: Tuple-valued functions must keep separate analytic Hessians for each output.
    """
    result = hessian(
        lambda rows: (np.sum(rows**2, axis=1), 3.0 * np.sum(rows**2, axis=1)), [[0.0, 0.0]]
    )
    assert isinstance(result, tuple)
    assert_allclose(result[0].values[0, 0], [[2.0, 0.0], [0.0, 2.0]], atol=1e-10)
    assert_allclose(result[1].values[0, 0], [[6.0, 0.0], [0.0, 6.0]], atol=1e-10)


def test_hessian_without_trace_keeps_derivatives_and_returns_empty_trace() -> None:
    """Check hessian without trace keeps derivatives and returns empty trace.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The quadratic x1**2 + x2**2 has gradient (2, 4) at (1, 2) and Hessian 2*I.

    Trace retention only stores evaluation points and values, so it cannot change derivatives.

    Regression: Disabling trace retention must not change derivatives or retain evaluation arrays.
    """
    result = hessian(
        lambda rows: np.sum(rows**2, axis=1), [[1.0, 2.0]], retain_evaluation_trace=False
    )
    assert_allclose(result.values[0, 0], [[2.0, 0.0], [0.0, 2.0]], atol=1e-6)
    assert result.gradient_values is not None
    assert_allclose(result.gradient_values[0, 0], [2.0, 4.0], atol=1e-8)
    assert result.evaluation_points.shape == (0, 2)
    assert result.function_values.shape == (0, 1)


@pytest.mark.parametrize(
    ("relative_points", "step_size", "warns"),
    [
        ((-1.0, 0.0, 1.0), 1.0, False),
        ((-1e8, 0.0, 1e8), 1e-8, True),
        ((-1.0, 0.0, 1.0, 1e5), 1.0, True),
    ],
    ids=["unit-stencil", "scaled-stencil", "far-offset-stencil"],
)
def test_hessian_keeps_the_polynomial_exactness_of_its_stencil(
    relative_points: tuple[float, ...], step_size: float, warns: bool
) -> None:
    """Check hessian keeps the polynomial exactness of its stencil.

    Parameters
    ----------
    relative_points : tuple[float, ...]
        Finite dimensionless stencil offsets for the polynomial-exactness case.
    step_size : float
        Positive step multiplier selected to produce the stated evaluation nodes.
    warns : bool
        Whether the selected stencil must produce an ill-conditioning warning.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The outputs 1, x**2, and 1 + x**2 have curvatures 0, 2, 2 and zero slope at x = 0.

    The scaled stencil (-1e8, 0, 1e8) with step 1e-8 evaluates the same points as the unit stencil
    with step 1. Its second-derivative weights are the unit weights times 1e-16, so a filter scaled
    to one would drop the center weight -2e-16 and report the curvatures 2, 2, 4. The far offset 1e5
    has the first-derivative weight -1e-15 and a zero second weight. The weight is small, but it
    cancels the x**2 term 1e10 of the far point. Without it, the slope of x**2 would be about 1e-5.
    Both scaled stencils are ill-conditioned and warn.

    Regression: Scaled and far-offset Hessian stencils must retain polynomial exactness.
    """

    def outputs(rows: np.ndarray) -> np.ndarray:
        """Evaluate constant, quadratic, and shifted-quadratic response outputs.

        Parameters
        ----------
        rows : numpy.ndarray
            Finite design matrix; its first coordinate is the polynomial variable.

        Returns
        -------
        numpy.ndarray
            Matrix with columns one, x**2, and one+x**2.

        Notes
        -----
        At zero their slopes vanish and their curvatures are zero, two, and two.
        """
        return np.column_stack((np.ones(len(rows)), rows[:, 0] ** 2, 1.0 + rows[:, 0] ** 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = hessian(outputs, [[0.0]], step_size=step_size, relative_points=relative_points)
    assert any("ill-conditioned" in str(item.message) for item in caught) is warns
    assert not isinstance(result, tuple)
    assert_allclose(result.values[0, :, 0, 0], [0.0, 2.0, 2.0], atol=1e-10)
    assert result.gradient_values is not None
    assert_allclose(result.gradient_values[0, :, 0], [0.0, 0.0, 0.0], atol=1e-10)


@pytest.mark.parametrize("retain_trace", [True, False])
def test_large_finite_constant_has_zero_axial_and_mixed_derivatives(retain_trace: bool) -> None:
    """Check large finite constant has zero axial and mixed derivatives.

    Parameters
    ----------
    retain_trace : bool
        Whether evaluation points and values remain stored in the result.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The seven-point weights sum to about 1e-16 in float64, not to zero.

    Without the subtraction of the first response, a constant of 1e6 gives derivatives of about
    1e-10, above the tolerance 1e-12.

    Regression: Large constants must not acquire roundoff-driven derivatives.
    """

    def constant(points: np.ndarray) -> np.ndarray:
        """Return two opposite constant response outputs for every probe row.

        Parameters
        ----------
        points : numpy.ndarray
            Stencil design matrix whose row count determines the result shape.

        Returns
        -------
        numpy.ndarray
            Matrix with columns 1e6 and -1e6, with one row per input design.

        Notes
        -----
        Every partial derivative of a constant is exactly zero; a nonzero result exposes
        cancellation error.
        """
        return np.full((len(points), 2), 1e6) * np.array([1.0, -1.0])

    first = gradient(
        constant,
        [[0.0, 0.0]],
        step_size=1.0,
        relative_points=(-3, -2, -1, 0, 1, 2, 3),
        retain_evaluation_trace=retain_trace,
    )
    second = hessian(
        constant,
        [[0.0, 0.0]],
        step_size=1.0,
        relative_points=(-3, -2, -1, 0, 1, 2, 3),
        retain_evaluation_trace=retain_trace,
    )
    assert_allclose(first.values, np.zeros((1, 2, 2)), atol=1e-12)
    assert_allclose(second.values, np.zeros((1, 2, 2, 2)), atol=1e-12)
    assert_allclose(second.gradient_values, np.zeros((1, 2, 2)), atol=1e-12)


def test_representable_scaled_stencils_differentiate_translated_functions() -> None:
    """Check representable scaled stencils differentiate translated functions.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The slope of x - 1e20 is 1, and the curvature of (x - 1e10)**2 is 2.

    The default relative step scales with 1e20. The absolute binary step 2**-10 is exactly
    representable at 1e10.

    Regression: Translated functions must remain differentiable when their steps are representable.
    """
    first = gradient(lambda rows: rows[:, 0] - 1e20, [[1e20]])
    second = hessian(
        lambda rows: (rows[:, 0] - 1e10) ** 2,
        [[1e10]],
        step_size=2.0**-10,
        use_relative_step_size=False,
    )
    assert_allclose(first.values, [[[1.0]]], rtol=1e-8, atol=1e-8)
    assert_allclose(second.values, [[[[2.0]]]], atol=1e-10)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_unrepresentable_derivative_steps_fail_before_callback(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Check unrepresentable derivative steps fail before callback.

    Parameters
    ----------
    differentiate : Callable[..., DerivativeResult | tuple[DerivativeResult, ...]]
        Gradient, Hessian, or zero-argument derivative operation under test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The absolute offset 1e-6 vanishes when added to 1e20 in float64.

    Regression: Unrepresentable steps must fail before any callback execution.
    """

    def unavailable(_: np.ndarray) -> Never:
        """Fail if differentiation evaluates an unrepresentable stencil.

        Parameters
        ----------
        _ : numpy.ndarray
            Unexpected stencil design matrix; its contents are unused.

        Returns
        -------
        Never
            No value; always raises the pytest failure exception.

        Notes
        -----
        Validating nodes must precede model evaluation, so this callback must remain unused.
        """
        pytest.fail("callback called with an unrepresentable stencil")

    with pytest.raises(ValueError, match="step_size"):
        differentiate(unavailable, [[1e20]], step_size=1e-6, use_relative_step_size=False)


def test_coincident_stencil_nodes_fail_before_callback() -> None:
    """Check coincident stencil nodes fail before callback.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    At 1e16 the float64 spacing is 2, so the offsets 1e6 and 1e6 + 1 give one node.

    The rounding changes the second offset by 1, within its tolerance 1e-6 * (1e6 + 1). Only the
    distinct-node check detects that the two probe rows are identical. The node check runs before
    the weights of the fitted stencil are solved.

    Regression: Rounded coincident stencil nodes must fail before callback execution.
    """

    def unavailable(_: np.ndarray) -> Never:
        """Fail if differentiation evaluates coincident rounded stencil nodes.

        Parameters
        ----------
        _ : numpy.ndarray
            Unexpected stencil design matrix; its contents are unused.

        Returns
        -------
        Never
            No value; always raises the pytest failure exception.

        Notes
        -----
        Distinct-node validation must precede both callback execution and derivative assembly.
        """
        pytest.fail("callback called with coincident stencil nodes")

    with pytest.raises(ValueError, match=r"step_size.*distinct"):
        gradient(
            unavailable,
            [[1e16]],
            step_size=1.0,
            use_relative_step_size=False,
            relative_points=[1e6, 1e6 + 1],
        )


def _step_of_two_e308(points: np.ndarray) -> np.ndarray:
    """Evaluate a finite step with an unrepresentable jump magnitude.

    Parameters
    ----------
    points : numpy.ndarray
        Finite real design matrix with at least one column.

    Returns
    -------
    numpy.ndarray
        Vector containing -1e308 for negative first coordinates and 1e308 otherwise.

    Notes
    -----
    Both plateaus are finite, but their difference 2e308 exceeds the float64 range.
    """
    return np.where(points[:, 0] < 0.0, -1e308, 1e308)


def _tiny_scale_parabola(rows: np.ndarray) -> np.ndarray:
    """Evaluate a parabola with tiny responses and a representable large curvature.

    Parameters
    ----------
    rows : numpy.ndarray
        Real design matrix with its first coordinate near the origin, of order 1e-160.

    Returns
    -------
    numpy.ndarray
        Vector of values 1e-300*(x/1e-160)**2.

    Notes
    -----
    Near the tested nodes x=0 and x=+-1e-160, the second derivative is 2e20. Other magnitudes can
    overflow.
    """
    return 1e-300 * (rows[:, 0] / 1e-160) ** 2


def test_step_with_subnormal_square_gives_the_analytic_second_derivative() -> None:
    """Check step with subnormal square gives the analytic second derivative.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The samples 1e-300 * (t / h)**2 with h = 1e-160 have the second derivative 2e20.

    The square h**2 = 1e-320 is subnormal. Two divisions by h keep every quotient normal.

    Regression: A subnormal step square must not destroy a representable second derivative.
    """
    second = hessian(_tiny_scale_parabola, [[0.0]], step_size=1e-160)
    assert not isinstance(second, tuple)
    assert_allclose(second.values, [[[[2e20]]]], rtol=1e-12)
    signal = signal_derivative([0.0, 1e-300, 4e-300], 1e-160, 2, 3)
    assert_allclose(signal, [2e20, 2e20, 2e20], rtol=1e-12)


@pytest.mark.parametrize(
    "differentiate",
    [
        lambda: gradient(_step_of_two_e308, [[0.0]], step_size=0.1),
        lambda: hessian(_step_of_two_e308, [[0.0]], step_size=0.1),
        lambda: gradient_from_function_values([[-1e308], [1e308]], False, [-1.0, 1.0], [[1.0]]),
        lambda: signal_derivative([-1e308, 1e308, -1e308], 1.0, 1, 3),
    ],
    ids=["gradient", "hessian", "reuse", "signal"],
)
def test_derivative_outside_float64_range_raises_value_error_naming_its_entry(
    differentiate: Callable[[], DerivativeResult | tuple[DerivativeResult, ...] | np.ndarray],
) -> None:
    """Check derivative outside float64 range raises value error naming its entry.

    Parameters
    ----------
    differentiate : Callable[[], DerivativeResult | tuple[DerivativeResult, ...] | numpy.ndarray]
        Gradient, Hessian, or zero-argument derivative operation under test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Finite responses of size 1e308 differ by 2e308, above the float64 maximum of 1.8e308.

    Regression: Unrepresentable derivatives must raise with their affected sample index.
    """
    with pytest.raises(ValueError, match=r"sample 0.*not finite"):
        differentiate()


@pytest.mark.parametrize("differentiator", [gradient, hessian])
def test_derivative_adapters_reject_complex_callback_outputs(
    differentiator: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Check derivative adapters reject complex callback outputs.

    Parameters
    ----------
    differentiator : Callable[..., DerivativeResult | tuple[DerivativeResult, ...]]
        Gradient or Hessian callable selected for the invalid-domain check.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The adapters and step validators require real data, so neither may silently discard an imaginary
    component.

    Regression: Complex callback results and steps must fail before real conversion.
    """
    with pytest.raises(ValueError, match="function output"):
        differentiator(
            lambda rows: rows[:, :1], [[1]], evaluation_adapter=lambda _, rows: rows[:, :1] + 1j
        )
    with pytest.raises(ValueError, match="step_size"):
        differentiator(lambda rows: rows[:, :1], [[1]], step_size=np.array([1e-4 + 1j]))


def test_precomputed_derivative_rejects_complex_function_data() -> None:
    """Check precomputed derivative rejects complex function data.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Stored responses and signal steps belong to the real numerical domain.

    Regression: Complex precomputed values and signal spacing must fail before real conversion.
    """
    with pytest.raises(ValueError, match="function_values"):
        gradient_from_function_values([[1 + 1j], [2 + 1j]], False, [-0.5, 0.5], [[1]])
    with pytest.raises(ValueError, match="signal_step"):
        signal_derivative([0, 1, 2], np.array(1 + 1j), n_point=3)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_empty_derivative_batch_preserves_known_axes(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Check empty derivative batch preserves known axes.

    Parameters
    ----------
    differentiate : Callable[..., DerivativeResult | tuple[DerivativeResult, ...]]
        Gradient, Hessian, or zero-argument derivative operation under test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Zero samples do not erase the declared three outputs or two variables from gradient and Hessian
    shapes.

    Regression: Empty derivative batches must preserve known output and variable axes.
    """
    result = differentiate(lambda rows: np.empty((rows.shape[0], 3)), np.empty((0, 2)))
    expected = (0, 3, 2) if differentiate is gradient else (0, 3, 2, 2)
    assert result.values.shape == expected
    assert result.function_values.shape == (0, 3)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_zero_dimensional_derivatives_preserve_known_output_schema(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Check zero dimensional derivatives preserve known output schema.

    Parameters
    ----------
    differentiate : Callable[..., DerivativeResult | tuple[DerivativeResult, ...]]
        Gradient, Hessian, or zero-argument derivative operation under test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Two designs with three outputs have zero derivative directions, rather than zero samples or
    outputs.

    Regression: Zero-dimensional designs must retain their sample and output axes.
    """
    result = differentiate(lambda rows: np.ones((rows.shape[0], 3)), np.empty((2, 0)))
    expected = (2, 3, 0) if differentiate is gradient else (2, 3, 0, 0)
    assert result.values.shape == expected


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_zero_output_width_preserves_derivative_dimensions(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Check zero output width preserves derivative dimensions.

    Parameters
    ----------
    differentiate : Callable[..., DerivativeResult | tuple[DerivativeResult, ...]]
        Gradient, Hessian, or zero-argument derivative operation under test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A one-sample, two-variable function with no outputs still has shapes (1, 0, 2) or (1, 0, 2, 2).

    Regression: Zero-output functions must retain sample and derivative axes.
    """
    result = differentiate(lambda rows: np.empty((len(rows), 0)), [[0.0, 0.0]], step_size=1.0)
    expected = (1, 0, 2) if differentiate is gradient else (1, 0, 2, 2)
    assert result.values.shape == expected


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_empty_batch_still_validates_steps_and_trace_switch(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Check empty batch still validates steps and trace switch.

    Parameters
    ----------
    differentiate : Callable[..., DerivativeResult | tuple[DerivativeResult, ...]]
        Gradient, Hessian, or zero-argument derivative operation under test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A negative step and a string trace switch are invalid independently of sample count.

    Regression: Empty derivative batches must not bypass step and trace-option validation.
    """
    with pytest.raises(ValueError, match="step_size"):
        differentiate(lambda rows: rows[:, :1], np.empty((0, 2)), step_size=-1)
    with pytest.raises(TypeError, match="retain_evaluation_trace"):
        differentiate(lambda rows: rows[:, :1], np.empty((0, 2)), retain_evaluation_trace="false")


def test_empty_derivative_reuse_validates_coefficients_and_preserves_axes() -> None:
    """Check empty derivative reuse validates coefficients and preserves axes.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    An empty result retains shape (0, 3, 2). Nonfinite weights and zero steps remain invalid.

    Regression: Empty derivative reuse must validate its metadata while keeping tensor axes.
    """
    result = gradient_from_function_values(np.empty((0, 3)), False, [-0.5, 0.5], np.empty((0, 2)))
    assert result.shape == (0, 3, 2)
    with pytest.raises(ValueError, match="active_coefficients"):
        gradient_from_function_values(np.empty((0, 3)), False, [np.nan], np.empty((0, 2)))
    with pytest.raises(ValueError, match="step_sizes"):
        gradient_from_function_values(np.empty((0, 3)), False, [-0.5, 0.5], [[0, 0]])


@pytest.mark.parametrize(
    ("half_width", "n_samples", "n_point"), [(2.0, 9, 5), (3.0, 1_000, 7)], ids=["short", "long"]
)
def test_signal_derivative_of_a_cubic_matches_its_analytic_derivative(
    half_width: float, n_samples: int, n_point: int
) -> None:
    """Check signal derivative of a cubic matches its analytic derivative.

    Parameters
    ----------
    half_width : float
        Positive half-width of the symmetric signal coordinate interval.
    n_samples : int
        Positive sample count of the uniformly spaced cubic signal.
    n_point : int
        Odd number of points in the local polynomial derivative stencil.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Five- and seven-point local polynomial rules differentiate x**3 exactly up to rounding.

    The derivative 3 * x**2 holds at interior and boundary samples.

    Regression: Cubic signal derivatives must remain exact at boundaries and interiors.
    """
    coordinates = np.linspace(-half_width, half_width, n_samples)
    derivative = signal_derivative(coordinates**3, coordinates, 1, n_point)
    assert_allclose(derivative, 3.0 * coordinates**2, rtol=2e-10, atol=2e-10)


def test_large_constant_signal_has_zero_derivatives() -> None:
    """Check large constant signal has zero derivatives.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Without the subtraction of the value at each derivative sample, seven-point second-derivative
    weights give up to about 3e-9 for a constant of 1e6. This error is above the tolerance
    1e-12.

    Regression: Constant signal offsets must not produce spurious second derivatives.
    """
    assert_allclose(signal_derivative(np.full(7, 1e6), derivative_order=2), np.zeros(7), atol=1e-12)


@pytest.mark.parametrize("origin", [0.0, 1e15])
def test_irregular_signal_intervals_are_rejected_after_translation(origin: float) -> None:
    """Check irregular signal intervals are rejected after translation.

    Parameters
    ----------
    origin : float
        Time-coordinate translation, either zero or 1e15.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The interval sequence 1, 2, 1, 1 violates the uniform-coordinate contract at either tested
    origin.

    Regression: A large time origin must not make irregular signal intervals appear uniform.
    """
    with pytest.raises(ValueError, match="coordinate vector"):
        signal_derivative([0, 1, 3, 4, 5], origin + np.array([0, 1, 3, 4, 5]), n_point=3)


@pytest.mark.parametrize("origin", [0.0, 1e15])
def test_uniform_translated_signal_retains_the_affine_derivative(origin: float) -> None:
    """Check uniform translated signal retains the affine derivative.

    Parameters
    ----------
    origin : float
        Time-coordinate translation, either zero or 1e15.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The values 2, 5, 8, 11, 14 at unit spacing have the slope 3.

    Regression: Translation of a uniform time vector must not change its affine signal derivative.
    """
    coordinates = origin + np.arange(5, dtype=np.float64)
    result = signal_derivative([2, 5, 8, 11, 14], coordinates, n_point=3)
    assert_allclose(result, [3, 3, 3, 3, 3], rtol=1e-12, atol=1e-12)


def _signal_derivative_one_sample_at_a_time(
    signal: np.ndarray, step: float, n_point: int
) -> np.ndarray:
    """Return the first signal derivative from one weighted dot product per sample.

    Parameters
    ----------
    signal : numpy.ndarray
        Finite one-dimensional samples, at least ``n_point`` of them.
    step : float
        Positive uniform sample spacing.
    n_point : int
        Odd stencil size of at least three.

    Returns
    -------
    numpy.ndarray
        One derivative per sample. Each sample subtracts its own value from its stencil values,
        forms the dot product with the stencil weights, and divides by ``step``. Entries that
        leave the float64 range are infinite or NaN.
    """
    half = n_point // 2
    result = np.empty_like(signal)
    with np.errstate(over="ignore", invalid="ignore"):
        for index in range(signal.size):
            start = min(max(index - half, 0), signal.size - n_point)
            weights = finite_difference_coefficients(np.arange(n_point) + start - index, 1)
            result[index] = weights @ (signal[start : start + n_point] - signal[index]) / step
    return result


def _large_stencil_signal_near_float64_max() -> tuple[np.ndarray, float]:
    """Return a signal and subnormal step whose 17-point derivative nearly reaches float64 max.

    No input arguments.

    Returns
    -------
    tuple of numpy.ndarray and float
        49 samples that are zero except for 15 normal draws, and the subnormal step
        ``0x0.99ac7110730abp-1022``. The derivative at sample 22 is about ``-1.797e308``.
    """
    signal = np.zeros(49)
    signal[17:32] = np.random.default_rng(0).normal(size=(6, 15))[-1]
    return signal, float.fromhex("0x0.99ac7110730abp-1022")


@pytest.mark.filterwarnings("ignore:finite-difference Vandermonde:RuntimeWarning")
@pytest.mark.parametrize(
    ("signal", "step"),
    [
        (np.random.default_rng(0).normal(size=31), 1.0),
        _large_stencil_signal_near_float64_max(),
    ],
    ids=["random", "near_float64_max"],
)
def test_large_stencil_signal_derivative_keeps_each_sample_weighted_sum(
    signal: np.ndarray, step: float
) -> None:
    """Check that a 17-point signal derivative equals one weighted dot product per sample.

    Parameters
    ----------
    signal : numpy.ndarray
        Finite signal with 31 or 49 samples.
    step : float
        Positive uniform spacing; the second case uses a subnormal step.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The interior samples are computed together, but each value must stay the dot product of
    one sample. The second case has a derivative within rounding of the float64 maximum, so
    the summation order decides between a finite result and ``ValueError``. The function
    raises only when one of the per-sample values leaves the float64 range.

    Regression: Before, an offset-by-offset interior sum of a 17-point stencil changed the
    last digits, and the second case raised ``ValueError`` at sample 22 instead of returning
    finite values.
    """
    expected = _signal_derivative_one_sample_at_a_time(signal, step, 17)
    nonfinite = np.flatnonzero(~np.isfinite(expected))
    if nonfinite.size:
        with pytest.raises(ValueError, match=f"sample {int(nonfinite[0])} is not finite"):
            signal_derivative(signal, step, n_point=17)
    else:
        assert_array_equal(signal_derivative(signal, step, n_point=17), expected)
