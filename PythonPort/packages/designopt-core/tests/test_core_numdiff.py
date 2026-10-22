"""Check finite-difference coefficients, gradients, Hessians, and signal derivatives.

Derivative arrays use the axes sample, output, and variable. Polynomials with known derivatives
supply the expected values. Steps whose products leave the normal float64 range must raise.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.numdiff import (
    finite_difference_coefficients,
    gradient,
    gradient_from_function_values,
    hessian,
    signal_derivative,
)


def test_centered_first_derivative_coefficients() -> None:
    """Unit offsets [-1, 0, 1] give (f(1) - f(-1)) / 2, hence weights [-0.5, 0, 0.5]."""
    assert_allclose(finite_difference_coefficients([-1, 0, 1], 1), [-0.5, 0.0, 0.5])


@pytest.mark.parametrize(
    ("points", "threshold"),
    [(np.array([-1, 0, 1]), 1.0), (np.arange(-7, 8), 1e-12)],
    ids=["threshold-one", "wide-stencil"],
)
def test_ill_conditioned_stencil_warns(points: np.ndarray, threshold: float) -> None:
    """A large condition number of the coefficient solve can amplify rounding in the weights."""
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        finite_difference_coefficients(points, 1, threshold)


def test_disabled_conditioning_threshold_is_warning_free() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*ill-conditioned", category=RuntimeWarning)
        coefficients = finite_difference_coefficients([-1, 0, 1], 1, 0.0)
    assert_allclose(coefficients, [-0.5, 0.0, 0.5])


def test_extreme_stencil_retains_linear_derivative_support() -> None:
    """Small weights on the offsets +-1e16 still differentiate f(x) = x exactly."""
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        result = gradient(
            lambda rows: rows[:, :1], [[1]], relative_points=[-1e16, 0, 1e16], step_size=1
        )
    assert_allclose(result.values, [[[1]]], rtol=1e-12)


def test_gradient_vector_outputs() -> None:
    """For f1 = x**2 + y the gradient is [2x, 1]; for f2 = x*y it is [y, x].

    Substitution at (2, 3) and (1, -2) gives the two literal output-gradient blocks.
    """

    def function(points: np.ndarray) -> np.ndarray:
        return np.column_stack((points[:, 0] ** 2 + points[:, 1], points[:, 0] * points[:, 1]))

    result = gradient(function, [[2.0, 3.0], [1.0, -2.0]], step_size=1e-5)
    assert not isinstance(result, tuple)
    expected = np.array([[[4.0, 1.0], [3.0, 2.0]], [[2.0, 1.0], [-2.0, 1.0]]])
    assert_allclose(result.values, expected, rtol=1e-8, atol=1e-8)


def test_gradient_values_can_be_reused() -> None:
    """The forward difference of x + y with weights [-1, 1] / 0.1 gives the gradient [1, 1]."""
    result = gradient(
        lambda points: np.sum(points, axis=1), [[2.0, 3.0]], step_size=0.1, relative_points=[0, 1]
    )
    assert not isinstance(result, tuple)
    assert_allclose(result.values, [[[1.0, 1.0]]])
    reused = gradient_from_function_values(result.function_values, True, [-1.0, 1.0], [[0.1, 0.1]])
    assert_allclose(reused, result.values)


def test_reused_nonzero_sum_weights_keep_the_constant_contribution() -> None:
    """The weights [1, 2] on the values [2, 3] with unit step give 1 * 2 + 2 * 3 = 8."""
    result = gradient_from_function_values([[2.0], [3.0]], False, [1.0, 2.0], [[1.0]])
    assert_allclose(result, [[[8.0]]], rtol=1e-12, atol=1e-12)


def test_gradient_evaluation_adapter_preserves_empty_constraint_output() -> None:
    """The objective x**2 + y**2 has gradient [2, 4] at (1, 2)."""

    def adapter(
        function: Callable[[np.ndarray], object], points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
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
    """For symmetric A, the quadratic x^T A x has gradient 2Ax and Hessian 2A."""
    matrix = np.array([[2.0, 0.5], [0.5, 3.0]])

    def function(points: np.ndarray) -> np.ndarray:
        return np.einsum("ni,ij,nj->n", points, matrix, points)

    result = hessian(function, [[0.5, -0.2], [2.0, 3.0]], step_size=1e-3)
    assert not isinstance(result, tuple)
    assert_allclose(
        result.values[:, 0], np.repeat((2.0 * matrix)[None, :, :], 2, axis=0), atol=1e-8
    )
    expected_gradient = 2.0 * np.asarray([[0.5, -0.2], [2.0, 3.0]]) @ matrix
    assert_allclose(result.gradient_values[:, 0], expected_gradient, atol=1e-8)


def test_hessian_returns_analytic_result_for_each_tuple_channel() -> None:
    """The Hessians of x**2 + y**2 and 3 * (x**2 + y**2) are 2I and 6I."""
    result = hessian(
        lambda rows: (np.sum(rows**2, axis=1), 3.0 * np.sum(rows**2, axis=1)), [[0.0, 0.0]]
    )
    assert isinstance(result, tuple)
    assert_allclose(result[0].values[0, 0], [[2.0, 0.0], [0.0, 2.0]], atol=1e-10)
    assert_allclose(result[1].values[0, 0], [[6.0, 0.0], [0.0, 6.0]], atol=1e-10)


def test_hessian_without_trace_keeps_derivatives_and_returns_empty_trace() -> None:
    """The quadratic x1**2 + x2**2 has gradient (2, 4) at (1, 2) and Hessian 2*I.

    Trace retention only stores evaluation points and values, so it cannot change derivatives.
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
    """The channels 1, x**2, and 1 + x**2 have curvatures 0, 2, 2 and zero slope at x = 0.

    The scaled stencil (-1e8, 0, 1e8) with step 1e-8 evaluates the same points as the unit
    stencil with step 1. Its second-derivative weights are the unit weights times 1e-16, so a
    filter scaled to one would drop the center weight -2e-16 and report the curvatures 2, 2, 4.
    The far offset 1e5 has the first-derivative weight -1e-15 and a zero second weight. The
    weight is small, but it cancels the x**2 term 1e10 of the far point. Without it, the slope
    of x**2 would be about 1e-5. Both scaled stencils are ill-conditioned and warn.
    """

    def channels(rows: np.ndarray) -> np.ndarray:
        return np.column_stack((np.ones(len(rows)), rows[:, 0] ** 2, 1.0 + rows[:, 0] ** 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = hessian(channels, [[0.0]], step_size=step_size, relative_points=relative_points)
    assert any("ill-conditioned" in str(item.message) for item in caught) is warns
    assert not isinstance(result, tuple)
    assert_allclose(result.values[0, :, 0, 0], [0.0, 2.0, 2.0], atol=1e-10)
    assert result.gradient_values is not None
    assert_allclose(result.gradient_values[0, :, 0], [0.0, 0.0, 0.0], atol=1e-10)


@pytest.mark.parametrize("retain_trace", [True, False])
def test_large_finite_constant_has_zero_axial_and_mixed_derivatives(retain_trace: bool) -> None:
    """The seven-point weights sum to about 1e-16 in float64, not to zero.

    Without the subtraction of the first response, a constant of 1e6 gives derivatives of about
    1e-10, above the tolerance 1e-12.
    """

    def constant(points: np.ndarray) -> np.ndarray:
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
    """The slope of x - 1e20 is 1, and the curvature of (x - 1e10)**2 is 2."""
    first = gradient(lambda rows: rows[:, 0] - 1e20, [[1e20]], use_relative_step_size=True)
    second = hessian(lambda rows: (rows[:, 0] - 1e10) ** 2, [[1e10]], step_size=2.0**-10)
    assert_allclose(first.values, [[[1.0]]], rtol=1e-8, atol=1e-8)
    assert_allclose(second.values, [[[[2.0]]]], atol=1e-10)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_unrepresentable_derivative_steps_fail_before_callback(differentiate: Callable) -> None:
    """The offset 1e-6 vanishes when added to 1e20 in float64."""

    def unavailable(_: np.ndarray) -> object:
        pytest.fail("callback called with an unrepresentable stencil")

    with pytest.raises(ValueError, match="step_size"):
        differentiate(unavailable, [[1e20]], step_size=1e-6)


def test_large_origin_default_gradient_reports_material_step_rounding() -> None:
    with pytest.raises(ValueError, match="step_size"):
        gradient(lambda rows: rows[:, 0] - 1e10, [[1e10]])


def _forbidden(points: np.ndarray) -> np.ndarray:
    raise RuntimeError("callback reached")


def _step_of_two_e308(points: np.ndarray) -> np.ndarray:
    return np.where(points[:, 0] < 0.0, -1e308, 1e308)


@pytest.mark.parametrize(
    "differentiate",
    [
        lambda: gradient(_forbidden, [[0.0]], step_size=1e-310),
        lambda: hessian(_forbidden, [[0.0]], step_size=1e155),
        lambda: hessian(_forbidden, [[0.0]], step_size=1e-160),
        lambda: gradient_from_function_values([[0.0], [1.0]], False, [-0.5, 0.5], [[1e-310]]),
        lambda: signal_derivative(np.arange(7.0), 1e-200, 2),
    ],
    ids=["gradient", "hessian-large", "hessian-small", "reuse", "signal"],
)
def test_step_product_outside_normal_range_raises_value_error(
    differentiate: Callable[[], object],
) -> None:
    """Each step product leaves the normal float64 range [2.2e-308, 1.8e308].

    The gradient step 1e-310 is subnormal. The Hessian squares are 1e310 and 1e-320.
    The signal square 1e-400 underflows to zero.
    """
    with pytest.raises(ValueError, match=r"step.*not a normal float64 number"):
        differentiate()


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
    differentiate: Callable[[], object],
) -> None:
    """Finite responses of size 1e308 differ by 2e308, above the float64 maximum of 1.8e308."""
    with pytest.raises(ValueError, match=r"sample 0.*not finite"):
        differentiate()


@pytest.mark.parametrize("differentiator", [gradient, hessian])
def test_derivative_adapters_reject_complex_callback_outputs(differentiator: Callable) -> None:
    with pytest.raises(ValueError, match="function output"):
        differentiator(
            lambda rows: rows[:, :1], [[1]], evaluation_adapter=lambda _, rows: rows[:, :1] + 1j
        )
    with pytest.raises(ValueError, match="step_size"):
        differentiator(lambda rows: rows[:, :1], [[1]], step_size=np.array([1e-4 + 1j]))


def test_precomputed_derivative_rejects_complex_function_data() -> None:
    with pytest.raises(ValueError, match="function_values"):
        gradient_from_function_values([[1 + 1j], [2 + 1j]], False, [-0.5, 0.5], [[1]])
    with pytest.raises(ValueError, match="signal_step"):
        signal_derivative([0, 1, 2], np.array(1 + 1j), n_point=3)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_empty_derivative_batch_preserves_known_axes(differentiate: Callable) -> None:
    result = differentiate(lambda rows: np.empty((rows.shape[0], 3)), np.empty((0, 2)))
    expected = (0, 3, 2) if differentiate is gradient else (0, 3, 2, 2)
    assert result.values.shape == expected
    assert result.function_values.shape == (0, 3)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_zero_dimensional_derivatives_preserve_known_output_schema(differentiate: Callable) -> None:
    result = differentiate(lambda rows: np.ones((rows.shape[0], 3)), np.empty((2, 0)))
    expected = (2, 3, 0) if differentiate is gradient else (2, 3, 0, 0)
    assert result.values.shape == expected


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_zero_output_width_preserves_derivative_dimensions(differentiate: Callable) -> None:
    result = differentiate(lambda rows: np.empty((len(rows), 0)), [[0.0, 0.0]], step_size=1.0)
    expected = (1, 0, 2) if differentiate is gradient else (1, 0, 2, 2)
    assert result.values.shape == expected


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_empty_batch_still_validates_steps_and_trace_switch(differentiate: Callable) -> None:
    with pytest.raises(ValueError, match="step_size"):
        differentiate(lambda rows: rows[:, :1], np.empty((0, 2)), step_size=-1)
    with pytest.raises(TypeError, match="retain_evaluation_trace"):
        differentiate(lambda rows: rows[:, :1], np.empty((0, 2)), retain_evaluation_trace="false")


def test_empty_derivative_reuse_validates_coefficients_and_preserves_axes() -> None:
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
    """Five- and seven-point local polynomial rules differentiate x**3 exactly up to rounding.

    The derivative 3 * x**2 holds at interior and boundary samples.
    """
    coordinates = np.linspace(-half_width, half_width, n_samples)
    derivative = signal_derivative(coordinates**3, coordinates, 1, n_point)
    assert_allclose(derivative, 3.0 * coordinates**2, rtol=2e-10, atol=2e-10)


def test_large_constant_signal_has_zero_derivatives() -> None:
    """Without the subtraction of the first value, seven-point second-derivative weights give up
    to about 3e-9 for a constant of 1e6, above the tolerance 1e-12.
    """
    assert_allclose(signal_derivative(np.full(7, 1e6), derivative_order=2), np.zeros(7), atol=1e-12)


@pytest.mark.parametrize("origin", [0.0, 1e15])
def test_irregular_signal_intervals_are_rejected_after_translation(origin: float) -> None:
    with pytest.raises(ValueError, match="coordinate vector"):
        signal_derivative([0, 1, 3, 4, 5], origin + np.array([0, 1, 3, 4, 5]), n_point=3)


@pytest.mark.parametrize("origin", [0.0, 1e15])
def test_uniform_translated_signal_retains_the_affine_derivative(origin: float) -> None:
    """The values 2, 5, 8, 11, 14 at unit spacing have the slope 3."""
    coordinates = origin + np.arange(5, dtype=np.float64)
    result = signal_derivative([2, 5, 8, 11, 14], coordinates, n_point=3)
    assert_allclose(result, [3, 3, 3, 3, 3], rtol=1e-12, atol=1e-12)
