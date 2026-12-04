# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check finite-difference coefficients, gradients, Hessians, and signal derivatives."""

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
    """Centered first-derivative weights have the correct sign and scale."""
    # Unit offsets give (f(1) - f(-1)) / 2.
    assert_allclose(finite_difference_coefficients([-1, 0, 1], 1), [-0.5, 0.0, 0.5])


@pytest.mark.parametrize(
    ("points", "threshold"),
    [(np.array([-1, 0, 1]), 1.0), (np.arange(-7, 8), 1e-12)],
    ids=["threshold-one", "wide-stencil"],
)
def test_ill_conditioned_stencil_warns(points: np.ndarray, threshold: float) -> None:
    """An ill-conditioned coefficient solve emits a warning."""
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        finite_difference_coefficients(points, 1, threshold)


def test_disabled_conditioning_threshold_is_warning_free() -> None:
    """A zero conditioning threshold disables the warning and keeps the weights."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*ill-conditioned", category=RuntimeWarning)
        coefficients = finite_difference_coefficients([-1, 0, 1], 1, 0.0)
    assert_allclose(coefficients, [-0.5, 0.0, 0.5])


def test_extreme_stencil_retains_linear_derivative_support() -> None:
    """An extreme stencil spacing still differentiates a linear function exactly."""
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        result = gradient(
            lambda rows: rows[:, :1], [[1]], relative_points=[-1e16, 0, 1e16], step_size=1
        )
    assert_allclose(result.values, [[[1]]], rtol=1e-12)


def test_gradient_keeps_a_small_far_weight_for_polynomial_exactness() -> None:
    """The gradient keeps a small far-node weight that cancels a polynomial term."""
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        result = gradient(
            lambda rows: rows[:, 0] ** 2, [[0.0]], step_size=1.0, relative_points=[0, 1, 1e8]
        )
    assert not isinstance(result, tuple)
    assert_allclose(result.evaluation_points[:, 0], [0.0, 1.0, 1e8])
    # The far weight -1.00000001e-16 cancels the term 1e16 of x**2 at the far node.
    # Without it, the slope would be 1.00000001.
    assert_allclose(result.values, [[[0.0]]], atol=1e-6)


def test_bounded_five_point_stencil_recovers_derivatives_at_the_lower_bound() -> None:
    """A bounded five-point stencil shifts inward and keeps slope and curvature."""
    relative_points = (-2, -1, 0, 1, 2)
    first = gradient(
        lambda rows: rows[:, 0] ** 2, [[0.0]], relative_points=relative_points, lower_bound=0.0
    )
    second = hessian(
        lambda rows: rows[:, 0] ** 2, [[0.0]], relative_points=relative_points, lower_bound=0.0
    )
    assert not isinstance(first, tuple)
    assert not isinstance(second, tuple)
    # At the bound x = 0, the stencil (-2, ..., 2) shifts to (0, ..., 4).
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
    """A fixed coordinate has zero derivatives and gets no off-bound probes."""
    result = differentiate(
        lambda rows: rows[:, 0] * rows[:, 1] + rows[:, 1] ** 2,
        [[1.0, 2.0]],
        lower_bound=[1.0, -np.inf],
        upper_bound=[1.0, np.inf],
    )
    assert_array_equal(result.evaluation_points[:, 0], 1.0)
    # Along y, x * y + y**2 has the slope x + 2 * y = 5 and the curvature 2.
    if differentiate is gradient:
        assert_allclose(result.values, [[[0.0, 5.0]]], atol=1e-8)
    else:
        assert_allclose(result.values, [[[[0.0, 0.0], [0.0, 2.0]]]], atol=1e-6)
        assert_allclose(result.gradient_values, [[[0.0, 5.0]]], atol=1e-6)


def test_fixed_coordinates_apply_no_stencil() -> None:
    """An all-fixed Hessian applies no stencil, even one too short for its order."""
    result = hessian(
        lambda rows: rows[:, 0] ** 2,
        [[1.0, 2.0]],
        # Two nodes cannot fit a second derivative, so the fixed coordinates must not fit one.
        relative_points=(0, 1),
        lower_bound=[1.0, 2.0],
        upper_bound=[1.0, 2.0],
    )
    assert not isinstance(result, tuple)
    assert_array_equal(result.values, np.zeros((1, 1, 2, 2)))
    assert result.evaluation_points.shape[0] == 0


def test_gradient_vector_outputs() -> None:
    """Gradient tensors keep the sample, output, and variable axes aligned."""

    def function(points: np.ndarray) -> np.ndarray:
        """Return x**2 + y and x * y, whose gradients are [2 x, 1] and [y, x]."""
        return np.column_stack((points[:, 0] ** 2 + points[:, 1], points[:, 0] * points[:, 1]))

    result = gradient(function, [[2.0, 3.0], [1.0, -2.0]], step_size=1e-5)
    assert not isinstance(result, tuple)
    # The gradients [2 x, 1] and [y, x] at (2, 3) and (1, -2).
    expected = np.array([[[4.0, 1.0], [3.0, 2.0]], [[2.0, 1.0], [-2.0, 1.0]]])
    assert_allclose(result.values, expected, rtol=1e-8, atol=1e-8)


def test_gradient_values_can_be_reused() -> None:
    """Recorded steps and function values reproduce the computed gradient."""
    result = gradient(
        lambda points: np.sum(points, axis=1), [[2.0, 3.0]], step_size=0.1, relative_points=[0, 1]
    )
    assert not isinstance(result, tuple)
    assert_allclose(result.values, [[[1.0, 1.0]]])
    # The relative step 0.1 * max(abs(x), 1) is 0.2 and 0.3 at (2, 3).
    assert_allclose(result.step_sizes, [[0.2, 0.3]])
    reused = gradient_from_function_values(
        result.function_values, True, [-1.0, 1.0], result.step_sizes
    )
    assert_allclose(reused, result.values)


def test_typical_x_sets_the_relative_step_below_its_magnitude() -> None:
    """The relative step uses typical_x when it exceeds the coordinate magnitude."""
    result = gradient(lambda rows: rows[:, 0] ** 2, [[0.0, 5.0]], step_size=1e-2, typical_x=1e-3)
    assert not isinstance(result, tuple)
    # h * max(abs(x), typical_x) is 1e-2 * 1e-3 at 0 and 1e-2 * 5 at 5.
    assert_allclose(result.step_sizes, [[1e-5, 5e-2]], rtol=1e-15)


def test_reused_nonzero_sum_weights_keep_the_constant_contribution() -> None:
    """Reused weights with a nonzero sum keep the constant contribution."""
    result = gradient_from_function_values([[2.0], [3.0]], False, [1.0, 2.0], [[1.0]])
    # The weights [1, 2] on the values [2, 3] give 1 * 2 + 2 * 3 = 8.
    assert_allclose(result, [[[8.0]]], rtol=1e-12, atol=1e-12)


def test_gradient_evaluation_adapter_preserves_empty_constraint_output() -> None:
    """A gradient evaluation adapter keeps an empty constraint output."""

    def adapter(
        function: Callable[[np.ndarray], np.ndarray], points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the objective values and an empty constraint output."""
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
    """The Hessian and gradient of a quadratic form x^T A x are 2 A and 2 A x."""
    matrix = np.array([[2.0, 0.5], [0.5, 3.0]])

    def function(points: np.ndarray) -> np.ndarray:
        """Return x^T A x for each row of points."""
        return np.einsum("ni,ij,nj->n", points, matrix, points)

    result = hessian(function, [[0.5, -0.2], [2.0, 3.0]], step_size=1e-3)
    assert not isinstance(result, tuple)
    assert_allclose(
        result.values[:, 0], np.repeat((2.0 * matrix)[None, :, :], 2, axis=0), atol=1e-8
    )
    expected_gradient = 2.0 * np.asarray([[0.5, -0.2], [2.0, 3.0]]) @ matrix
    assert_allclose(result.gradient_values[:, 0], expected_gradient, atol=1e-8)


def test_hessian_inferred_step_balances_second_derivative_rounding() -> None:
    """An inferred Hessian step uses the second-derivative weights and stays accurate."""
    result = hessian(lambda x: np.exp(x[:, 0] + 0.5 * x[:, 1]), [[1.0, 0.0]], step_size=None)
    assert not isinstance(result, tuple)
    expected = np.e * np.array([[1.0, 0.5], [0.5, 0.25]])
    # A first-derivative step, epsilon**(1/3), gives relative errors near 1e-5 here.
    assert_allclose(result.values[0, 0], expected, rtol=1e-7)


def test_hessian_returns_analytic_result_for_each_tuple_output() -> None:
    """Each output of a tuple-valued function gets its own analytic Hessian."""
    result = hessian(
        lambda rows: (np.sum(rows**2, axis=1), 3.0 * np.sum(rows**2, axis=1)), [[0.0, 0.0]]
    )
    assert isinstance(result, tuple)
    assert_allclose(result[0].values[0, 0], [[2.0, 0.0], [0.0, 2.0]], atol=1e-10)
    assert_allclose(result[1].values[0, 0], [[6.0, 0.0], [0.0, 6.0]], atol=1e-10)


def test_hessian_without_trace_keeps_derivatives_and_returns_empty_trace() -> None:
    """Disabling trace retention keeps derivatives and returns empty evaluation arrays."""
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
        # The same nodes as the unit stencil. Its weights are the unit weights times
        # 1e-16, so a filter scaled to one would drop the center weight -2e-16.
        ((-1e8, 0.0, 1e8), 1e-8, True),
        # The far weight -1e-15 cancels the x**2 term 1e10 of the far point.
        # Without it, the slope of x**2 would be about 1e-5.
        ((-1.0, 0.0, 1.0, 1e5), 1.0, True),
    ],
    ids=["unit-stencil", "scaled-stencil", "far-offset-stencil"],
)
def test_hessian_keeps_the_polynomial_exactness_of_its_stencil(
    relative_points: tuple[float, ...], step_size: float, warns: bool
) -> None:
    """Scaled and far-offset Hessian stencils keep polynomial exactness."""

    def outputs(rows: np.ndarray) -> np.ndarray:
        """Return the outputs 1, x**2, and 1 + x**2, with curvatures 0, 2, and 2."""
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
    """A large finite constant has zero axial and mixed derivatives."""

    def constant(points: np.ndarray) -> np.ndarray:
        """Return the constants 1e6 and -1e6 for every probe row."""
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
    # The seven-point weights sum to about 1e-16. Without the subtraction of the first
    # response, a constant of 1e6 gives derivatives of about 1e-10.
    assert_allclose(first.values, np.zeros((1, 2, 2)), atol=1e-12)
    assert_allclose(second.values, np.zeros((1, 2, 2, 2)), atol=1e-12)
    assert_allclose(second.gradient_values, np.zeros((1, 2, 2)), atol=1e-12)


def test_representable_scaled_stencils_differentiate_translated_functions() -> None:
    """Translated functions stay differentiable when their steps are representable."""
    # The default relative step scales with 1e20.
    first = gradient(lambda rows: rows[:, 0] - 1e20, [[1e20]])
    second = hessian(
        lambda rows: (rows[:, 0] - 1e10) ** 2,
        [[1e10]],
        # The absolute binary step 2**-10 is exactly representable at 1e10.
        step_size=2.0**-10,
        use_relative_step_size=False,
    )
    assert_allclose(first.values, [[[1.0]]], rtol=1e-8, atol=1e-8)
    assert_allclose(second.values, [[[[2.0]]]], atol=1e-10)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_unrepresentable_derivative_steps_fail_before_callback(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Unrepresentable derivative steps raise before any callback runs."""

    def unavailable(_: np.ndarray) -> Never:
        """Fail if differentiation evaluates an unrepresentable stencil."""
        pytest.fail("callback called with an unrepresentable stencil")

    with pytest.raises(ValueError, match="step_size"):
        # The absolute offset 1e-6 vanishes when added to 1e20 in float64.
        differentiate(unavailable, [[1e20]], step_size=1e-6, use_relative_step_size=False)


def test_coincident_stencil_nodes_fail_before_callback() -> None:
    """Stencil nodes that round together raise before any callback runs."""

    def unavailable(_: np.ndarray) -> Never:
        """Fail if differentiation evaluates coincident rounded stencil nodes."""
        pytest.fail("callback called with coincident stencil nodes")

    with pytest.raises(ValueError, match=r"step_size.*distinct"):
        gradient(
            unavailable,
            [[1e16]],
            step_size=1.0,
            use_relative_step_size=False,
            # At 1e16 the float64 spacing is 2, so these offsets give one node. The rounding
            # stays within the step tolerance, so only the distinct-node check catches it.
            relative_points=[1e6, 1e6 + 1],
        )


def _step_of_two_e308(points: np.ndarray) -> np.ndarray:
    """Return the finite plateaus -1e308 and 1e308, whose jump exceeds float64."""
    return np.where(points[:, 0] < 0.0, -1e308, 1e308)


def _tiny_scale_parabola(rows: np.ndarray) -> np.ndarray:
    """Return 1e-300 * (x / 1e-160)**2, with second derivative 2e20 near the origin."""
    return 1e-300 * (rows[:, 0] / 1e-160) ** 2


def test_step_with_subnormal_square_gives_the_analytic_second_derivative() -> None:
    """A step whose square is subnormal still gives the analytic second derivative."""
    # h**2 = 1e-320 is subnormal; two divisions by h keep every quotient normal.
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
    """A derivative outside the float64 range raises and names its sample."""
    with pytest.raises(ValueError, match=r"sample 0.*not finite"):
        differentiate()


@pytest.mark.parametrize("differentiator", [gradient, hessian])
def test_derivative_adapters_reject_complex_callback_outputs(
    differentiator: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Derivative adapters reject complex callback outputs and complex steps."""
    with pytest.raises(ValueError, match="function output"):
        differentiator(
            lambda rows: rows[:, :1], [[1]], evaluation_adapter=lambda _, rows: rows[:, :1] + 1j
        )
    with pytest.raises(ValueError, match="step_size"):
        differentiator(lambda rows: rows[:, :1], [[1]], step_size=np.array([1e-4 + 1j]))


def test_precomputed_derivative_rejects_complex_function_data() -> None:
    """Precomputed derivatives reject complex function values and signal steps."""
    with pytest.raises(ValueError, match="function_values"):
        gradient_from_function_values([[1 + 1j], [2 + 1j]], False, [-0.5, 0.5], [[1]])
    with pytest.raises(ValueError, match="signal_step"):
        signal_derivative([0, 1, 2], np.array(1 + 1j), n_point=3)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_empty_derivative_batch_preserves_known_axes(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """An empty derivative batch keeps the known output and variable axes."""
    result = differentiate(lambda rows: np.empty((rows.shape[0], 3)), np.empty((0, 2)))
    expected = (0, 3, 2) if differentiate is gradient else (0, 3, 2, 2)
    assert result.values.shape == expected
    assert result.function_values.shape == (0, 3)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_zero_dimensional_derivatives_preserve_known_output_schema(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """Zero-dimensional designs keep their sample and output axes."""
    result = differentiate(lambda rows: np.ones((rows.shape[0], 3)), np.empty((2, 0)))
    expected = (2, 3, 0) if differentiate is gradient else (2, 3, 0, 0)
    assert result.values.shape == expected


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_zero_output_width_preserves_derivative_dimensions(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """A zero-output function keeps the sample and derivative axes."""
    result = differentiate(lambda rows: np.empty((len(rows), 0)), [[0.0, 0.0]], step_size=1.0)
    expected = (1, 0, 2) if differentiate is gradient else (1, 0, 2, 2)
    assert result.values.shape == expected


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_empty_batch_still_validates_steps_and_trace_switch(
    differentiate: Callable[..., DerivativeResult | tuple[DerivativeResult, ...]],
) -> None:
    """An empty batch still validates the step and the trace switch."""
    with pytest.raises(ValueError, match="step_size"):
        differentiate(lambda rows: rows[:, :1], np.empty((0, 2)), step_size=-1)
    with pytest.raises(TypeError, match="retain_evaluation_trace"):
        differentiate(lambda rows: rows[:, :1], np.empty((0, 2)), retain_evaluation_trace="false")


def test_empty_derivative_reuse_validates_coefficients_and_preserves_axes() -> None:
    """Empty derivative reuse validates coefficients and steps and keeps tensor axes."""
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
    """Signal derivatives of a cubic are exact at boundary and interior samples."""
    coordinates = np.linspace(-half_width, half_width, n_samples)
    derivative = signal_derivative(coordinates**3, coordinates, 1, n_point)
    # Five- and seven-point rules differentiate x**3 exactly up to rounding.
    assert_allclose(derivative, 3.0 * coordinates**2, rtol=2e-10, atol=2e-10)


def test_large_constant_signal_has_zero_derivatives() -> None:
    """A large constant signal has zero derivatives."""
    # Without subtraction of each sample value, the weights give up to 3e-9 here.
    assert_allclose(signal_derivative(np.full(7, 1e6), derivative_order=2), np.zeros(7), atol=1e-12)


@pytest.mark.parametrize("origin", [0.0, 1e15])
def test_irregular_signal_intervals_are_rejected_after_translation(origin: float) -> None:
    """Irregular signal intervals are rejected, also after a large time translation."""
    with pytest.raises(ValueError, match="coordinate vector"):
        signal_derivative([0, 1, 3, 4, 5], origin + np.array([0, 1, 3, 4, 5]), n_point=3)


@pytest.mark.parametrize("origin", [0.0, 1e15])
def test_uniform_translated_signal_retains_the_affine_derivative(origin: float) -> None:
    """A translated uniform time vector keeps the affine signal derivative."""
    coordinates = origin + np.arange(5, dtype=np.float64)
    result = signal_derivative([2, 5, 8, 11, 14], coordinates, n_point=3)
    assert_allclose(result, [3, 3, 3, 3, 3], rtol=1e-12, atol=1e-12)


def _signal_derivative_one_sample_at_a_time(
    signal: np.ndarray, step: float, n_point: int
) -> np.ndarray:
    """Return the first signal derivative as one weighted dot product per sample."""
    half = n_point // 2
    result = np.empty_like(signal)
    # Entries that leave the float64 range become infinite or NaN.
    with np.errstate(over="ignore", invalid="ignore"):
        for index in range(signal.size):
            start = min(max(index - half, 0), signal.size - n_point)
            weights = finite_difference_coefficients(np.arange(n_point) + start - index, 1)
            result[index] = weights @ (signal[start : start + n_point] - signal[index]) / step
    return result


def _large_stencil_signal_near_float64_max() -> tuple[np.ndarray, float]:
    """Return a signal and subnormal step whose 17-point derivative nearly reaches float64 max."""
    signal = np.zeros(49)
    signal[17:32] = np.random.default_rng(0).normal(size=(6, 15))[-1]
    # The derivative at sample 22 is about -1.797e308.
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
    """A 17-point signal derivative equals one weighted dot product per sample."""
    expected = _signal_derivative_one_sample_at_a_time(signal, step, 17)
    # Near the float64 maximum, the summation order decides between finite and error.
    nonfinite = np.flatnonzero(~np.isfinite(expected))
    if nonfinite.size:
        with pytest.raises(ValueError, match=f"sample {int(nonfinite[0])} is not finite"):
            signal_derivative(signal, step, n_point=17)
    else:
        assert_array_equal(signal_derivative(signal, step, n_point=17), expected)
