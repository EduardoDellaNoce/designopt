# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check symmetric pivots, inertia and trust-region shift calculations."""

import numpy as np
import pytest

from designoptpy.point.factorization import bunch_kaufman, trust_region_secular_equation


def test_symmetric_factorization_reconstructs_and_counts_eigenvalue_signs() -> None:
    """Keep earlier multipliers aligned when later pivots exchange rows."""
    rng = np.random.default_rng(1284)
    for n in (1, 4, 9, 17):
        samples = rng.normal(size=(n, n))
        matrix = samples + samples.T
        factors = bunch_kaufman(matrix)
        p = factors.permutation
        lower = factors.lower
        np.testing.assert_allclose(
            lower @ factors.block_diagonal @ lower.T,
            matrix[np.ix_(p, p)],
            atol=2e-14,
            rtol=2e-14,
        )
        eigenvalues = np.linalg.eigvalsh(matrix)
        assert factors.inertia == (
            int(np.count_nonzero(eigenvalues > 0)),
            int(np.count_nonzero(eigenvalues < 0)),
            0,
        )
        rhs = rng.normal(size=(n, 2))
        np.testing.assert_allclose(matrix @ factors.solve(rhs), rhs, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("scale", [1e-310, 1e-200, 1e200])
def test_two_by_two_pivot_works_when_squaring_its_entries_would_fail(scale: float) -> None:
    """Keep both signs when a determinant would overflow or underflow."""
    matrix = scale * np.array([[0, 0, 2], [0, -1, 1], [2, 1, 0]])
    factors = bunch_kaufman(matrix)
    assert factors.inertia == (1, 2, 0)
    expected = np.array([3.0, -4.0, 1.0])
    np.testing.assert_allclose(factors.solve(matrix @ expected), expected)


def test_subnormal_pivots_and_solutions_keep_their_signs() -> None:
    """Keep representable subnormals and reject a nonzero quotient rounded to zero."""
    factors = bunch_kaufman([[1e308]])
    assert factors.solve([1.0])[0] == 1e-308
    with pytest.raises(FloatingPointError):
        factors.solve([1e-100])
    assert bunch_kaufman([[1e308, 0.9], [0.9, 0.0]]).inertia == (1, 1, 0)
    with pytest.raises(FloatingPointError):
        bunch_kaufman([[1e308, 1e-10], [1e-10, 0.0]])


def test_backward_solve_keeps_a_rounded_nonzero_subnormal_product() -> None:
    """A representable backward update must not trigger the lost-product guard."""
    matrix = np.array([[1e308, 5e307], [5e307, 1e308]])
    solution = bunch_kaufman(matrix).solve([1.0, 0.0])
    np.testing.assert_allclose(solution * 1e308, [4 / 3, -2 / 3], rtol=2e-15)


def test_two_by_two_pivot_scales_each_right_hand_side() -> None:
    """Keep finite solutions when dividing a right-hand side by the pivot would overflow."""
    factors = bunch_kaufman([[0.3, 0.5], [0.5, -0.3]])
    rhs = np.diag([1e308, 1e-308])
    expected = np.array([[0.3, 0.5], [0.5, -0.3]]) / 0.34
    np.testing.assert_allclose(factors.solve(rhs) / rhs.diagonal(), expected, rtol=1e-14)


def test_two_by_two_solve_preserves_both_scales_in_one_column() -> None:
    """A large component must not erase the other component during scaling."""
    rhs = [1e308, 1e-308]
    exchange = bunch_kaufman([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_array_equal(exchange.solve(rhs), rhs[::-1])
    factors = bunch_kaufman([[0.3, 0.5], [0.5, -0.3]])
    np.testing.assert_allclose(factors.solve(rhs) / 1e308, np.array([0.3, 0.5]) / 0.34)


def test_forward_solve_overflow_stops_before_the_pivot_solve() -> None:
    """A nonfinite intermediate must produce the documented arithmetic error."""
    factors = bunch_kaufman(np.array([[1, 0.5, 0], [0.5, 0.25, 1], [0, 1, 0]]))
    with pytest.raises(FloatingPointError):
        factors.solve([-1.6e308, 1.6e308, 0])


def test_forward_solve_keeps_a_product_amplified_by_the_next_pivot() -> None:
    """A forward product below float64 range can still control a representable solution."""
    factors = bunch_kaufman([[1e100, 1e-100], [1e-100, 0.0]])
    solution = factors.solve([1e-200, 0.0])
    assert abs(solution[0]) < 1e-314
    assert solution[1] == pytest.approx(1e-100, rel=1e-14, abs=0)


@pytest.mark.parametrize("scale", [np.finfo(float).tiny, 16 * np.finfo(float).smallest_subnormal])
@pytest.mark.parametrize("first", [3, 65])
def test_forward_solve_retains_the_remainder_of_a_rounded_product(scale: float, first: int) -> None:
    """A rounded subnormal product can erase or change the second solution."""
    unit = np.finfo(float).smallest_subnormal
    matrix = scale * np.array([[1.0, 0.25], [0.25, 1.0]])
    solution = bunch_kaufman(matrix).solve([first * unit, unit])
    expected = (unit / scale) * np.array([(16 * first - 4) / 15, (16 - 4 * first) / 15])
    np.testing.assert_allclose(solution, expected, rtol=1e-14, atol=0)


def test_forward_solve_ignores_rounding_that_cannot_change_an_ordinary_component() -> None:
    """A negligible subnormal product must not prevent a mixed-scale solve."""
    unit = np.finfo(float).smallest_subnormal
    factors = bunch_kaufman([[1.0, 0.25], [0.25, 1.0]])
    np.testing.assert_allclose(factors.solve([3 * unit, 1.0]), [-4 / 15, 16 / 15], rtol=1e-14)


def test_ordinary_component_leaves_room_to_scale_a_subnormal_remainder() -> None:
    """An independent ordinary component must not block a needed upward scale."""
    unit = np.finfo(float).smallest_subnormal
    factors = bunch_kaufman([[1.0, 0.25, 0.0], [0.25, 1.0, 0.0], [0.0, 0.0, 1.0]])
    solution = factors.solve([65 * unit, unit, 1.0])
    np.testing.assert_array_equal(solution, [69 * unit, -16 * unit, 1.0])


def test_forward_solve_uses_the_full_scale_for_a_subnormal_multiplier() -> None:
    """A fixed scale limit can lose the only contribution to the second solution."""
    factors = bunch_kaufman([[2.0**1023, 2.0**-20], [2.0**-20, 0.0]])
    unit = np.finfo(float).smallest_subnormal
    np.testing.assert_array_equal(factors.solve([3 * unit, 0.0]), [0, 3 * 2.0**-1054])


def test_zero_pivot_preserves_inertia_but_prevents_a_unique_solve() -> None:
    """Distinguish a zero after elimination from a small nonzero eigenvalue."""
    factors = bunch_kaufman(np.array([[1, 1, 0], [1, 1, 0], [0, 0, -1e-200]]))
    assert factors.inertia == (1, 1, 1)
    with pytest.raises(np.linalg.LinAlgError, match="zero pivot"):
        factors.solve([1, 1, 0])


def test_invalid_or_overflowing_matrix_cannot_report_inertia() -> None:
    """Reject ambiguous symmetry and unavailable elimination results."""
    with pytest.raises(ValueError, match="symmetric"):
        bunch_kaufman([[1, 0], [1, 1]])
    with pytest.raises(ValueError, match="finite"):
        bunch_kaufman([[np.inf]])
    with pytest.raises(FloatingPointError):
        bunch_kaufman([[1e308, 1e308], [1e308, -1e308]])


def test_secular_derivative_matches_perturbing_the_shift() -> None:
    """The lower Cholesky solve must use the correct orientation and norm power."""
    hessian = np.array([[2.0, -1.0], [-1.0, -1.0]])
    gradient = np.array([1.0, 2.0])
    radius = 0.75
    shift = 3.0
    shifted = hessian + shift * np.eye(2)
    step = np.linalg.solve(shifted, -gradient)
    residual, derivative = trust_region_secular_equation(step, np.linalg.cholesky(shifted), radius)

    def reciprocal_length(value: float) -> float:
        """Recompute the step at a nearby shift."""
        return 1.0 / float(np.linalg.norm(np.linalg.solve(hessian + value * np.eye(2), -gradient)))

    assert residual == pytest.approx(reciprocal_length(shift) - 1 / radius)
    h = 1e-5
    difference = (reciprocal_length(shift + h) - reciprocal_length(shift - h)) / (2 * h)
    assert derivative == pytest.approx(difference, rel=1e-9)


def test_secular_equation_needs_a_nonzero_step_and_positive_definite_system() -> None:
    """Keep a singular endpoint out of a regular Newton update."""
    with pytest.raises(ValueError, match="step"):
        trust_region_secular_equation([0], [[1]], 1.0)
    with pytest.raises(ValueError, match="lower_cholesky"):
        trust_region_secular_equation([1], [[0]], 1.0)
    with pytest.raises(ValueError, match="radius"):
        trust_region_secular_equation([1], [[1]], np.inf)


def test_unrepresentable_residual_cannot_report_an_exact_boundary_step() -> None:
    """Distinguish a tiny positive secular residual from a root."""
    with pytest.raises(FloatingPointError, match="residual"):
        trust_region_secular_equation([1e308], [[1]], float(np.nextafter(1e308, np.inf)))


def test_subnormal_radius_can_have_a_finite_secular_derivative() -> None:
    """Avoid overflowing the intermediate reciprocal of a tiny step length."""
    value, derivative = trust_region_secular_equation([1e-310], [[10.0]], 1e-310)
    assert value == 0
    assert derivative == pytest.approx(1e308, rel=1e-14)


def test_secular_derivative_keeps_a_small_step_amplified_by_the_factor() -> None:
    """Normalization must not erase the dominant component of the triangular solve."""
    step = [1e100, 1e-250]
    value, derivative = trust_region_secular_equation(step, np.diag([1e100, 1e-300]), 1e100)
    assert value == 0
    assert derivative == pytest.approx(1e-200, rel=1e-14, abs=0)
