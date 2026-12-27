# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check scalar enclosures, Hessian evidence and finite-difference sampling."""

import math
import operator
import sys
from fractions import Fraction

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.intervals import (
    Interval,
    estimate_hessian_bounds,
    hessian_eigenvalue_bounds,
)


def test_interval_arithmetic_encloses_exact_corner_values() -> None:
    """Keep the exact result even when a rounded endpoint moves inward."""
    x, y = Interval(-1.3, 0.1), Interval(-3.7, -0.3)
    for operation in (operator.add, operator.sub, operator.mul, operator.truediv):
        result = operation(x, y)
        assert result.bound_rigorous
        for a in (x.lower, x.upper):
            for b in (y.lower, y.upper):
                exact = operation(Fraction(a), Fraction(b))
                assert result.lower <= exact <= result.upper


def test_subnormal_results_and_overflow_have_distinct_evidence() -> None:
    """Enclose a product below binary64 range and discard an overflowing enclosure."""
    tiny = math.ulp(0.0)
    for result in (tiny * Interval(0.5, 0.5), Interval(tiny, tiny) / 2):
        assert result.bound_rigorous and result.lower <= Fraction(tiny) / 2 <= result.upper
    huge = Interval(1.0, sys.float_info.max)
    for failed in (huge * 2, huge + huge, 1 / Interval(tiny, tiny), huge.exp()):
        assert (failed.lower, failed.upper) == (-math.inf, math.inf)
        assert not failed.bound_rigorous


def test_scalar_validation_prevents_an_unsound_singleton() -> None:
    """Reject lost integer precision and malformed endpoints before a certificate."""
    with pytest.raises(ValueError, match="representable"):
        Interval(0, 1) + (2**53 + 1)
    with pytest.raises(ValueError):
        Interval(0, math.nan)
    with pytest.raises(ValueError, match="lower"):
        Interval(1, 0)
    with pytest.raises(TypeError, match="bound_rigorous"):
        Interval(0, 1, bound_rigorous=np.bool_(True))  # type: ignore[arg-type]


def test_powers_and_elementary_estimates_propagate_their_guarantees() -> None:
    """Use integer powers for checked curvature and keep library estimates unverified."""
    x = Interval(-2, 1)
    even = x**6
    assert even.lower == 0 and even.upper >= 64 and even.bound_rigorous
    assert (x**3).lower <= -8 and (x**3).upper >= 1
    y = Interval(1, 2)
    assert (y**-2).lower <= 0.25 and (y**-2).bound_rigorous
    for estimate in (y**0.5, y.exp(), y.log(), y.sin(), y.cos(), x.tan()):
        assert not (1 - 2 * estimate).bound_rigorous
        assert not (estimate**0).bound_rigorous
    assert Interval(0, math.tau).sin().lower == -1
    assert Interval(-0.2, 0.2).cos().upper == 1
    assert Interval(0.0, 0.25).tan().upper == pytest.approx(math.tan(0.25))
    for undefined in (1 / x, x.log(), x**-1, x**0.5, y.tan()):
        assert not undefined.bound_rigorous and undefined.upper == math.inf


def test_gershgorin_limits_include_symmetric_extremes() -> None:
    """Bound eigenvalues of equal-diagonal Hessians even when a radius rounds away."""
    diagonal = Interval(1.0, 1.0)
    radius = Interval(-1e-18, 1e-18)
    bounds = hessian_eigenvalue_bounds([[diagonal, radius], [radius, diagonal]])
    assert bounds.bound_rigorous
    assert bounds.lower <= 1 - Fraction(1e-18) and bounds.upper >= 1 + Fraction(1e-18)
    estimate = Interval(0, 2, bound_rigorous=False)
    limits = hessian_eigenvalue_bounds([[diagonal, estimate], [diagonal, diagonal]])
    assert not limits.bound_rigorous
    assert limits.lower == pytest.approx(0.0) and limits.upper == pytest.approx(2.0)
    huge = Interval(1e308, 1e308)
    lost = hessian_eigenvalue_bounds([[huge, huge], [huge, huge]])
    assert not lost.bound_rigorous and lost.lower == -math.inf and lost.upper == math.inf


def test_hessian_checks_shape_and_symmetry() -> None:
    """Reject missing curvature directions and incompatible mixed partial derivatives."""
    a, b = Interval(0, 1), Interval(2, 3)
    with pytest.raises(ValueError, match="dimension"):
        hessian_eigenvalue_bounds([[a]], dimension=2)
    with pytest.raises(ValueError, match="overlap"):
        hessian_eigenvalue_bounds([[a, a], [b, a]])


def test_estimated_bounds_share_rows_and_never_certify() -> None:
    """Charge one bounded Hessian batch, including fixed coordinates and failed outputs."""
    batches: list[FloatArray] = []

    def values(points: FloatArray) -> FloatArray:
        batches.append(points)
        x, y, z = points.T
        return np.column_stack((x**2 + 3 * x * y + y**2, z, np.full_like(x, np.nan)))

    bounds, fixed, failed = estimate_hessian_bounds(values, [-1, -2, 5], [1, 2, 5])
    assert len(batches) == 1 and batches[0].shape == (9, 3)
    assert np.all(batches[0] >= [-1, -2, 5]) and np.all(batches[0] <= [1, 2, 5])
    assert not (bounds.bound_rigorous or fixed.bound_rigorous or failed.bound_rigorous)
    assert bounds.lower == pytest.approx(-1) and bounds.upper == pytest.approx(5)
    assert fixed.lower == fixed.upper == 0
    assert failed.lower == -math.inf and failed.upper == math.inf


def test_estimation_respects_evaluation_denials_and_degenerate_boxes() -> None:
    """Propagate a denied batch and avoid invented samples outside a tiny box."""

    def denied(points: FloatArray) -> FloatArray:
        raise ValueError(f"Denied {len(points)} rows")

    with pytest.raises(ValueError, match="Denied 3 rows"):
        estimate_hessian_bounds(denied, [-1], [1])
    with pytest.raises(ValueError, match="step_size"):
        estimate_hessian_bounds(denied, [1.0], [math.nextafter(1.0, 2.0)])
    (fixed,) = estimate_hessian_bounds(lambda p: p[:, 0], [1], [1])
    assert not fixed.bound_rigorous and fixed.lower == fixed.upper == 0
