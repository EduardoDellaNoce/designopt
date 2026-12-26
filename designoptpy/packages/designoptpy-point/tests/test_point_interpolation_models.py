# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check interpolation, curvature updates and geometry for model-based search."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods._interpolation_models import _InterpolationSet


def _samples() -> FloatArray:
    """Return a simplex, two opposite axial points and one mixed point, in that order."""
    return np.array([[0.0, 0.0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1]])


def test_simplex_models_share_the_same_geometry() -> None:
    """The same simplex must fit distinct affine objectives and constraints."""
    samples = _samples()[:3]
    models = _InterpolationSet(samples, samples[1])
    for gradient in (np.array([2.0, -1.0]), np.array([-0.5, 3.0])):
        model = models.fit(1e12 + samples @ gradient)
        assert_allclose(model.gradient, gradient)
        assert_allclose(model.hessian, np.zeros((2, 2)))
        assert model.change(np.array([2.0, 3.0])) == 2 * gradient[0] + 3 * gradient[1]


def test_full_quadratic_survives_replacements_and_origin_shifts() -> None:
    """Updating cardinal polynomials must preserve mixed terms and physical derivative units."""
    origin = np.array([1e8, -1e8])
    samples = origin + _samples() / 4
    models = _InterpolationSet(samples, origin)
    hessian = np.array([[3.0, -2.0], [-2.0, -4.0]])
    gradient = np.array([1.0, 2.0])
    for i in range(15):
        index = i % len(samples)
        new_point = samples[index] + np.array([(i + 1) % 4, i % 5]) / 64
        models = models.replace(index, new_point, new_point)
        steps = models.points - origin
        values = 2.0 + steps @ gradient + 0.5 * np.sum(steps * (steps @ hessian), axis=1)
        model = models.fit(values).shifted(origin)
        assert_allclose(model.constant, 2.0, atol=1e-13)
        assert_allclose(model.gradient, gradient, atol=1e-12, rtol=0)
        assert_allclose(model.hessian, hessian, atol=1e-12, rtol=0)


def test_partial_quadratic_minimizes_the_hessian_change() -> None:
    """A mixed term counts twice in the squared Frobenius norm."""
    samples = _samples()[:4]
    samples[3] = [2.0, 1.0]
    values = np.array([0.0, 2.0, 1.0, 19.0])
    previous = np.array([[2.0, 3.0], [3.0, 4.0]])
    models = _InterpolationSet(samples, samples[0]).shifted(samples[1])
    model = models.fit(values, previous)
    assert_allclose([model.value(row) for row in samples], values, atol=1e-13)
    # Eliminating the affine coefficients leaves dH_11 + 2 dH_12 = 6.
    # The shortest symmetric correction is parallel to [[1, 1], [1, 0]].
    assert_allclose(model.hessian, [[4.0, 5.0], [5.0, 4.0]], atol=1e-13)


@pytest.mark.parametrize("count", [3, 4, 5, 6])
def test_lagrange_polynomials_interpolate_unit_data(count: int) -> None:
    """The individual and simultaneous cardinal evaluations must agree at the nodes."""
    samples = _samples()[:count]
    models = _InterpolationSet(samples, samples[2])
    for i, sample in enumerate(samples):
        cardinal = models.lagrange(i)
        assert_allclose([cardinal.value(row) for row in samples], np.eye(count)[i], atol=1e-13)
        assert_allclose(models.lagrange_values(sample), np.eye(count)[i], atol=1e-13)


def test_replacement_denominators_measure_the_change_in_determinant() -> None:
    """A candidate can supply curvature information even where a cardinal vanishes."""

    def determinant(points: FloatArray) -> float:
        """Calculate the determinant of Powell's symmetric interpolation equations."""
        affine = np.column_stack((np.ones(len(points)), points))
        kernel = 0.5 * (points @ points.T) ** 2
        return float(np.linalg.det(np.block([[kernel, affine], [affine.T, np.zeros((3, 3))]])))

    samples = _samples()[:5]
    models = _InterpolationSet(samples, samples[1])
    point = np.array([1.0, 1.0])
    for i, denominator in enumerate(models.denominators(point)):
        replaced = samples.copy()
        replaced[i] = point
        assert denominator == pytest.approx(determinant(replaced) / determinant(samples))


@pytest.mark.parametrize("count", [3, 5, 6])
def test_geometry_step_improves_a_crowded_sample(count: int) -> None:
    """Replacing a near duplicate must reduce its maximum cardinal magnitude over the ball."""
    samples = _samples()[:count]
    samples[1] *= 0.01
    models = _InterpolationSet(samples, samples[0])
    point = models.geometry_point(1, 1.0)
    assert np.linalg.norm(point) <= 1.0 + 1e-14
    before = models.poisedness(1.0, 1)
    assert abs(models.lagrange(1).value(point)) == pytest.approx(before)
    assert before > 50
    improved = models.replace(1, point)
    assert improved.poisedness(1.0, 1) == pytest.approx(1.0)
    assert improved.poisedness(1.0) < models.poisedness(1.0)


def test_rank_loss_is_reported_instead_of_silently_fitting_inconsistent_values() -> None:
    """Both affine and quadratic dependencies must prevent interpolation."""
    samples = _samples()
    with pytest.raises(FloatingPointError):
        _InterpolationSet(samples[[0, 1, 3]], samples[0])
    for count in (4, 5, 6):
        models = _InterpolationSet(samples[:count], samples[0])
        with pytest.raises(FloatingPointError):
            models.replace(1, samples[0])


@pytest.mark.parametrize("scale", [1e-100, 1e100])
def test_isotropic_scaling_preserves_the_model(scale: float) -> None:
    """A change of units must not cause spurious rank loss or corrupt the curvature."""
    samples = _samples()[:5] * scale
    models = _InterpolationSet(samples, samples[0])
    model = models.fit(np.array([2.0, 4.0, -1.0, 1.0, 3.0]))
    assert_allclose(model.gradient * scale, [1.5, -2.0], atol=1e-13)
    assert_allclose(model.hessian * scale**2, [[1.0, 0.0], [0.0, -2.0]], atol=1e-13)
    assert models.poisedness(scale, 1) == pytest.approx(1.0)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_unrepresentable_physical_curvature_is_reported(scale: float) -> None:
    """Overflow or underflow must not silently change a quadratic into an invalid model."""
    samples = np.array([[-scale], [0.0], [scale]])
    models = _InterpolationSet(samples, samples[1])
    with pytest.raises(FloatingPointError):
        models.fit(np.array([1.0, 0.0, 1.0]))


def test_large_previous_curvature_cannot_erase_the_observations() -> None:
    """Reject cancellation when the restored model misses its interpolation points."""
    samples = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    models = _InterpolationSet(samples, samples[0])
    with pytest.raises(FloatingPointError, match="interpolation accuracy"):
        models.fit(np.array([0.0, 1.0, 0.0, 1.0]), np.diag([1e18, 0.0]))


def test_geometry_step_stays_inside_the_ball_after_rounding() -> None:
    """The ball solver's tolerance must not enlarge the geometry radius."""
    samples = np.array([[0.0], [1.0], [2.0]])
    models = _InterpolationSet(samples, samples[0])
    point = models.geometry_point(0, 0.1)
    assert abs(point[0]) <= 0.1
    assert point[0] == pytest.approx(-0.1)


def test_geometry_step_smaller_than_coordinate_spacing_is_reported() -> None:
    """Rounding an absolute coordinate must not move the replacement outside the ball."""
    origin = np.array([1e8])
    models = _InterpolationSet(origin + np.array([[0.0], [1.0]]), origin)
    with pytest.raises(FloatingPointError, match="geometry step"):
        models.geometry_point(1, 1e-8)
