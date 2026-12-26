# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Behavior of the cubic interpolant used in radial basis optimization."""

import numpy as np

from designoptpy.point.methods._radial_basis import fit_radial_basis


def test_affine_tail_reproduces_a_plane_off_the_training_points() -> None:
    """An affine response needs no curvature, even between sample points."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    model = fit_radial_basis(points, 3.0 + points @ np.array([4.0, -2.0]))
    assert model is not None
    np.testing.assert_allclose(model.predict(np.array([[0.25, 0.5], [0.5, 0.0]])), [3.0, 5.0])
    np.testing.assert_allclose(model.loo_errors, 0.0, atol=1e-13)


def test_large_constant_response_has_zero_leave_one_out_error() -> None:
    """A large common offset must not introduce apparent interpolation errors."""
    points = np.linspace(0.0, 1.0, 16)[:, None]
    model = fit_radial_basis(points, np.full(len(points), 1e15))
    assert model is not None
    np.testing.assert_array_equal(model.loo_errors, 0.0)


def test_leave_one_out_errors_match_direct_refits() -> None:
    """Each signed error uses the prediction from the remaining observations."""
    points = np.array([[0.0], [0.2], [0.6], [0.8], [1.0]])
    values = np.array([1.0, 2.0, -1.0, 0.0, 4.0])
    model = fit_radial_basis(points, values)
    assert model is not None
    np.testing.assert_allclose(model.predict(points), values, atol=1e-13)
    for i, observation in enumerate(values):
        keep = np.arange(len(points)) != i
        reduced = fit_radial_basis(points[keep], values[keep])
        assert reduced is not None
        expected = observation - reduced.predict(points[[i]])[0]
        np.testing.assert_allclose(model.loo_errors[i], expected, atol=1e-13)


def test_nearly_collinear_fold_reproduces_its_affine_response() -> None:
    """A tiny inverse diagonal must not amplify roundoff into a spurious error."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 5e-8], [0.0, 1.0]])
    model = fit_radial_basis(points, points[:, 1])
    assert model is not None
    np.testing.assert_allclose(model.loo_errors, 0.0, atol=1e-13)


def test_direct_refit_preserves_the_error_on_a_large_baseline() -> None:
    """Adding a common offset must not round the omitted-row error to the response spacing."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 3 * 2.0**-24], [0.0, 1.0]])
    values = np.array([0.0, 0.0, 1.0, 5592405.5])
    for offset in (0.0, 1e15):
        model = fit_radial_basis(points, values + offset)
        assert model is not None
        np.testing.assert_allclose(model.loo_errors[-1], 1 / 6)


def test_missing_affine_direction_prevents_only_the_affected_fit() -> None:
    """Omitting the sole off-axis sample leaves its prediction unavailable."""
    points = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.3, 0.6]])
    values = np.array([0.0, 0.5, 1.0, -1.0])
    model = fit_radial_basis(points, values)
    assert model is not None
    assert np.isposinf(model.loo_errors[-1])
    assert np.isfinite(model.loo_errors[:-1]).all()
    assert fit_radial_basis(points[:-1], values[:-1]) is None
    assert fit_radial_basis(points[[0, 1, 1, 3]], values) is None
