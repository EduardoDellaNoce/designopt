"""Check continuous profiles, material boundaries, conditioning, and display range.

Analytic bar stiffness and manual cubic values provide independent numerical references.
Controlled empty batches verify material definitions before expansion.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.testing import assert_allclose

from designopt.truss import (
    TrussApplicationDefinition,
    TrussModel,
    analyze_truss,
    evaluate_truss_bar_properties_dependent_material,
    evaluate_truss_bar_properties_fixed_material,
    two_bar_continuous_area_stiffness,
    two_bar_continuous_stiffness,
)
from designopt.truss.models import _positive_profile_values
from designopt.truss.plotting import plot_truss_deformation


def _two_independent_bars() -> TrussApplicationDefinition:
    """Return two unit bars, each with one free axial coordinate and zero applied load."""
    return TrussApplicationDefinition(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]],
        [[True, True], [False, True], [True, True], [False, True]],
        np.zeros((4, 2)),
        [[0, 1], [2, 3]],
    )


@pytest.mark.parametrize("small,large", [(1e-200, 1e200), (1e-308, 1e308)])
@pytest.mark.parametrize("fixed_moduli", [False, True])
def test_endpoint_compliance_preserves_extreme_positive_profiles(
    small: float,
    large: float,
    fixed_moduli: bool,
) -> None:
    """Verify two-point integration retains the small area and returns four times its value.

    Each unit bar has trapezoidal compliance approximately 1/(2*small).
    Two identical parallel bars therefore have stiffness approximately 4*small.
    """
    if fixed_moduli:
        stiffness = two_bar_continuous_area_stiffness(
            [[small, large, small, large]],
            lengths=(1.0, 1.0),
            young_moduli=(1.0, 1.0),
            interpolation_points=2,
        )
    else:
        stiffness = two_bar_continuous_stiffness(
            [[1.0, 1.0, small, large, 1.0, 1.0, small, large]],
            lengths=(1.0, 1.0),
            interpolation_points=2,
        )
    assert_allclose(stiffness, [4.0 * small], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("fixed_moduli", [False, True])
def test_linear_taper_converges_to_analytic_parallel_stiffness(fixed_moduli: bool) -> None:
    """Verify unit bars with A(x)=1+x converge to the analytic result 2/log(2).

    Integrating 1/(1+x) from zero to one gives log(2) compliance per bar.
    The literal reference below is 2/log(2), independent of interpolation and quadrature.
    """
    results = []
    for count in (41, 401):
        if fixed_moduli:
            value = two_bar_continuous_area_stiffness(
                [[1.0, 2.0, 1.0, 2.0]],
                lengths=(1.0, 1.0),
                young_moduli=(1.0, 1.0),
                interpolation_points=count,
            )
        else:
            value = two_bar_continuous_stiffness(
                [[1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0]],
                lengths=(1.0, 1.0),
                interpolation_points=count,
            )
        results.append(float(value[0]))
    reference = 2.8853900817779268
    assert_allclose(results[1], reference, rtol=2e-6, atol=0.0)
    assert abs(results[1] - reference) < 0.1 * abs(results[0] - reference)


def test_positive_cubic_profile_matches_manual_nonlinear_values() -> None:
    """Verify the cubic interpolator uses harmonic-mean and one-sided endpoint slopes.

    The interval slopes for values [1,2,4] are 1 and 2 on an index coordinate.
    PCHIP nodal slopes are 1/2, 4/3, and 5/2. Their Hermite midpoints give these literals.
    """
    values = _positive_profile_values(np.array([1.0, 2.0, 4.0]), np.linspace(0.0, 1.0, 5))
    assert_allclose(
        values, [1.0, 1.3958333333333333, 2.0, 2.8541666666666665, 4.0], rtol=1e-12, atol=0.0
    )


def test_local_cubic_interpolation_preserves_small_neighboring_values() -> None:
    """Verify the small first interval remains resolved beside a huge final control value.

    Its left slope is zero and right slope approaches twice its secant.
    The midpoint is therefore 1.25e-200.
    """
    values = _positive_profile_values(
        np.array([1e-200, 2e-200, 1e200]),
        np.array([0.0, 0.25, 0.5, 1.0]),
    )
    assert_allclose(values, [1e-200, 1.25e-200, 2e-200, 1e200], rtol=1e-12, atol=0.0)


def test_positive_cubic_profile_preserves_exact_internal_control_values() -> None:
    """Verify every exact control point retains its prescribed value across extreme local scales.

    A cubic interpolant passes through its control points. Multiplying their coordinates
    by the interval count must not move small extrema into neighboring segments.
    """
    controls = np.tile([1e-200, 1e200], 50)
    values = _positive_profile_values(controls, np.linspace(0.0, 1.0, 100))
    assert_allclose(values[::2], 1e-200, rtol=1e-12, atol=0.0)
    assert_allclose(values[1::2], 1e200, rtol=1e-12, atol=0.0)


def test_positive_cubic_profile_does_not_snap_nearby_coordinates_to_extrema() -> None:
    """Verify adjacent floating-point coordinates remain on the cubic rather than its control knot.

    The extreme scale makes even one-coordinate-unit offsets from this minimum observable.
    Both cubic segments rise above the minimum, although their nodal slope is zero.
    The endpoint-zero-slope cubic is y_min + (y_max-y_min)*(3*s**2-2*s**3), where s
    is distance from the minimum divided by interval width. Exact input ratios give these literals.
    """
    controls = np.tile([1e-200, 1e200], 50)
    knot = np.linspace(0.0, 1.0, 100)[2]
    nearby = np.array([np.nextafter(knot, 0.0), np.nextafter(knot, 1.0)])
    values = _positive_profile_values(controls, nearby)
    assert_allclose(values, [3.539257384676117e169, 3.539257384676118e169], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("fixed_moduli", [False, True])
def test_control_aligned_compliance_retains_all_small_extrema(fixed_moduli: bool) -> None:
    """Verify 100-point trapezoidal compliance gives parallel stiffness 4e-200.

    Two unit bars alternate 50 small and 50 large area values. Endpoint-adjusted
    quadrature weights give each group half the unit length. Each bar's compliance
    is therefore approximately 0.5e200, and its stiffness is approximately 2e-200.
    """
    areas = np.tile([1e-200, 1e200], 50)
    if fixed_moduli:
        stiffness = two_bar_continuous_area_stiffness(
            np.concatenate((areas, areas))[None, :],
            lengths=(1.0, 1.0),
            young_moduli=(1.0, 1.0),
            interpolation_points=100,
        )
    else:
        modulus = np.ones(100)
        stiffness = two_bar_continuous_stiffness(
            np.concatenate((modulus, areas, modulus, areas))[None, :],
            lengths=(1.0, 1.0),
            interpolation_points=100,
        )
    assert_allclose(stiffness, [4e-200], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("rows", [0, 1])
@pytest.mark.parametrize("name", ["density", "yield_strength"])
@pytest.mark.parametrize("invalid", [-1.0, 0.0, np.nan, np.inf])
@pytest.mark.parametrize("per_element", [False, True])
def test_fixed_material_definition_is_validated_before_empty_expansion(
    rows: int,
    name: str,
    invalid: float,
    per_element: bool,
) -> None:
    """Verify an invalid supplied scalar or element vector fails for empty and populated batches."""
    properties = {"density": 1.0, "yield_strength": 20.0}
    properties[name] = [1.0, invalid] if per_element else invalid
    with pytest.raises(ValueError, match=name):
        evaluate_truss_bar_properties_fixed_material(
            np.tile([1.0, 0.1, 10.0, 1.0, 0.1, 10.0], (rows, 1)),
            _two_independent_bars(),
            **properties,
        )


def test_shaped_empty_material_matrices_retain_empty_response_widths() -> None:
    """Verify genuinely empty sample-by-element properties remain valid for an empty batch."""
    result = evaluate_truss_bar_properties_fixed_material(
        np.empty((0, 6)),
        _two_independent_bars(),
        density=np.empty((0, 2)),
        yield_strength=np.empty((0, 2)),
    )
    assert result.performance.shape == (0, 6)
    assert result.physical_feasibility.shape == (0, 2)


@pytest.mark.parametrize("name", ["density", "yield_strength"])
def test_empty_dependent_material_evaluation_rejects_invalid_scalar(name: str) -> None:
    """Verify material estimators cannot hide an invalid scalar by returning it for zero rows."""
    with pytest.raises(ValueError, match=name):
        evaluate_truss_bar_properties_dependent_material(
            np.empty((0, 6)),
            _two_independent_bars(),
            density_estimator=lambda modulus: -1.0 if name == "density" else 1.0,
            yield_strength_estimator=lambda modulus: -1.0 if name == "yield_strength" else 20.0,
        )


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e-310])
def test_scalar_condition_number_remains_one_for_subnormal_stiffness(scale: float) -> None:
    """Verify one supported axial coordinate has condition one at every stiffness scale."""
    model = TrussModel(
        [[0.0, 0.0], [1.0, 0.0]],
        [[0, 1]],
        1.0,
        scale,
        [[0.0, 0.0], [scale * 0.001, 0.0]],
        [[True, True], [False, True]],
    )
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        result = analyze_truss(model)
    assert not any("conditioning" in str(warning.message) for warning in observed)
    assert_allclose(result.conditioning_estimate, 1.0, rtol=1e-12, atol=0.0)
    assert_allclose(result.displacements[1, 0], 0.001, rtol=1e-9, atol=0.0)
    assert result.equilibrium_backward_error <= 1e-8


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e-310])
@pytest.mark.parametrize("second_ratio", [1.0, 4.0])
def test_condition_number_is_invariant_under_uniform_stiffness_scaling(
    scale: float,
    second_ratio: float,
) -> None:
    """Verify diagonal bar systems retain condition one or four, including subnormal stiffness.

    Scale loads with stiffness to retain a unit-millimetre displacement in both bars.
    The one-norm condition of a positive diagonal matrix is its largest-to-smallest entry ratio.
    """
    definition = _two_independent_bars()
    model = TrussModel(
        definition.node_positions,
        definition.connectivity,
        1.0,
        [scale, second_ratio * scale],
        [[0.0, 0.0], [scale * 0.001, 0.0], [0.0, 0.0], [second_ratio * scale * 0.001, 0.0]],
        definition.prescribed_displacements,
    )
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        result = analyze_truss(model)
    assert not any("conditioning" in str(warning.message) for warning in observed)
    assert_allclose(result.conditioning_estimate, second_ratio, rtol=1e-12, atol=0.0)
    assert_allclose(result.displacements[[1, 3], 0], [0.001, 0.001], rtol=1e-9, atol=0.0)
    assert result.equilibrium_backward_error <= 1e-8


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("coordinate_overflow", [False, True])
def test_unrepresentable_display_geometry_preserves_caller_axes(
    dimension: int,
    coordinate_overflow: bool,
) -> None:
    """Verify scaled-displacement and coordinate overflow raise before changing caller axes."""
    figure = Figure()
    try:
        axes = figure.add_subplot(projection="3d" if dimension == 3 else None)
        if dimension == 3:
            (sentinel,) = axes.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
        else:
            (sentinel,) = axes.plot([0.0, 1.0], [0.0, 1.0])
        axes.set_xlim(-2.0, 2.0)
        axes.set_ylim(-3.0, 3.0)
        original_collections = tuple(axes.collections)
        positions = np.zeros((2, dimension))
        positions[1, 0] = 1e308 if coordinate_overflow else 1.0
        displacement = np.zeros_like(positions)
        displacement[1, 0] = 1e308
        with pytest.raises(ValueError, match=r"deformation_scale|node_displacements"):
            plot_truss_deformation(
                axes,
                positions,
                [[0, 1]],
                node_displacements=displacement,
                deformation_scale=1.0 if coordinate_overflow else 2.0,
            )
        assert sentinel in axes.lines
        assert_allclose(sentinel.get_xdata(), [0.0, 1.0], rtol=1e-12, atol=1e-12)
        assert tuple(axes.collections) == original_collections
        assert_allclose(axes.get_xlim(), [-2.0, 2.0], rtol=1e-12, atol=1e-12)
        assert_allclose(axes.get_ylim(), [-3.0, 3.0], rtol=1e-12, atol=1e-12)
    finally:
        figure.clear()
