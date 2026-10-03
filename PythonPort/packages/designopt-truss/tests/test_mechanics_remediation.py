"""Independent analytic mechanics and endpoint-color acceptance fixtures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from numpy.testing import assert_allclose

from designopt.truss.analysis import TrussModel, analyze_truss, truss_strain
from designopt.truss.models import (
    TrussApplicationDefinition,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_dependent_material,
    truss_performance_names,
    two_bar_continuous_area_stiffness,
    two_bar_continuous_stiffness,
)
from designopt.truss.plotting import plot_truss_deformation


@pytest.fixture
def orthogonal_application() -> TrussApplicationDefinition:
    """Return two unit bars restraining a node with equal tensile forces of ten."""
    return TrussApplicationDefinition(
        np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        np.array([[True, True], [True, True], [False, False]]),
        np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]]),
        np.array([[0, 2], [1, 2]]),
    )


@pytest.mark.parametrize("imaginary_part", [0.0, 2.0])
def test_complex_prescribed_supports_are_rejected_before_coercion(
    orthogonal_application: TrussApplicationDefinition, imaginary_part: float
) -> None:
    """Complex support arrays cannot silently become fixed real supports."""
    prescribed = np.array([[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]], dtype=complex)
    prescribed[0, 0] = complex(0.0, imaginary_part)
    with pytest.raises(ValueError, match="prescribed_displacements"):
        TrussModel(
            orthogonal_application.node_positions,
            orthogonal_application.connectivity,
            1.0,
            10.0,
            orthogonal_application.node_forces,
            prescribed,
        )


@pytest.mark.parametrize("boolean_supports", [False, True])
def test_real_numeric_and_boolean_supports_keep_the_two_bar_response(
    orthogonal_application: TrussApplicationDefinition, boolean_supports: bool
) -> None:
    """Numeric NaN free-DOF markers and Boolean masks both give unit extension."""
    prescribed = (
        orthogonal_application.prescribed_displacements
        if boolean_supports
        else np.array([[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]])
    )
    result = analyze_truss(
        TrussModel(
            orthogonal_application.node_positions,
            orthogonal_application.connectivity,
            1.0,
            10.0,
            orthogonal_application.node_forces,
            prescribed,
        )
    )
    assert_allclose(result.displacements, [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], atol=1e-12)
    assert_allclose(result.stress, [10.0, 10.0], atol=1e-12)


@pytest.mark.parametrize("complex_callback", ["density_estimator", "yield_strength_estimator"])
def test_dependent_material_callbacks_reject_complex_properties(
    orthogonal_application: TrussApplicationDefinition, complex_callback: str
) -> None:
    """Neither material callback may discard an imaginary component."""
    with pytest.raises(ValueError, match=complex_callback):
        evaluate_truss_bar_properties_dependent_material(
            [[1.0, 1.0, 10.0] * 2],
            orthogonal_application,
            density_estimator=lambda modulus: np.full_like(
                modulus,
                2.0 + 3.0j if complex_callback == "density_estimator" else 2.0,
                dtype=complex if complex_callback == "density_estimator" else float,
            ),
            yield_strength_estimator=lambda modulus: np.full_like(
                modulus,
                10.0 + 3.0j if complex_callback == "yield_strength_estimator" else 10.0,
                dtype=complex if complex_callback == "yield_strength_estimator" else float,
            ),
        )


def test_real_dependent_materials_keep_analytic_mass_stress_and_load_displacement(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Solid unit-radius bars have mass 4*pi and tensile stress ratio 1/pi."""
    result = evaluate_truss_bar_properties_dependent_material(
        [[1.0, 1.0, 10.0] * 2],
        orthogonal_application,
        density_estimator=lambda modulus: np.full_like(modulus, 2.0),
        yield_strength_estimator=lambda modulus: np.full_like(modulus, 10.0),
    )
    assert_allclose(
        result.performance,
        [
            [
                0.4501581580785531,
                12.566370614359172,
                0.3183098861837907,
                0.3183098861837907,
                0.0,
                0.0,
            ]
        ],
        rtol=1e-12,
        atol=1e-12,
    )
    assert_allclose(result.physical_feasibility, [[0.0, 0.0]], atol=1e-12)


def test_material_feasibility_callback_rejects_complex_scores(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """A complex feasibility score cannot become a plausible real score."""
    with pytest.raises(ValueError, match="material_feasibility_estimator"):
        evaluate_truss_bar_properties(
            [[1.0, 1.0, 10.0, 2.0, 10.0] * 2],
            orthogonal_application,
            material_feasibility_estimator=lambda modulus, density: np.full_like(
                modulus, 0.0 + 2.0j, dtype=complex
            ),
        )


@pytest.mark.parametrize(
    "parameter", ["node_positions", "node_forces", "prescribed_displacements", "connectivity"]
)
def test_application_inputs_reject_complex_values_before_mechanical_evaluation(
    orthogonal_application: TrussApplicationDefinition, parameter: str
) -> None:
    """Application definitions preserve raw inputs for the owning real validator."""
    value = np.asarray(getattr(orthogonal_application, parameter), dtype=complex).copy()
    value[0, 0] += 2.0j
    with pytest.raises(ValueError, match=parameter):
        definition = replace(orthogonal_application, **{parameter: value})
        evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 2.0, 10.0] * 2], definition)


@pytest.mark.parametrize("connectivity", [[[0.0, 2.5], [1.0, 2.0]], [[0, 3], [1, 2]]])
def test_application_connectivity_is_validated_before_length_indexing(
    orthogonal_application: TrussApplicationDefinition, connectivity: list[list[float]]
) -> None:
    """Fractional or out-of-range node pairs raise the owned connectivity error."""
    with pytest.raises(ValueError, match="connectivity"):
        definition = replace(orthogonal_application, connectivity=np.asarray(connectivity))
        evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 2.0, 10.0] * 2], definition)


@pytest.mark.parametrize("complex_parameter", ["node_positions", "designs"])
def test_movable_node_inputs_reject_complex_coordinates(
    orthogonal_application: TrussApplicationDefinition, complex_parameter: str
) -> None:
    """Both the base geometry and replacement coordinates require raw real values."""
    positions = orthogonal_application.node_positions.copy()
    positions[2, 0] = np.nan
    designs = np.array([[1.0]])
    if complex_parameter == "node_positions":
        positions = positions.astype(complex)
        positions[0, 0] += 2.0j
    else:
        designs = designs.astype(complex) + 2.0j
    with pytest.raises(ValueError, match=complex_parameter):
        definition = replace(orthogonal_application, node_positions=positions)
        evaluate_movable_node_truss(designs, definition, cross_section_areas=1.0, young_moduli=10.0)


def test_real_movable_coordinates_keep_nan_replacement_and_absent_measure_sentinels(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """A real replacement gives unit extensions and preserves unavailable measures."""
    positions = orthogonal_application.node_positions.copy()
    positions[2, 0] = np.nan
    result = evaluate_movable_node_truss(
        [[1.0]],
        replace(orthogonal_application, node_positions=positions),
        cross_section_areas=1.0,
        young_moduli=10.0,
    )
    assert_allclose(result[0, [0, 2, 3]], [1.4142135623730951, 10.0, 10.0], atol=1e-12)
    assert np.isneginf(result[0, [1, 4, 5]]).all()


@pytest.mark.parametrize("load", [(0.0, 0.0), (-3e-9, 2e-9)])
def test_inclined_mechanism_is_rejected_independently_of_load(load: tuple[float, float]) -> None:
    """One bar cannot restrain two independent free nodal coordinates."""
    model = TrussModel(
        [[0.0, 0.0], [2.0, 3.0]],
        [[0, 1]],
        1.0,
        1.0,
        [[0.0, 0.0], load],
        [[True, True], [False, False]],
    )
    with pytest.raises(ValueError, match="singular"):
        analyze_truss(model)


def test_stable_anisotropy_returns_verified_solution_and_conditioning_diagnostic() -> None:
    """Orthogonal supports with stiffnesses 1 and 1e-18 remain rigid."""
    model = TrussModel(
        [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        [[0, 2], [1, 2]],
        [1.0, 1.0],
        [1.0, 1e-18],
        [[0.0, 0.0], [0.0, 0.0], [1.0, 1e-18]],
        [[True, True], [True, True], [False, False]],
    )
    with pytest.warns(RuntimeWarning, match="conditioning"):
        result = analyze_truss(model)
    assert_allclose(result.displacements[2], [1.0, 1.0], rtol=1e-12, atol=1e-12)
    assert result.conditioning_estimate >= 1e17
    assert result.equilibrium_backward_error <= 1e-10


def test_series_bars_return_analytic_displacements_and_finite_conditioning() -> None:
    """Three unit bars with E*A=8 extend by one under an end force of eight."""
    result = analyze_truss(
        TrussModel(
            [[0.0], [1.0], [2.0], [3.0]],
            [[0, 1], [1, 2], [2, 3]],
            2.0,
            4.0,
            [[0.0], [0.0], [0.0], [8.0]],
            [[True], [False], [False], [False]],
        )
    )
    assert_allclose(result.displacements, [[0.0], [1.0], [2.0], [3.0]], atol=1e-12)
    assert_allclose(result.reactions, [[-8.0], [0.0], [0.0], [0.0]], atol=1e-12)
    assert_allclose(result.stress, [4.0, 4.0, 4.0], atol=1e-12)
    assert np.isfinite(result.conditioning_estimate)
    assert result.conditioning_estimate >= 1.0
    assert result.equilibrium_backward_error <= 1e-10


def test_translated_unit_bar_keeps_local_response() -> None:
    """An unchanged transverse coordinate does not alter length resolution."""
    model = TrussModel(
        [[0.0, 1e16], [1.0, 1e16]],
        [[0, 1]],
        1.0,
        10.0,
        [[0.0, 0.0], [1.0, 0.0]],
        [[True, True], [False, True]],
    )
    result = analyze_truss(model)
    assert_allclose(result.displacements, [[0.0, 0.0], [0.1, 0.0]], atol=1e-12)


@pytest.mark.parametrize("load", [1e-200, 1e200])
def test_equilibrium_acceptance_uses_the_applied_force_scale(load: float) -> None:
    """Changing the engineering force scale preserves the linear response."""
    model = TrussModel([[0.0], [1.0]], [[0, 1]], 1.0, 10.0, [[0.0], [load]], [[True], [False]])
    result = analyze_truss(model)
    assert_allclose(result.displacements[1], [0.1 * load], rtol=1e-12, atol=0.0)
    assert_allclose(result.axial_forces, [[-load, load]], rtol=1e-12, atol=0.0)
    assert result.equilibrium_backward_error <= 1e-10


def test_nearly_parallel_rigid_bars_keep_the_analytic_transverse_response() -> None:
    """Two distinct directions remain rigid despite a 1e16 stiffness contrast."""
    model = TrussModel(
        [[-1.0, 0.0], [1.0, 0.0], [0.0, 1e-8]],
        [[0, 2], [1, 2]],
        1.0,
        1.0,
        [[0.0, 0.0], [0.0, 0.0], [0.0, 2e-16]],
        [[True, True], [True, True], [False, False]],
    )
    with pytest.warns(RuntimeWarning, match="conditioning"):
        result = analyze_truss(model)
    assert_allclose(result.displacements[2], [0.0, 1.0], atol=1e-12)


def test_long_prescribed_bar_has_finite_constitutive_and_geometric_strain() -> None:
    """A 1e199 extension of a 1e200 bar has strain and unit-modulus stress .1."""
    model = TrussModel([[0.0], [1e200]], [[0, 1]], 1.0, 1.0, [[0.0], [0.0]], [[0.0], [1e199]])
    result = analyze_truss(model)
    assert_allclose(result.strain, [0.1], rtol=1e-12)
    assert_allclose(result.stress, [0.1], rtol=1e-12)
    assert_allclose(
        truss_strain(model.node_positions, result.displacements, [[0, 1]]), [0.1], rtol=1e-12
    )


@pytest.mark.parametrize(
    "prescribed,load,expected", [([0.0, np.nan], 1.0, 1e-200), ([0.0, 1.0], 0.0, 1.0)]
)
def test_representable_stiffness_avoids_material_product_overflow(
    prescribed: list[float],
    load: float,
    expected: float,
) -> None:
    """E=A=L=1e200 has finite stiffness 1e200 for free and fixed endpoints."""
    model = TrussModel(
        [[0.0], [1e200]],
        [[0, 1]],
        1e200,
        1e200,
        [[0.0], [load]],
        np.asarray(prescribed)[:, None],
    )
    result = analyze_truss(model)
    assert_allclose(result.displacements[1], [expected], rtol=1e-12, atol=0.0)
    assert np.isfinite(result.axial_forces).all()
    assert_allclose(
        result.axial_forces, [[-1e200 * expected, 1e200 * expected]], rtol=1e-12, atol=0.0
    )


def test_geometric_strain_remains_distinct_from_linear_constitutive_strain() -> None:
    """A prescribed transverse motion has geometric extension but no linear axial force."""
    model = TrussModel(
        [[0.0, 0.0], [1.0, 0.0]],
        [[0, 1]],
        1.0,
        1.0,
        np.zeros((2, 2)),
        [[0.0, 0.0], [0.0, 1.0]],
    )
    result = analyze_truss(model)
    assert_allclose(result.strain, [0.0], atol=1e-12)
    assert_allclose(
        truss_strain(model.node_positions, result.displacements, [[0, 1]]),
        [0.4142135623730951],
        atol=1e-12,
    )


@pytest.mark.parametrize("load,expected", [([3.0, 4.0], 1.0 / (2.0 * np.pi)), ([0.0, 0.0], 0.0)])
def test_application_load_projection_has_one_stable_column(
    load: list[float], expected: float
) -> None:
    """Oblique and unloaded cases preserve the same scalar requirement schema."""
    definition = TrussApplicationDefinition(
        np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        np.array([[True, True], [True, True], [False, False]]),
        np.array([[0.0, 0.0], [0.0, 0.0], load]),
        np.array([[0, 2], [1, 2]]),
    )
    result = evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 1.0, 10.0] * 2], definition)
    assert_allclose(result.performance[0, 0], expected, atol=1e-12)
    assert_allclose(result.performance[0, 1], 2.0 * np.pi, atol=1e-12)
    assert result.performance_names[0] == "displacement_in_load_direction"
    assert result.performance.shape[1] == len(truss_performance_names(definition))
    movable = evaluate_movable_node_truss(
        np.empty((1, 0)),
        definition,
        cross_section_areas=np.pi,
        young_moduli=10.0,
    )
    assert_allclose(movable[0, 0], expected, atol=1e-12)
    assert np.isneginf(movable[0, 1])
    assert np.isneginf(movable[0, 4:]).all()


@pytest.mark.parametrize("moduli", [(np.nan, 5.0), (np.inf, 5.0), np.array([1.0 + 1.0j, 5.0])])
def test_fixed_continuous_materials_reject_nonfinite_moduli(moduli: object) -> None:
    """Both fixed-modulus bars require finite positive material properties."""
    with pytest.raises(ValueError, match="young_moduli"):
        two_bar_continuous_area_stiffness(
            [[2.0, 4.0]], lengths=(2.0, 4.0), young_moduli=moduli, interpolation_points=17
        )


@pytest.mark.parametrize("fixed_moduli", [False, True])
def test_constant_continuous_bars_have_analytic_parallel_stiffness(fixed_moduli: bool) -> None:
    """Two uniform parallel bars have E*A/L stiffnesses ten and twenty."""
    if fixed_moduli:
        stiffness = two_bar_continuous_area_stiffness(
            [[2.0, 2.0, 3.0, 3.0]],
            lengths=(2.0, 3.0),
            young_moduli=(10.0, 20.0),
            interpolation_points=5,
        )
    else:
        stiffness = two_bar_continuous_stiffness(
            [[10.0, 10.0, 2.0, 2.0, 20.0, 20.0, 3.0, 3.0]],
            lengths=(2.0, 3.0),
            interpolation_points=5,
        )
    assert_allclose(stiffness, [30.0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("load,expected", [(-10.0, 4.0 / np.pi**3), (10.0, 0.0)])
def test_buckling_measures_compression_and_has_zero_tension_demand(
    load: float, expected: float
) -> None:
    """Euler demand is positive for compression and zero for tension."""
    definition = TrussApplicationDefinition(
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([[True, True], [False, True]]),
        np.array([[0.0, 0.0], [load, 0.0]]),
        np.array([[0, 1]]),
    )
    result = evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 1.0, 10.0]], definition)
    assert_allclose(result.performance[0, 3], expected, atol=1e-12)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("selection", [None, [2, 3]])
def test_endpoint_markers_follow_element_colors(
    dimension: int, selection: list[int] | None
) -> None:
    """Each element's literal color is applied to both of its selected endpoints."""
    figure = Figure()
    FigureCanvasAgg(figure)
    try:
        axes = figure.add_subplot(projection="3d" if dimension == 3 else None)
        nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 2.0]])[:, :dimension]
        plot_truss_deformation(
            axes,
            nodes,
            [[0, 1], [1, 2]],
            truss_options={"colors": ["red", "blue"], "markevery": selection},
        )
        markers = [artist for artist in axes.collections if isinstance(artist, PathCollection)]
        assert markers
        expected = [[1.0, 0.0, 0.0, 1.0]] * 2 + [[0.0, 0.0, 1.0, 1.0]] * 2
        if selection is not None:
            expected = [[0.0, 0.0, 1.0, 1.0]] * 2
        figure.canvas.draw()
        actual_rgb = sorted(
            tuple(color[:3]) for artist in markers for color in artist.get_facecolors()
        )
        expected_rgb = sorted(tuple(color[:3]) for color in expected)
        assert_allclose(actual_rgb, expected_rgb, atol=1e-12)
    finally:
        figure.clear()
