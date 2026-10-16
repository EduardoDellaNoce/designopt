"""Test the truss application models: tube designs, continuous bars, and movable nodes.

Analytic tube areas, masses, stiffnesses, and Euler loads give the expected responses.
Rejected designs and numeric range failures must keep separate signals.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import CallableMapping, deficit_to_label_score, measure_to_deficit
from designopt.truss import (
    PreparedTrussApplication,
    TrussApplicationDefinition,
    TrussDesignRejectedError,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_dependent_material,
    evaluate_truss_bar_properties_fixed_material,
    truss_performance_names,
    two_bar_continuous_area_stiffness,
    two_bar_continuous_stiffness,
)


@pytest.fixture
def orthogonal_application() -> TrussApplicationDefinition:
    """Return two unit bars restraining a node with equal tensile forces of ten."""
    return TrussApplicationDefinition(
        np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        np.array([[True, True], [True, True], [False, False]]),
        np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]]),
        np.array([[0, 2], [1, 2]]),
    )


def _definition() -> TrussApplicationDefinition:
    """Return a unit bar carrying tensile force ten with one free coordinate."""
    return TrussApplicationDefinition(
        [[0.0, 0.0], [1.0, 0.0]], [[True, True], [False, True]], [[0.0, 0.0], [10.0, 0.0]], [[0, 1]]
    )


def _two_independent_bars() -> TrussApplicationDefinition:
    """Return two unit bars, each with one free axial coordinate and zero applied load."""
    return TrussApplicationDefinition(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]],
        [[True, True], [False, True], [True, True], [False, True]],
        np.zeros((4, 2)),
        [[0, 1], [2, 3]],
    )


def _movable_bar() -> TrussApplicationDefinition:
    """Create one movable axial bar with its transverse coordinate supported."""
    return TrussApplicationDefinition(
        [[0.0, 0.0], [np.nan, np.nan]],
        [[True, True], [False, True]],
        [[0.0, 0.0], [10.0, 0.0]],
        [[0, 1]],
    )


class _FalsyMaterial:
    """Return an infeasible material score from a callable object, supporting parentheses calls,
    whose Boolean value is false.
    """

    def __bool__(self) -> bool:
        return False

    def __call__(self, modulus: np.ndarray, density: np.ndarray) -> np.ndarray:
        return np.ones_like(modulus)


def test_real_dependent_materials_keep_analytic_mass_stress_and_load_displacement(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Verify real dependent materials give analytic mass, stress, and displacement.

    Solid unit-radius bars have mass 4*pi and tensile stress ratio 1/pi.
    """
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


@pytest.mark.parametrize("load,expected", [([3.0, 4.0], 1.0 / (2.0 * np.pi)), ([0.0, 0.0], 0.0)])
def test_application_load_projection_has_one_stable_column(
    load: list[float], expected: float
) -> None:
    """Verify oblique and unloaded cases retain one scalar load-direction displacement column."""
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


@pytest.mark.parametrize("load,expected", [(-10.0, 4.0 / np.pi**3), (10.0, 0.0)])
def test_buckling_measures_compression_and_has_zero_tension_demand(
    load: float, expected: float
) -> None:
    """Verify Euler buckling demand is positive for compression and zero for tension."""
    definition = TrussApplicationDefinition(
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([[True, True], [False, True]]),
        np.array([[0.0, 0.0], [load, 0.0]]),
        np.array([[0, 1]]),
    )
    result = evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 1.0, 10.0]], definition)
    assert_allclose(result.performance[0, 3], expected, atol=1e-12)


def test_thin_tube_cancellation_does_not_erase_mass() -> None:
    """Verify very thin tubes retain nonzero analytic mass despite radius-rounding limits."""
    definition = replace(_definition(), node_forces=np.zeros((2, 2)))
    result = evaluate_truss_bar_properties([[1.0, 1e-20, 1.0, 1.0, 1.0]], definition)
    assert_allclose(result.performance[0, 1], 2e-20 * np.pi, rtol=1e-12, atol=0.0)
    assert "stress_to_yield_ratio[0]" in result.performance_names


@pytest.mark.parametrize("rows", [0, 1])
def test_supplied_falsy_material_has_its_own_retained_channel(rows: int) -> None:
    """Verify supplied feasibility functions contribute output groups for empty and populated
    batches. Each separate output group is a channel, including when its row count is zero.
    """
    result = evaluate_truss_bar_properties(
        np.tile([1.0, 1.0, 10.0, 1.0, 10.0], (rows, 1)),
        _definition(),
        material_feasibility_estimator=_FalsyMaterial(),
    )
    assert result.physical_feasibility.shape == (rows, 2)
    assert_allclose(result.physical_feasibility[:, 1], np.ones(rows), atol=1e-12)


def test_prepared_material_wrappers_forward_material_feasibility() -> None:
    """Both material wrappers forward feasibility supplied functions and match full-property
    results.
    """
    context = PreparedTrussApplication(_definition())
    designs = [[1.0, 1.0, 10.0], [2.0, 1.0, 20.0]]
    expected = evaluate_truss_bar_properties(
        [[1.0, 1.0, 10.0, 1.0, 10.0], [2.0, 1.0, 20.0, 1.0, 10.0]],
        context.definition,
        prepared=context,
        material_feasibility_estimator=_FalsyMaterial(),
    )
    fixed = evaluate_truss_bar_properties_fixed_material(
        designs,
        context.definition,
        density=1.0,
        yield_strength=10.0,
        prepared=context,
        material_feasibility_estimator=_FalsyMaterial(),
    )
    dependent = evaluate_truss_bar_properties_dependent_material(
        designs,
        context.definition,
        density_estimator=lambda values: np.ones_like(values),
        yield_strength_estimator=lambda values: np.full_like(values, 10.0),
        prepared=context,
        material_feasibility_estimator=_FalsyMaterial(),
    )
    for result in (fixed, dependent):
        assert_allclose(result.performance, expected.performance, rtol=1e-12, atol=1e-12)
        assert_allclose(result.physical_feasibility, expected.physical_feasibility, atol=1e-12)


def test_restored_prepared_context_evaluates_new_design() -> None:
    """Verify serialization retains usable geometry, loading, and material-feasibility evaluation.

    A unit solid bar with radius one has area pi. Force ten and modulus ten give extension 1/pi.
    Unit density gives mass pi; yield strength ten gives stress ratio 1/pi.
    Tension gives zero buckling demand, and thickness equal to radius gives zero geometry deficit.
    """
    restored = pickle.loads(pickle.dumps(PreparedTrussApplication(_definition())))
    result = evaluate_truss_bar_properties(
        [[1.0, 1.0, 10.0, 1.0, 10.0]],
        restored.definition,
        prepared=restored,
        material_feasibility_estimator=_FalsyMaterial(),
    )
    assert_allclose(
        result.performance,
        [[0.3183098861837907, 3.141592653589793, 0.3183098861837907, 0.0]],
        rtol=1e-12,
        atol=1e-12,
    )
    assert_allclose(result.physical_feasibility, [[0.0, 1.0]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("node_forces", [[0.0, 0.0], [np.inf, 0.0]]),
        ("prescribed_displacements", [[0.0, 0.0], [np.nan, np.inf]]),
        ("connectivity", [[0.0, 1.5]]),
        ("node_forces", [[0.0, 0.0]]),
        ("prescribed_displacements", [[True, True]]),
    ],
)
def test_application_source_validation_precedes_any_empty_batch(
    parameter: str, value: object
) -> None:
    """Verify invalid source definitions fail at construction even when the evaluation batch is
    empty.
    """
    with pytest.raises(ValueError, match=parameter):
        replace(_definition(), **{parameter: value})


@pytest.mark.parametrize(
    "parameter", ["node_positions", "node_forces", "prescribed_displacements", "connectivity"]
)
def test_application_inputs_reject_complex_values_before_mechanical_evaluation(
    orthogonal_application: TrussApplicationDefinition, parameter: str
) -> None:
    """Verify application definitions reject complex source arrays before mechanical evaluation."""
    value = np.asarray(getattr(orthogonal_application, parameter), dtype=complex).copy()
    value[0, 0] += 2.0j
    with pytest.raises(ValueError, match=parameter):
        definition = replace(orthogonal_application, **{parameter: value})
        evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 2.0, 10.0] * 2], definition)


@pytest.mark.parametrize("connectivity", [[[0.0, 2.5], [1.0, 2.0]], [[0, 3], [1, 2]]])
def test_application_connectivity_is_validated_before_length_indexing(
    orthogonal_application: TrussApplicationDefinition, connectivity: list[list[float]]
) -> None:
    """Verify fractional or out-of-range node indices raise a connectivity error."""
    with pytest.raises(ValueError, match="connectivity"):
        definition = replace(orthogonal_application, connectivity=np.asarray(connectivity))
        evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 2.0, 10.0] * 2], definition)


def test_material_feasibility_callback_rejects_complex_scores(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Verify complex material-feasibility residuals are rejected before real conversion."""
    with pytest.raises(ValueError, match="material_feasibility_estimator"):
        evaluate_truss_bar_properties(
            [[1.0, 1.0, 10.0, 2.0, 10.0] * 2],
            orthogonal_application,
            material_feasibility_estimator=lambda modulus, density: np.full_like(
                modulus, 0.0 + 2.0j, dtype=complex
            ),
        )


@pytest.mark.parametrize("complex_callback", ["density_estimator", "yield_strength_estimator"])
def test_dependent_material_callbacks_reject_complex_properties(
    orthogonal_application: TrussApplicationDefinition, complex_callback: str
) -> None:
    """Verify both material supplied functions reject complex property values."""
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


@pytest.mark.parametrize("fixed_moduli", [False, True])
def test_constant_continuous_bars_have_analytic_parallel_stiffness(fixed_moduli: bool) -> None:
    """Verify two uniform parallel bars add stiffnesses ten and twenty.

    Both bars undergo the same extension, so their resisting forces add.
    """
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


@pytest.mark.parametrize("fixed_moduli", [False, True])
def test_curved_area_profile_uses_shape_preserving_cubic_values(fixed_moduli: bool) -> None:
    """Verify five-point compliance of unit bars with area controls [1, 2, 4] and unit modulus.

    The interval slopes are 1 and 2 on an index coordinate. PCHIP nodal slopes are 1/2, 4/3,
    and 5/2. The Hermite midpoints of the two intervals are 67/48 and 137/48. The trapezoidal
    compliance of one bar is (1/4)(9/8 + 48/67 + 48/137); two bars give twice its reciprocal.
    Linear interpolation would give midpoints 1.5 and 3 and a different stiffness.
    """
    if fixed_moduli:
        stiffness = two_bar_continuous_area_stiffness(
            [[1.0, 2.0, 4.0, 1.0, 2.0, 4.0]],
            lengths=(1.0, 1.0),
            young_moduli=(1.0, 1.0),
            interpolation_points=5,
        )
    else:
        stiffness = two_bar_continuous_stiffness(
            [[1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 1.0, 1.0, 1.0, 1.0, 2.0, 4.0]],
            lengths=(1.0, 1.0),
            interpolation_points=5,
        )
    assert_allclose(stiffness, [3.6499965827259904], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("moduli", [(np.nan, 5.0), (np.inf, 5.0), np.array([1.0 + 1.0j, 5.0])])
def test_fixed_continuous_materials_reject_nonfinite_moduli(moduli: object) -> None:
    """Verify both fixed-modulus bars reject NaN or infinite material properties."""
    with pytest.raises(ValueError, match="young_moduli"):
        two_bar_continuous_area_stiffness(
            [[2.0, 4.0]], lengths=(2.0, 4.0), young_moduli=moduli, interpolation_points=17
        )


def test_real_movable_coordinates_keep_nan_replacement_and_absent_measure_sentinels(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Verify real movable coordinates give unit extensions and preserve absent-measure markers."""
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


@pytest.mark.parametrize("complex_parameter", ["node_positions", "designs"])
def test_movable_node_inputs_reject_complex_coordinates(
    orthogonal_application: TrussApplicationDefinition, complex_parameter: str
) -> None:
    """Verify both base geometry and replacement coordinates reject complex values."""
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


def test_mixed_movable_truss_batch_rejects_only_bad_geometry() -> None:
    """Analytic bar responses coexist with collapsed and mechanism rejection rows."""
    definition = _movable_bar()

    def responses(designs: np.ndarray) -> np.ndarray:
        """Evaluate the controlled two-unit-area, hundred-unit-modulus bar."""
        return evaluate_movable_node_truss(
            designs, definition, cross_section_areas=2.0, young_moduli=100.0, density=3.0
        )

    mapped = CallableMapping(responses).response([[2.0, 0.0], [0.0, 0.0], [0.0, 2.0]])
    assert_allclose(mapped.performance[0, :3], [0.1, 12.0, 5.0], atol=1e-12)
    assert np.isneginf(mapped.performance[0, 3])
    assert np.isposinf(mapped.performance[1:]).all()
    deficits, _ = measure_to_deficit(mapped.performance, upper_limit=[0.2, 20.0, 6.0, 1.0])
    labels, scores = deficit_to_label_score(deficits)
    np.testing.assert_array_equal(labels, [True, False, False])
    assert scores[0] < 0.0
    assert np.isposinf(scores[1:]).all()


def test_available_only_layout_still_preserves_rejection_rows() -> None:
    """Omitting unavailable properties does not erase explicit geometry rejection."""
    responses = evaluate_movable_node_truss(
        [[2.0, 0.0], [0.0, 0.0]],
        _movable_bar(),
        cross_section_areas=2.0,
        young_moduli=100.0,
        available_measures_only=True,
    )
    assert_allclose(responses[0], [0.1, 5.0], atol=1e-12)
    assert np.isposinf(responses[1]).all()


def test_empty_movable_truss_keeps_default_column_layout() -> None:
    """An empty batch declares displacement, mass, stress, and buckling columns."""
    responses = evaluate_movable_node_truss(
        np.empty((0, 2)), _movable_bar(), cross_section_areas=2.0, young_moduli=100.0
    )
    assert responses.shape == (0, 4)


def test_unrepresentable_mass_is_not_a_structural_rejection() -> None:
    """A valid geometry with overflowing mass raises a range error instead of returning infinity."""
    with pytest.raises(ValueError, match="mass") as failure:
        evaluate_movable_node_truss(
            [[2.0, 0.0]],
            _movable_bar(),
            cross_section_areas=2.0,
            young_moduli=100.0,
            density=1e308,
        )
    assert not isinstance(failure.value, TrussDesignRejectedError)


def test_unrepresentable_displacement_is_not_a_structural_rejection() -> None:
    """A rigid bar with an unrepresentable extension raises a numeric range diagnostic."""
    definition = TrussApplicationDefinition(
        [[0.0, 0.0], [np.nan, np.nan]],
        [[True, True], [False, True]],
        [[0.0, 0.0], [1e308, 0.0]],
        [[0, 1]],
    )
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="displacement") as failure:
        evaluate_movable_node_truss(
            [[1.0, 0.0]], definition, cross_section_areas=1.0, young_moduli=1e-308
        )
    assert not isinstance(failure.value, TrussDesignRejectedError)
