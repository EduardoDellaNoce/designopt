"""Test the truss application models: tube designs and movable nodes.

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

from designopt.core import (
    CallableMapping,
    MappingResult,
    deficit_to_label_score,
    measure_to_deficit,
)
from designopt.truss import (
    TrussApplicationDefinition,
    TrussDesignRejectedError,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_fixed_material,
    truss_performance_names,
    two_bar_definition,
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


def test_solid_bars_give_analytic_mass_stress_and_load_displacement(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Verify fixed materials give analytic mass, stress, and displacement.

    Solid unit-radius bars with density two have mass 4*pi and tensile stress ratio 1/pi.
    """
    result = evaluate_truss_bar_properties_fixed_material(
        [[1.0, 1.0, 10.0] * 2], orthogonal_application, density=2.0, yield_strength=10.0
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
    assert_allclose(result.physical_feasibility, [[0.0, 0.0, -np.inf]], atol=1e-12)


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
    assert result.metadata == truss_performance_names(definition, normalized_stress=True)
    movable = evaluate_movable_node_truss(
        np.empty((1, 0)),
        definition,
        cross_section_areas=np.pi,
        young_moduli=10.0,
    )
    assert_allclose(movable.performance[0, 0], expected, atol=1e-12)
    assert movable.metadata == ("displacement_in_load_direction", "stress[0]", "stress[1]")


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_load_direction_displacement_is_correct_at_extreme_load_scales(scale: float) -> None:
    """Verify load and modulus scaled together give unit displacement in both mappings.

    A unit solid bar with radius one has area pi. The load scale*pi and the modulus scale give
    the extension scale*pi / (scale*pi) = 1. The squared load underflows to zero at 1e-200 and
    overflows at 1e200, so the projection must scale the forces before it normalizes them.
    """
    definition = replace(_definition(), node_forces=np.array([[0.0, 0.0], [scale * np.pi, 0.0]]))
    tube = evaluate_truss_bar_properties([[1.0, 1.0, scale, 1.0, 1.0]], definition)
    movable = evaluate_movable_node_truss(
        np.empty((1, 0)), definition, cross_section_areas=np.pi, young_moduli=scale
    )
    assert_allclose(tube.performance[0, 0], 1.0, rtol=1e-12)
    assert_allclose(movable.performance[0, 0], 1.0, rtol=1e-12)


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


def test_hollow_tubes_give_the_readme_stress_and_buckling_ratios() -> None:
    """Verify the README two-bar tube answer: stress ratios 0.49948 and buckling ratio 0.18492.

    Both bars have length L = sqrt(1.25) m. Equilibrium of the loaded node gives axial forces
    of magnitude 60 kN * L: the lower bar is in compression and the upper bar in tension.
    A tube with outer radius r = 0.03 m and wall t = 0.003 m has inner radius ri = r - t,
    area pi (r**2 - ri**2), and second moment of area pi (r**4 - ri**4) / 4. The inner-radius
    terms check the hollow section. Yield strength is 250 MPa and Young's modulus is 210 GPa.
    """
    force = 60_000.0 * np.sqrt(1.25)
    outer, inner = 0.03, 0.027
    area = np.pi * (outer**2 - inner**2)
    euler_load = np.pi**2 * 210e9 * (np.pi * (outer**4 - inner**4) / 4.0) / 1.25
    result = evaluate_truss_bar_properties_fixed_material(
        [[0.03, 0.003, 210e9] * 2], two_bar_definition(), density=7800.0, yield_strength=250e6
    )
    stress_ratio = force / area / 250e6
    assert_allclose(
        result.performance[0, 2:],
        [stress_ratio, stress_ratio, force / euler_load, 0.0],
        rtol=1e-12,
    )
    assert_allclose(result.performance[0, 2:], [0.49948, 0.49948, 0.18492, 0.0], atol=5e-6)
    assert_allclose(result.physical_feasibility, [[-0.027, -0.027, -np.inf]], atol=1e-15)


def test_tubes_without_a_response_are_rejected_row_by_row() -> None:
    """Verify a batch of one valid tube, r < t < 2r, t >= 2r, and a rejected solve.

    A wall thicker than its outer radius r has no physical tube. These rows have +inf
    performance and keep their positive thickness - radius deficits. The wall t >= 2r would
    also give a nonpositive area; it must not abort the batch. The last row has valid walls,
    but its moduli 1 and 1e18 make the free stiffness numerically singular, so the solve is
    rejected. Every rejected row has +inf in the last, structural-rejection column; for the
    last row it is the only positive deficit. The valid row keeps its finite response.
    """
    designs = [
        [0.03, 0.003, 210e9] * 2,
        [0.03, 0.045, 210e9] * 2,
        [0.03, 0.07, 210e9] * 2,
        [0.03, 0.003, 1.0, 0.03, 0.003, 1e18],
    ]
    result = evaluate_truss_bar_properties_fixed_material(
        designs, two_bar_definition(), density=7800.0, yield_strength=250e6
    )
    assert np.isfinite(result.performance[0]).all()
    assert np.isposinf(result.performance[1:]).all()
    assert_allclose(
        result.physical_feasibility,
        [
            [-0.027, -0.027, -np.inf],
            [0.015, 0.015, np.inf],
            [0.04, 0.04, np.inf],
            [-0.027, -0.027, np.inf],
        ],
        atol=1e-15,
    )


def test_nonpositive_primitive_values_reject_only_their_rows(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Verify a zero radius or a negative modulus rejects its row while a sibling row continues.

    These finite values are physically impossible designs, not malformed inputs. The element
    with the invalid value gets the geometry deficit +inf. Its row has +inf performance and
    +inf structural rejection. The first row is the solid-bar design of
    test_solid_bars_give_analytic_mass_stress_and_load_displacement and keeps its response.
    """
    valid_bar = [1.0, 1.0, 10.0, 2.0, 10.0]
    result = evaluate_truss_bar_properties(
        [
            valid_bar * 2,
            [0.0, 1.0, 10.0, 2.0, 10.0, *valid_bar],
            [*valid_bar, 1.0, 1.0, -10.0, 2.0, 10.0],
        ],
        orthogonal_application,
    )
    assert_allclose(result.performance[0, :2], [0.4501581580785531, 12.566370614359172], rtol=1e-12)
    assert np.isposinf(result.performance[1:]).all()
    np.testing.assert_array_equal(
        result.physical_feasibility,
        [[0.0, 0.0, -np.inf], [np.inf, 0.0, np.inf], [0.0, np.inf, np.inf]],
    )


def test_overflowing_second_moment_of_area_raises_instead_of_zero_buckling_demand() -> None:
    """Verify an out-of-range section quantity raises a named range error.

    Radius 1e155 and thickness 1e-155 give the area 2*pi, but the second moment of area is
    near 1e310, above the largest double (about 1.8e308). An infinite second moment would give
    the compressed bar zero buckling demand, a false safe signal.
    """
    definition = replace(_definition(), node_forces=np.array([[0.0, 0.0], [-10.0, 0.0]]))
    with pytest.raises(ValueError, match="second moment of area") as failure:
        evaluate_truss_bar_properties([[1e155, 1e-155, 10.0, 1.0, 10.0]], definition)
    assert not isinstance(failure.value, TrussDesignRejectedError)


def test_thin_tube_cancellation_does_not_erase_mass() -> None:
    """Verify very thin tubes retain nonzero analytic mass despite radius-rounding limits."""
    definition = replace(_definition(), node_forces=np.zeros((2, 2)))
    result = evaluate_truss_bar_properties([[1.0, 1e-20, 1.0, 1.0, 1.0]], definition)
    assert_allclose(result.performance[0, 1], 2e-20 * np.pi, rtol=1e-12, atol=0.0)
    assert "stress_to_yield_ratio[0]" in result.metadata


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
    assert result.physical_feasibility.shape == (rows, 3)
    assert_allclose(result.physical_feasibility[:, 1], np.ones(rows), atol=1e-12)


def test_fixed_material_wrapper_forwards_material_feasibility() -> None:
    """The fixed-material wrapper forwards the feasibility function and matches full-property
    results.
    """
    definition = _definition()
    expected = evaluate_truss_bar_properties(
        [[1.0, 1.0, 10.0, 1.0, 10.0], [2.0, 1.0, 20.0, 1.0, 10.0]],
        definition,
        material_feasibility_estimator=_FalsyMaterial(),
    )
    fixed = evaluate_truss_bar_properties_fixed_material(
        [[1.0, 1.0, 10.0], [2.0, 1.0, 20.0]],
        definition,
        density=1.0,
        yield_strength=10.0,
        material_feasibility_estimator=_FalsyMaterial(),
    )
    assert_allclose(fixed.performance, expected.performance, rtol=1e-12, atol=1e-12)
    assert_allclose(fixed.physical_feasibility, expected.physical_feasibility, atol=1e-12)


def test_restored_definition_evaluates_new_design() -> None:
    """Verify serialization retains usable geometry, loading, and material-feasibility evaluation.

    A unit solid bar with radius one has area pi. Force ten and modulus ten give extension 1/pi.
    Unit density gives mass pi; yield strength ten gives stress ratio 1/pi.
    Tension gives zero buckling demand, and thickness equal to radius gives zero geometry deficit.
    """
    restored = pickle.loads(pickle.dumps(_definition()))
    result = evaluate_truss_bar_properties(
        [[1.0, 1.0, 10.0, 1.0, 10.0]],
        restored,
        material_feasibility_estimator=_FalsyMaterial(),
    )
    assert_allclose(
        result.performance,
        [[0.3183098861837907, 3.141592653589793, 0.3183098861837907, 0.0]],
        rtol=1e-12,
        atol=1e-12,
    )
    assert_allclose(result.physical_feasibility, [[0.0, 1.0, -np.inf]], rtol=1e-12, atol=1e-12)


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


@pytest.mark.parametrize(
    "rows,name,invalid",
    [
        (0, "density", 0.0),
        (0, "yield_strength", np.inf),
        (0, "density", [1.0, np.nan]),
        (1, "yield_strength", [1.0, -1.0]),
    ],
)
def test_fixed_material_definition_is_validated_before_empty_expansion(
    rows: int,
    name: str,
    invalid: float | list[float],
) -> None:
    """Verify an invalid supplied scalar or element vector fails for empty and populated batches.

    The cases cover a scalar and a per-element vector, both property names, the positivity
    boundary zero, a negative value, and the nonfinite values NaN and infinity.
    """
    properties: dict[str, float | list[float]] = {"density": 1.0, "yield_strength": 20.0}
    properties[name] = invalid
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
    assert result.physical_feasibility.shape == (0, 3)


def test_movable_coordinates_fill_nan_and_omit_absent_measures(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Verify a filled movable coordinate gives unit extensions and omits mass and buckling.

    Without density and second moments of area, the result has no mass or buckling columns.
    The accepted geometry has the satisfied structural-rejection value -inf.
    """
    positions = orthogonal_application.node_positions.copy()
    positions[2, 0] = np.nan
    result = evaluate_movable_node_truss(
        [[1.0]],
        replace(orthogonal_application, node_positions=positions),
        cross_section_areas=1.0,
        young_moduli=10.0,
    )
    assert_allclose(result.performance, [[1.4142135623730951, 10.0, 10.0]], atol=1e-12)
    assert result.metadata == ("displacement_in_load_direction", "stress[0]", "stress[1]")
    np.testing.assert_array_equal(result.physical_feasibility, [[-np.inf]])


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
    """Analytic bar responses coexist with collapsed and mechanism rejection rows.

    The second design collapses the free node onto the support. The third leaves a mechanism.
    Both rejected rows have +inf performance. A lower-only performance limit, here a minimum,
    counts +inf as satisfied. The structural-rejection column is a physical-feasibility
    deficit, so its +inf rejects these rows for every performance-limit direction.
    """
    definition = _movable_bar()

    def responses(designs: np.ndarray) -> MappingResult:
        """Evaluate the controlled two-unit-area, hundred-unit-modulus bar."""
        return evaluate_movable_node_truss(
            designs, definition, cross_section_areas=2.0, young_moduli=100.0, density=3.0
        )

    mapped = CallableMapping(responses).response([[2.0, 0.0], [0.0, 0.0], [0.0, 2.0]])
    assert_allclose(mapped.performance[0], [0.1, 12.0, 5.0], atol=1e-12)
    assert np.isposinf(mapped.performance[1:]).all()
    performance_deficit, _ = measure_to_deficit(
        mapped.performance, lower_limit=[0.05, 10.0, 1.0], upper_limit=np.inf
    )
    physical_deficit, _ = measure_to_deficit(mapped.physical_feasibility)
    labels, scores = deficit_to_label_score(np.hstack((performance_deficit, physical_deficit)))
    np.testing.assert_array_equal(labels, [True, False, False])
    assert scores[0] < 0.0
    assert np.isposinf(physical_deficit[1:]).all()


def test_empty_movable_truss_declares_the_supplied_measure_columns() -> None:
    """An empty batch declares the displacement and stress columns and the rejection column."""
    responses = evaluate_movable_node_truss(
        np.empty((0, 2)), _movable_bar(), cross_section_areas=2.0, young_moduli=100.0
    )
    assert responses.performance.shape == (0, 2)
    assert responses.physical_feasibility.shape == (0, 1)
    assert responses.metadata == ("displacement_in_load_direction", "stress[0]")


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
