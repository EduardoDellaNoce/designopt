# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the truss application models: tube designs and movable nodes.

Rejected designs and numeric range failures keep separate signals.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import (
    CallableMapping,
    MappingResult,
    deficit_to_label_score,
    measure_to_deficit,
)
from designoptpy.core.arrays import FloatArray
from designoptpy.truss import (
    TrussApplicationDefinition,
    TrussDesignRejectedError,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_fixed_material,
    movable_node_positions,
    truss_performance_names,
    two_bar_definition,
)
from designoptpy.truss.analysis import ConditionMethod


@pytest.fixture
def orthogonal_application() -> TrussApplicationDefinition:
    """Return two unit bars restraining a node with equal tensile forces of ten."""
    return TrussApplicationDefinition(
        np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        np.array([[True, True], [True, True], [False, False]]),
        np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]]),
        np.array([[0, 2], [1, 2]]),
    )


def _definition_from_lists(
    positions: list[list[float]],
    supports: list[list[bool]],
    forces: list[list[float]] | FloatArray,
    connectivity: list[list[int]],
) -> TrussApplicationDefinition:
    """Exercise the constructor's conversion of nested lists to read-only arrays."""
    # The dataclass annotates the stored arrays. Pass lists through unchanged here.
    return TrussApplicationDefinition(positions, supports, forces, connectivity)  # type: ignore[arg-type]


def _definition() -> TrussApplicationDefinition:
    """Return a unit bar carrying tensile force ten with one free coordinate."""
    return _definition_from_lists(
        [[0.0, 0.0], [1.0, 0.0]], [[True, True], [False, True]], [[0.0, 0.0], [10.0, 0.0]], [[0, 1]]
    )


def _two_independent_bars() -> TrussApplicationDefinition:
    """Return two unit bars, each with one free axial coordinate and zero load."""
    return _definition_from_lists(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]],
        [[True, True], [False, True], [True, True], [False, True]],
        np.zeros((4, 2)),
        [[0, 1], [2, 3]],
    )


def _movable_bar() -> TrussApplicationDefinition:
    """Return one movable axial bar with its transverse coordinate supported."""
    return _definition_from_lists(
        [[0.0, 0.0], [np.nan, np.nan]],
        [[True, True], [False, True]],
        [[0.0, 0.0], [10.0, 0.0]],
        [[0, 1]],
    )


class _FalsyMaterial:
    """Material estimator whose Boolean value is false and whose scores are infeasible."""

    def __bool__(self) -> bool:
        """Return False, like a supplied callback with a false Boolean value."""
        return False

    def __call__(self, modulus: np.ndarray, density: np.ndarray) -> np.ndarray:
        """Return the infeasible score one for every element."""
        return np.ones_like(modulus)


def test_solid_bars_give_analytic_mass_stress_and_load_displacement(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Fixed-material solid bars give analytic mass, stress ratio, and displacement."""
    result = evaluate_truss_bar_properties_fixed_material(
        [[1.0, 1.0, 10.0] * 2], orthogonal_application, density=2.0, yield_strength=10.0
    )
    assert result.performance is not None
    assert result.physical_feasibility is not None
    # Each unit-radius bar has area pi and stiffness 10*pi: extension 1/pi, mass 2*pi,
    # and stress ratio 1/pi. The load-direction projection is sqrt(2)/pi. Both bars are
    # in tension, so the buckling demand is zero.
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
    """Oblique and zero loads keep one scalar load-direction displacement column."""
    definition = TrussApplicationDefinition(
        np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        np.array([[True, True], [True, True], [False, False]]),
        np.array([[0.0, 0.0], [0.0, 0.0], load]),
        np.array([[0, 2], [1, 2]]),
    )
    result = evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 1.0, 10.0] * 2], definition)
    assert result.performance is not None
    assert_allclose(result.performance[0, 0], expected, atol=1e-12)
    assert_allclose(result.performance[0, 1], 2.0 * np.pi, atol=1e-12)
    assert result.metadata == truss_performance_names(definition, normalized_stress=True)
    movable = evaluate_movable_node_truss(
        np.empty((1, 0)),
        definition,
        cross_section_areas=np.pi,
        young_moduli=10.0,
    )
    assert movable.performance is not None
    assert_allclose(movable.performance[0, 0], expected, atol=1e-12)
    assert movable.metadata == ("displacement_in_load_direction", "stress[0]", "stress[1]")


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_load_direction_displacement_is_correct_at_extreme_load_scales(scale: float) -> None:
    """Load and modulus scaled together give unit displacement at extreme force scales."""
    # Area pi, load scale*pi, and modulus scale give unit extension. The squared load
    # underflows at 1e-200 and overflows at 1e200, so the forces must be scaled first.
    definition = replace(_definition(), node_forces=np.array([[0.0, 0.0], [scale * np.pi, 0.0]]))
    tube = evaluate_truss_bar_properties([[1.0, 1.0, scale, 1.0, 1.0]], definition)
    movable = evaluate_movable_node_truss(
        np.empty((1, 0)), definition, cross_section_areas=np.pi, young_moduli=scale
    )
    assert tube.performance is not None
    assert movable.performance is not None
    assert_allclose(tube.performance[0, 0], 1.0, rtol=1e-12)
    assert_allclose(movable.performance[0, 0], 1.0, rtol=1e-12)


@pytest.mark.parametrize("load,expected", [(-10.0, 4.0 / np.pi**3), (10.0, 0.0)])
def test_buckling_measures_compression_and_has_zero_tension_demand(
    load: float, expected: float
) -> None:
    """Euler buckling demand is positive in compression and zero in tension."""
    definition = TrussApplicationDefinition(
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([[True, True], [False, True]]),
        np.array([[0.0, 0.0], [load, 0.0]]),
        np.array([[0, 1]]),
    )
    result = evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 1.0, 10.0]], definition)
    assert result.performance is not None
    assert_allclose(result.performance[0, 3], expected, atol=1e-12)


def test_hollow_tubes_give_the_readme_stress_and_buckling_ratios() -> None:
    """The README two-bar tubes give stress ratios 0.49948 and buckling ratio 0.18492."""
    # Both bars have L = sqrt(1.25); node equilibrium gives axial forces of 60 kN * L.
    force = 60_000.0 * np.sqrt(1.25)
    # The inner-radius terms check the hollow section.
    outer, inner = 0.03, 0.027
    area = np.pi * (outer**2 - inner**2)
    euler_load = np.pi**2 * 210e9 * (np.pi * (outer**4 - inner**4) / 4.0) / 1.25
    result = evaluate_truss_bar_properties_fixed_material(
        [[0.03, 0.003, 210e9] * 2], two_bar_definition(), density=7800.0, yield_strength=250e6
    )
    stress_ratio = force / area / 250e6
    assert result.performance is not None
    assert result.physical_feasibility is not None
    assert_allclose(
        result.performance[0, 2:],
        [stress_ratio, stress_ratio, force / euler_load, 0.0],
        rtol=1e-12,
    )
    assert_allclose(result.performance[0, 2:], [0.49948, 0.49948, 0.18492, 0.0], atol=5e-6)
    assert_allclose(result.physical_feasibility, [[-0.027, -0.027, -np.inf]], atol=1e-15)


def test_tubes_without_a_response_are_rejected_row_by_row() -> None:
    """Impossible tubes and a rejected solve reject only their rows and keep their deficits."""
    # Rows: a valid tube, r < t < 2r, t >= 2r (nonpositive area), and moduli 1 and 1e18,
    # which make the free stiffness numerically singular.
    designs = [
        [0.03, 0.003, 210e9] * 2,
        [0.03, 0.045, 210e9] * 2,
        [0.03, 0.07, 210e9] * 2,
        [0.03, 0.003, 1.0, 0.03, 0.003, 1e18],
    ]
    result = evaluate_truss_bar_properties_fixed_material(
        designs, two_bar_definition(), density=7800.0, yield_strength=250e6
    )
    assert result.performance is not None
    assert result.physical_feasibility is not None
    assert np.isfinite(result.performance[0]).all()
    assert np.isposinf(result.performance[1:]).all()
    # Every rejected row has +inf in the last, structural-rejection column.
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
    """A zero radius or negative modulus rejects only its row and gives its element +inf."""
    # Finite impossible values are rejected designs, not malformed inputs.
    # Row 0 repeats the solid-bar design of the first test.
    valid_bar = [1.0, 1.0, 10.0, 2.0, 10.0]
    result = evaluate_truss_bar_properties(
        [
            valid_bar * 2,
            [0.0, 1.0, 10.0, 2.0, 10.0, *valid_bar],
            [*valid_bar, 1.0, 1.0, -10.0, 2.0, 10.0],
        ],
        orthogonal_application,
    )
    assert result.performance is not None
    assert result.physical_feasibility is not None
    assert_allclose(result.performance[0, :2], [0.4501581580785531, 12.566370614359172], rtol=1e-12)
    assert np.isposinf(result.performance[1:]).all()
    np.testing.assert_array_equal(
        result.physical_feasibility,
        [[0.0, 0.0, -np.inf], [np.inf, 0.0, np.inf], [0.0, np.inf, np.inf]],
    )


def test_overflowing_second_moment_of_area_raises_instead_of_zero_buckling_demand() -> None:
    """An overflowing second moment of area raises instead of giving zero buckling demand."""
    definition = replace(_definition(), node_forces=np.array([[0.0, 0.0], [-10.0, 0.0]]))
    # Radius 1e155 and wall 1e-155 give area 2*pi but a second moment near 1e310.
    # An infinite second moment would give a false zero buckling demand.
    with pytest.raises(ValueError, match="second moment of area") as failure:
        evaluate_truss_bar_properties([[1e155, 1e-155, 10.0, 1.0, 10.0]], definition)
    assert not isinstance(failure.value, TrussDesignRejectedError)


def test_thin_tube_cancellation_does_not_erase_mass() -> None:
    """Very thin tubes keep their nonzero analytic mass despite radius cancellation."""
    definition = replace(_definition(), node_forces=np.zeros((2, 2)))
    result = evaluate_truss_bar_properties([[1.0, 1e-20, 1.0, 1.0, 1.0]], definition)
    assert result.performance is not None
    assert_allclose(result.performance[0, 1], 2e-20 * np.pi, rtol=1e-12, atol=0.0)
    assert isinstance(result.metadata, tuple)
    assert "stress_to_yield_ratio[0]" in result.metadata


@pytest.mark.parametrize("rows", [0, 1])
def test_supplied_falsy_material_has_its_own_retained_deficit(rows: int) -> None:
    """A supplied falsy material estimator keeps its own deficit column, also for empty batches."""
    result = evaluate_truss_bar_properties(
        np.tile([1.0, 1.0, 10.0, 1.0, 10.0], (rows, 1)),
        _definition(),
        material_feasibility_estimator=_FalsyMaterial(),
    )
    assert result.physical_feasibility is not None
    assert result.physical_feasibility.shape == (rows, 3)
    assert_allclose(result.physical_feasibility[:, 1], np.ones(rows), atol=1e-12)


def test_fixed_material_wrapper_forwards_material_feasibility() -> None:
    """The fixed-material wrapper forwards material feasibility and matches full properties."""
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
    assert expected.performance is not None and fixed.performance is not None
    assert expected.physical_feasibility is not None and fixed.physical_feasibility is not None
    assert_allclose(fixed.performance, expected.performance, rtol=1e-12, atol=1e-12)
    assert_allclose(fixed.physical_feasibility, expected.physical_feasibility, atol=1e-12)


def test_batch_material_estimator_gives_the_per_design_scores_in_one_call() -> None:
    """The batch material estimator gives the per-design scores in one checked call."""
    definition = _definition()
    designs = [[1.0, 1.0, 10.0, 1.0, 10.0], [2.0, 1.0, 20.0, 2.0, 10.0]]
    calls: list[int] = []

    def batch(modulus: FloatArray, density: FloatArray) -> FloatArray:
        """Return ``modulus / density - 5`` per sample and element and count the calls."""
        calls.append(len(modulus))
        return modulus / density - 5.0

    # The score depends only on its own row, so batch and per-design calls must agree.
    per_design = evaluate_truss_bar_properties(
        designs, definition, material_feasibility_estimator=lambda e, d: e / d - 5.0
    )
    batched = evaluate_truss_bar_properties(
        designs, definition, material_feasibility_estimator_batch=batch
    )
    assert calls == [2]
    np.testing.assert_array_equal(batched.physical_feasibility, per_design.physical_feasibility)
    np.testing.assert_array_equal(batched.performance, per_design.performance)
    with pytest.raises(ValueError, match="material_feasibility_estimator_batch"):
        evaluate_truss_bar_properties(
            designs, definition, material_feasibility_estimator_batch=lambda e, d: e[:1]
        )
    with pytest.raises(ValueError, match="not both"):
        evaluate_truss_bar_properties(
            designs,
            definition,
            material_feasibility_estimator=lambda e, d: e,
            material_feasibility_estimator_batch=batch,
        )


def _singular_joint_definition(*, movable: bool = False) -> TrussApplicationDefinition:
    """Return a 3D truss whose rank decision differs between exact and estimated conditioning.

    Parameters
    ----------
    movable : bool, default=False
        True makes the first coordinate of node 1 movable; the design value
        ``0.5773502708090863`` restores the fixed geometry.
    """
    # Three almost parallel bars restrain the joint at the origin, so the scaled
    # condition exceeds 1 / eps. The exact condition rejects the design; the
    # Hager-Higham lower bound accepts it with a conditioning warning.
    far_end = np.array(
        [
            [0.5773502708090863, 0.57735027817002471, 0.57735025858976619],
            [0.57735025416166819, 0.57735028003905997, 0.57735027336814893],
            [0.57735026817129842, 0.5773502593204648, 0.57735028007711386],
        ]
    )
    independent_bars = 248
    position = np.arange(independent_bars, dtype=np.float64) + 11.0
    nodes = np.concatenate(
        (
            np.zeros((1, 3)),
            far_end,
            np.column_stack((position, np.zeros((independent_bars, 2)))),
            np.column_stack((position, np.ones(independent_bars), np.zeros(independent_bars))),
        )
    )
    supports = np.ones_like(nodes, dtype=np.bool_)
    supports[0] = False
    supports[4 + independent_bars :, 1] = False
    connectivity = np.concatenate(
        (
            np.column_stack((np.zeros(3, dtype=np.int64), np.arange(1, 4))),
            np.column_stack(
                (np.arange(4, 4 + independent_bars), np.arange(4 + independent_bars, len(nodes)))
            ),
        )
    )
    if movable:
        nodes[1, 0] = np.nan
    return TrussApplicationDefinition(nodes, supports, np.zeros_like(nodes), connectivity)


def test_evaluators_forward_and_validate_the_condition_method() -> None:
    """Each evaluator applies the condition-method option and rejects unknown names."""
    definition = _singular_joint_definition()
    bars = len(definition.connectivity)
    evaluators: dict[str, Callable[[ConditionMethod], MappingResult]] = {
        "fixed material": lambda method: evaluate_truss_bar_properties_fixed_material(
            np.ones((1, 3 * bars)),
            definition,
            density=1.0,
            yield_strength=1.0,
            condition_method=method,
        ),
        "bar properties": lambda method: evaluate_truss_bar_properties(
            np.ones((1, 5 * bars)), definition, condition_method=method
        ),
        "movable node": lambda method: evaluate_movable_node_truss(
            [[0.5773502708090863]],
            _singular_joint_definition(movable=True),
            cross_section_areas=1.0,
            young_moduli=1.0,
            condition_method=method,
        ),
    }
    # Exact rejects the singular joint (+inf); the estimate accepts it (-inf rejection).
    # An evaluator that drops the option gives the exact result for both calls.
    for name, evaluate in evaluators.items():
        exact = evaluate("exact")
        with pytest.warns(RuntimeWarning, match="truss conditioning"):
            estimate = evaluate("hager-higham-estimate")
        assert exact.performance is not None, name
        assert estimate.performance is not None, name
        assert exact.physical_feasibility is not None, name
        assert estimate.physical_feasibility is not None, name
        assert exact.physical_feasibility[0, -1] == np.inf, name
        assert np.all(exact.performance == np.inf), name
        assert estimate.physical_feasibility[0, -1] == -np.inf, name
        assert np.all(np.isfinite(estimate.performance)), name
    two_bar = two_bar_definition()
    with pytest.raises(ValueError, match="condition_method"):
        evaluate_truss_bar_properties_fixed_material(
            np.empty((0, 6)),
            two_bar,
            density=7800.0,
            yield_strength=250e6,
            condition_method="estimate",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="condition_method"):
        evaluate_movable_node_truss(
            np.empty((0, 0)),
            two_bar,
            cross_section_areas=1.0,
            young_moduli=1.0,
            condition_method="estimate",  # type: ignore[arg-type]
        )


def test_stacked_solve_keeps_the_per_design_responses_and_signals() -> None:
    """The stacked solve keeps each design's responses, rejections, and conditioning warnings."""
    designs = [
        [0.03, 0.003, 210e9] * 2,
        [0.03, 0.045, 210e9] * 2,
        [0.03, 0.07, 210e9] * 2,
        [0.03, 0.003, 1.0, 0.03, 0.003, 1e18],
        # Condition between the warning limit 1e12 and 1 / eps: accepted with one warning.
        [0.03, 0.003, 1.0, 0.03, 0.003, 1e13],
        [0.025, 0.004, 150e9, 0.035, 0.002, 250e9],
    ]
    results = {}
    for stacked in (False, True):
        with pytest.warns(RuntimeWarning, match="conditioning") as record:
            results[stacked] = evaluate_truss_bar_properties_fixed_material(
                designs,
                two_bar_definition(),
                density=7800.0,
                yield_strength=250e6,
                stacked_solve=stacked,
            )
        assert sum("conditioning" in str(warning.message) for warning in record) == 1
    default, stacked_result = results[False], results[True]
    assert default.performance is not None and stacked_result.performance is not None
    np.testing.assert_array_equal(stacked_result.physical_feasibility, default.physical_feasibility)
    np.testing.assert_array_equal(
        np.isinf(stacked_result.performance), np.isinf(default.performance)
    )
    assert_allclose(stacked_result.performance[[0, 5]], default.performance[[0, 5]], rtol=1e-12)
    # Row 4 amplifies rounding by its condition number: about 1e13 * 1e-16 = 1e-3.
    assert_allclose(stacked_result.performance[4], default.performance[4], rtol=1e-2)
    # The stacked solve computes exact condition numbers only.
    with pytest.raises(ValueError, match="stacked_solve"):
        evaluate_truss_bar_properties(
            [[1.0, 1.0, 10.0, 1.0, 10.0]],
            _definition(),
            condition_method="hager-higham-estimate",
            stacked_solve=True,
        )


def test_restored_definition_evaluates_new_design() -> None:
    """A pickled and restored definition evaluates a new design with analytic responses."""
    restored = pickle.loads(pickle.dumps(_definition()))
    result = evaluate_truss_bar_properties(
        [[1.0, 1.0, 10.0, 1.0, 10.0]],
        restored,
        material_feasibility_estimator=_FalsyMaterial(),
    )
    # Area pi, force ten, and modulus ten give extension 1/pi; unit density gives mass pi.
    # Tension gives zero buckling demand; thickness equal to radius gives zero deficit.
    assert result.performance is not None
    assert result.physical_feasibility is not None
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
    parameter: str, value: list[list[float | bool]]
) -> None:
    """Invalid source definitions fail at construction, before any empty batch."""
    with pytest.raises(ValueError, match=parameter):
        # Exercise the constructor with the malformed list before any array conversion.
        replace(_definition(), **{parameter: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "parameter", ["node_positions", "node_forces", "prescribed_displacements", "connectivity"]
)
def test_application_inputs_reject_complex_values_before_mechanical_evaluation(
    orthogonal_application: TrussApplicationDefinition, parameter: str
) -> None:
    """Application definitions reject complex source arrays before mechanical evaluation."""
    value = np.asarray(getattr(orthogonal_application, parameter), dtype=complex).copy()
    value[0, 0] += 2.0j
    with pytest.raises(ValueError, match=parameter):
        definition = replace(orthogonal_application, **{parameter: value})
        evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 2.0, 10.0] * 2], definition)


@pytest.mark.parametrize("connectivity", [[[0.0, 2.5], [1.0, 2.0]], [[0, 3], [1, 2]]])
def test_application_connectivity_is_validated_before_length_indexing(
    orthogonal_application: TrussApplicationDefinition, connectivity: list[list[float]]
) -> None:
    """Fractional or out-of-range node indices raise a connectivity error."""
    with pytest.raises(ValueError, match="connectivity"):
        # Integer conversion here would hide the fractional index from the validator.
        definition = replace(
            orthogonal_application,
            connectivity=np.asarray(connectivity),  # type: ignore[arg-type]
        )
        evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 2.0, 10.0] * 2], definition)


def test_material_feasibility_callback_rejects_complex_scores(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Complex material-feasibility scores raise ValueError instead of losing imaginary parts."""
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
    """Invalid fixed-material properties raise for empty and populated batches."""
    with pytest.raises(ValueError, match=name):
        evaluate_truss_bar_properties_fixed_material(
            np.tile([1.0, 0.1, 10.0, 1.0, 0.1, 10.0], (rows, 1)),
            _two_independent_bars(),
            density=invalid if name == "density" else 1.0,
            yield_strength=invalid if name == "yield_strength" else 20.0,
        )


def test_shaped_empty_material_matrices_retain_empty_response_widths() -> None:
    """Empty sample-by-element material matrices are valid for an empty batch."""
    result = evaluate_truss_bar_properties_fixed_material(
        np.empty((0, 6)),
        _two_independent_bars(),
        density=np.empty((0, 2)),
        yield_strength=np.empty((0, 2)),
    )
    assert result.performance is not None
    assert result.physical_feasibility is not None
    assert result.performance.shape == (0, 6)
    assert result.physical_feasibility.shape == (0, 3)


def test_movable_coordinates_fill_nan_and_omit_absent_measures(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """A filled movable coordinate gives unit extensions and omits mass and buckling columns."""
    positions = orthogonal_application.node_positions.copy()
    positions[2, 0] = np.nan
    result = evaluate_movable_node_truss(
        [[1.0]],
        replace(orthogonal_application, node_positions=positions),
        cross_section_areas=1.0,
        young_moduli=10.0,
    )
    assert result.performance is not None
    assert result.physical_feasibility is not None
    assert_allclose(result.performance, [[1.4142135623730951, 10.0, 10.0]], atol=1e-12)
    assert result.metadata == ("displacement_in_load_direction", "stress[0]", "stress[1]")
    np.testing.assert_array_equal(result.physical_feasibility, [[-np.inf]])


def test_movable_node_positions_fill_nan_coordinates_in_row_order() -> None:
    """Each design fills the NaN coordinates in row-major order."""
    definition = _definition_from_lists(
        # Case A of the reference vector file G284-movable-node-positions.json.
        [[0.0, np.nan], [np.nan, 2.0], [np.nan, np.nan]],
        [[True, True], [False, False], [False, False]],
        np.zeros((3, 2)),
        [[0, 1], [1, 2]],
    )
    # Row-major order fills node 0 column 1, node 1 column 0, then node 2 columns 0 and 1.
    positions = movable_node_positions([[1.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0]], definition)
    np.testing.assert_array_equal(
        positions,
        [[[0.0, 1.0], [3.0, 2.0], [4.0, 5.0]], [[0.0, 6.0], [7.0, 2.0], [8.0, 9.0]]],
    )
    with pytest.raises(ValueError, match="one finite value per movable node coordinate"):
        movable_node_positions([[1.0, 3.0, 4.0]], definition)


@pytest.mark.parametrize("complex_parameter", ["node_positions", "designs"])
def test_movable_node_inputs_reject_complex_coordinates(
    orthogonal_application: TrussApplicationDefinition, complex_parameter: str
) -> None:
    """Complex base or replacement coordinates raise ValueError."""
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
    """Collapsed and mechanism rows are rejected even under lower-only performance limits."""
    definition = _movable_bar()

    def responses(designs: np.ndarray) -> MappingResult:
        """Evaluate the bar with area two, modulus 100, and density three."""
        return evaluate_movable_node_truss(
            designs, definition, cross_section_areas=2.0, young_moduli=100.0, density=3.0
        )

    # Check that the mapping accepts a nested list of designs before truss evaluation.
    mapped = CallableMapping(responses).response(
        [[2.0, 0.0], [0.0, 0.0], [0.0, 2.0]]  # type: ignore[arg-type]
    )
    assert mapped.performance is not None
    assert mapped.physical_feasibility is not None
    assert_allclose(mapped.performance[0], [0.1, 12.0, 5.0], atol=1e-12)
    assert np.isposinf(mapped.performance[1:]).all()
    # A lower-only limit counts +inf performance as satisfied. The +inf rejection
    # deficit still rejects row 1 (collapsed) and row 2 (mechanism).
    performance_deficit, _ = measure_to_deficit(
        mapped.performance, lower_limit=[0.05, 10.0, 1.0], upper_limit=np.inf
    )
    physical_deficit, _ = measure_to_deficit(mapped.physical_feasibility)
    labels, scores = deficit_to_label_score(np.hstack((performance_deficit, physical_deficit)))
    np.testing.assert_array_equal(labels, [True, False, False])
    assert scores[0] < 0.0
    assert np.isposinf(physical_deficit[1:]).all()


def test_empty_movable_truss_declares_the_supplied_measure_columns() -> None:
    """An empty batch declares the displacement, stress, and rejection columns."""
    responses = evaluate_movable_node_truss(
        np.empty((0, 2)), _movable_bar(), cross_section_areas=2.0, young_moduli=100.0
    )
    assert responses.performance is not None
    assert responses.physical_feasibility is not None
    assert responses.performance.shape == (0, 2)
    assert responses.physical_feasibility.shape == (0, 1)
    assert responses.metadata == ("displacement_in_load_direction", "stress[0]")


def test_unrepresentable_mass_is_not_a_structural_rejection() -> None:
    """An overflowing mass raises a range error, not a structural rejection."""
    with np.errstate(over="raise"), pytest.raises(ValueError, match="mass") as failure:
        evaluate_movable_node_truss(
            [[2.0, 0.0]],
            _movable_bar(),
            cross_section_areas=2.0,
            young_moduli=100.0,
            density=1e308,
        )
    assert not isinstance(failure.value, TrussDesignRejectedError)


def test_unrepresentable_displacement_is_not_a_structural_rejection() -> None:
    """An unrepresentable displacement raises a range error, not a structural rejection."""
    definition = _definition_from_lists(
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
