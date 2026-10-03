"""Analytic truss boundary, range, reuse and owned plotting failure behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import pickle
from dataclasses import replace

import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.testing import assert_allclose

from designopt.core.resources import ResourceBudgetPolicy
from designopt.truss import (
    PreparedTrussApplication,
    TrussApplicationDefinition,
    TrussGeometry,
    TrussModel,
    TrussWorkPolicy,
    analyze_truss,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_dependent_material,
    evaluate_truss_bar_properties_fixed_material,
    prepare_truss_geometry,
    truss_stress,
    two_bar_continuous_area_stiffness,
    two_bar_continuous_stiffness,
)
from designopt.truss._numerics import positive_product_quotient, require_available_values
from designopt.truss.plotting import plot_truss_deformation, plot_truss_element_response


def _definition() -> TrussApplicationDefinition:
    """Return a unit bar carrying tensile force ten with one free coordinate."""
    return TrussApplicationDefinition(
        [[0.0, 0.0], [1.0, 0.0]], [[True, True], [False, True]], [[0.0, 0.0], [10.0, 0.0]], [[0, 1]]
    )


def _sensitive_model(independent_bars: int) -> TrussModel:
    """Append independent supported bars to two distinct nearly parallel directions."""
    positions = [[-1.0, 0.0], [1.0, 0.0], [0.0, 1e-7]]
    connectivity = [[0, 2], [1, 2]]
    supports = [[True, True], [True, True], [False, False]]
    for index in range(independent_bars):
        first = len(positions)
        positions.extend([[3.0 + 2 * index, 0.0], [4.0 + 2 * index, 0.0]])
        connectivity.append([first, first + 1])
        supports.extend([[True, True], [False, True]])
    return TrussModel(positions, connectivity, 1.0, 1.0, np.zeros((len(positions), 2)), supports)


@pytest.mark.parametrize("independent_bars", [0, 511])
def test_independent_supported_augmentation_preserves_sensitive_rigidity(
    independent_bars: int,
) -> None:
    """An unchanged resolved subsystem remains qualified beyond the old sparse switch."""
    with pytest.warns(RuntimeWarning, match="conditioning"):
        result = analyze_truss(_sensitive_model(independent_bars))
    assert_allclose(result.displacements, 0.0, atol=1e-12)
    assert result.equilibrium_backward_error <= 1e-8


def test_geometry_derives_lengths_and_reuses_changed_materials() -> None:
    """A validated cache computes unit length and cannot accept forged derived fields."""
    definition = _definition()
    model = TrussModel(
        definition.node_positions,
        definition.connectivity,
        1.0,
        100.0,
        definition.node_forces,
        definition.prescribed_displacements,
    )
    geometry = prepare_truss_geometry(model)
    assert_allclose(geometry.lengths, [1.0], atol=1e-12)
    with pytest.raises((TypeError, ValueError), match="lengths"):
        replace(geometry, lengths=np.array([2.0]))
    first = analyze_truss(model, geometry=geometry)
    second = analyze_truss(replace(model, young_moduli=np.array([200.0])), geometry=geometry)
    assert_allclose(first.displacements[1, 0], 0.1, atol=1e-12)
    assert_allclose(second.displacements[1, 0], 0.05, atol=1e-12)
    with pytest.raises(ValueError, match="geometry"):
        analyze_truss(
            replace(model, node_positions=np.array([[0.0, 0.0], [2.0, 0.0]])), geometry=geometry
        )


@pytest.mark.parametrize("independent_bars", [0, 511])
def test_unloaded_parallel_mechanism_is_rejected_with_independent_augmentation(
    independent_bars: int,
) -> None:
    """Unloaded genuine mechanisms remain invalid on either side of the old size switch."""
    model = _sensitive_model(independent_bars)
    positions = model.node_positions.copy()
    positions[2] = [0.0, 0.0]
    with pytest.raises(ValueError, match="mechanism"):
        analyze_truss(replace(model, node_positions=positions))


def test_prepared_geometry_rebuilds_response_for_changed_loads() -> None:
    """Changed physical loads cannot reuse the previous numerical solution."""
    definition = _definition()
    model = TrussModel(
        definition.node_positions,
        definition.connectivity,
        1.0,
        100.0,
        definition.node_forces,
        definition.prescribed_displacements,
    )
    geometry = prepare_truss_geometry(model)
    changed = replace(model, node_forces=np.array([[0.0, 0.0], [20.0, 0.0]]))
    reused = analyze_truss(changed, geometry=geometry)
    fresh = analyze_truss(changed)
    assert_allclose(reused.displacements, fresh.displacements, rtol=1e-12, atol=1e-12)
    assert_allclose(reused.displacements[1, 0], 0.2, atol=1e-12)
    assert_allclose(reused.stress, [20.0], atol=1e-12)
    with pytest.raises(ValueError, match="work_policy"):
        analyze_truss(changed, geometry=geometry, work_policy=TrussWorkPolicy(batch_size=1))


class _FalsyMaterial:
    """Supply an infeasible material score even though Boolean conversion is false."""

    def __bool__(self) -> bool:
        return False

    def __call__(self, modulus: np.ndarray, density: np.ndarray) -> np.ndarray:
        return np.ones_like(modulus)


@pytest.mark.parametrize("rows", [0, 1])
def test_supplied_falsy_material_has_its_own_retained_channel(rows: int) -> None:
    """Presence controls both empty and populated feasibility widths."""
    result = evaluate_truss_bar_properties(
        np.tile([1.0, 1.0, 10.0, 1.0, 10.0], (rows, 1)),
        _definition(),
        material_feasibility_estimator=_FalsyMaterial(),
    )
    assert result.physical_feasibility.shape == (rows, 2)
    assert_allclose(result.physical_feasibility[:, 1], np.ones(rows), atol=1e-12)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_continuous_constant_bars_preserve_representable_extreme_stiffness(scale: float) -> None:
    """Each constant bar has E*A/L=scale despite unrepresentable intermediate E*A."""
    result = two_bar_continuous_stiffness(
        [[scale] * 8], lengths=(scale, scale), interpolation_points=5
    )
    assert_allclose(result, [2.0 * scale], rtol=1e-12, atol=0.0)
    fixed = two_bar_continuous_area_stiffness(
        [[scale] * 4],
        lengths=(scale, scale),
        young_moduli=(scale, scale),
        interpolation_points=5,
    )
    assert_allclose(fixed, [2.0 * scale], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_positive_product_quotient_avoids_unrepresentable_intermediate_product(
    scale: float,
) -> None:
    """Binary exponent arithmetic retains a representable final scaled product."""
    result = positive_product_quotient((scale, [scale, 2.0 * scale]), (scale,), name="area")
    assert_allclose(result, [scale, 2.0 * scale], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_positive_product_quotient_rejects_truly_unrepresentable_nonzero_result(
    scale: float,
) -> None:
    """Final overflow and underflow fail instead of becoming infinity or spurious zero."""
    with pytest.raises(ValueError, match="area"):
        positive_product_quotient((scale, scale), name="area")


def test_positive_product_quotient_preserves_zero_through_extreme_factor_ranges() -> None:
    """A genuine zero demand stays zero even when its other factors would overflow."""
    result = positive_product_quotient(
        (0.0, 1e308, 1e308), (1e-308,), name="demand", allow_zero=True
    )
    assert_allclose(result, 0.0, atol=1e-12)


def test_positive_product_quotient_does_not_hide_available_overflow_with_zero_rows() -> None:
    """An adjacent zero numerator cannot excuse an unrepresentable nonzero channel."""
    with pytest.raises(ValueError, match="demand"):
        positive_product_quotient(([0.0, 1.0], 1e308, 1e308), name="demand", allow_zero=True)


def test_positive_product_quotient_retains_representable_subnormal_values() -> None:
    """A subnormal final quantity survives cancellation of extreme material factors."""
    result = positive_product_quotient((1e-308, 1e-200), (1e-200,), name="area")
    assert_allclose(result, 1e-308, rtol=1e-12, atol=0.0)


def test_response_qualification_preserves_only_explicit_absent_sentinels() -> None:
    """Absent mass can remain negative infinity without permitting invalid available values."""
    result = require_available_values([[1.0, -np.inf]], name="response", allow_absent=True)
    assert_allclose(result[:, 0], [1.0], atol=1e-12)
    assert np.isneginf(result[0, 1])
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="response"):
            require_available_values([[value]], name="response")
    for value in (np.nan, np.inf):
        with pytest.raises(ValueError, match="response"):
            require_available_values([[value]], name="response", allow_absent=True)


def test_thin_tube_cancellation_does_not_erase_mass() -> None:
    """A thickness below radius spacing retains its analytic first-order tube area."""
    definition = replace(_definition(), node_forces=np.zeros((2, 2)))
    result = evaluate_truss_bar_properties([[1.0, 1e-20, 1.0, 1.0, 1.0]], definition)
    assert_allclose(result.performance[0, 1], 2e-20 * np.pi, rtol=1e-12, atol=0.0)
    assert "stress_to_yield_ratio[0]" in result.performance_names


def test_unrepresentable_available_mass_and_stress_fail_explicitly() -> None:
    """Produced available channels cannot contain infinity."""
    with pytest.raises(ValueError, match="mass"):
        evaluate_movable_node_truss(
            np.empty((1, 0)),
            _definition(),
            cross_section_areas=2.0,
            young_moduli=10.0,
            density=1e308,
            available_measures_only=True,
        )
    with pytest.raises(ValueError, match="stress"):
        truss_stress([[-1e308, 1e308]], 1e-308)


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
    """Invalid physical definitions fail at construction, without relying on a sample loop."""
    with pytest.raises(ValueError, match=parameter):
        replace(_definition(), **{parameter: value})


def test_work_policy_rejects_assembly_and_result_estimates() -> None:
    """Small configured limits reject planned owned memory before broad allocation."""
    with pytest.raises(OverflowError, match="truss assembly"):
        TrussGeometry(
            [[0.0, 0.0], [1.0, 0.0]],
            [[0, 1]],
            work_policy=TrussWorkPolicy(ResourceBudgetPolicy(maximum_memory_estimate_bytes=100)),
        )
    with pytest.raises(OverflowError, match="truss batch"):
        evaluate_truss_bar_properties(
            np.tile([1.0] * 5, (30, 1)),
            _definition(),
            work_policy=TrussWorkPolicy(ResourceBudgetPolicy(maximum_memory_estimate_bytes=2000)),
        )


def test_prepared_chunked_wrappers_forward_material_feasibility() -> None:
    """Both convenience paths retain the collaborator and agree with full property rows."""
    context = PreparedTrussApplication(_definition(), TrussWorkPolicy(batch_size=1))
    designs = [[1.0, 1.0, 10.0], [2.0, 1.0, 20.0]]
    expected = context.evaluate(
        [[1.0, 1.0, 10.0, 1.0, 10.0], [2.0, 1.0, 20.0, 1.0, 10.0]],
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
        assert result.work_policy.batch_size == 1
        assert result.owned_memory_estimate_bytes > result.performance.nbytes
    assert pickle.loads(pickle.dumps(context)) == context


def test_conditioning_diagnostic_does_not_mutate_legacy_random_state() -> None:
    """Large-system deterministic condition probes preserve legacy global RNG state."""
    before = np.random.get_state()
    with pytest.warns(RuntimeWarning, match="conditioning"):
        analyze_truss(_sensitive_model(40))
    after = np.random.get_state()
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize("response_plot", [False, True])
def test_failed_borrowed_axes_plot_preserves_caller_artist_and_limits(response_plot: bool) -> None:
    """A late invalid marker leaves the caller's line and view intact."""
    figure = Figure()
    axes = figure.subplots()
    (caller,) = axes.plot([0.0, 1.0], [3.0, 4.0])
    axes.set_xlim(-4.0, 5.0)
    axes.set_ylim(-7.0, 9.0)
    try:
        with pytest.raises(ValueError, match="markevery"):
            if response_plot:
                plot_truss_element_response(
                    axes, [[0.0, 0.0], [1.0, 0.0]], [[0, 1]], [1.0], plot_options={"markevery": 0}
                )
            else:
                plot_truss_deformation(
                    axes, [[0.0, 0.0], [1.0, 0.0]], [[0, 1]], truss_options={"markevery": 0}
                )
        assert caller in axes.lines
        assert_allclose(axes.get_xlim(), [-4.0, 5.0], atol=1e-12)
        assert_allclose(axes.get_ylim(), [-7.0, 9.0], atol=1e-12)
        assert not axes.collections
    finally:
        figure.clear()
