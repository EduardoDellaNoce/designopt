"""Test truss validation, numerical range, geometry reuse, and plotting failure cleanup.

Controlled test data with formula-based expected results expose physical responses across
extreme material scales. Prepared geometry must preserve rigidity checks while rebuilding
responses for new inputs.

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
    """Verify adding independent supported bars preserves an existing sensitive subsystem's
    rigidity result.
    """
    with pytest.warns(RuntimeWarning, match="conditioning"):
        result = analyze_truss(_sensitive_model(independent_bars))
    assert_allclose(result.displacements, 0.0, atol=1e-12)
    assert result.equilibrium_backward_error <= 1e-8


def test_geometry_derives_lengths_and_reuses_changed_materials() -> None:
    """Verify prepared geometry derives unit length and rejects caller-supplied derived data."""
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
    """Verify adding independent supported bars does not hide an unloaded mechanism."""
    model = _sensitive_model(independent_bars)
    positions = model.node_positions.copy()
    positions[2] = [0.0, 0.0]
    with pytest.raises(ValueError, match="mechanism"):
        analyze_truss(replace(model, node_positions=positions))


def test_prepared_geometry_rebuilds_response_for_changed_loads() -> None:
    """Verify prepared geometry rebuilds responses after applied loads change."""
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
    """Return an infeasible material score from a callable object, supporting parentheses calls,
    whose Boolean value is false.
    """

    def __bool__(self) -> bool:
        return False

    def __call__(self, modulus: np.ndarray, density: np.ndarray) -> np.ndarray:
        return np.ones_like(modulus)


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


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_continuous_constant_bars_preserve_representable_extreme_stiffness(scale: float) -> None:
    """Verify each constant bar returns E*A/L=scale without forming an overflowing E*A product."""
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
    """Verify binary exponent arithmetic returns a representable product after extreme-factor
    cancellation.
    """
    result = positive_product_quotient((scale, [scale, 2.0 * scale]), (scale,), name="area")
    assert_allclose(result, [scale, 2.0 * scale], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_positive_product_quotient_rejects_truly_unrepresentable_nonzero_result(
    scale: float,
) -> None:
    """Verify unrepresentable nonzero results raise errors for both overflow and underflow."""
    with pytest.raises(ValueError, match="area"):
        positive_product_quotient((scale, scale), name="area")


def test_positive_product_quotient_preserves_zero_through_extreme_factor_ranges() -> None:
    """Verify genuine zero demands remain zero across extreme factor ranges."""
    result = positive_product_quotient(
        (0.0, 1e308, 1e308), (1e-308,), name="demand", allow_zero=True
    )
    assert_allclose(result, 0.0, atol=1e-12)


def test_positive_product_quotient_does_not_hide_available_overflow_with_zero_rows() -> None:
    """Verify a zero numerator in another row does not hide a nonzero result's overflow."""
    with pytest.raises(ValueError, match="demand"):
        positive_product_quotient(([0.0, 1.0], 1e308, 1e308), name="demand", allow_zero=True)


def test_positive_product_quotient_retains_representable_subnormal_values() -> None:
    """Verify representable subnormal results (nonzero values below the normal floating-point
    magnitude range) survive cancellation of extreme material factors.
    """
    result = positive_product_quotient((1e-308, 1e-200), (1e-200,), name="area")
    assert_allclose(result, 1e-308, rtol=1e-12, atol=0.0)


def test_response_qualification_preserves_only_explicit_absent_sentinels() -> None:
    """Verify explicit absent-measure markers do not permit invalid available values."""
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
    """Verify very thin tubes retain nonzero analytic mass despite radius-rounding limits."""
    definition = replace(_definition(), node_forces=np.zeros((2, 2)))
    result = evaluate_truss_bar_properties([[1.0, 1e-20, 1.0, 1.0, 1.0]], definition)
    assert_allclose(result.performance[0, 1], 2e-20 * np.pi, rtol=1e-12, atol=0.0)
    assert "stress_to_yield_ratio[0]" in result.performance_names


def test_unrepresentable_available_mass_and_stress_fail_explicitly() -> None:
    """Verify unrepresentable available mass or stress raises a contextual range error."""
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
    """Verify invalid source definitions fail at construction even when the evaluation batch is
    empty.
    """
    with pytest.raises(ValueError, match=parameter):
        replace(_definition(), **{parameter: value})


def test_work_policy_rejects_assembly_and_result_estimates() -> None:
    """Verify small work-policy limits reject planned assembly and result allocations."""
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
    """Both material wrappers forward feasibility supplied functions and match full-property
    results.
    """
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


def test_restored_prepared_context_evaluates_new_design() -> None:
    """Verify serialization retains usable geometry, loading, and material-feasibility evaluation.

    A unit solid bar with radius one has area pi. Force ten and modulus ten give extension 1/pi.
    Unit density gives mass pi; yield strength ten gives stress ratio 1/pi.
    Tension gives zero buckling demand, and thickness equal to radius gives zero geometry deficit.
    """
    context = PreparedTrussApplication(_definition(), TrussWorkPolicy(batch_size=1))
    restored = pickle.loads(pickle.dumps(context))
    result = restored.evaluate(
        [[1.0, 1.0, 10.0, 1.0, 10.0]], material_feasibility_estimator=_FalsyMaterial()
    )
    assert_allclose(
        result.performance,
        [[0.3183098861837907, 3.141592653589793, 0.3183098861837907, 0.0]],
        rtol=1e-12,
        atol=1e-12,
    )
    assert_allclose(result.physical_feasibility, [[0.0, 1.0]], rtol=1e-12, atol=1e-12)


def test_conditioning_diagnostic_does_not_mutate_legacy_random_state() -> None:
    """Verify repeatable condition estimates without random draws preserve the global random number
    generator (RNG) state.

    Using fixed probe vectors makes the estimate deterministic: the same operator gives the same
    result without random draws. The diagnostic must therefore leave later draws from the global
    random number generator unchanged.
    """
    before = np.random.get_state()
    try:
        expected_generator = np.random.RandomState()
        expected_generator.set_state(before)
        with pytest.warns(RuntimeWarning, match="conditioning"):
            analyze_truss(_sensitive_model(40))
        assert_allclose(
            np.random.random_sample(4), expected_generator.random_sample(4), rtol=1e-12, atol=1e-12
        )
        assert_allclose(
            np.random.standard_normal(4),
            expected_generator.standard_normal(4),
            rtol=1e-12,
            atol=1e-12,
        )
    finally:
        np.random.set_state(before)


@pytest.mark.parametrize("response_plot", [False, True])
def test_failed_borrowed_axes_plot_preserves_caller_artist_and_limits(response_plot: bool) -> None:
    """Verify a late marker failure preserves the caller's line and axes limits."""
    figure = Figure()
    try:
        axes = figure.subplots()
        (caller,) = axes.plot([0.0, 1.0], [3.0, 4.0])
        axes.set_xlim(-4.0, 5.0)
        axes.set_ylim(-7.0, 9.0)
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
