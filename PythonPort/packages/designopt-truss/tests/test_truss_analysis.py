"""Test the sparse direct-stiffness truss solver and the strain and stress functions.

Analytic bar solutions give the expected displacements, reactions, forces, strain, and stress.
Rigidity tests separate structural mechanisms from ill-conditioning.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.truss import (
    TrussDesignRejectedError,
    TrussModel,
    analyze_truss,
    prepare_truss_geometry,
    truss_strain,
    truss_stress,
)


def _unit_bar_model() -> TrussModel:
    """Return a unit bar with E*A = 100 and one free axial coordinate under tensile force ten."""
    return TrussModel(
        [[0.0, 0.0], [1.0, 0.0]],
        [[0, 1]],
        1.0,
        100.0,
        [[0.0, 0.0], [10.0, 0.0]],
        [[True, True], [False, True]],
    )


def _orthogonal_bars(prescribed_displacements: object) -> TrussModel:
    """Return two orthogonal unit bars with E*A = 10 that restrain node 2 under force (10, 10)."""
    return TrussModel(
        [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        [[0, 2], [1, 2]],
        1.0,
        10.0,
        [[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]],
        prescribed_displacements,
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


def _braced_lattice(columns: int, rows: int, *, pin_and_roller: bool) -> TrussModel:
    """Return a unit-spaced lattice braced by one diagonal per cell, with E*A = 1.

    A downward unit load acts at the last node. ``pin_and_roller`` pins the first node and
    fixes the vertical displacement of the last node of the bottom row. Otherwise, every node
    of the left column is fixed.
    """
    positions = np.array([(x, y) for y in range(rows) for x in range(columns)], dtype=np.float64)
    connectivity = []
    for y in range(rows):
        for x in range(columns):
            node = y * columns + x
            if x + 1 < columns:
                connectivity.append((node, node + 1))
            if y + 1 < rows:
                connectivity.append((node, node + columns))
            if x + 1 < columns and y + 1 < rows:
                connectivity.append((node, node + columns + 1))
    supports = np.zeros(positions.shape, dtype=np.bool_)
    if pin_and_roller:
        supports[0] = True
        supports[columns - 1, 1] = True
    else:
        supports[positions[:, 0] == 0.0] = True
    forces = np.zeros(positions.shape)
    forces[-1, 1] = -1.0
    return TrussModel(positions, connectivity, 1.0, 1.0, forces, supports)


def _dense_displacements(model: TrussModel) -> np.ndarray:
    """Assemble the stiffness matrix densely and solve K_ff u_f = f_f with numpy.linalg.solve.

    Use for models with zero prescribed displacements, so the free equations need no
    prescribed-displacement term.
    """
    positions = model.node_positions
    dimension = positions.shape[1]
    stiffness = np.zeros((positions.size, positions.size))
    for element, (start, end) in enumerate(model.connectivity):
        difference = positions[end] - positions[start]
        length = np.linalg.norm(difference)
        projection = np.concatenate((-difference, difference)) / length
        coordinates = np.concatenate(
            (start * dimension + np.arange(dimension), end * dimension + np.arange(dimension))
        )
        axial_stiffness = model.young_moduli[element] * model.cross_section_areas[element] / length
        stiffness[np.ix_(coordinates, coordinates)] += axial_stiffness * np.outer(
            projection, projection
        )
    free = np.isnan(model.prescribed_displacements.reshape(-1))
    displacements = np.zeros(positions.size)
    displacements[free] = np.linalg.solve(
        stiffness[np.ix_(free, free)], model.node_forces.reshape(-1)[free]
    )
    return displacements.reshape(positions.shape)


def test_one_bar_gives_analytic_extension_forces_strain_and_stress() -> None:
    """Verify tensile displacement, axial force, strain, and stress for one supported bar.

    Axial stiffness E*A/L is 100, so force ten gives extension 0.1.
    The bar carries tension ten, which gives tensile stress five and strain 0.05.
    """
    model = TrussModel(
        node_positions=np.array([[0.0], [2.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=np.array([2.0]),
        young_moduli=np.array([100.0]),
        node_forces=np.array([[0.0], [10.0]]),
        prescribed_displacements=np.array([[0.0], [np.nan]]),
    )
    result = analyze_truss(model)
    assert_allclose(result.displacements, [[0.0], [0.1]])
    assert_allclose(result.reactions, [[-10.0], [0.0]])
    assert_allclose(result.axial_force, [10.0])
    assert_allclose(result.strain, [0.05])
    assert_allclose(result.stress, [5.0])


def test_prescribed_extension_gives_analytic_reactions_strain_and_stress() -> None:
    """Verify support forces and geometric strain for prescribed bar extension.

    Unit length and extension 0.1 give strain 0.1. Modulus ten gives stress one.
    Area two gives tension two and equal-and-opposite reaction forces of magnitude two.
    """
    model = TrussModel(
        node_positions=np.array([[0.0], [1.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=2.0,
        young_moduli=10.0,
        node_forces=np.zeros((2, 1)),
        prescribed_displacements=np.array([[0.0], [0.1]]),
    )
    result = analyze_truss(model)
    assert_allclose(result.reactions, [[-2.0], [2.0]])
    assert_allclose(
        truss_strain(model.node_positions, result.displacements, model.connectivity), [0.1]
    )
    assert_allclose(truss_stress(result.axial_force, 2.0), [1.0])


def test_large_chain_with_element_properties() -> None:
    """Verify a 500-node chain uses each element property in its sparse equilibrium response."""
    n_node = 500
    node_positions = np.arange(n_node, dtype=np.float64).reshape(-1, 1)
    connectivity = np.column_stack(
        (np.arange(n_node - 1), np.arange(1, n_node)),
    )
    prescribed = np.full((n_node, 1), np.nan)
    prescribed[0] = 0.0
    node_forces = np.zeros((n_node, 1))
    node_forces[-1] = 1.0
    cross_section_areas = np.linspace(1.0, 2.0, n_node - 1)
    young_moduli = np.full(n_node - 1, 2.0)

    model = TrussModel(
        node_positions=node_positions,
        connectivity=connectivity,
        cross_section_areas=cross_section_areas,
        young_moduli=young_moduli,
        node_forces=node_forces,
        prescribed_displacements=prescribed,
    )
    result = analyze_truss(model)

    expected_displacement = np.concatenate(
        ([0.0], np.cumsum(1.0 / (cross_section_areas * young_moduli))),
    ).reshape(-1, 1)
    assert_allclose(result.displacements, expected_displacement, rtol=1e-10)
    assert_allclose(result.reactions[0, 0], -1.0, atol=1e-10)
    assert_allclose(result.reactions[1:], np.zeros((n_node - 1, 1)), atol=1e-10)
    assert_allclose(result.axial_force, np.ones(n_node - 1), atol=1e-10)


def test_inclined_two_dimensional_bar() -> None:
    """Verify two-dimensional displacement indexing matches the analytic inclined-bar solution.

    Each degree of freedom (DOF) corresponds to one nodal coordinate. The bar from (0, 0) to
    (1, 1) has unit modulus and area, and only x is free at its end. A unit x load needs axial
    tension sqrt(2) along the bar. Projecting the axial stiffness onto x halves it, so x moves
    2*sqrt(2). With unit modulus, the linear strain equals the stress sqrt(2).
    """
    model = TrussModel(
        node_positions=np.array([[0.0, 0.0], [1.0, 1.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=np.array(1.0),
        young_moduli=np.array(1.0),
        node_forces=np.array([[0.0, 0.0], [1.0, 0.0]]),
        prescribed_displacements=np.array([[True, True], [False, True]]),
    )

    result = analyze_truss(model)

    assert_allclose(result.displacements, [[0.0, 0.0], [2 * np.sqrt(2), 0.0]], atol=1e-12)
    assert_allclose(result.reactions, [[-1.0, -1.0], [0.0, 1.0]], atol=1e-12)
    assert_allclose(result.axial_force, [np.sqrt(2)], atol=1e-12)
    assert_allclose(result.stress, [np.sqrt(2)], atol=1e-12)
    assert_allclose(result.strain, [np.sqrt(2)], atol=1e-12)


def test_reaction_includes_load_applied_to_fixed_degree() -> None:
    """Verify loads applied at fixed coordinates contribute to support reactions."""
    model = TrussModel(
        node_positions=np.array([[0.0], [1.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=np.array(1.0),
        young_moduli=np.array(1.0),
        node_forces=np.array([[5.0], [1.0]]),
        prescribed_displacements=np.array([[True], [False]]),
    )

    result = analyze_truss(model)

    assert_allclose(result.reactions, [[-6.0], [0.0]], atol=1e-12)


@pytest.mark.parametrize("boolean_supports", [False, True])
def test_real_numeric_and_boolean_supports_keep_the_two_bar_response(
    boolean_supports: bool,
) -> None:
    """Verify numeric NaN markers and Boolean supports both give unit extension.

    A degree of freedom (DOF) is one nodal displacement coordinate. NaN marks a free coordinate;
    a True Boolean value fixes it.
    """
    prescribed = (
        [[True, True], [True, True], [False, False]]
        if boolean_supports
        else [[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]]
    )
    result = analyze_truss(_orthogonal_bars(prescribed))
    assert_allclose(result.displacements, [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], atol=1e-12)
    assert_allclose(result.stress, [10.0, 10.0], atol=1e-12)


def test_series_bars_return_analytic_displacements_and_finite_conditioning() -> None:
    """Verify three unit bars with E*A=8 each extend by one under force eight."""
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
    """Verify transverse translation preserves the unit-bar response and length resolution."""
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


def test_short_element_at_large_coordinate_offset_is_resolvable() -> None:
    """Verify a resolvable short element far from the origin returns finite responses."""
    model = TrussModel(
        node_positions=np.array([[1e9], [1e9 + 1e-3]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=np.array(1.0),
        young_moduli=np.array(1.0),
        node_forces=np.array([[0.0], [1.0]]),
        prescribed_displacements=np.array([[True], [False]]),
    )

    result = analyze_truss(model)

    assert_allclose(
        result.displacements,
        [[0.0], [0.001000046730041504]],
        rtol=1e-12,
        atol=1e-15,
    )
    assert_allclose(result.reactions, [[-1.0], [0.0]], atol=1e-12)
    assert_allclose(result.axial_force, [1.0], atol=1e-12)
    assert np.isfinite(result.displacements).all()


@pytest.mark.parametrize("load", [1e-9, 1e9])
def test_equilibrium_acceptance_uses_the_applied_force_scale(load: float) -> None:
    """Verify equilibrium checks use the applied force scale.

    The unit bar keeps axial stiffness E*A/L = 10 for both loads.
    Its displacement is load/10. The equilibrium check uses the applied force magnitude.
    """
    model = TrussModel([[0.0], [1.0]], [[0, 1]], 1.0, 10.0, [[0.0], [load]], [[True], [False]])
    result = analyze_truss(model)
    assert_allclose(result.displacements[1], [0.1 * load], rtol=1e-12, atol=0.0)
    assert_allclose(result.axial_force, [load], rtol=1e-12, atol=0.0)
    assert result.equilibrium_backward_error <= 1e-10


@pytest.mark.parametrize(
    "columns,rows,pin_and_roller",
    [(3, 3, False), (3, 2, True)],
    ids=["fixed-left-3x3", "pin-roller-3x2"],
)
def test_rigid_braced_lattices_are_accepted_and_match_a_dense_solve(
    columns: int, rows: int, pin_and_roller: bool
) -> None:
    """Verify valid rigid lattices with nearly unloaded bars are accepted and accurate.

    Both lattices are rigid, and their one-norm stiffness condition numbers are below 200.
    Several of their bars carry almost no force. The terms of such a bar force cancel, so
    rounding error is large relative to the force itself. A correct solve must still pass the
    componentwise equilibrium checks, and its displacements must agree with an independent
    dense numpy.linalg.solve. Mechanisms stay rejected (see the mechanism tests below).
    """
    model = _braced_lattice(columns, rows, pin_and_roller=pin_and_roller)
    result = analyze_truss(model)
    reference = _dense_displacements(model)
    assert_allclose(
        result.displacements, reference, rtol=0.0, atol=1e-12 * np.max(np.abs(reference))
    )
    assert result.equilibrium_backward_error <= 1e-12


def test_zero_length_element_is_rejected() -> None:
    """Verify coincident endpoints are a typed structural rejection, not a range error."""
    model = TrussModel(
        node_positions=np.array([[0.0], [0.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=np.array(1.0),
        young_moduli=np.array(1.0),
        node_forces=np.array([[0.0], [1.0]]),
        prescribed_displacements=np.array([[True], [False]]),
    )

    with pytest.raises(TrussDesignRejectedError, match="length tolerance"):
        analyze_truss(model)


def test_mechanism_is_rejected_as_singular() -> None:
    """Verify an unsupported displacement coordinate is rejected as a structural mechanism."""
    model = TrussModel(
        node_positions=np.array([[0.0, 0.0], [1.0, 0.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=np.array(1.0),
        young_moduli=np.array(1.0),
        node_forces=np.array([[0.0, 0.0], [0.0, 0.0]]),
        prescribed_displacements=np.array([[True, True], [False, False]]),
    )

    with pytest.raises(ValueError, match="singular"):
        analyze_truss(model)


@pytest.mark.parametrize("load", [(0.0, 0.0), (-3e-9, 2e-9)])
def test_inclined_mechanism_is_rejected_independently_of_load(load: tuple[float, float]) -> None:
    """Verify one inclined bar cannot restrain two independent free coordinates.

    A displacement transverse to that bar produces no first-order axial extension.
    """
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


def test_nearly_parallel_rigid_bars_keep_the_analytic_transverse_response() -> None:
    """Verify two distinct nearly parallel directions remain rigid despite a 1e16 stiffness
    contrast.
    """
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


def test_stable_anisotropy_returns_verified_solution_and_conditioning_diagnostic() -> None:
    """Verify orthogonal bars remain rigid with stiffnesses 1 and 1e-18.

    Independent bar directions restrain both coordinates despite the stiffness contrast.

    The condition number measures sensitivity to small input changes. A large value indicates
    ill-conditioning. The test keeps geometric rigidity separate from this sensitivity and
    verifies the force-balance residual, the remaining equilibrium mismatch.
    """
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


@pytest.mark.parametrize("scale", [1.0, 1e-9, 1e9])
def test_scalar_condition_number_is_one_at_every_stiffness_scale(scale: float) -> None:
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


@pytest.mark.parametrize("scale", [1.0, 1e-9, 1e9])
@pytest.mark.parametrize("second_ratio", [1.0, 4.0])
def test_condition_number_is_invariant_under_uniform_stiffness_scaling(
    scale: float,
    second_ratio: float,
) -> None:
    """Verify diagonal bar systems retain condition one or four at every stiffness scale.

    Scale loads with stiffness to retain a unit-millimetre displacement in both bars.
    The one-norm condition of a positive diagonal matrix is its largest-to-smallest entry ratio.
    """
    model = TrussModel(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]],
        [[0, 1], [2, 3]],
        1.0,
        [scale, second_ratio * scale],
        [[0.0, 0.0], [scale * 0.001, 0.0], [0.0, 0.0], [second_ratio * scale * 0.001, 0.0]],
        [[True, True], [False, True], [True, True], [False, True]],
    )
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        result = analyze_truss(model)
    assert not any("conditioning" in str(warning.message) for warning in observed)
    assert_allclose(result.conditioning_estimate, second_ratio, rtol=1e-12, atol=0.0)
    assert_allclose(result.displacements[[1, 3], 0], [0.001, 0.001], rtol=1e-9, atol=0.0)
    assert result.equilibrium_backward_error <= 1e-8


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


def test_geometry_derives_lengths_and_reuses_changed_materials() -> None:
    """Verify prepared geometry derives unit length and rejects caller-supplied derived data."""
    model = _unit_bar_model()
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


def test_prepared_geometry_rebuilds_response_for_changed_loads() -> None:
    """Verify prepared geometry rebuilds responses after applied loads change."""
    model = _unit_bar_model()
    geometry = prepare_truss_geometry(model)
    changed = replace(model, node_forces=np.array([[0.0, 0.0], [20.0, 0.0]]))
    reused = analyze_truss(changed, geometry=geometry)
    fresh = analyze_truss(changed)
    assert_allclose(reused.displacements, fresh.displacements, rtol=1e-12, atol=1e-12)
    assert_allclose(reused.displacements[1, 0], 0.2, atol=1e-12)
    assert_allclose(reused.stress, [20.0], atol=1e-12)


def test_invalid_connectivity_is_rejected() -> None:
    """Verify out-of-range node indices are rejected before stiffness assembly."""
    with pytest.raises(ValueError, match="connectivity"):
        TrussModel(
            node_positions=np.array([[0.0], [1.0]]),
            connectivity=np.array([[0, 2]]),
            cross_section_areas=np.array(1.0),
            young_moduli=np.array(1.0),
            node_forces=np.array([[0.0], [1.0]]),
            prescribed_displacements=np.array([[True], [False]]),
        )


def test_fractional_and_nonfinite_connectivity_are_rejected() -> None:
    """Verify mechanics functions reject fractional, NaN, or infinite indices before integer
    conversion.
    """
    positions = np.array([[0.0], [1.0]])
    displacements = np.array([[0.0], [0.1]])
    for connectivity in ([[0.0, 1.9]], [[0.0, np.nan]], [[0.0, np.inf]]):
        with pytest.raises(ValueError, match="connectivity"):
            truss_strain(positions, displacements, connectivity)

    with pytest.raises(ValueError, match="connectivity"):
        TrussModel(
            node_positions=positions,
            connectivity=np.array([[0.0, 1.9]]),
            cross_section_areas=1.0,
            young_moduli=1.0,
            node_forces=np.zeros((2, 1)),
            prescribed_displacements=np.array([[0.0], [np.nan]]),
        )


def test_invalid_cross_section_area_is_rejected() -> None:
    """Verify nonpositive cross-section areas are rejected before stiffness assembly."""
    with pytest.raises(ValueError, match="cross_section_areas"):
        TrussModel(
            node_positions=np.array([[0.0], [1.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=np.array(0.0),
            young_moduli=np.array(1.0),
            node_forces=np.array([[0.0], [1.0]]),
            prescribed_displacements=np.array([[True], [False]]),
        )


@pytest.mark.parametrize("imaginary_part", [0.0, 2.0])
def test_complex_prescribed_supports_are_rejected_before_coercion(
    imaginary_part: float,
) -> None:
    """Verify complex support arrays are rejected before conversion to real values."""
    prescribed = np.array([[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]], dtype=complex)
    prescribed[0, 0] = complex(0.0, imaginary_part)
    with pytest.raises(ValueError, match="prescribed_displacements"):
        _orthogonal_bars(prescribed)


def test_stiffness_outside_the_floating_point_range_is_a_value_error() -> None:
    """Verify E=A=1e200 on a unit bar raises ValueError, not a structural rejection.

    The product E*A/L = 1e400 exceeds the double-precision range, which is outside the
    supported input domain.
    """
    model = TrussModel([[0.0], [1.0]], [[0, 1]], 1e200, 1e200, [[0.0], [1.0]], [[True], [False]])
    with pytest.raises(ValueError, match="stiffness") as failure:
        analyze_truss(model)
    assert not isinstance(failure.value, TrussDesignRejectedError)


def test_strain_matches_deformed_length_change() -> None:
    """Verify geometric strain equals relative deformed-length change."""
    node_positions = [[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]]
    node_displacements = [[0.0, 0.0], [0.0, 1.0], [3.0, 0.0]]
    connectivity = [[0, 1], [1, 2]]

    strain = truss_strain(node_positions, node_displacements, connectivity)

    assert_allclose(
        strain,
        [np.sqrt(10) / 3 - 1, np.sqrt(18) / 4 - 1],
        atol=1e-12,
    )


def test_zero_displacement_has_zero_strain() -> None:
    """Verify zero displacement gives zero geometric strain in each element."""
    node_positions = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
    connectivity = [[0, 1], [1, 2]]

    strain = truss_strain(node_positions, np.zeros((3, 2)), connectivity)

    assert_allclose(strain, [0.0, 0.0], atol=1e-12)


def test_geometric_strain_remains_distinct_from_linear_constitutive_strain() -> None:
    """Verify transverse motion changes geometric strain without producing linear axial force."""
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


def test_stress_divides_tension_positive_axial_force_by_element_area() -> None:
    """Verify tension 20 on area 4 gives stress 5 and compression 15 on area 3 gives -5."""
    stress = truss_stress([20.0, -15.0], [4.0, 3.0])

    assert_allclose(stress, [5.0, -5.0])


def test_strain_rejects_dimension_and_connectivity_errors() -> None:
    """Verify strain calculation rejects invalid dimensions, connectivity, and zero lengths."""
    node_positions = [[0.0, 0.0], [1.0, 0.0]]

    with pytest.raises(ValueError, match="node_displacements"):
        truss_strain(node_positions, np.zeros((2, 1)), [[0, 1]])
    with pytest.raises(ValueError, match="connectivity"):
        truss_strain(node_positions, np.zeros((2, 2)), [[0, 2]])
    with pytest.raises(ValueError, match="length"):
        truss_strain(node_positions, np.zeros((2, 2)), [[0, 0]])


def test_stress_rejects_dimension_and_area_errors() -> None:
    """Verify stress calculation rejects a force matrix and invalid element areas."""
    axial_force = [20.0, -15.0]

    with pytest.raises(ValueError, match="cross_section_areas"):
        truss_stress(axial_force, [2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="cross_section_areas"):
        truss_stress(axial_force, [2.0, 0.0])
    with pytest.raises(ValueError, match="axial_force"):
        truss_stress([[-20.0, 20.0], [15.0, -15.0]], [2.0, 3.0])


def test_stress_that_is_not_finite_raises_value_error() -> None:
    """Force 1e308 on area 1e-308 gives a stress outside the floating-point range."""
    with pytest.raises(ValueError, match="stress"):
        truss_stress([1e308], 1e-308)
