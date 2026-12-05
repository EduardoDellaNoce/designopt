# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the direct-stiffness truss solver and the strain and stress functions.

Rigidity tests separate structural mechanisms from ill-conditioning.
"""

from __future__ import annotations

import pickle
import warnings
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.truss import (
    TrussDesignRejectedError,
    TrussModel,
    analyze_truss,
    prepare_truss_geometry,
    truss_strain,
    truss_stress,
)


def _unit_bar_model() -> TrussModel:
    """Return a unit bar with E*A = 100 and one free axial coordinate under force ten."""
    return TrussModel(
        [[0.0, 0.0], [1.0, 0.0]],
        [[0, 1]],
        1.0,
        100.0,
        [[0.0, 0.0], [10.0, 0.0]],
        [[True, True], [False, True]],
    )


def _orthogonal_bars(prescribed_displacements: np.ndarray) -> TrussModel:
    """Return two orthogonal unit bars with E*A = 10 that restrain node 2 under force (10, 10).

    Parameters
    ----------
    prescribed_displacements : np.ndarray
        Boolean supports, or real displacements with NaN marking free coordinates.
    """
    return TrussModel(
        [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        [[0, 2], [1, 2]],
        1.0,
        10.0,
        [[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]],
        prescribed_displacements,
    )


def _sensitive_model(independent_bars: int) -> TrussModel:
    """Return two nearly parallel supported bars plus independent supported unit bars."""
    positions = [[-1.0, 0.0], [1.0, 0.0], [0.0, 1e-7]]
    connectivity = [[0, 2], [1, 2]]
    supports = [[True, True], [True, True], [False, False]]
    # Each appended bar adds a separate stiffness block; the weak transverse stiffness stays.
    for index in range(independent_bars):
        first = len(positions)
        positions.extend([[3.0 + 2 * index, 0.0], [4.0 + 2 * index, 0.0]])
        connectivity.append([first, first + 1])
        supports.extend([[True, True], [False, True]])
    return TrussModel(positions, connectivity, 1.0, 1.0, np.zeros((len(positions), 2)), supports)


def _braced_lattice(columns: int, rows: int, *, pin_and_roller: bool) -> TrussModel:
    """Return a unit-spaced braced lattice with E*A = 1 and a downward unit load at the last node.

    Parameters
    ----------
    pin_and_roller : bool
        True pins node 0 and holds the last bottom-row node vertically.
        False fixes every node of the left column.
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
    """Solve K_ff u_f = f_f densely for a model with zero prescribed displacements."""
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
    """One supported bar gives the analytic extension, reaction, force, strain, and stress."""
    model = TrussModel(
        node_positions=np.array([[0.0], [2.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=np.array([2.0]),
        young_moduli=np.array([100.0]),
        node_forces=np.array([[0.0], [10.0]]),
        prescribed_displacements=np.array([[0.0], [np.nan]]),
    )
    result = analyze_truss(model)
    # E*A/L = 100, so force ten gives extension 0.1; tension ten on area two gives stress 5.
    assert_allclose(result.displacements, [[0.0], [0.1]])
    assert_allclose(result.reactions, [[-10.0], [0.0]])
    assert_allclose(result.axial_force, [10.0])
    assert_allclose(result.strain, [0.05])
    assert_allclose(result.stress, [5.0])


def test_prescribed_extension_gives_analytic_reactions_strain_and_stress() -> None:
    """A prescribed extension gives analytic support reactions, geometric strain, and stress."""
    model = TrussModel(
        node_positions=np.array([[0.0], [1.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=2.0,
        young_moduli=10.0,
        node_forces=np.zeros((2, 1)),
        prescribed_displacements=np.array([[0.0], [0.1]]),
    )
    result = analyze_truss(model)
    # Strain 0.1 times modulus ten times area two gives tension two at each support.
    assert_allclose(result.reactions, [[-2.0], [2.0]])
    assert_allclose(
        truss_strain(model.node_positions, result.displacements, model.connectivity), [0.1]
    )
    assert_allclose(truss_stress(result.axial_force, 2.0), [1.0])


def test_large_chain_with_element_properties() -> None:
    """A 500-node chain uses each element's stiffness in its sparse equilibrium response."""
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

    # Series bars carry the same unit force; each adds the extension L/(E*A) with L = 1.
    expected_displacement = np.concatenate(
        ([0.0], np.cumsum(1.0 / (cross_section_areas * young_moduli))),
    ).reshape(-1, 1)
    assert_allclose(result.displacements, expected_displacement, rtol=1e-10)
    assert_allclose(result.reactions[0, 0], -1.0, atol=1e-10)
    assert_allclose(result.reactions[1:], np.zeros((n_node - 1, 1)), atol=1e-10)
    assert_allclose(result.axial_force, np.ones(n_node - 1), atol=1e-10)


def test_inclined_two_dimensional_bar() -> None:
    """An inclined two-dimensional bar gives the analytic projected-stiffness response."""
    model = TrussModel(
        node_positions=np.array([[0.0, 0.0], [1.0, 1.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=np.array(1.0),
        young_moduli=np.array(1.0),
        node_forces=np.array([[0.0, 0.0], [1.0, 0.0]]),
        prescribed_displacements=np.array([[True, True], [False, True]]),
    )

    result = analyze_truss(model)

    # A unit x load needs tension sqrt(2). Projection onto x halves the axial stiffness,
    # so x moves 2*sqrt(2). With unit modulus, the strain equals the stress.
    assert_allclose(result.displacements, [[0.0, 0.0], [2 * np.sqrt(2), 0.0]], atol=1e-12)
    assert_allclose(result.reactions, [[-1.0, -1.0], [0.0, 1.0]], atol=1e-12)
    assert_allclose(result.axial_force, [np.sqrt(2)], atol=1e-12)
    assert_allclose(result.stress, [np.sqrt(2)], atol=1e-12)
    assert_allclose(result.strain, [np.sqrt(2)], atol=1e-12)


def test_reaction_includes_load_applied_to_fixed_degree() -> None:
    """Support reactions include loads applied at fixed coordinates."""
    model = TrussModel(
        node_positions=np.array([[0.0], [1.0]]),
        connectivity=np.array([[0, 1]]),
        cross_section_areas=np.array(1.0),
        young_moduli=np.array(1.0),
        node_forces=np.array([[5.0], [1.0]]),
        prescribed_displacements=np.array([[True], [False]]),
    )

    result = analyze_truss(model)

    # Reaction = internal force minus applied force = -1 - 5 at the fixed coordinate.
    assert_allclose(result.reactions, [[-6.0], [0.0]], atol=1e-12)


@pytest.mark.parametrize("boolean_supports", [False, True])
def test_real_numeric_and_boolean_supports_keep_the_two_bar_response(
    boolean_supports: bool,
) -> None:
    """NaN free-coordinate markers and Boolean supports give the same two-bar response."""
    prescribed = (
        [[True, True], [True, True], [False, False]]
        if boolean_supports
        else [[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]]
    )
    # Each bar restrains one coordinate: force ten over stiffness ten gives unit motion.
    result = analyze_truss(_orthogonal_bars(prescribed))
    assert_allclose(result.displacements, [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], atol=1e-12)
    assert_allclose(result.stress, [10.0, 10.0], atol=1e-12)


def test_series_bars_return_analytic_displacements_and_finite_conditioning() -> None:
    """Three series bars give analytic responses and finite equilibrium diagnostics."""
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
    # Each unit bar has E*A = 8, so force eight extends it by one.
    assert_allclose(result.displacements, [[0.0], [1.0], [2.0], [3.0]], atol=1e-12)
    assert_allclose(result.reactions, [[-8.0], [0.0], [0.0], [0.0]], atol=1e-12)
    assert_allclose(result.stress, [4.0, 4.0, 4.0], atol=1e-12)
    assert np.isfinite(result.condition_number)
    assert result.condition_number >= 1.0
    assert result.equilibrium_backward_error <= 1e-10


@pytest.mark.parametrize("number_bars", [40, 110])
def test_series_bar_condition_number_includes_every_inverse_column(number_bars: int) -> None:
    """The exact condition number of a bar chain is 2n(n+1) on the dense and sparse paths."""
    forces = np.zeros((number_bars + 1, 1))
    forces[-1] = 1.0
    supports = np.zeros((number_bars + 1, 1), dtype=np.bool_)
    supports[0] = True
    result = analyze_truss(
        TrussModel(
            np.arange(number_bars + 1).reshape(-1, 1),
            np.column_stack((np.arange(number_bars), np.arange(1, number_bars + 1))),
            1.0,
            1.0,
            forces,
            supports,
        )
    )
    # The free inverse stiffness has entries min(i, j) (one-based): its largest column
    # sum is n(n+1)/2, and the stiffness one-norm is four.
    assert_allclose(result.condition_number, 2 * number_bars * (number_bars + 1), rtol=1e-11)


@pytest.mark.parametrize("number_bars", [40, 110])
def test_estimated_condition_number_is_exact_for_a_nonnegative_inverse(number_bars: int) -> None:
    """The Hager-Higham estimate is exact for a nonnegative inverse and keeps the response."""
    forces = np.zeros((number_bars + 1, 1))
    forces[-1] = 1.0
    supports = np.zeros((number_bars + 1, 1), dtype=np.bool_)
    supports[0] = True
    model = TrussModel(
        np.arange(number_bars + 1).reshape(-1, 1),
        np.column_stack((np.arange(number_bars), np.arange(1, number_bars + 1))),
        1.0,
        1.0,
        forces,
        supports,
    )
    exact = analyze_truss(model)
    estimate = analyze_truss(model, condition_method="hager-higham-estimate")
    assert exact.condition_method == "exact"
    assert estimate.condition_method == "hager-higham-estimate"
    # With a nonnegative inverse, the first gradient is the column-sum vector, so the
    # second step picks the largest column and the estimate equals the exact one-norm.
    assert_allclose(estimate.condition_number, 2 * number_bars * (number_bars + 1), rtol=1e-11)
    np.testing.assert_array_equal(estimate.displacements, exact.displacements)


@pytest.mark.parametrize(
    "columns,rows,pin_and_roller",
    [(3, 3, False), (6, 4, True), (30, 5, False)],
    ids=["fixed-left-3x3", "pin-roller-6x4", "sparse-fixed-left-30x5"],
)
def test_estimated_condition_number_is_a_lower_bound(
    columns: int, rows: int, pin_and_roller: bool
) -> None:
    """The Hager-Higham estimate never exceeds the exact condition number."""
    model = _braced_lattice(columns, rows, pin_and_roller=pin_and_roller)
    exact = analyze_truss(model)
    estimate = analyze_truss(model, condition_method="hager-higham-estimate")
    # Each estimate candidate is norm_1(K^-1 x) / norm_1(x), which the exact norm bounds.
    # The lattice inverse has entries of both signs, unlike the chain above.
    assert 1.0 <= estimate.condition_number <= exact.condition_number * (1.0 + 1e-12)


def test_unknown_condition_method_is_rejected() -> None:
    """An unknown condition-method name raises ValueError instead of selecting a method."""
    with pytest.raises(ValueError, match="condition_method"):
        analyze_truss(_unit_bar_model(), condition_method="estimate")  # type: ignore[arg-type]


@pytest.mark.parametrize("independent_bars", [0, 248])
def test_locally_singular_joint_is_rejected_among_independent_supported_bars(
    independent_bars: int,
) -> None:
    """A locally singular joint is rejected on both storage paths, even with zero loads."""
    # Three almost parallel bars restrain the joint at the origin. The scaled condition
    # exceeds 1 / eps, although the compatibility keeps full numerical column rank.
    far_end = np.array(
        [
            [0.5773502708090863, 0.57735027817002471, 0.57735025858976619],
            [0.57735025416166819, 0.57735028003905997, 0.57735027336814893],
            [0.57735026817129842, 0.5773502593204648, 0.57735028007711386],
        ]
    )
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
    # Zero loads give a zero force residual, so the residual alone cannot certify a response.
    with pytest.raises(TrussDesignRejectedError, match=r"singular|positive definite"):
        analyze_truss(TrussModel(nodes, connectivity, 1.0, 1.0, np.zeros_like(nodes), supports))


def test_translated_unit_bar_keeps_local_response() -> None:
    """A large transverse node translation keeps the local unit-bar response."""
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
    """A resolvable short element far from the origin is solved accurately, not rejected."""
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
    """Equilibrium checks scale with the applied force, so tiny and large loads are accepted."""
    model = TrussModel([[0.0], [1.0]], [[0, 1]], 1.0, 10.0, [[0.0], [load]], [[True], [False]])
    result = analyze_truss(model)
    # Axial stiffness E*A/L = 10, so the displacement is load / 10.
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
    """Rigid braced lattices with nearly unloaded bars are accepted and match a dense solve."""
    model = _braced_lattice(columns, rows, pin_and_roller=pin_and_roller)
    result = analyze_truss(model)
    # Nearly unloaded bars have cancelling force terms, so rounding is large relative to
    # their force. A correct solve must still pass equilibrium and match a dense solve.
    reference = _dense_displacements(model)
    assert_allclose(
        result.displacements, reference, rtol=0.0, atol=1e-12 * np.max(np.abs(reference))
    )
    assert result.equilibrium_backward_error <= 1e-12


def test_zero_length_element_is_rejected() -> None:
    """Coincident endpoints raise TrussDesignRejectedError, not a range error."""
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
    """An unsupported displacement coordinate is rejected as a singular mechanism."""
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
    """One inclined bar with two free coordinates is rejected as a mechanism for any load."""
    model = TrussModel(
        # Transverse motion of the free node gives no first-order axial extension.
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
    """Independent supported bars do not hide an unloaded parallel-bar mechanism."""
    model = _sensitive_model(independent_bars)
    positions = model.node_positions.copy()
    positions[2] = [0.0, 0.0]
    with pytest.raises(ValueError, match="mechanism"):
        analyze_truss(replace(model, node_positions=positions))


@pytest.mark.parametrize("independent_bars", [0, 511])
def test_independent_supported_augmentation_preserves_sensitive_rigidity(
    independent_bars: int,
) -> None:
    """Independent supported bars do not change the rigidity of a sensitive subsystem."""
    with pytest.warns(RuntimeWarning, match="conditioning"):
        # Separate supported subsystems cannot change the rank of the original extension map.
        result = analyze_truss(_sensitive_model(independent_bars))
    assert_allclose(result.displacements, 0.0, atol=1e-12)
    assert result.equilibrium_backward_error <= 1e-8


def test_nearly_parallel_rigid_bars_keep_the_analytic_transverse_response() -> None:
    """Two nearly parallel bars stay rigid and give the analytic transverse response."""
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
    """Orthogonal bars with stiffnesses 1 and 1e-18 stay rigid and report ill-conditioning."""
    model = TrussModel(
        [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        [[0, 2], [1, 2]],
        [1.0, 1.0],
        # Independent bar directions restrain both coordinates despite the stiffness contrast.
        [1.0, 1e-18],
        [[0.0, 0.0], [0.0, 0.0], [1.0, 1e-18]],
        [[True, True], [True, True], [False, False]],
    )
    with pytest.warns(RuntimeWarning, match="conditioning"):
        result = analyze_truss(model)
    assert_allclose(result.displacements[2], [1.0, 1.0], rtol=1e-12, atol=1e-12)
    assert result.condition_number is not None
    assert result.condition_number >= 1e17
    assert result.equilibrium_backward_error <= 1e-10


@pytest.mark.parametrize("condition_method", ["exact", "hager-higham-estimate"])
def test_condition_number_outside_float_range_is_unavailable(
    condition_method: Literal["exact", "hager-higham-estimate"],
) -> None:
    """A condition number that leaves the float64 range is None, with its own warning."""
    model = TrussModel(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [[0, 1], [0, 2]],
        1.0,
        # The scaled rank test passes, but the unscaled condition number is about 1e320.
        [1e-160, 1e160],
        np.zeros((3, 2)),
        [[False, False], [True, True], [True, True]],
    )
    with pytest.warns(RuntimeWarning, match="unavailable"):
        result = analyze_truss(model, condition_method=condition_method)
    assert result.condition_number is None
    assert result.equilibrium_backward_error == 0.0


@pytest.mark.parametrize("scale", [1.0, 1e-9, 1e9])
def test_scalar_condition_number_is_one_at_every_stiffness_scale(scale: float) -> None:
    """One supported axial coordinate has condition number one at every stiffness scale."""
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
    # A scalar stiffness k has condition number abs(k) * abs(1/k) = 1.
    assert_allclose(result.condition_number, 1.0, rtol=1e-12, atol=0.0)
    assert_allclose(result.displacements[1, 0], 0.001, rtol=1e-9, atol=0.0)
    assert result.equilibrium_backward_error <= 1e-8


@pytest.mark.parametrize("scale", [1.0, 1e-9, 1e9])
@pytest.mark.parametrize("second_ratio", [1.0, 4.0])
def test_condition_number_is_invariant_under_uniform_stiffness_scaling(
    scale: float,
    second_ratio: float,
) -> None:
    """Uniform stiffness scaling keeps the condition number of a diagonal bar system."""
    model = TrussModel(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]],
        [[0, 1], [2, 3]],
        1.0,
        [scale, second_ratio * scale],
        # Loads scale with stiffness, so both bars move 0.001.
        [[0.0, 0.0], [scale * 0.001, 0.0], [0.0, 0.0], [second_ratio * scale * 0.001, 0.0]],
        [[True, True], [False, True], [True, True], [False, True]],
    )
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        result = analyze_truss(model)
    assert not any("conditioning" in str(warning.message) for warning in observed)
    # A positive diagonal matrix has one-norm condition max entry / min entry.
    assert_allclose(result.condition_number, second_ratio, rtol=1e-12, atol=0.0)
    assert_allclose(result.displacements[[1, 3], 0], [0.001, 0.001], rtol=1e-9, atol=0.0)
    assert result.equilibrium_backward_error <= 1e-8


@pytest.mark.parametrize("independent_bars", [0, 511])
def test_conditioning_diagnostic_does_not_mutate_legacy_random_state(
    independent_bars: int,
) -> None:
    """The conditioning diagnostic leaves the global NumPy random stream unchanged."""
    before = np.random.get_state()
    try:
        expected_generator = np.random.RandomState()
        expected_generator.set_state(before)
        with pytest.warns(RuntimeWarning, match="conditioning"):
            analyze_truss(_sensitive_model(independent_bars))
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
    """Prepared geometry derives lengths, rejects forged lengths, and reuses changed moduli."""
    model = _unit_bar_model()
    geometry = prepare_truss_geometry(model)
    assert_allclose(geometry.lengths, [1.0], atol=1e-12)
    with pytest.raises((TypeError, ValueError), match="lengths"):
        replace(geometry, lengths=np.array([2.0]))
    first = analyze_truss(model, geometry=geometry)
    second = analyze_truss(replace(model, young_moduli=np.array([200.0])), geometry=geometry)
    assert_allclose(first.displacements[1, 0], 0.1, atol=1e-12)
    # Doubled modulus halves the displacement; the lengths stay the same.
    assert_allclose(second.displacements[1, 0], 0.05, atol=1e-12)
    with pytest.raises(ValueError, match="geometry"):
        analyze_truss(
            replace(model, node_positions=np.array([[0.0, 0.0], [2.0, 0.0]])), geometry=geometry
        )


def test_geometry_stores_read_only_compatibility_that_survives_pickling() -> None:
    """Prepared compatibility matrices are correct, read-only, and survive pickling."""
    model = TrussModel(
        # Unit direction (0.6, 0.8); only the far node's x is free, so the free entry is 0.6.
        [[0.0, 0.0], [3.0, 4.0]],
        [[0, 1]],
        1.0,
        1.0,
        [[0.0, 0.0], [1.0, 0.0]],
        [[True, True], [False, True]],
    )
    geometry = prepare_truss_geometry(model)
    restored = pickle.loads(pickle.dumps(geometry))
    assert restored == geometry
    for prepared in (geometry, restored):
        assert_allclose(prepared.compatibility.toarray(), [[-0.6, -0.8, 0.6, 0.8]], atol=1e-15)
        assert_allclose(prepared.compatibility_magnitude.toarray(), [[0.6, 0.8, 0.6, 0.8]])
        assert prepared.free_compatibility_magnitude is not None
        assert_allclose(prepared.free_compatibility_magnitude.toarray(), [[0.6]], atol=1e-15)
        with pytest.raises(ValueError, match="read-only"):
            prepared.compatibility.data[0] = 1.0
    np.testing.assert_array_equal(
        analyze_truss(model, geometry=restored).displacements,
        analyze_truss(model).displacements,
    )


def test_prepared_geometry_rebuilds_response_for_changed_loads() -> None:
    """Prepared geometry stores no load-dependent response, so changed loads are solved anew."""
    model = _unit_bar_model()
    geometry = prepare_truss_geometry(model)
    changed = replace(model, node_forces=np.array([[0.0, 0.0], [20.0, 0.0]]))
    reused = analyze_truss(changed, geometry=geometry)
    fresh = analyze_truss(changed)
    assert_allclose(reused.displacements, fresh.displacements, rtol=1e-12, atol=1e-12)
    assert_allclose(reused.displacements[1, 0], 0.2, atol=1e-12)
    assert_allclose(reused.stress, [20.0], atol=1e-12)


def test_invalid_connectivity_is_rejected() -> None:
    """Out-of-range node indices raise ValueError at model construction."""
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
    """Fractional, NaN, and infinite node indices raise ValueError before integer conversion."""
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
    """A nonpositive cross-section area raises ValueError at model construction."""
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
    """Complex support arrays raise ValueError instead of conversion to real values."""
    prescribed = np.array([[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]], dtype=complex)
    prescribed[0, 0] = complex(0.0, imaginary_part)
    with pytest.raises(ValueError, match="prescribed_displacements"):
        _orthogonal_bars(prescribed)


def test_stiffness_outside_the_floating_point_range_is_a_value_error() -> None:
    """A stiffness above the float range raises ValueError, not a structural rejection."""
    # E*A/L = 1e400 exceeds the double-precision range.
    model = TrussModel([[0.0], [1.0]], [[0, 1]], 1e200, 1e200, [[0.0], [1.0]], [[True], [False]])
    with pytest.raises(ValueError, match="stiffness") as failure:
        analyze_truss(model)
    assert not isinstance(failure.value, TrussDesignRejectedError)


def test_strain_matches_deformed_length_change() -> None:
    """Geometric strain equals the relative change of the deformed bar length."""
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
    """Zero displacement gives zero geometric strain in every element."""
    node_positions = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
    connectivity = [[0, 1], [1, 2]]

    strain = truss_strain(node_positions, np.zeros((3, 2)), connectivity)

    assert_allclose(strain, [0.0, 0.0], atol=1e-12)


def test_geometric_strain_remains_distinct_from_linear_constitutive_strain() -> None:
    """Transverse motion changes geometric strain but gives no linear axial strain."""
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
    """Stress divides the tension-positive axial force by each element area."""
    stress = truss_stress([20.0, -15.0], [4.0, 3.0])

    assert_allclose(stress, [5.0, -5.0])


def test_strain_rejects_dimension_and_connectivity_errors() -> None:
    """Strain rejects bad displacement dimensions, bad connectivity, and zero lengths."""
    node_positions = [[0.0, 0.0], [1.0, 0.0]]

    with pytest.raises(ValueError, match="node_displacements"):
        truss_strain(node_positions, np.zeros((2, 1)), [[0, 1]])
    with pytest.raises(ValueError, match="connectivity"):
        truss_strain(node_positions, np.zeros((2, 2)), [[0, 2]])
    with pytest.raises(ValueError, match="length"):
        truss_strain(node_positions, np.zeros((2, 2)), [[0, 0]])


def test_stress_rejects_dimension_and_area_errors() -> None:
    """Stress rejects a force matrix and invalid element areas."""
    axial_force = [20.0, -15.0]

    with pytest.raises(ValueError, match="cross_section_areas"):
        truss_stress(axial_force, [2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="cross_section_areas"):
        truss_stress(axial_force, [2.0, 0.0])
    with pytest.raises(ValueError, match="axial_force"):
        truss_stress([[-20.0, 20.0], [15.0, -15.0]], [2.0, 3.0])


def test_stress_that_is_not_finite_raises_value_error() -> None:
    """A stress outside the float range raises ValueError instead of returning infinity."""
    with pytest.raises(ValueError, match="stress"):
        truss_stress([1e308], 1e-308)
