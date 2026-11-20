# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the truss application models: tube designs and movable nodes.

Analytic tube areas, masses, stiffnesses, and Euler loads give the expected responses.
Rejected designs and numeric range failures must keep separate signals.
"""

from __future__ import annotations

import pickle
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


@pytest.fixture
def orthogonal_application() -> TrussApplicationDefinition:
    """Return two unit bars restraining a node with equal tensile forces of ten.

    No inputs.

    Returns
    -------
    TrussApplicationDefinition
        Truss geometry, supports, loads, and properties specified above.
    """
    return TrussApplicationDefinition(
        np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        np.array([[True, True], [True, True], [False, False]]),
        np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]]),
        np.array([[0, 2], [1, 2]]),
    )


def _definition() -> TrussApplicationDefinition:
    """Return a unit bar carrying tensile force ten with one free coordinate.

    No inputs.

    Returns
    -------
    TrussApplicationDefinition
        Truss geometry, supports, loads, and properties specified above.
    """
    return TrussApplicationDefinition(
        [[0.0, 0.0], [1.0, 0.0]], [[True, True], [False, True]], [[0.0, 0.0], [10.0, 0.0]], [[0, 1]]
    )


def _two_independent_bars() -> TrussApplicationDefinition:
    """Return two unit bars, each with one free axial coordinate and zero applied load.

    No inputs.

    Returns
    -------
    TrussApplicationDefinition
        Truss geometry, supports, loads, and properties specified above.
    """
    return TrussApplicationDefinition(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]],
        [[True, True], [False, True], [True, True], [False, True]],
        np.zeros((4, 2)),
        [[0, 1], [2, 3]],
    )


def _movable_bar() -> TrussApplicationDefinition:
    """Create one movable axial bar with its transverse coordinate supported.

    No inputs.

    Returns
    -------
    TrussApplicationDefinition
        Truss geometry, supports, loads, and properties specified above.
    """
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
        """Return False to simulate a supplied callback with a false Boolean value.

        No inputs beyond the instance.

        Returns
        -------
        bool
            Always False; the callback remains explicitly supplied.
        """
        return False

    def __call__(self, modulus: np.ndarray, density: np.ndarray) -> np.ndarray:
        """Return one positive, infeasible material score for each modulus entry.

        Parameters
        ----------
        modulus : np.ndarray
            Element modulus matrix; one returned material-feasibility score corresponds to each
            entry.
        density : np.ndarray
            Element density matrix aligned with modulus; the constant-score fixture ignores its
            values.

        Returns
        -------
        np.ndarray
            ``np.ones_like(modulus)``.
        """
        return np.ones_like(modulus)


def test_solid_bars_give_analytic_mass_stress_and_load_displacement(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Verify fixed materials give analytic mass, stress, and displacement.

    Parameters
    ----------
    orthogonal_application : TrussApplicationDefinition
        Fixture containing two supported orthogonal unit bars loaded by force ten in both free
        directions.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Solid unit-radius bars with density two have mass 4*pi and tensile stress ratio 1/pi.

    Regression: Prevent solid-bar application measures from disagreeing with axial equilibrium
    and analytic mass.

    Each bar has area pi and axial stiffness 10*pi. The two orthogonal extensions are 1/pi, so
    their load-direction projection is sqrt(2)/pi. Both bars carry tension and therefore have
    zero compression buckling demand.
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
    """Verify oblique and unloaded cases retain one scalar load-direction displacement column.

    Parameters
    ----------
    load : list[float]
        Case value: ``[3.0, 4.0]``, ``[0.0, 0.0]``.
    expected : float
        Case value: ``1.0 / (2.0 * np.pi)``, ``0.0``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent zero or oblique loads from changing the scalar displacement column contract.
    """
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

    Parameters
    ----------
    scale : float
        Case value: ``1e-200``, ``1.0``, ``1e+200``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A unit solid bar with radius one has area pi. The load scale*pi and the modulus scale give the
    extension scale*pi / (scale*pi) = 1. The squared load underflows to zero at 1e-200 and overflows
    at 1e200, so the projection must scale the forces before it normalizes them.

    Regression: Prevent load normalization from losing displacement accuracy at extreme finite
    force scales.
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
    """Verify Euler buckling demand is positive for compression and zero for tension.

    Parameters
    ----------
    load : float
        Case value: ``-10.0``, ``10.0``.
    expected : float
        Case value: ``4.0 / np.pi ** 3``, ``0.0``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent tensile bars from receiving compression buckling demand.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both bars have length L = sqrt(1.25) m. Equilibrium of the loaded node gives axial forces of
    magnitude 60 kN * L: the lower bar is in compression and the upper bar in tension. A tube
    has outer radius r = 0.03 m and wall t = 0.003 m. Its inner radius is ri = r - t. Its area
    is pi (r**2 - ri**2), and its second moment of area is pi (r**4 - ri**4) / 4. The
    inner-radius terms check the hollow section. Yield strength is 250 MPa and Young's
    modulus is 210 GPa.

    Regression: Prevent hollow tubes from being treated as solid sections in stress and Euler
    buckling ratios.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A wall thicker than its outer radius r has no physical tube. These rows have +inf performance
    and keep their positive thickness - radius deficits. The wall t >= 2r would also give a
    nonpositive area; it must not abort the batch. The last row has valid walls, but its moduli 1
    and 1e18 make the free stiffness numerically singular, so the solve is rejected. Every rejected
    row has +inf in the last, structural-rejection column; for the last row it is the only positive
    deficit. The valid row keeps its finite response.

    Regression: Prevent an impossible tube or rejected solve from aborting valid sibling designs
    or losing rejection signals.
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

    Parameters
    ----------
    orthogonal_application : TrussApplicationDefinition
        Fixture containing two supported orthogonal unit bars loaded by force ten in both free
        directions.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    These finite values are physically impossible designs, not malformed inputs. The element with
    the invalid value gets the geometry deficit +inf. Its row has +inf performance and +inf
    structural rejection. The first row is the solid-bar design of
    test_solid_bars_give_analytic_mass_stress_and_load_displacement and keeps its response.

    Regression: Prevent nonpositive physical properties from rejecting valid sibling rows or
    losing their element deficits.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Radius 1e155 and thickness 1e-155 give the area 2*pi, but the second moment of area is near
    1e310, above the largest double (about 1.8e308). An infinite second moment would give the
    compressed bar zero buckling demand, a false safe signal.

    Regression: Prevent an overflowing section inertia from reporting a false zero buckling
    demand.
    """
    definition = replace(_definition(), node_forces=np.array([[0.0, 0.0], [-10.0, 0.0]]))
    with pytest.raises(ValueError, match="second moment of area") as failure:
        evaluate_truss_bar_properties([[1e155, 1e-155, 10.0, 1.0, 10.0]], definition)
    assert not isinstance(failure.value, TrussDesignRejectedError)


def test_thin_tube_cancellation_does_not_erase_mass() -> None:
    """Verify very thin tubes retain nonzero analytic mass despite radius-rounding limits.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent thin-wall cancellation from erasing nonzero tube mass.
    """
    definition = replace(_definition(), node_forces=np.zeros((2, 2)))
    result = evaluate_truss_bar_properties([[1.0, 1e-20, 1.0, 1.0, 1.0]], definition)
    assert_allclose(result.performance[0, 1], 2e-20 * np.pi, rtol=1e-12, atol=0.0)
    assert "stress_to_yield_ratio[0]" in result.metadata


@pytest.mark.parametrize("rows", [0, 1])
def test_supplied_falsy_material_has_its_own_retained_deficit(rows: int) -> None:
    """Verify supplied feasibility functions contribute output groups for empty and populated
    batches. The material deficit stays separate from the tube geometry deficits,
    including for zero rows.

    Parameters
    ----------
    rows : int
        Case value: ``0``, ``1``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a supplied false-valued material callback from losing its output columns.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent the fixed-material wrapper from dropping material-feasibility results.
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


def test_batch_material_estimator_gives_the_per_design_scores_in_one_call() -> None:
    """Verify that the batch material estimator gives the per-design scores with one call.

    No inputs.

    Returns
    -------
    None
        Regression: Prevent the batch estimator from changing a material score, from being
        called more than once per batch, or from accepting a wrongly shaped result or both
        estimator forms.

    Notes
    -----
    The estimator ``modulus / density - 5`` depends only on its own row, so the batch call and
    the per-design calls must give the same matrix.
    """
    definition = _definition()
    designs = [[1.0, 1.0, 10.0, 1.0, 10.0], [2.0, 1.0, 20.0, 2.0, 10.0]]
    calls: list[int] = []

    def batch(modulus: np.ndarray, density: np.ndarray) -> np.ndarray:
        """Return one score per sample and element and count the calls.

        Parameters
        ----------
        modulus, density : ndarray of shape (n_samples, n_elements)
            Material matrices of the batch.

        Returns
        -------
        ndarray of shape (n_samples, n_elements)
            ``modulus / density - 5``.
        """
        calls.append(len(modulus))
        return modulus / density - 5.0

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
    """Return a truss whose rank decision differs between the exact and estimated methods.

    Parameters
    ----------
    movable : bool, default=False
        True replaces the first coordinate of node 1 with NaN, so a movable-node design of
        one value supplies it. The value ``0.5773502708090863`` restores the fixed geometry.

    Returns
    -------
    TrussApplicationDefinition
        A three-dimensional truss with 251 bars and 251 free coordinates, and zero loads.

    Notes
    -----
    Three almost parallel bars restrain a free joint at the origin, so the scaled stiffness
    condition exceeds ``1 / eps``. 248 independent supported bars surround the joint. The exact
    condition number rejects the design. The Hager-Higham estimate is a lower bound, and on
    this truss it stays below the rank limit, so the design is accepted with a conditioning
    warning (see the README of this package).
    """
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
    """Verify that each evaluator applies the condition-method option and rejects unknown names.

    No inputs.

    Returns
    -------
    None
        Regression: Prevent an evaluator from dropping the condition-method option, or from
        accepting a misspelled method when its batch is empty.

    Notes
    -----
    On the singular-joint truss the exact method rejects the design, so its row holds ``+inf``
    in every performance column and in the structural-rejection column. The estimate accepts
    the design with a conditioning warning, so its row is finite and the rejection column is
    ``-inf``. An evaluator that drops the option gives the exact result for both calls. Unit
    tubes (radius, thickness, and modulus one) keep every response finite under zero loads.
    """
    definition = _singular_joint_definition()
    bars = len(definition.connectivity)
    evaluators = {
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
    for name, evaluate in evaluators.items():
        exact = evaluate("exact")
        with pytest.warns(RuntimeWarning, match="truss conditioning"):
            estimate = evaluate("hager-higham-estimate")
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
    """Verify that the stacked solve keeps the responses, rejections, and warnings of each design.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The rows are a valid two-bar tube, two walls thicker than their radius, a solve that the
    moduli 1 and 1e18 make numerically singular, a solve with moduli 1 and 1e13, and a second
    valid tube. The fifth row has a condition number between the warning limit 1e12 and the
    rank limit ``1 / eps``, so both modes accept it with one conditioning warning. Both modes
    must give the same feasibility matrix and the same rejected rows. The valid rows agree up
    to rounding. The fifth row amplifies rounding by its condition number (about
    ``1e13 * 1e-16 = 1e-3``), so it gets a looser tolerance. The stacked solve computes exact
    condition numbers only, so the estimate is an input error.

    Regression: Prevent the stacked solve from changing a rejection, losing or adding a
    conditioning warning, or moving well-conditioned responses beyond rounding.
    """
    designs = [
        [0.03, 0.003, 210e9] * 2,
        [0.03, 0.045, 210e9] * 2,
        [0.03, 0.07, 210e9] * 2,
        [0.03, 0.003, 1.0, 0.03, 0.003, 1e18],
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
    np.testing.assert_array_equal(stacked_result.physical_feasibility, default.physical_feasibility)
    np.testing.assert_array_equal(
        np.isinf(stacked_result.performance), np.isinf(default.performance)
    )
    assert_allclose(stacked_result.performance[[0, 5]], default.performance[[0, 5]], rtol=1e-12)
    assert_allclose(stacked_result.performance[4], default.performance[4], rtol=1e-2)
    with pytest.raises(ValueError, match="stacked_solve"):
        evaluate_truss_bar_properties(
            [[1.0, 1.0, 10.0, 1.0, 10.0]],
            _definition(),
            condition_method="hager-higham-estimate",
            stacked_solve=True,
        )


def test_restored_definition_evaluates_new_design() -> None:
    """Verify serialization retains usable geometry, loading, and material-feasibility evaluation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A unit solid bar with radius one has area pi. Force ten and modulus ten give extension 1/pi.
    Unit density gives mass pi; yield strength ten gives stress ratio 1/pi. Tension gives zero
    buckling demand, and thickness equal to radius gives zero geometry deficit.

    Regression: Prevent serialized application definitions from losing usable geometry, loads, or
    material evaluation.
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
    parameter: str, value: list[list[float | bool]]
) -> None:
    """Verify invalid source definitions fail at construction even when the evaluation batch is
    empty.

    Parameters
    ----------
    parameter : str
        Case value: ``'node_forces'``, ``'prescribed_displacements'``, ``'connectivity'``.
    value : list[list[float | bool]]
        Case value: ``[[0.0, 0.0], [np.inf, 0.0]]``, ``[[0.0, 0.0], [np.nan, np.inf]]``, ``[[0.0,
        1.5]]``, ``[[0.0, 0.0]]``, ``[[True, True]]``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed source definitions from bypassing construction checks in empty
    workflows.
    """
    with pytest.raises(ValueError, match=parameter):
        replace(_definition(), **{parameter: value})


@pytest.mark.parametrize(
    "parameter", ["node_positions", "node_forces", "prescribed_displacements", "connectivity"]
)
def test_application_inputs_reject_complex_values_before_mechanical_evaluation(
    orthogonal_application: TrussApplicationDefinition, parameter: str
) -> None:
    """Verify application definitions reject complex source arrays before mechanical evaluation.

    Parameters
    ----------
    orthogonal_application : TrussApplicationDefinition
        Fixture containing two supported orthogonal unit bars loaded by force ten in both free
        directions.
    parameter : str
        Case value: ``'node_positions'``, ``'node_forces'``, ``'prescribed_displacements'``,
        ``'connectivity'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent complex application data from being silently converted to real mechanical
    inputs.
    """
    value = np.asarray(getattr(orthogonal_application, parameter), dtype=complex).copy()
    value[0, 0] += 2.0j
    with pytest.raises(ValueError, match=parameter):
        definition = replace(orthogonal_application, **{parameter: value})
        evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 2.0, 10.0] * 2], definition)


@pytest.mark.parametrize("connectivity", [[[0.0, 2.5], [1.0, 2.0]], [[0, 3], [1, 2]]])
def test_application_connectivity_is_validated_before_length_indexing(
    orthogonal_application: TrussApplicationDefinition, connectivity: list[list[float]]
) -> None:
    """Verify fractional or out-of-range node indices raise a connectivity error.

    Parameters
    ----------
    orthogonal_application : TrussApplicationDefinition
        Fixture containing two supported orthogonal unit bars loaded by force ten in both free
        directions.
    connectivity : list[list[float]]
        Case value: ``[[0.0, 2.5], [1.0, 2.0]]``, ``[[0, 3], [1, 2]]``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid connectivity from reaching node-length indexing.
    """
    with pytest.raises(ValueError, match="connectivity"):
        definition = replace(orthogonal_application, connectivity=np.asarray(connectivity))
        evaluate_truss_bar_properties([[1.0, 1.0, 10.0, 2.0, 10.0] * 2], definition)


def test_material_feasibility_callback_rejects_complex_scores(
    orthogonal_application: TrussApplicationDefinition,
) -> None:
    """Verify complex material-feasibility residuals are rejected before real conversion.

    Parameters
    ----------
    orthogonal_application : TrussApplicationDefinition
        Fixture containing two supported orthogonal unit bars loaded by force ten in both free
        directions.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent complex material scores from losing their imaginary parts during conversion.
    """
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

    Parameters
    ----------
    rows : int
        Case value: ``0``, ``1``.
    name : str
        Case value: ``'density'``, ``'yield_strength'``.
    invalid : float | list[float]
        Case value: ``0.0``, ``np.inf``, ``[1.0, np.nan]``, ``[1.0, -1.0]``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The cases cover a scalar and a per-element vector. They also cover both property names, the
    positivity boundary zero, a negative value, and the nonfinite values not a number (NaN) and
    infinity.

    Regression: Prevent empty batches from hiding invalid fixed-material properties.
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
    """Verify genuinely empty sample-by-element properties remain valid for an empty batch.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent valid empty material matrices from losing declared response widths.
    """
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

    Parameters
    ----------
    orthogonal_application : TrussApplicationDefinition
        Fixture containing two supported orthogonal unit bars loaded by force ten in both free
        directions.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Without density and second moments of area, the result has no mass or buckling columns. The
    accepted geometry has the satisfied structural-rejection value -inf.

    Regression: Prevent movable coordinates from changing measure order or adding absent mass and
    buckling columns.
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


def test_movable_node_positions_fill_nan_coordinates_in_row_order() -> None:
    """Verify that each design fills the NaN coordinates in row-major order.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The base ``[[0, NaN], [NaN, 2], [NaN, NaN]]`` has four NaN entries. Row-major order visits
    node 0 column 1, node 1 column 0, then node 2 columns 0 and 1, so the design ``[1, 3, 4, 5]``
    gives ``[[0, 1], [3, 2], [4, 5]]``. The fixed entries 0 and 2 stay. A design with three
    values cannot fill four entries. This fixture is case A of the reference vector file
    ``G284-movable-node-positions.json``.

    Regression: Prevent plots that show another geometry than the model evaluates.
    """
    definition = TrussApplicationDefinition(
        [[0.0, np.nan], [np.nan, 2.0], [np.nan, np.nan]],
        [[True, True], [False, False], [False, False]],
        np.zeros((3, 2)),
        [[0, 1], [1, 2]],
    )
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
    """Verify both base geometry and replacement coordinates reject complex values.

    Parameters
    ----------
    orthogonal_application : TrussApplicationDefinition
        Fixture containing two supported orthogonal unit bars loaded by force ten in both free
        directions.
    complex_parameter : str
        Case value: ``'node_positions'``, ``'designs'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent complex base or replacement coordinates from being silently accepted.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The second design collapses the free node onto the support. The third leaves a mechanism. Both
    rejected rows have +inf performance. A lower-only performance limit, here a minimum, counts +inf
    as satisfied. The structural-rejection column is a physical feasibility deficit, so its +inf
    rejects these rows for every performance-limit direction.

    Regression: Prevent collapsed or mechanism rows from passing lower-only performance
    requirements.
    """
    definition = _movable_bar()

    def responses(designs: np.ndarray) -> MappingResult:
        """Evaluate the controlled two-unit-area, hundred-unit-modulus bar.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            Evaluate the controlled two-unit-area, hundred-unit-modulus bar.
        """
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
    """An empty batch declares the displacement and stress columns and the rejection column.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent empty movable-node batches from losing measure names and output widths.
    """
    responses = evaluate_movable_node_truss(
        np.empty((0, 2)), _movable_bar(), cross_section_areas=2.0, young_moduli=100.0
    )
    assert responses.performance.shape == (0, 2)
    assert responses.physical_feasibility.shape == (0, 1)
    assert responses.metadata == ("displacement_in_load_direction", "stress[0]")


def test_unrepresentable_mass_is_not_a_structural_rejection() -> None:
    """A valid geometry with overflowing mass raises a range error instead of returning infinity.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent mass overflow from being mislabeled as structural design rejection.
    """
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
    """A rigid bar with an unrepresentable extension raises a numeric range diagnostic.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent displacement overflow from being mislabeled as structural design rejection.
    """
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
