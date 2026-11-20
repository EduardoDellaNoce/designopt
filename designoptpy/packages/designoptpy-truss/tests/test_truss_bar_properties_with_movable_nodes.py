# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the combined bar-property and movable-node evaluator and its local buckling ratio.

The four-bar library truss carries 60 kN at node 2. Its movable node 1 and the tube radius,
thickness, and modulus of each bar are the design values. The expected values are reference
outputs of the same model; the one-bar case follows from hand calculation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.truss import (
    TrussApplicationDefinition,
    evaluate_truss_bar_properties_fixed_material,
    evaluate_truss_bar_properties_movable_nodes,
    truss_topology,
    two_bar_definition,
)

_TUBE = [0.03, 0.003, 210e9]
_ROW_0 = [*_TUBE * 4, 1.0, 0.5]
_ROW_1 = [*_TUBE * 4, 1.5, 0.8]
_ROW_2 = [*_TUBE, 0.03, 0.04, 210e9, *_TUBE * 2, 1.0, 0.5]
_ROW_3 = [-0.01, 0.003, 210e9, *_TUBE * 3, 1.0, 0.5]
_ROW_4 = [0.02, 0.002, 70e9, 0.05, 0.005, 200e9, 0.03, 0.03, 116e9, 0.04, 0.001, 45e9, 1.2, 0.7]
_PERFORMANCE_0 = [
    0.0017524780657700353,
    15.755435402031903,
    *[0.49948248660854516, 0.4467507174509334, 0.0, 0.49948248660854516],
    *[0.18492266929680765, 0.03307997273026995, 0.0, 0.0],
    *[0.009824767971894457, 0.008787539619327484, 0.0, 0.0],
]
_PERFORMANCE_1 = [
    0.016596242100916665,
    20.03885844393027,
    *[0.5063174797777242, 1.2029131205894283, 1.1168767936273345, 1.5774651924158276],
    *[0.433391749396843, 0.1033218408814509, 0.3307997273026998, 0.0],
    *[0.009959211568571142, 0.023661174549651248, 0.021968849048318733, 0.0],
]
_PERFORMANCE_4 = [
    0.026482961956573237,
    31.432659683683898,
    *[1.163711122393858, 0.19329391429436926, 0.05658842421045169, 1.6612978258406843],
    *[4.49020472560555, 0.0028132816180459572, 0.05491959886453726, 0.0],
    *[0.06867022610620356, 0.003992174510014921, 0.0002015073740294066, 0.0],
]
# Table of the illustrative material relation: Young's modulus and the three properties.
_TABLE_MODULUS = [45e9, 70e9, 116e9, 200e9]
_TABLE_DENSITY = [1740.0, 2700.0, 4500.0, 7850.0]
_TABLE_YIELD_STRENGTH = [200e6, 110e6, 1200e6, 250e6]
_TABLE_POISSON_RATIO = [0.35, 0.33, 0.32, 0.30]


def _four_bar() -> TrussApplicationDefinition:
    """Return the four-bar library truss with its movable node 1.

    No inputs.

    Returns
    -------
    TrussApplicationDefinition
        Geometry of ``truss_topology("4-bar-planar")``: two corners fixed, node 1 movable,
        60 kN downward at node 2.
    """
    return truss_topology("4-bar-planar").definition


def _counted_relation(
    values: list[float], calls: list[str], name: str
) -> Callable[[FloatArray], FloatArray]:
    """Return a linear table relation of the modulus that records each call.

    Parameters
    ----------
    values : list[float]
        Property values at the table moduli.
    calls : list[str]
        List that receives ``name`` at each call.
    name : str
        Property name recorded in ``calls``.

    Returns
    -------
    callable
        Function of the modulus matrix: linear interpolation of the table, NaN outside it.
    """

    def relation(modulus: FloatArray) -> FloatArray:
        """Interpolate the table and record the call.

        Parameters
        ----------
        modulus : ndarray of shape (n_samples, n_elements)
            Young's modulus of every element.

        Returns
        -------
        ndarray of shape (n_samples, n_elements)
            Interpolated property values; NaN outside the table.
        """
        calls.append(name)
        return np.interp(modulus, _TABLE_MODULUS, values, left=np.nan, right=np.nan)

    return relation


def _table_materials(calls: list[str]) -> dict[str, Callable[[FloatArray], FloatArray]]:
    """Return the three counted table relations as evaluator keywords.

    Parameters
    ----------
    calls : list[str]
        List that receives the property name at each call.

    Returns
    -------
    dict
        ``density``, ``yield_strength``, and ``poisson_ratio`` relations.
    """
    return {
        "density": _counted_relation(_TABLE_DENSITY, calls, "density"),
        "yield_strength": _counted_relation(_TABLE_YIELD_STRENGTH, calls, "yield_strength"),
        "poisson_ratio": _counted_relation(_TABLE_POISSON_RATIO, calls, "poisson_ratio"),
    }


def test_movable_node_bar_properties_match_the_reference_four_bar_rows() -> None:
    """Verify the five reference rows: three evaluated designs and two rejected designs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    In row 0 the vertical bar 1 (0.5 m) carries the whole 60 kN load in compression, so its
    stress ratio is ``60000 / A / 250e6 = 0.44675...`` with ``A = 5.372e-4``. Row 2 has a wall
    thicker than its radius in bar 1, and row 3 a negative radius in bar 0. Both rows are
    rejected and not solved; only the offending element gets the ``+inf`` deficit when the
    value is not positive.

    Regression: wrong column order, wrong coordinate fill order, or a rejected row that is
    solved.
    """
    result = evaluate_truss_bar_properties_movable_nodes(
        [_ROW_0, _ROW_1, _ROW_2, _ROW_3, _ROW_4],
        _four_bar(),
        density=7850.0,
        yield_strength=250e6,
        poisson_ratio=0.3,
    )
    evaluated = result.performance[[0, 1, 4]]
    assert_allclose(
        evaluated, [_PERFORMANCE_0, _PERFORMANCE_1, _PERFORMANCE_4], rtol=1e-9, atol=1e-15
    )
    assert_array_equal(result.performance[[2, 3]], np.inf)
    assert_array_equal(
        result.physical_feasibility,
        [
            [-0.027, -0.027, -0.027, -0.027, -np.inf],
            [-0.027, -0.027, -0.027, -0.027, -np.inf],
            [-0.027, 0.010000000000000002, -0.027, -0.027, np.inf],
            [np.inf, -0.027, -0.027, -0.027, np.inf],
            [-0.018000000000000002, -0.045000000000000005, 0.0, -0.039, -np.inf],
        ],
    )


def test_material_functions_of_modulus_follow_the_interpolated_table() -> None:
    """Verify table relations of the modulus, their single call, and both nonfinite policies.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    At the table point 116e9 the relation gives density 4500 and yield strength 1200e6, so
    row 0 has the mass ``4500 / 7850`` times the steel mass and stress ratios ``250 / 1200``
    times the steel ratios. The modulus 30e9 lies below the table, so its density is NaN:
    ``"raise"`` raises because the design values of that row are valid, and ``"reject"``
    rejects the row through the ``+inf`` deficit of bar 0. A zero modulus rejects its row by
    itself, so its NaN material values raise nothing under ``"raise"``. An empty batch has
    the output widths of the layout and calls no function.

    Regression: per-row calls, calls for an empty batch, an undefined material that passes
    silently, or a zero modulus bound that aborts the batch.
    """
    row_116 = [0.03, 0.003, 116e9] * 4 + [1.0, 0.5]
    row_30 = [0.03, 0.003, 30e9] + [0.03, 0.003, 116e9] * 3 + [1.0, 0.5]
    row_zero = [0.03, 0.003, 0.0] + [0.03, 0.003, 116e9] * 3 + [1.0, 0.5]
    calls: list[str] = []
    rejected = evaluate_truss_bar_properties_movable_nodes(
        [row_116, row_30, row_zero],
        _four_bar(),
        nonfinite_material_policy="reject",
        **_table_materials(calls),
    )
    assert calls == ["density", "yield_strength", "poisson_ratio"]
    assert_allclose(rejected.performance[0, 1], 9.031778255941857, rtol=1e-9)
    assert_allclose(
        rejected.performance[0, 2:6],
        [0.10405885137678034, 0.0930730661356112, 0.0, 0.10405885137678034],
        rtol=1e-9,
        atol=1e-15,
    )
    assert_array_equal(rejected.performance[1:], np.inf)
    assert_array_equal(rejected.physical_feasibility[1:, 0], np.inf)
    assert_array_equal(rejected.physical_feasibility[1:, 1:4], -0.027)
    assert_array_equal(rejected.physical_feasibility[:, -1], [-np.inf, np.inf, np.inf])
    calls.clear()
    kept = evaluate_truss_bar_properties_movable_nodes(
        [row_116, row_zero], _four_bar(), **_table_materials(calls)
    )
    assert calls == ["density", "yield_strength", "poisson_ratio"]
    assert_array_equal(kept.performance[0], rejected.performance[0])
    assert_array_equal(kept.physical_feasibility[:, -1], [-np.inf, np.inf])
    with pytest.raises(ValueError, match="density function must return finite values"):
        evaluate_truss_bar_properties_movable_nodes(
            [row_116, row_30], _four_bar(), **_table_materials([])
        )
    calls.clear()
    empty = evaluate_truss_bar_properties_movable_nodes(
        np.empty((0, 14)), _four_bar(), **_table_materials(calls)
    )
    assert calls == []
    assert empty.performance.shape == (0, 14)
    assert empty.physical_feasibility.shape == (0, 5)


@pytest.mark.parametrize(
    ("definition", "number_elements", "number_movable"),
    [(_four_bar(), 4, 2), (two_bar_definition(), 2, 0)],
    ids=["movable-nodes", "fixed-geometry"],
)
def test_empty_batch_calls_no_material_estimator(
    definition: TrussApplicationDefinition, number_elements: int, number_movable: int
) -> None:
    """Verify that an empty batch skips the batch estimator and keeps its material columns.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Case value: the four-bar truss with one movable node, or the two-bar truss without one.
    number_elements : int
        Number of bars of ``definition``.
    number_movable : int
        Number of movable coordinates of ``definition``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An empty batch has no design to score, so the evaluator calls no callback. The physical
    feasibility still holds the geometry deficits, the material scores, and the structural
    column. Both cases matter: without movable coordinates, the rows share one geometry and
    take another evaluation path.

    Regression: a batch estimator called with a ``(0, n_elements)`` modulus matrix, or the
    material-score columns lost from an empty result.
    """
    calls: list[tuple[int, ...]] = []

    def estimator(modulus: FloatArray, density: FloatArray) -> FloatArray:
        """Record the call and return satisfied scores.

        Parameters
        ----------
        modulus, density : ndarray of shape (n_samples, n_elements)
            Young's modulus and density of every element.

        Returns
        -------
        ndarray of shape (n_samples, n_elements)
            Scores of minus one.
        """
        calls.append(modulus.shape)
        return -np.ones_like(density)

    result = evaluate_truss_bar_properties_movable_nodes(
        np.empty((0, 3 * number_elements + number_movable)),
        definition,
        density=7850.0,
        yield_strength=250e6,
        material_feasibility_estimator_batch=estimator,
    )
    assert calls == []
    assert result.performance.shape == (0, 2 + 2 * number_elements)
    assert result.physical_feasibility.shape == (0, 2 * number_elements + 1)


def test_fixed_geometry_without_poisson_equals_the_fixed_material_evaluator() -> None:
    """Verify that the combined evaluator without movable nodes repeats the tube evaluator.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The two-bar truss has no movable coordinate, so each row holds only the three tube values
    per bar. With fixed density and yield strength and no Poisson ratio, both evaluators
    describe the same model. ``MappingResult`` keeps its metadata as an opaque field, so the
    test compares the three fields.

    Regression: the two tube evaluators drifting apart.
    """
    rows = [[0.03, 0.003, 210e9] * 2, [0.05, 0.004, 70e9, 0.02, 0.002, 200e9]]
    combined = evaluate_truss_bar_properties_movable_nodes(
        rows, two_bar_definition(), density=7850.0, yield_strength=250e6
    )
    fixed = evaluate_truss_bar_properties_fixed_material(
        rows, two_bar_definition(), density=7850.0, yield_strength=250e6
    )
    assert_array_equal(combined.performance, fixed.performance)
    assert_array_equal(combined.physical_feasibility, fixed.physical_feasibility)
    assert combined.metadata == fixed.metadata


def test_invalid_poisson_ratio_raises_only_for_evaluated_rows() -> None:
    """Verify where an invalid Poisson ratio raises: fixed values always, functions per row.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A fixed Poisson ratio of one is an invalid model parameter, so it raises even for an empty
    batch. A function value of one raises for a row that reaches the local buckling check. It
    does not raise for a row that its wall rejects, because that row is not evaluated.

    Regression: a Poisson check that aborts batches of rejected rows, or a missing check.
    """
    with pytest.raises(ValueError, match="poisson_ratio must be finite with magnitude below one"):
        evaluate_truss_bar_properties_movable_nodes(
            np.empty((0, 14)), _four_bar(), density=7850.0, yield_strength=250e6, poisson_ratio=1.0
        )

    def unit_ratio(modulus: FloatArray) -> FloatArray:
        """Return the invalid Poisson ratio one for every element.

        Parameters
        ----------
        modulus : ndarray of shape (n_samples, n_elements)
            Young's modulus of every element.

        Returns
        -------
        ndarray of shape (n_samples, n_elements)
            Ones.
        """
        return np.ones_like(modulus)

    with pytest.raises(ValueError, match="poisson_ratio must be finite with magnitude below one"):
        evaluate_truss_bar_properties_movable_nodes(
            [_ROW_0], _four_bar(), density=7850.0, yield_strength=250e6, poisson_ratio=unit_ratio
        )
    result = evaluate_truss_bar_properties_movable_nodes(
        [_ROW_2], _four_bar(), density=7850.0, yield_strength=250e6, poisson_ratio=unit_ratio
    )
    assert_array_equal(result.performance, np.inf)
    assert result.physical_feasibility[0, -1] == np.inf


def test_mechanism_rows_are_rejected_alone() -> None:
    """Verify that a movable node that makes a mechanism rejects only its own row.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With node 1 at (1.5, 1.0), bars 1 and 2 lie on one line through node 2, so the vertical
    motion of node 2 meets no bar stiffness: the geometry is a mechanism. The first row keeps
    the reference responses.

    Regression: one mechanism aborting the batch of a solution space study.
    """
    mechanism = [*_TUBE * 4, 1.5, 1.0]
    result = evaluate_truss_bar_properties_movable_nodes(
        [_ROW_0, mechanism], _four_bar(), density=7850.0, yield_strength=250e6, poisson_ratio=0.3
    )
    assert_allclose(result.performance[0], _PERFORMANCE_0, rtol=1e-9, atol=1e-15)
    assert_array_equal(result.performance[1], np.inf)
    assert_array_equal(result.physical_feasibility[:, -1], [-np.inf, np.inf])


@pytest.mark.parametrize(
    ("force", "expected"),
    [
        (
            -1.0,
            [
                0.033506303808820075,
                1.1938052083641213,
                0.16753151904410038,
                0.015005075630450478,
                0.25129727856615053,
            ],
        ),
        (
            1.0,
            [0.033506303808820075, 1.1938052083641213, 0.16753151904410038, 0.0, 0.0],
        ),
    ],
    ids=["compression", "tension"],
)
def test_local_buckling_ratio_uses_the_thin_shell_critical_stress(
    force: float, expected: list[float]
) -> None:
    """Verify the local buckling ratio of one bar against a hand calculation.

    Parameters
    ----------
    force : float
        Case value: axial force at the free end, ``-1`` (compression) or ``+1`` (tension).
    expected : list[float]
        Displacement, mass, stress ratio, Euler ratio, and local buckling ratio.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The bar has length 2, outer radius 1, wall 0.1, modulus 100, density 1, yield strength 10,
    and Poisson ratio 0.5. Then ``A = 0.19 pi``, ``I = A (1 + 0.81) / 4``, and the local
    critical stress is ``100 / sqrt(3 * 0.75) * 0.1 = 20 / 3``. The local ratio is
    ``(1 / A) / (20 / 3)``. With the mean radius ``0.95`` or without the square root, the
    value would differ. Tension gives zero local and Euler demand.

    Regression: the mean instead of the outer radius, a missing square root, tension counted
    as demand, or the names out of step with the columns.
    """
    definition = TrussApplicationDefinition(
        node_positions=[[0.0], [2.0]],
        prescribed_displacements=[[True], [False]],
        node_forces=[[0.0], [force]],
        connectivity=[[0, 1]],
    )
    result = evaluate_truss_bar_properties_movable_nodes(
        [[1.0, 0.1, 100.0]], definition, density=1.0, yield_strength=10.0, poisson_ratio=0.5
    )
    assert_allclose(result.performance[0], expected, rtol=1e-12, atol=0.0)
    assert result.metadata[-1] == "local_buckling_ratio[0]"
    assert len(result.metadata) == result.performance.shape[1]
