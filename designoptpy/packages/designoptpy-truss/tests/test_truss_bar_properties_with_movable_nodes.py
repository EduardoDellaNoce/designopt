# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the combined bar-property and movable-node evaluator and its local buckling ratio.

Expected values are reference outputs of the four-bar library truss.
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
    """Return the four-bar library truss with movable node 1 and 60 kN down at node 2."""
    return truss_topology("4-bar-planar").definition


def _counted_relation(
    values: list[float], calls: list[str], name: str
) -> Callable[[FloatArray], FloatArray]:
    """Return a table relation of the modulus that appends ``name`` to ``calls`` per call.

    Parameters
    ----------
    values : list[float]
        Property values at the moduli of ``_TABLE_MODULUS``.
    """

    def relation(modulus: FloatArray) -> FloatArray:
        """Interpolate the table, NaN outside it, and record the call."""
        calls.append(name)
        return np.interp(modulus, _TABLE_MODULUS, values, left=np.nan, right=np.nan)

    return relation


def _table_materials(calls: list[str]) -> dict[str, Callable[[FloatArray], FloatArray]]:
    """Return the three counted table relations as evaluator keywords."""
    return {
        "density": _counted_relation(_TABLE_DENSITY, calls, "density"),
        "yield_strength": _counted_relation(_TABLE_YIELD_STRENGTH, calls, "yield_strength"),
        "poisson_ratio": _counted_relation(_TABLE_POISSON_RATIO, calls, "poisson_ratio"),
    }


def test_movable_node_bar_properties_match_the_reference_four_bar_rows() -> None:
    """The five reference rows give three evaluated designs and two rejected, unsolved rows."""
    result = evaluate_truss_bar_properties_movable_nodes(
        [_ROW_0, _ROW_1, _ROW_2, _ROW_3, _ROW_4],
        _four_bar(),
        density=7850.0,
        yield_strength=250e6,
        poisson_ratio=0.3,
    )
    # Row 0: vertical bar 1 (0.5 m) carries all 60 kN in compression, so its stress
    # ratio is 60000 / A / 250e6 = 0.44675... with A = 5.372e-4.
    evaluated = result.performance[[0, 1, 4]]
    assert_allclose(
        evaluated, [_PERFORMANCE_0, _PERFORMANCE_1, _PERFORMANCE_4], rtol=1e-9, atol=1e-15
    )
    # Row 2 has a wall thicker than its radius in bar 1; row 3 a negative radius in bar 0.
    # Only a nonpositive value gives its element the deficit +inf.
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
    """Each table material relation runs once per batch and follows both nonfinite policies."""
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
    assert sorted(calls) == ["density", "poisson_ratio", "yield_strength"]
    # At 116e9 the table gives density 4500 and yield strength 1200e6, so mass and
    # stress ratios are the steel values times 4500 / 7850 and 250 / 1200.
    assert_allclose(rejected.performance[0, 1], 9.031778255941857, rtol=1e-9)
    assert_allclose(
        rejected.performance[0, 2:6],
        [0.10405885137678034, 0.0930730661356112, 0.0, 0.10405885137678034],
        rtol=1e-9,
        atol=1e-15,
    )
    # Modulus 30e9 lies below the table: its NaN density rejects row 1 through bar 0.
    assert_array_equal(rejected.performance[1:], np.inf)
    assert_array_equal(rejected.physical_feasibility[1:, 0], np.inf)
    assert_array_equal(rejected.physical_feasibility[1:, 1:4], -0.027)
    assert_array_equal(rejected.physical_feasibility[:, -1], [-np.inf, np.inf, np.inf])
    calls.clear()
    # A zero modulus rejects its row by itself, so its NaN materials raise nothing.
    kept = evaluate_truss_bar_properties_movable_nodes(
        [row_116, row_zero], _four_bar(), **_table_materials(calls)
    )
    assert sorted(calls) == ["density", "poisson_ratio", "yield_strength"]
    assert_array_equal(kept.performance[0], rejected.performance[0])
    assert_array_equal(kept.physical_feasibility[:, -1], [-np.inf, np.inf])
    # The row with modulus 30e9 is otherwise valid, so "raise" raises.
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
    # Without movable coordinates, rows share one geometry and take another path.
    [(_four_bar(), 4, 2), (two_bar_definition(), 2, 0)],
    ids=["movable-nodes", "fixed-geometry"],
)
def test_empty_batch_calls_no_material_estimator(
    definition: TrussApplicationDefinition, number_elements: int, number_movable: int
) -> None:
    """An empty batch calls no material estimator and keeps the material-score columns."""
    calls: list[tuple[int, ...]] = []

    def estimator(modulus: FloatArray, density: FloatArray) -> FloatArray:
        """Record the call and return satisfied scores of minus one."""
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
    """Without movable nodes or Poisson ratio, the combined evaluator equals the tube one."""
    rows = [[0.03, 0.003, 210e9] * 2, [0.05, 0.004, 70e9, 0.02, 0.002, 200e9]]
    combined = evaluate_truss_bar_properties_movable_nodes(
        rows, two_bar_definition(), density=7850.0, yield_strength=250e6
    )
    fixed = evaluate_truss_bar_properties_fixed_material(
        rows, two_bar_definition(), density=7850.0, yield_strength=250e6
    )
    # MappingResult keeps metadata as an opaque field, so compare the three fields.
    assert_array_equal(combined.performance, fixed.performance)
    assert_array_equal(combined.physical_feasibility, fixed.physical_feasibility)
    assert combined.metadata == fixed.metadata


def test_invalid_poisson_ratio_raises_only_for_evaluated_rows() -> None:
    """A fixed invalid Poisson ratio always raises; a function raises only for evaluated rows."""
    with pytest.raises(ValueError, match="poisson_ratio must be finite with magnitude below one"):
        evaluate_truss_bar_properties_movable_nodes(
            np.empty((0, 14)), _four_bar(), density=7850.0, yield_strength=250e6, poisson_ratio=1.0
        )

    def unit_ratio(modulus: FloatArray) -> FloatArray:
        """Return the invalid Poisson ratio one for every element."""
        return np.ones_like(modulus)

    with pytest.raises(ValueError, match="poisson_ratio must be finite with magnitude below one"):
        evaluate_truss_bar_properties_movable_nodes(
            [_ROW_0], _four_bar(), density=7850.0, yield_strength=250e6, poisson_ratio=unit_ratio
        )
    result = evaluate_truss_bar_properties_movable_nodes(
        # The wall of row 2 rejects it before the local buckling check, so it does not raise.
        [_ROW_2],
        _four_bar(),
        density=7850.0,
        yield_strength=250e6,
        poisson_ratio=unit_ratio,
    )
    assert_array_equal(result.performance, np.inf)
    assert result.physical_feasibility[0, -1] == np.inf


def test_mechanism_rows_are_rejected_alone() -> None:
    """A movable node that makes a mechanism rejects only its own row."""
    # Node 1 at (1.5, 1.0) puts bars 1 and 2 on one line through node 2: a mechanism.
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
    """The local buckling ratio of one bar matches a hand calculation with the outer radius.

    Parameters
    ----------
    expected : list[float]
        Displacement, mass, stress ratio, Euler ratio, and local buckling ratio.
    """
    # Length 2, radius 1, wall 0.1, E = 100, Poisson 0.5: A = 0.19 pi, I = A (1 + 0.81) / 4.
    # Local critical stress 100 / sqrt(3 * 0.75) * 0.1 = 20 / 3; ratio (1 / A) / (20 / 3).
    # The mean radius 0.95 or no square root would change it. Tension gives no demand.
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
