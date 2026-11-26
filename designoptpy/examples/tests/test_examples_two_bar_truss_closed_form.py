# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the closed-form two-bar tube truss against reference rows and the stiffness solver.

The four reference rows use a steel upper bar, an aluminium lower bar, a 1000 N tip force,
and a 1 m tip distance. The cases are also the reference vector
``G288-two-bar-closed-form.json`` of the plan.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.truss import TrussModel, analyze_truss
from examples.application_examples.two_bar_truss_closed_form import (
    ALUMINIUM,
    STEEL,
    TWO_BAR_TRUSS_COLUMNS,
    two_bar_tube_truss,
)

_DESIGNS = [
    [0.01, 0.1, 1.0, 0.02, 0.1, 1.5],
    [0.003, 0.06, 1.2, 0.004, 0.08, 1.4],
    [0.05, 0.1, math.sqrt(2.0), 0.05, 0.1, math.sqrt(2.0)],
    [0.002, 0.05, 1.25, 0.002, 0.05, 1.0],
]
# The 29 outputs of rows A to D in the order of TWO_BAR_TRUSS_COLUMNS.
_OUTPUTS = [
    [0.9991089044839847, 0.9973308904621856, 1.0001489051456884, 0.9989773377988311,
     42.41150082346221, 9.020885332655708e-06, 0.0, 0.8410686705679303, 0.0, 1.118033988749895,
     0.08, 0.060000000000000005, 0.0028274333882308145, 0.005026548245743669,
     2.898119222936585e-06, 4.272566008882119e-06, 0.8944271909999159, 1.3416407864998738,
     894.4271909999159, -1341.640786499874, 1003738.8528219392, 502654.8245743669,
     6006690.949891084, 1311910.0177620188, 22.053980428200354, 20.357520395261858,
     593761011.5284711, 234572251.46803787, 9.020885332655708e-09],
    [0.9961705411953015, 0.9910785576909289, 1.002319252930485, 0.9965041338884731,
     8.63837448772278, 2.0876148713524715e-05, 0.5856855434571508, 0.7751933733103613,
     0.6633249580710797, 0.9797958971132712, 0.054, 0.07200000000000001, 0.0005372123437638546,
     0.0009550441666912966, 2.187797269978297e-07, 6.914519766844985e-07, 0.730317551635826,
     0.8520371435751304, 730.317551635826, -852.0371435751304, 190710.3820361684,
     95504.41666912966, 314893.4478151741, 243727.0525795451, 5.028307537629679,
     3.6100669500931004, 94012160.15867457, 47752208.33456483, 2.0876148713524715e-08],
    [0.9997463897700966, 0.9990996836838429, 1.0001390036035132, 0.9995829891894603,
     116.62567712665714, 1.7148882212516302e-06, 0.7853981633974484, 0.7853981633974484,
     1.0000000000000002, 1.0000000000000002, 0.0, 0.0, 0.007853981633974483,
     0.007853981633974483, 4.9087385212340526e-06, 4.9087385212340526e-06, 0.7071067811865475,
     0.7071067811865475, 707.1067811865474, -707.1067811865474, 2788163.4800609415,
     785398.1633974484, 5086967.2678616885, 1695655.7559538959, 86.63621729408815,
     29.989459832568976, 1166256771.2665713, 388752257.08885705, 1.7148882212516301e-09],
    [0.9844332019667551, 0.9557902935855848, 1.014440519332307, 0.9778193623055765,
     3.7548315395705245, 0.0001390325092596197, 0.6435011087932843, 0.0, 0.7499999999999998,
     0.0, 0.046, 0.046, 0.00030159289474462046, 0.00030159289474462046, 8.700955013382299e-08,
     8.700955013382299e-08, 1.666666666666667, 1.3333333333333337, 1666.666666666667,
     -1333.3333333333337, 107065.47763434026, 30159.289474462046, 115415.97835321137,
     60112.488725630916, 2.940530723760049, 0.8143008158104752, 50667606.31709624,
     21111502.632123433, 1.390325092596197e-07],
]  # fmt: skip


def _evaluate(designs: object, *, force: float = 1000.0) -> np.ndarray:
    """Evaluate designs with the reference materials and tip distance.

    Parameters
    ----------
    designs : array_like
        Design rows ``[t0, D0, L0, t1, D1, L1]`` in metres.
    force : float, default=1000
        Tip force in newtons.

    Returns
    -------
    ndarray of shape (n, 29)
        Closed-form outputs.
    """
    result = two_bar_tube_truss(
        designs, upper_material=STEEL, lower_material=ALUMINIUM, force=force, tip_distance=1.0
    )
    assert result.performance is not None
    assert result.metadata == TWO_BAR_TRUSS_COLUMNS
    return result.performance


def test_closed_form_two_bar_truss_matches_the_reference_rows() -> None:
    """Verify the 29 outputs of the four reference rows and the empty batch.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Row A has a horizontal upper bar and row D a horizontal lower bar. Row C is the hand
    check: two solid bars at 45 degrees give ``s0 = s1 = 1/sqrt(2)``, so each bar carries
    ``1000/sqrt(2)`` N, the upper bar in tension and the lower bar in compression.

    Regression: swapped unit forces, a sign error in the compression force, or a wrong
    compliance.
    """
    assert_allclose(_evaluate(_DESIGNS), _OUTPUTS, rtol=1e-12, atol=1e-15)
    assert _evaluate(np.empty((0, 6))).shape == (0, 29)


def test_closed_form_two_bar_truss_agrees_with_the_stiffness_solver() -> None:
    """Verify the axial forces and the vertical tip displacement with the stiffness solver.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The truss is statically determinate, so the solver must find the closed-form forces. The
    solver coordinates point upward, so its vertical tip displacement is ``-u``. The supports
    sit at the support heights that the closed form derives from the bar lengths.

    Regression: a wrong support height derivation from the lengths.
    """
    columns = {name: index for index, name in enumerate(TWO_BAR_TRUSS_COLUMNS)}
    outputs = _evaluate(_DESIGNS[:2])
    for design, row in zip(_DESIGNS[:2], outputs, strict=True):
        length_0, length_1 = design[2], design[5]
        height_0 = math.sqrt(length_0**2 - 1.0)
        height_1 = math.sqrt(length_1**2 - 1.0)
        solver = analyze_truss(
            TrussModel(
                node_positions=np.array([[0.0, height_0], [0.0, -height_1], [1.0, 0.0]]),
                connectivity=np.array([[0, 2], [1, 2]]),
                cross_section_areas=row[[columns["area[0]"], columns["area[1]"]]],
                young_moduli=np.array([210e9, 70e9]),
                node_forces=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -1000.0]]),
                prescribed_displacements=np.array([[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]]),
            )
        )
        assert_allclose(
            solver.axial_force,
            row[[columns["axial_force[0]"], columns["axial_force[1]"]]],
            rtol=1e-9,
        )
        assert_allclose(solver.displacements[2, 1], -row[columns["tip_displacement"]], rtol=1e-9)


@pytest.mark.parametrize(
    ("design", "force", "message"),
    [
        ([0.06, 0.1, 1.2, 0.004, 0.08, 1.4], 1000.0, "half the outer diameter"),
        ([0.003, 0.06, 0.9, 0.004, 0.08, 1.4], 1000.0, "at least tip_distance"),
        ([0.003, 0.06, 1.0, 0.004, 0.08, 1.0], 1000.0, "horizontal"),
        ([0.0, 0.06, 1.2, 0.004, 0.08, 1.4], 1000.0, "must be positive"),
        ([0.003, 0.06, 1.2, 0.004, 0.08, 1.4], -1000.0, "force must be positive"),
        ([0.003, 0.06, math.nan, 0.004, 0.08, 1.4], 1000.0, "finite"),
    ],
    ids=["thick-wall", "short-bar", "both-horizontal", "zero-thickness", "negative-force", "nan"],
)
def test_closed_form_two_bar_truss_rejects_impossible_geometry(
    design: list[float], force: float, message: str
) -> None:
    """Verify that impossible geometry and invalid physical inputs raise ValueError.

    Parameters
    ----------
    design : list[float]
        Case value: one design row ``[t0, D0, L0, t1, D1, L1]`` in metres.
    force : float
        Case value: tip force in newtons.
    message : str
        Case value: a part of the expected error message.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The cases are a wall thicker than half the diameter, a bar shorter than the tip distance,
    two horizontal bars (no vertical stiffness), a zero wall thickness, a negative force, and
    a NaN length.

    Regression: a silent result for a wall thicker than the radius or two horizontal bars.
    """
    with pytest.raises(ValueError, match=message):
        _evaluate([design], force=force)
