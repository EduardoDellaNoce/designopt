"""Check the continuous-area stiffness model against constant sections and a linear taper.

A constant section has the stiffness ``E*A/L``, and parallel bars add their stiffnesses. A
linear taper from ``A0`` to ``A1`` has the exact compliance ``L*ln(A1/A0)/(E*(A1 - A0))``, so
the trapezoidal compliance must converge to it as the integration resolution grows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from examples.application_examples.continuous_area_stiffness import (
    two_bar_continuous_area_stiffness,
)


@pytest.mark.parametrize(
    "designs,parameters,expected",
    [
        ([[2.0, 3.0]], [1.0, 2.0, 5.0, 7.0, 100.0], 20.5),
        ([[6.0, 6.0, 6.0, 6.0]], [2.0, 4.0, 10.0, 20.0, 11.0], 60.0),
    ],
)
def test_constant_sections_recover_parallel_stiffness(
    designs: list[list[float]], parameters: list[float], expected: float
) -> None:
    """Constant areas give ``E1*A1/L1 + E2*A2/L2``: 5*2/1 + 7*3/2 = 20.5 and 10*6/2 + 20*6/4 = 60.

    The first case is a hand calculation with one area sample per bar. The second case uses
    two equal area samples per bar.
    """
    assert_allclose(two_bar_continuous_area_stiffness(designs, parameters), [expected], rtol=1e-12)


def test_linear_taper_converges_to_the_analytic_compliance() -> None:
    """Two samples per bar give a linear taper, whose trapezoidal error falls with resolution.

    Both bars taper from area 1 to area 3 over length 2 with modulus 5. Each has the exact
    compliance 2*ln(3)/(5*2) = ln(3)/5, so the total stiffness is 2*5/ln(3).
    """
    exact = 2.0 * 5.0 / np.log(3.0)
    designs = [[1.0, 3.0, 1.0, 3.0]]
    errors = [
        abs(two_bar_continuous_area_stiffness(designs, [2, 2, 5, 5, count])[0] - exact)
        for count in (11, 101, 2001)
    ]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] <= 1e-6 * exact


@pytest.mark.parametrize(
    "designs,parameters",
    [
        ([[0.0, 0.0]], [2.0, 4.0, 10.0, 20.0, 11.0]),
        ([[1.0, 2.0, 3.0]], [2.0, 4.0, 10.0, 20.0, 11.0]),
        ([[1.0, 1.0]], [2.0, 4.0, 10.0, 20.0, 1.0]),
        ([[1.0, 1.0]], [2.0, 4.0, 10.0, 20.0, 10.5]),
        ([[1.0, 1.0]], [2.0, 4.0, 0.0, 20.0, 11.0]),
    ],
)
def test_invalid_areas_or_parameters_raise(
    designs: list[list[float]], parameters: list[float]
) -> None:
    """A zero area, an odd column count, a resolution below two or not an integer, or a zero
    modulus raises ValueError.
    """
    with pytest.raises(ValueError):
        two_bar_continuous_area_stiffness(designs, parameters)
