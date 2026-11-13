# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the continuous-area stiffness model and the validation evidence of its study.

A constant section has the stiffness ``E*A/L``, and parallel bars add their stiffnesses. A
linear taper from ``A0`` to ``A1`` has the exact compliance ``L*ln(A1/A0)/(E*(A1 - A0))``, so
the trapezoidal compliance must converge to it as the integration resolution grows. The study
checks every returned region with independent validation draws.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from examples.application_examples.continuous_area_stiffness import (
    run,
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
    """Recover the analytic stiffness of two parallel constant-section bars.

    Parameters
    ----------
    designs : list[list[float]]
        Positive constant area samples, one or two values per bar, for one two-bar design.
    parameters : list[float]
        Positive [L1,L2,E1,E2,point_count] configuration, with lengths in metres, moduli in
        pascals, and integer resolution at least two.
    expected : float
        Independent positive stiffness reference E1*A1/L1 + E2*A2/L2, in newtons per metre.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Constant areas give ``E1*A1/L1 + E2*A2/L2``: 5*2/1 + 7*3/2 = 20.5 and 10*6/2 + 20*6/4 =
    60.

    The first case is a hand calculation with one area sample per bar. The second case uses
    two area samples per bar.

    Regression: constant-section integration disagreeing with the parallel-bar stiffness formula.
    """
    assert_allclose(two_bar_continuous_area_stiffness(designs, parameters), [expected], rtol=1e-12)


def test_linear_taper_converges_to_the_analytic_compliance() -> None:
    """Two samples per bar give a linear taper, whose trapezoidal error falls with resolution.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Both bars taper from area 1 to area 3 over length 2 with modulus 5. Each has the exact
    compliance 2*ln(3)/(5*2) = ln(3)/5, so the total stiffness is 2*5/ln(3).

    Regression: area interpolation or integration failing to converge for a linear taper.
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

    Parameters
    ----------
    designs : list[list[float]]
        Area samples for two parallel bars in square metres; invalid cases include zero
        areas or an odd column count.
    parameters : list[float]
        [L1,L2,E1,E2,point_count], with lengths in metres and moduli in pascals; invalid
        cases change one requirement.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Compliance integrates 1/(E*A), so E and A must be positive. Each bar needs the same
    area-sample count.

    Regression: invalid area layouts or integration parameters reaching compliance calculations.
    """
    with pytest.raises(ValueError):
        two_bar_continuous_area_stiffness(designs, parameters)


def test_study_validates_every_returned_region_with_independent_draws() -> None:
    """Each search reports independent validation evidence with the requested draw count.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A box is its own sampling box, so every box draw lies in the region. When draws enter a
    region, the empirical purity lies in ``[0, 1]`` and inside its Wilson interval. The test
    passes one area value per bar, small sample counts, and 50 integration points, so it stays
    short.

    Regression: region studies omitting requested independent validation evidence.
    """
    searches = run(
        divisions=1, samples=16, iterations=1, interpolation_points=50, validation_samples=20
    )
    assert [search.method for search in searches] == ["box", "planar", "corner"]
    for search in searches:
        validation = search.validation
        assert validation is not None
        assert validation.draw_count == 20
        assert validation.design_samples.shape == (validation.in_region_count, 2)
        if validation.in_region_count > 0:
            assert validation.empirical_purity is not None
            assert validation.purity_interval is not None
            lower, upper = validation.purity_interval
            assert 0.0 <= lower <= validation.empirical_purity <= upper <= 1.0
    assert searches[0].validation is not None
    assert searches[0].validation.in_region_count == 20
