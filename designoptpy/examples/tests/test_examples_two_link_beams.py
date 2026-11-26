# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the two-link beam models against reference rows and the closed-form cantilever.

The reference rows hold ordinary sections, rectangles, a web wider than its flange, and
impossible sections. The cases are also the reference vector ``G298-two-link-beams.json`` of
the plan.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.mapping import MappingResult
from examples.application_examples.two_link_beams import (
    TWO_LINK_PERFORMANCE_NAMES,
    two_link_ibeam_and_tube,
    two_link_ibeams,
)

_INF = np.inf

# Model, designs [mm], performance [tip mm, mass t], deficits, rows that are evaluable with
# skip_infeasible=False, and their performance.
_CASES = {
    "two-ibeams": (
        two_link_ibeams,
        [[2, 10, 2, 10], [3, 20, 2, 15], [10, 10, 5, 5], [12, 10, 2, 10], [0, 10, 2, 10]],
        [
            [1.8955881939959036, 2.0736000000000002e-04],
            [1.0543872291811685, 3.0780e-04],
            [1.0848214285714253, 4.8600e-04],
            [_INF, _INF],
            [_INF, _INF],
        ],
        [[-8, -8], [-17, -13], [0, 0], [2, -8], [_INF, -8]],
        [0, 1, 2, 3],
        [
            [1.8955881939959036, 2.0736000000000002e-04],
            [1.0543872291811685, 3.0780e-04],
            [1.0848214285714253, 4.8600e-04],
            [0.9884013330130945, 4.8276000000000005e-04],
        ],
    ),
    "ibeam-and-tube": (
        two_link_ibeam_and_tube,
        [[2, 10, 5, 8], [3, 20, 0, 6], [2, 10, 8, 8], [12, 10, 5, 8], [2, 10, -1, 8]],
        [
            [4.0167818071741763, 2.0292291192690158e-04],
            [7.1982675671343523, 2.7142884177867838e-04],
            [_INF, _INF],
            [_INF, _INF],
            [_INF, _INF],
        ],
        [[-8, -3], [-17, -6], [-8, _INF], [2, -3], [-8, _INF]],
        [0, 1, 3],
        [
            [4.0167818071741763, 2.0292291192690158e-04],
            [7.1982675671343523, 2.7142884177867838e-04],
            [3.1095949461913719, 4.7832291192690161e-04],
        ],
    ),
}

type _Model = Callable[..., MappingResult]


def _second_moments(name: str, designs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the second moments of area of both links from the section formulas.

    Parameters
    ----------
    name : str
        Case name: ``"two-ibeams"`` or ``"ibeam-and-tube"``.
    designs : ndarray of shape (n, 4)
        Design rows in millimetres.

    Returns
    -------
    tuple[ndarray, ndarray]
        Second moments of area of link 0 and link 1 in mm^4: ``(H**3*W - h**3*(W - w))/12``
        for an I-beam (``H = 40``, ``h = 34``) and ``pi/4*(R**4 - r**4)`` for a tube.
    """

    def ibeam(web: np.ndarray, flange: np.ndarray) -> np.ndarray:
        return (40.0**3 * flange - 34.0**3 * (flange - web)) / 12.0

    first = ibeam(designs[:, 0], designs[:, 1])
    if name == "two-ibeams":
        return first, ibeam(designs[:, 2], designs[:, 3])
    return first, np.pi / 4.0 * (designs[:, 3] ** 4 - designs[:, 2] ** 4)


@pytest.mark.parametrize("name", list(_CASES))
def test_two_link_models_match_the_reference_rows_and_the_cantilever_formula(name: str) -> None:
    """Verify the five reference rows and the closed-form tip displacement of each solved row.

    Parameters
    ----------
    name : str
        Case name: the two-I-beam model or the I-beam-and-tube model.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With the bending moment ``M(x) = P*(2L - x)`` and the unit moment ``m(x) = 2L - x``, the
    unit-load method integrates ``(2L - x)**2`` over each link: ``7*L**3/3`` over link 0 at
    the wall and ``L**3/3`` over link 1 at the tip. This gives the factors 7 and 1 in
    ``P*L**3/(3*E) * (7/I0 + 1/I1)``. Cubic beam elements are exact for a tip load, so the
    assembled solve must equal this formula. Rows with a positive deficit are skipped with
    ``+inf``, and impossible sections have the deficit ``+inf``.

    Regression: a wrong assembly, a missing clamp, a sign flip, or the largest finite float
    instead of ``+inf`` for a rejected section.
    """
    model, designs, performance, deficits, _, _ = _CASES[name]
    result = model(designs)
    assert result.performance is not None and result.physical_feasibility is not None
    assert_allclose(result.performance, performance, rtol=1e-12)
    assert_array_equal(result.physical_feasibility, deficits)
    assert result.metadata == TWO_LINK_PERFORMANCE_NAMES
    solved = np.isfinite(result.performance[:, 0])
    inertia_0, inertia_1 = _second_moments(name, np.asarray(designs, dtype=float)[solved])
    closed_form = 50.0 * 300.0**3 / (3.0 * 70e3) * (7.0 / inertia_0 + 1.0 / inertia_1)
    assert_allclose(result.performance[solved, 0], closed_form, rtol=1e-12)


@pytest.mark.parametrize("name", list(_CASES))
def test_skip_option_evaluates_order_violations_and_raises_for_impossible_sections(
    name: str,
) -> None:
    """Verify the responses without skipping, the impossible-section error, and the option type.

    Parameters
    ----------
    name : str
        Case name: the two-I-beam model or the I-beam-and-tube model.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``skip_infeasible=False`` solves a web wider than its flange: the I-beam formula stays
    positive. An impossible section (a zero web, a tube without wall area, a negative inner
    radius) has no stiffness, so the whole call raises. ``1`` is an integer, not a Boolean.

    Regression: the option ignored, a zero wall area solved, or an integer accepted as a
    Boolean.
    """
    model, designs, _, _, rows, performance = _CASES[name]
    no_skip = model(np.asarray(designs, dtype=float)[rows], skip_infeasible=False)
    assert no_skip.performance is not None
    assert_allclose(no_skip.performance, performance, rtol=1e-12)
    with pytest.raises(ValueError, match="positive"):
        model(designs, skip_infeasible=False)
    with pytest.raises(TypeError, match="skip_infeasible"):
        model(designs, skip_infeasible=1)
    empty = model(np.empty((0, 4)))
    assert empty.performance is not None and empty.physical_feasibility is not None
    assert empty.performance.shape == (0, 2)
    assert empty.physical_feasibility.shape == (0, 2)
