# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the boundary-band selection of a two-stage refit: band, widening, ties, and errors.

The fixtures are the six cases of the reference vector file
``G207-boundary-band-selection.json`` of the P36 parity plan. Each expected value is the
magnitude of one input value, because the absolute value, the row maximum, the stable sort,
and the maximum are exact floating-point operations.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.surrogate import select_boundary_band

_CASE_B = np.array([[0.5], [-0.3], [0.3], [0.05], [-0.9]])

# name, deficits, band, minimum_count, absolute_deficit, is_selected, design_count,
# largest_deficit, is_widened
_CASES: tuple[
    tuple[str, FloatArray, float, int, list[float], list[bool], int, float | None, bool], ...
] = (
    (
        "A-inclusive-band",
        np.array([[-0.05], [0.2], [-0.08], [0.1], [-0.4]]),
        0.1,
        2,
        [0.05, 0.2, 0.08, 0.1, 0.4],
        [True, False, True, True, False],
        3,
        0.1,
        False,
    ),
    (
        "B-widened",
        _CASE_B,
        0.1,
        3,
        [0.5, 0.3, 0.3, 0.05, 0.9],
        [False, True, True, True, False],
        3,
        0.3,
        True,
    ),
    (
        "C-tie-keeps-row-order",
        _CASE_B,
        0.1,
        2,
        [0.5, 0.3, 0.3, 0.05, 0.9],
        [False, True, False, True, False],
        2,
        0.3,
        True,
    ),
    (
        "D-fewer-rows-than-minimum",
        np.array([[0.4], [-0.2]]),
        0.1,
        20,
        [0.4, 0.2],
        [True, True],
        2,
        0.4,
        True,
    ),
    (
        "E-largest-deficit-of-each-row",
        np.array([[-0.5, 0.05], [-0.02, -0.6], [0.3, -0.1], [-0.3, -0.4]]),
        0.1,
        1,
        [0.05, 0.02, 0.3, 0.3],
        [True, True, False, False],
        2,
        0.05,
        False,
    ),
    ("F-zero-rows", np.zeros((0, 1)), 0.1, 20, [], [], 0, None, True),
)


@pytest.mark.parametrize(
    (
        "deficits",
        "band",
        "minimum_count",
        "absolute_deficit",
        "is_selected",
        "design_count",
        "largest_deficit",
        "is_widened",
    ),
    [case[1:] for case in _CASES],
    ids=[case[0] for case in _CASES],
)
def test_boundary_band_selects_widens_and_breaks_ties_by_row_order(
    deficits: FloatArray,
    band: float,
    minimum_count: int,
    absolute_deficit: list[float],
    is_selected: list[bool],
    design_count: int,
    largest_deficit: float | None,
    is_widened: bool,
) -> None:
    """The selection equals the hand-checked reference cases A to F.

    Parameters
    ----------
    deficits : FloatArray
        Deficit matrix of one case, one row per design.
    band, minimum_count : float, int
        Controls of the case.
    absolute_deficit, is_selected : list
        Expected absolute deficits and selection mask.
    design_count : int
        Expected number of selected designs.
    largest_deficit : float or None
        Expected largest selected absolute deficit, None without a selected design.
    is_widened : bool
        Expected widening flag.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Case A puts the value 0.1 exactly on the band, so an inclusive band selects it. Case B
    holds one design in the band and widens to the three nearest designs. Case C has a tie
    at 0.3 for the second place, so the earlier row wins. Case D has fewer designs than the
    minimum, so every design is selected. Case E has two requirement columns, so the row
    maximum decides. Case F has zero rows, so nothing is selected and the selection counts
    as widened. The cases are the reference vector file
    ``G207-boundary-band-selection.json``.

    Regression: an exclusive band, a widening that ignores the minimum, an unstable tie order,
    a multi-column rule other than the largest deficit, or a zero instead of None for an
    empty selection.
    """
    selection = select_boundary_band(deficits, band=band, minimum_count=minimum_count)
    assert_array_equal(selection.absolute_deficit, np.array(absolute_deficit, dtype=np.float64))
    assert_array_equal(selection.is_selected, np.array(is_selected, dtype=bool))
    assert selection.design_count == design_count
    assert selection.is_widened is is_widened
    assert selection.band == band
    assert selection.minimum_count == minimum_count
    if largest_deficit is None:
        assert selection.largest_deficit is None
    else:
        assert selection.largest_deficit is not None
        assert_allclose(selection.largest_deficit, largest_deficit, rtol=1e-15, atol=0.0)


@pytest.mark.parametrize(
    ("deficits", "band", "minimum_count", "error", "message"),
    [
        ([[np.nan]], 0.1, 20, ValueError, "deficits must be finite"),
        ([[np.inf]], 0.1, 20, ValueError, "deficits must be finite"),
        (
            np.zeros((2, 0)),
            0.1,
            20,
            ValueError,
            "deficits must have at least one requirement column",
        ),
        ([[0.0]], 0.0, 20, ValueError, "band must be positive and finite"),
        ([[0.0]], np.inf, 20, ValueError, "band must be positive and finite"),
        ([[0.0]], True, 20, TypeError, "band must be a real number"),
        (
            [[0.0]],
            0.1,
            0,
            ValueError,
            "minimum_count must be a positive integer; received 0",
        ),
        (
            [[0.0]],
            0.1,
            2.0,
            TypeError,
            "minimum_count must be a positive integer; received float",
        ),
    ],
    ids=[
        "nan",
        "infinity",
        "zero-columns",
        "zero-band",
        "infinite-band",
        "boolean-band",
        "zero-minimum",
        "float-minimum",
    ],
)
def test_boundary_band_rejects_nonfinite_deficits_and_invalid_controls(
    deficits: ArrayLike,
    band: float,
    minimum_count: int,
    error: type[Exception],
    message: str,
) -> None:
    """Nonfinite deficits, zero requirement columns, and invalid controls raise exact errors.

    Parameters
    ----------
    deficits : array_like
        Deficit input of the case.
    band : float
        Band of the case; ``True`` stands for a Boolean passed by mistake.
    minimum_count : int
        Minimum count of the case; ``2.0`` stands for a float passed by mistake.
    error : type of Exception
        Expected exception type.
    message : str
        Expected full message.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A signed infinite deficit has no distance from a limit, so ranking it would be
    meaningless. A Boolean is not a band, and a float is not a count.

    Regression: silent ranking of nonfinite values or acceptance of an invalid control.
    """
    with pytest.raises(error) as raised:
        select_boundary_band(deficits, band=band, minimum_count=minimum_count)
    assert str(raised.value) == message
