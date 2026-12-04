# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the two-link beam models against reference rows and the closed-form cantilever."""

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
    """Return the second moments of area (mm^4) of both links from the section formulas."""

    def ibeam(web: np.ndarray, flange: np.ndarray) -> np.ndarray:
        return (40.0**3 * flange - 34.0**3 * (flange - web)) / 12.0

    first = ibeam(designs[:, 0], designs[:, 1])
    if name == "two-ibeams":
        return first, ibeam(designs[:, 2], designs[:, 3])
    return first, np.pi / 4.0 * (designs[:, 3] ** 4 - designs[:, 2] ** 4)


@pytest.mark.parametrize("name", list(_CASES))
def test_two_link_models_match_the_reference_rows_and_the_cantilever_formula(name: str) -> None:
    """The five reference rows and every solved tip displacement match the closed form."""
    model, designs, performance, deficits, _, _ = _CASES[name]
    result = model(designs)
    assert result.performance is not None and result.physical_feasibility is not None
    assert_allclose(result.performance, performance, rtol=1e-12)
    assert_array_equal(result.physical_feasibility, deficits)
    assert result.metadata == TWO_LINK_PERFORMANCE_NAMES
    solved = np.isfinite(result.performance[:, 0])
    inertia_0, inertia_1 = _second_moments(name, np.asarray(designs, dtype=float)[solved])
    # The unit-load method integrates (2L - x)**2 over each link: 7 L**3/3 over link 0 at the wall
    # and L**3/3 over link 1 at the tip. Cubic beam elements are exact for a tip load.
    closed_form = 50.0 * 300.0**3 / (3.0 * 70e3) * (7.0 / inertia_0 + 1.0 / inertia_1)
    assert_allclose(result.performance[solved, 0], closed_form, rtol=1e-12)


@pytest.mark.parametrize("name", list(_CASES))
def test_skip_option_evaluates_order_violations_and_raises_for_impossible_sections(
    name: str,
) -> None:
    """Without skipping, order violations solve, impossible sections raise, and 1 is no Boolean."""
    model, designs, _, _, rows, performance = _CASES[name]
    no_skip = model(np.asarray(designs, dtype=float)[rows], skip_infeasible=False)
    assert no_skip.performance is not None
    assert_allclose(no_skip.performance, performance, rtol=1e-12)
    # An impossible section (zero web, no tube wall area, negative inner radius) has no stiffness.
    with pytest.raises(ValueError, match="positive"):
        model(designs, skip_infeasible=False)
    with pytest.raises(TypeError, match="skip_infeasible"):
        model(designs, skip_infeasible=1)
    empty = model(np.empty((0, 4)))
    assert empty.performance is not None and empty.physical_feasibility is not None
    assert empty.performance.shape == (0, 2)
    assert empty.physical_feasibility.shape == (0, 2)
