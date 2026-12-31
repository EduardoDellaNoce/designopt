# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check design scales for multidisciplinary design optimization (MDO)."""

from dataclasses import replace

import numpy as np
import pytest

from designoptpy import mdo


def test_each_design_component_keeps_its_own_scale() -> None:
    """Changing ownership must preserve the order and units of every component."""
    x = mdo.Design("x", [0.0, 0.0], scale=[1000, 0.001])
    local = replace(x, owner="local")
    c, y = mdo.Design("c", 1.0), mdo.Output("y", width=2)
    model = mdo.Problem((c, local), (mdo.Discipline("local", lambda v: v, (local,), (y,)),))
    np.testing.assert_array_equal(model.design_scales, [1.0, 1000, 0.001])
    for invalid in (0.0, -1.0, np.inf, np.nan, [1.0, 2.0, 3.0]):
        with pytest.raises(ValueError, match="scale"):
            mdo.Design("x", [0.0, 0.0], scale=invalid)


@pytest.mark.parametrize("unit", [1.0, 1000.0, 0.001])
@pytest.mark.parametrize("method", [mdo.ATC(), mdo.IPD()])
def test_copy_agreement_is_independent_of_units(unit: float, method: mdo.ATC | mdo.IPD) -> None:
    """Opposing preferences must meet at the midpoint for each choice of design units."""
    x = mdo.Design("x", 0.0, bounds=(0, 4 * unit), scale=unit)
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("left", lambda u: u / unit, (x,), (a,)),
            mdo.Discipline("right", lambda u: u / unit, (x,), (b,)),
        ),
        (
            mdo.Term(lambda u: (u - 1) ** 2 / 2, (a,), owner="left"),
            mdo.Term(lambda u: (u - 3) ** 2 / 2, (b,), owner="right"),
        ),
    )

    result = mdo.solve(model, method)
    assert result.success and result.final is not None
    np.testing.assert_allclose(result.final.design / unit, [2.0], atol=2e-6)
    assert result.final.objective_value == pytest.approx(1.0)
    # With unit penalty, the first left copy is 1/2 for ATC or 1/3 for IPD.
    copy = 0.5 if isinstance(method, mdo.ATC) else 1 / 3
    first = result.history[0]
    np.testing.assert_allclose(first.mismatch, [-copy, copy], atol=1e-6)
    left = next(d for d in first.decisions if d.label == "left")
    np.testing.assert_allclose(left.metrics["point"], [copy * unit], rtol=1e-6)


def test_scaled_move_limits_preserve_physical_sensitivities() -> None:
    """The local optimum u = 2e-6 x must limit the first shared move to 500."""
    x = mdo.Design("x", 1500.0, bounds=(0, 2000), scale=1000)
    u = mdo.Design("u", 0.003, owner="local", scale=0.001)
    y = mdo.Output("y")
    model = mdo.Problem(
        (x, u),
        (mdo.Discipline("local", lambda v: v / 0.001, (u,), (y,)),),
        objectives=(mdo.Term(lambda v: v[:, 1] - v[:, 0] / 1000, (x, y)),),
        inequalities=(mdo.Term(lambda v: 2 * v[:, 0] / 1000 - v[:, 1], (x, y), owner="local"),),
    )
    result = mdo.solve(model, mdo.BLISS())
    first = result.history[0]
    np.testing.assert_allclose(first.design, [1000, 0.002])
    np.testing.assert_allclose(first.metrics["sensitivity"], [[1.0], [2e-6]])
    np.testing.assert_allclose(first.metrics["optimized_gradient"], [0.001])
