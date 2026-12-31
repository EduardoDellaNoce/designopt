# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect sample selection, validation and exact checks in fitted coordination."""

from pathlib import Path

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray


def _cube() -> mdo.Problem:
    """The volume of a cube equals one at unit side length."""
    x = mdo.Design("side", 0.5, (0.0, 2.0))
    y = mdo.Output("volume")
    return mdo.Problem(
        (x,),
        (mdo.Discipline("cube", lambda u: u**3, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: (u - 1) ** 2, (y,)),),
    )


@pytest.mark.parametrize("bliss", [False, True])
def test_validation_selects_the_more_accurate_predictor(tmp_path: Path, bliss: bool) -> None:
    """Both architectures must compare predictions with withheld exact responses."""
    options = mdo.SurrogateOptions(alternatives=(mdo.fit_quadratic,), contraction=0.25)
    method = (
        mdo.BLISS2000(radius=0.25, weight_variation=0, fitter=mdo.fit_linear, surrogate=options)
        if bliss
        else mdo.CSSO(fitter=mdo.fit_linear, surrogate=options)
    )
    result = mdo.solve(_cube(), method)
    saved = mdo.read_results(mdo.write_results(tmp_path, result))
    assert isinstance(saved, mdo.CoordinationRecord) and saved == mdo.record_run(result)
    assert saved.success and saved.design is not None
    np.testing.assert_allclose(saved.design, [1.0], atol=1e-6)
    first = saved.history[0]
    check = next(d.metrics for d in first.decisions if d.label == "validation:cube")
    np.testing.assert_allclose(check["validation_errors"], [49 / 864, 1 / 216])
    assert check["selected_fitter"] == 1
    if not bliss:
        assert first.metrics["next_step"] == pytest.approx(0.0625)


def test_sampling_bounds_reject_an_invalid_trial_before_evaluation() -> None:
    """A custom sampler cannot silently move an exact analysis outside the design box."""

    def outside(
        center: FloatArray, lower: FloatArray, upper: FloatArray, step: float
    ) -> FloatArray:
        return np.stack((center, lower - step, upper))

    method = mdo.CSSO(surrogate=mdo.SurrogateOptions(sampler=outside))
    with pytest.raises(ValueError, match="within bounds"):
        mdo.solve(_cube(), method)


def test_move_limit_controls_extrapolation() -> None:
    """The local and system solutions must stay within the requested displacement."""
    first = mdo.solve(
        _cube(),
        mdo.CSSO(limit_search=True),
        coordination_options=mdo.CoordinationOptions(max_iterations=1),
    )
    assert first.final is not None
    proposals = [d for d in first.final.decisions if d.label.startswith("prediction:")]
    assert len(proposals) == 2
    for proposal in proposals:
        np.testing.assert_allclose(proposal.metrics["design"], [0.75], atol=1e-6)
