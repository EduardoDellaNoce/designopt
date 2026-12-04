# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the series-parallel spring model and the two runs of the six-spring study."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.sso import CornerRemovalRegion, PlanarRegion
from examples.application_examples.springs_series_parallel import (
    SPRING_BRANCHES,
    run,
    series_parallel_stiffness,
)


def test_series_branches_add_compliance_and_parallel_branches_add_stiffness() -> None:
    """Series branches add compliances and parallel branches add stiffnesses."""
    # Six springs of stiffness 5 form two series branches of 5/3 each, so the total is 10/3.
    # [1, 1, 1, 30, 30, 30] gives 1/3 + 10 = 31/3. In the three-spring example, [2, 2, 3] with
    # branches [[0, 1], [2]] gives 1 + 3 = 4. The sums run in branch order from zero, so the
    # values hold to rounding.
    six = series_parallel_stiffness(
        [[5] * 6, [1, 1, 1, 30, 30, 30], [1, 2, 3, 4, 5, 6], [30] * 6, [1] * 6], SPRING_BRANCHES
    )
    assert six.shape == (5, 1)
    assert_allclose(
        six[:, 0],
        [3.333333333333333, 10.333333333333334, 2.167076167076167, 20.0, 0.6666666666666666],
        rtol=1e-15,
    )
    three = series_parallel_stiffness([[2, 2, 3], [1, 4, 4]], [[0, 1], [2]])
    assert_allclose(three[:, 0], [4.0, 4.8], rtol=1e-15)
    assert series_parallel_stiffness(np.empty((0, 6)), SPRING_BRANCHES).shape == (0, 1)


# A zero stiffness would divide by zero, and a negative spring is not physical. The branches
# must use every spring column exactly once.
@pytest.mark.parametrize(
    ("stiffnesses", "branches"),
    [
        ([[0.0, 1.0, 1.0]], [[0, 1], [2]]),
        ([[-1.0, 1.0, 1.0]], [[0, 1], [2]]),
        ([[np.nan, 1.0, 1.0]], [[0, 1], [2]]),
        ([[1.0, 1.0, 1.0]], [[0, 1, 2], []]),
        ([[1.0, 1.0, 1.0]], [[0, 1], [3]]),
        ([[1.0, 1.0, 1.0]], [[0, 1], [1, 2]]),
        ([[1.0, 1.0, 1.0]], [[0, 1]]),
    ],
    ids=["zero", "negative", "nan", "empty-branch", "out-of-range", "repeated", "missing"],
)
def test_spring_model_rejects_invalid_branches_and_stiffness(
    stiffnesses: list[list[float]], branches: list[list[int]]
) -> None:
    """A nonpositive or NaN stiffness, or branches that are not a partition, raise."""
    with pytest.raises(ValueError):
        series_parallel_stiffness(stiffnesses, branches)


def test_spring_study_runs_both_geometries_with_the_same_settings(tmp_path: Path) -> None:
    """Both study runs keep the iteration limits and region types, and bad inputs make no folder."""
    # 2 + 1 fixed iterations give three iteration records. Both runs start from the good design
    # k = 5, so their measures are finite and positive.
    study = run(
        number_samples=30,
        maximum_exploration_iterations=2,
        maximum_consolidation_iterations=1,
        rng=4,
        results_folder=None,
        show_figures=False,
    )
    for result, region_type in (
        (study.planar_trimming, PlanarRegion),
        (study.corner_removal, CornerRemovalRegion),
    ):
        assert len(result.iterations) == 3
        assert len(result.candidate_regions) == 2
        assert all(isinstance(region, region_type) for region in result.candidate_regions)
        measures = result.final_component_measure
        assert measures is not None
        assert np.all(np.isfinite(measures)) and np.all(measures > 0.0)
    assert all(seconds > 0.0 for seconds in study.elapsed_seconds)
    with pytest.raises(ValueError, match="number_samples"):
        run(number_samples=0, results_folder=tmp_path)
    with pytest.raises(ValueError, match="evolution_iterations"):
        run(
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=1,
            evolution_iterations=(3,),
            results_folder=tmp_path,
        )
    assert not any(tmp_path.iterdir())
