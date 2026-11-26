# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the series-parallel spring model and the two runs of the six-spring study.

The model values are exact sums of compliances and stiffnesses, so they are compared with a
tight tolerance. The study runs with small budgets and checks invariants, because its regions
depend on random draws. The model cases are also the reference vector
``G297-series-parallel-stiffness.json`` of the plan.
"""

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
    """Verify the total stiffness of the six-spring network and of the three-spring example.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Five equal springs of stiffness 5 in series of three give a branch of ``5/3``, and two
    parallel branches give ``10/3``. ``[1, 1, 1, 30, 30, 30]`` gives ``1/3 + 10 = 31/3``. In
    the three-spring example, ``[2, 2, 3]`` with branches ``[[0, 1], [2]]`` gives
    ``1 + 3 = 4``. The sums run in branch order from zero, so the values hold to rounding.

    Regression: the series and parallel rules swapped.
    """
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
    """Verify that a nonpositive or NaN stiffness and a non-partition of branches raise.

    Parameters
    ----------
    stiffnesses : list[list[float]]
        Case value: one row of three spring stiffnesses.
    branches : list[list[int]]
        Case value: the spring columns of each branch.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A zero stiffness would divide by zero, and a negative spring is not physical. The
    branches must use every spring column exactly once.

    Regression: a division by zero passing as a result or a spring counted twice.
    """
    with pytest.raises(ValueError):
        series_parallel_stiffness(stiffnesses, branches)


def test_spring_study_runs_both_geometries_with_the_same_settings(tmp_path: Path) -> None:
    """Verify the two small runs, their region types, and the input checks before the folder.

    Parameters
    ----------
    tmp_path : Path
        Temporary parent folder of a run folder that must not be created.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With 2 + 1 fixed iterations each run has three iteration records and one region per
    branch. The first run uses planar trimming regions and the second corner-removal regions.
    Both start from the good design ``k = 5`` everywhere, so their measures are finite and
    positive. Invalid counts and evolution indices raise before a run folder exists.

    Regression: a factory applied to the wrong run, a lost iteration limit, or a run folder
    created before input validation.
    """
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
