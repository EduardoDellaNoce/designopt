# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the comparison of growth-rate models and box measures on the ellipse problem.

The lesson runs box solution space optimization (SSO) four times from one shared random
stream state and reports the geometry of each returned box. The tests use small budgets and
write no file outside a temporary folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from designoptpy.sso import OptimizationPhase
from examples.simple_examples.growth_and_measure_alternatives import (
    ALTERNATIVES,
    compare_alternatives,
    run,
)


def test_alternatives_start_from_one_stream_and_report_box_geometry() -> None:
    """The four runs evaluate the same first batch and report the geometry of their boxes.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each run receives a copy of one generator state, so each first batch draws the same
    designs. One shared generator would give each run a different first batch. The area is the
    product and the minimum width the minimum of the box widths. The ellipse is convex, so the
    box lies inside it exactly when its four corners do.

    Regression: runs that do not share their initial stream, or misreported geometry.
    """
    runs = compare_alternatives(
        number_samples=20,
        maximum_exploration_iterations=2,
        maximum_consolidation_iterations=1,
        rng=5,
    )
    assert tuple((item.name, item.description) for item in runs) == ALTERNATIVES
    first = runs[0].result.iterations[0].evaluated_samples
    assert first is not None
    for item in runs:
        batch = item.result.iterations[0].evaluated_samples
        assert batch is not None
        assert np.array_equal(batch, first)
        box = item.result.candidate_box
        lengths = box.lengths
        assert item.area == np.prod(lengths)
        assert item.minimum_width == np.min(lengths)
        corners = np.array([[x1, x2] for x1 in box.as_array()[:, 0] for x2 in box.as_array()[:, 1]])
        expected_inside = bool(np.all(corners[:, 0] ** 2 + 4.0 * corners[:, 1] ** 2 <= 1.0))
        assert item.inside_ellipse == expected_inside
        explorations = [
            record
            for record in item.result.iterations
            if record.phase == OptimizationPhase.EXPLORATION
        ]
        assert item.growth_rates.shape == (len(explorations),)


def test_alternatives_check_counts_before_creating_a_run_folder(tmp_path: Path) -> None:
    """An invalid sample count fails before the run folder exists.

    Parameters
    ----------
    tmp_path : Path
        Empty temporary folder from pytest, used as the parent of the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A box SSO iteration needs at least one sample. The check runs before the run folder is
    opened, so the parent folder stays empty.

    Regression: a run folder created for invalid input.
    """
    with pytest.raises(ValueError, match="number_samples"):
        run(number_samples=0, results_folder=tmp_path, show_figures=False)
    assert not any(tmp_path.iterdir())
