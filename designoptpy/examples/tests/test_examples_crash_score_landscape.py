# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the requirement scores of the crash score landscape lesson."""

from __future__ import annotations

import numpy as np

from examples.application_examples.crash_score_landscape import run
from examples.application_examples.engineering_applications import car_crash_2d


def test_best_sampled_crash_score_meets_every_requirement() -> None:
    """The score signs agree with the labels, and the best sampled design is good."""
    # About 6 percent of the force box is good, so 500 samples hold good designs (35 here).
    result = run(number_samples=500, results_folder=None, show_figures=False)
    assert result.designs.shape == (500, 2)
    # A good design scores minus the geometric mean of its margins; a bad one, the violation norm.
    assert np.all(result.scores[result.is_good] <= 0.0)
    assert np.all(result.scores[~result.is_good] > 0.0)
    assert result.scores[result.best_index] <= 0.0
    energy, acceleration, order = car_crash_2d(
        result.designs[result.best_index][None, :], (2000.0, 0.3, 0.3, 15.6)
    )[0]
    assert energy <= 0.0
    assert 0.0 <= acceleration <= 32.0 * 9.81
    assert order <= 0.0
