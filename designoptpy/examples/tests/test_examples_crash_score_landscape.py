# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the requirement scores of the crash score landscape lesson.

The lesson scores Latin hypercube designs of the two-variable crash. The call passes
``results_folder=None`` and ``show_figures=False``, so the test writes no file and opens no
window.
"""

from __future__ import annotations

import numpy as np

from examples.application_examples.crash_score_landscape import run
from examples.application_examples.engineering_applications import car_crash_2d


def test_best_sampled_crash_score_meets_every_requirement() -> None:
    """The score signs agree with the labels, and the best sampled design is good.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A good design scores the negative geometric mean of its margins, so it scores at most
    zero; a bad design scores the norm of its violations, which is positive. About 6 percent
    of the force box is good, so 500 samples hold good designs (35 with the default seed), and
    the smallest score belongs to a good design. The raw model responses of that design must
    then meet the limits ``E_rem <= 0``, ``0 <= a_max <= 313.92``, and ``F1 - F2 <= 0``.

    Regression: a score sign that disagrees with the labels, or a bad design selected while
    good designs exist.
    """
    result = run(number_samples=500, results_folder=None, show_figures=False)
    assert result.designs.shape == (500, 2)
    assert np.all(result.scores[result.is_good] <= 0.0)
    assert np.all(result.scores[~result.is_good] > 0.0)
    assert result.scores[result.best_index] <= 0.0
    energy, acceleration, order = car_crash_2d(
        result.designs[result.best_index][None, :], (2000.0, 0.3, 0.3, 15.6)
    )[0]
    assert energy <= 0.0
    assert 0.0 <= acceleration <= 32.0 * 9.81
    assert order <= 0.0
