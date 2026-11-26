# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the reported objectives and the combined score of the movable-node optimization lesson.

The lesson minimizes the displacement and the mass of a movable-node truss, then the combined
margin score from the displacement design. Each reported objective must be the model response
of its design, and the combined score must follow the margin rule. The study call passes
``results_folder=None`` and ``show_figures=False``, so no test writes a file or opens a window.
"""

from __future__ import annotations

import numpy as np
import pytest

from designoptpy.core.geometry import Box
from designoptpy.truss import MovableNodeTrussStudy, evaluate_movable_node_truss
from examples.application_examples.truss_movable_node_optimization import (
    MovableNodeOptimization,
    run,
)


def _model_performance(study: MovableNodeTrussStudy, design: np.ndarray) -> np.ndarray:
    """Return the performance row of one design from the truss model of the study.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of the lesson.
    design : numpy.ndarray
        Movable coordinates of one design.

    Returns
    -------
    numpy.ndarray
        Displacement (mm), mass (kg), and the stress of each bar (MPa).
    """
    result = evaluate_movable_node_truss(
        design[None, :],
        study.definition,
        cross_section_areas=study.cross_section_area,
        young_moduli=study.young_modulus,
        density=study.density,
    )
    return np.asarray(result.performance)[0]


@pytest.fixture(scope="module")
def short_lesson() -> MovableNodeOptimization:
    """Run the lesson on ``4-coordinate-planar`` with 10 SQP iterations per problem, once.

    No inputs.

    Returns
    -------
    MovableNodeOptimization
        The three results. No file is written and no figure is drawn.

    Notes
    -----
    A module-scoped fixture runs the three solves once for the tests that read them.
    """
    return run(
        topology="4-coordinate-planar",
        max_iterations=10,
        results_folder=None,
        show_figures=False,
    )


def test_movable_node_optimization_reports_the_model_responses_of_its_designs(
    short_lesson: MovableNodeOptimization,
) -> None:
    """The displacement and mass objectives are the model responses of their designs.

    Parameters
    ----------
    short_lesson : MovableNodeOptimization
        Lesson of the module fixture.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The displacement problem minimizes column 0 of the model and the mass problem column 1,
    each in its own design space. A new model evaluation of each returned design must give the
    reported objective, and every design must lie inside its design space.

    Regression: an objective from another design or column.
    """
    study = short_lesson.study
    for result, column, space in (
        (short_lesson.displacement, 0, study.displacement_design_space),
        (short_lesson.mass, 1, study.mass_design_space),
        (short_lesson.combined, None, study.displacement_design_space),
    ):
        if column is not None:
            performance = _model_performance(study, result.design)
            assert result.objective == pytest.approx(performance[column], rel=1e-10)
        _assert_inside(result.design, space)


def test_combined_problem_starts_at_the_displacement_design_and_scores_its_margins(
    short_lesson: MovableNodeOptimization,
) -> None:
    """The combined problem starts at the displacement design and reports the margin score.

    Parameters
    ----------
    short_lesson : MovableNodeOptimization
        Lesson of the module fixture.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The limits are ``[0, y0]`` with the initial responses ``y0``. While ``y >= y0 / 2``, the
    relative deficit is ``y / y0 - 1``, so the margin is ``1 - y / y0``. With both margins
    nonnegative the score is ``-sqrt(margin_d * margin_m)``; otherwise it is the Euclidean norm
    of the positive deficits. The same rule gives the reference vector
    ``G249-movable-node-combined-score.json``.

    Regression: the combined solve restarting at the kink, or a different score rule.
    """
    np.testing.assert_array_equal(
        short_lesson.combined_start_design, short_lesson.displacement.design
    )
    initial = short_lesson.initial_performance[:2]
    combined = short_lesson.combined_performance[:2]
    assert np.all(combined >= initial / 2.0)
    margins = 1.0 - combined / initial
    if np.all(margins >= 0.0):
        expected = -np.sqrt(np.prod(margins))
    else:
        expected = float(np.linalg.norm(np.maximum(-margins, 0.0)))
    assert short_lesson.combined.objective == pytest.approx(expected, rel=1e-10, abs=1e-15)


def _assert_inside(design: np.ndarray, space: Box) -> None:
    """Assert that a design lies inside a box within an absolute tolerance of ``1e-10``.

    Parameters
    ----------
    design : numpy.ndarray
        Movable coordinates of one design.
    space : Box
        Design space of the problem.

    Returns
    -------
    None
        No return value. A failed assertion reports a design outside its design space.
    """
    assert np.all(design >= space.lower - 1e-10)
    assert np.all(design <= space.upper + 1e-10)
