# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the reported objectives and the combined score of the movable-node optimization lesson."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest

from designoptpy.core.geometry import Box
from designoptpy.truss import MovableNodeTrussStudy, evaluate_movable_node_truss
from examples.application_examples.truss_movable_node_optimization import (
    MovableNodeOptimization,
    run,
)


def _model_performance(study: MovableNodeTrussStudy, design: np.ndarray) -> np.ndarray:
    """Return the displacement (mm), mass (kg), and bar stresses (MPa) of one design."""
    result = evaluate_movable_node_truss(
        design[None, :],
        study.definition,
        cross_section_areas=study.cross_section_area,
        young_moduli=study.young_modulus,
        density=study.density,
    )
    assert result.performance is not None
    return np.asarray(result.performance[0])


@contextmanager
def _check_truss_warnings() -> Iterator[None]:
    """The mass search can reach a sensitive design. The exact path depends on rounding."""
    with warnings.catch_warnings(record=True) as diagnostics:
        warnings.simplefilter("always")
        yield
    for diagnostic in diagnostics:
        assert diagnostic.category is RuntimeWarning
        assert str(diagnostic.message) == (
            "truss conditioning: verified equilibrium has high stiffness sensitivity"
        )


@pytest.fixture(scope="module")
def short_lesson() -> MovableNodeOptimization:
    """Run the lesson on ``4-coordinate-planar`` with 10 SQP iterations per problem, once."""
    with _check_truss_warnings():
        return run(
            topology="4-coordinate-planar",
            max_iterations=10,
            results_folder=None,
            show_figures=False,
        )


def test_movable_node_optimization_reports_the_model_responses_of_its_designs(
    short_lesson: MovableNodeOptimization,
) -> None:
    """Each objective is the model response of its design, which lies inside its design space."""
    study = short_lesson.study
    for result, column, space in (
        (short_lesson.displacement, 0, study.displacement_design_space),
        (short_lesson.mass, 1, study.mass_design_space),
        (short_lesson.combined, None, study.displacement_design_space),
    ):
        if column is not None:
            with _check_truss_warnings():
                performance = _model_performance(study, result.design)
            assert result.objective == pytest.approx(performance[column], rel=1e-10)
        _assert_inside(result.design, space)


def test_combined_problem_starts_at_the_displacement_design_and_scores_its_margins(
    short_lesson: MovableNodeOptimization,
) -> None:
    """The combined problem starts at the displacement design and reports the margin score."""
    np.testing.assert_array_equal(
        short_lesson.combined_start_design, short_lesson.displacement.design
    )
    initial = short_lesson.initial_performance[:2]
    combined = short_lesson.combined_performance[:2]
    # The limits are [0, y0]. While y >= y0 / 2, the relative deficit is y / y0 - 1, so the margin
    # is 1 - y / y0. Nonnegative margins score -sqrt(margin_d * margin_m); otherwise the score is
    # the norm of the positive deficits.
    assert np.all(combined >= initial / 2.0)
    margins = 1.0 - combined / initial
    if np.all(margins >= 0.0):
        expected = -np.sqrt(np.prod(margins))
    else:
        expected = float(np.linalg.norm(np.maximum(-margins, 0.0)))
    assert short_lesson.combined.objective == pytest.approx(expected, rel=1e-10, abs=1e-15)


def _assert_inside(design: np.ndarray, space: Box) -> None:
    """Assert that a design lies inside a box within an absolute tolerance of ``1e-10``."""
    assert np.all(design >= space.lower - 1e-10)
    assert np.all(design <= space.upper + 1e-10)
