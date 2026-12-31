# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the nonlinear multidisciplinary design optimization (MDO) lessons."""

import numpy as np
import pytest

from designoptpy import mdo
from examples.multidisciplinary_optimization import aao, sand, sellar, sellar_study


def test_equations_alone_do_not_impose_target_agreement() -> None:
    """The all-at-once example must separate state equations from target discrepancies."""
    trial = aao.inconsistent_trial()
    np.testing.assert_array_equal(trial.governing, [[0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(trial.consistency, [[-2.0, 1.0]])
    assert trial.inequalities[0, 0] > 0


def test_full_state_solutions_match_the_positive_root() -> None:
    """Both formulations must recover the same nonlinear state and constrained minimum."""
    simultaneous = sand.run(results_folder=None, show_figures=False)
    all_at_once = aao.run(results_folder=None, show_figures=False)
    start = simultaneous.history[0]
    assert start.inequalities[0, 0] == 0.0
    np.testing.assert_allclose(start.scaled_governing[0], [-11 / 4, 1, -1])
    for result in (simultaneous, all_at_once):
        assert result.success and result.feasible and result.consistent
        assert result.final is not None
        np.testing.assert_allclose(result.final.packed[0, :4], [3, 4, 5, 4], atol=1e-5, rtol=0)
        np.testing.assert_allclose(result.final.objectives, [13], atol=1e-5, rtol=0)


def test_sellar_solutions_match_the_active_response_limit() -> None:
    """Solving each discipline and introducing targets must recover the same Sellar solution."""
    comparison = sellar.run(results_folder=None, show_figures=False)
    y1 = 3.16
    z1 = 0.1 + np.sqrt(0.01 + y1 + 0.2 * np.sqrt(y1))
    y2 = z1 + np.sqrt(y1)
    for result in (comparison.mdf, comparison.idf):
        assert result.success and result.feasible and result.consistent
        assert result.final is not None
        np.testing.assert_allclose(result.final.values[0], [z1, 0, 0, y1, y2], atol=1e-5, rtol=0)
        np.testing.assert_allclose(result.final.objectives, [y1 + np.exp(-y2)], atol=1e-5, rtol=0)


def test_sellar_partials_follow_the_local_input_order() -> None:
    """Analytical slopes must match both branches of the square-root extension."""
    model, _ = sellar.problem(analytical=True)
    first, second = model.disciplines
    for item, values in (
        (first, [2.0, 3.0, 4.0, 5.0]),
        (second, [2.0, 3.0, 4.0]),
        (second, [2.0, 3.0, -4.0]),
        (model.objectives[0], [1.0, 2.0, 3.0, 4.0]),
        (model.inequalities[0], [3.0]),
        (model.inequalities[1], [4.0]),
    ):
        row = np.array([values])
        delta = 1e-5 * np.eye(row.size)
        upper = np.asarray(item.function(row + delta), dtype=float)
        lower = np.asarray(item.function(row - delta), dtype=float)
        slopes = (upper - lower) / 2e-5
        assert item.jacobian is not None
        np.testing.assert_allclose(np.asarray(item.jacobian(row)), slopes.reshape(1, -1), atol=1e-9)
    assert second.jacobian is not None
    with pytest.raises(ValueError, match="no derivative"):
        second.jacobian(np.zeros((1, 3)))


def test_sellar_split_assigns_each_limit_to_its_response_producer() -> None:
    """The ownership exercise must preserve both original inequalities in order."""
    model, _ = sellar.problem()
    for split in (False, True):
        assignments = {
            case.label: case.decomposition.apply(model)
            for case in sellar_study.cases(model, split=split)
            if isinstance(case, mdo.Case) and case.decomposition is not None
        }
        for label in ("ECO", "EPD", "IPD"):
            first, second = assignments[label].inequalities
            assert first.owner == "first"
            assert second.owner == ("second" if split else "first")
            value = np.array([[4.0]])
            np.testing.assert_allclose(np.asarray(first.function(value)), [[-0.84]])
            np.testing.assert_allclose(np.asarray(second.function(value)), [[-20.0]])
