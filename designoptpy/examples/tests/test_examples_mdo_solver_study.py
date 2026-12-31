# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check how solver choices affect the Sellar study."""

import pytest

from designoptpy import mdo
from examples.multidisciplinary_optimization import solver_study


def test_solver_choices_recover_the_same_sellar_minimum() -> None:
    """The warm starts and retries must occur and preserve the reference cost."""
    study = solver_study.run(results_folder=None, show_figures=False)
    for result in study.runs:
        assert result.success and result.feasible
        assert result.objective_value == pytest.approx(3.183394, abs=1e-5)
    runs = dict(zip(study.labels, study.runs, strict=True))
    warm, retry = runs["MDF warm"], runs["MDF retry"]
    assert isinstance(warm, mdo.MdoResult) and isinstance(retry, mdo.MdoResult)
    assert any(a.stage == "warm" for a in warm.attempts)
    assert any(a.stage == "fallback" and a.status == "converged" for a in retry.attempts)


def test_failed_attempt_and_retry_share_the_row_limit() -> None:
    """A retry can exhaust the allowance before the first feedback solution."""
    study = solver_study.run(max_discipline_rows=20, results_folder=None, show_figures=False)
    assert all(sum(run.rows.values()) <= 20 for run in study.runs)
    runs = dict(zip(study.labels, study.runs, strict=True))
    retry = runs["MDF retry"]
    assert isinstance(retry, mdo.MdoResult)
    first, fallback = retry.attempts
    assert first.number == fallback.number and first.status == "analysis_failed"
    assert fallback.stage == "fallback" and fallback.status == "max_discipline_rows"
    assert retry.first_feasible is None and not retry.success
    assert runs["MDF warm"].first_feasible is not None
