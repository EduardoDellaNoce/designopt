# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the multi-fidelity box lesson of tutorial 04: costs, calibration policy, and inputs.

The calls use small budgets: few iterations, few candidates, and few validation designs.
They pass ``results_folder=None`` or a temporary folder and ``show_figures=False``, so no
window opens. Every cost counts rows sent to the true model; validation rows never count.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from designoptpy.core.geometry import Box
from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from examples.tutorials.tutorial_04_multi_fidelity import run as multi_fidelity_lesson

PNG_SIGNATURE = b"\x89PNG"


def test_multi_fidelity_lesson_counts_the_true_model_evaluations(tmp_path: Path) -> None:
    """Each cost category counts its true-model rows, and both figures and the results are saved.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two active-learning rounds of one design after 10 initial designs give 12 training
    rows. The high-fidelity search sends every design of its two fixed iterations of 10
    samples per phase to the true model, so its count equals the evaluated-row total of
    its own result, 40. The multi-fidelity search replaces at most the rows that it
    evaluated. Calibration checks at most 20 designs. The analytical cube has the side
    ``10 / sqrt(3)``. ``Results.json`` holds the same cost counts as the returned record.

    Regression: costs that lose their defined meaning, a counter that loses rows or counts
    uncounted validation rows, a wrong analytical reference, missing figures, or a missing or
    disagreeing ``Results.json``.
    """
    result = multi_fidelity_lesson(
        iterations=2,
        candidate_count=20,
        number_samples=10,
        calibration_candidate_count=20,
        calibration_maximum_evaluations=20,
        calibration_batch_size=10,
        validation_sample_count=100,
        results_folder=tmp_path,
        show_figures=False,
    )
    high_summary = result.high_fidelity.operation_summary
    multi_summary = result.multi_fidelity.operation_summary
    assert high_summary is not None and multi_summary is not None
    assert result.high_fidelity_evaluations == high_summary.total_evaluations == 40
    assert result.training_evaluations == 12
    assert result.calibration_evaluations == result.calibration.tested_rows <= 20
    assert 0 <= result.replaced_evaluations <= multi_summary.total_evaluations
    assert result.multi_fidelity_evaluations == (
        12 + result.calibration_evaluations + result.replaced_evaluations
    )
    assert [row.name for row in result.reference_comparison] == [
        "High fidelity",
        "Low fidelity",
        "Multi-fidelity",
    ]
    for row in result.reference_comparison:
        assert row.reference_volume == pytest.approx((10.0 / np.sqrt(3.0)) ** 3, rel=1e-12)
    for name in ("boxes.png", "projections.png"):
        (figure_path,) = tmp_path.rglob(name)
        assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    (results_path,) = tmp_path.rglob(RUN_RESULTS_FILE)
    document = read_run_results(results_path)
    assert document["run_name"] == "tutorial_04_multi_fidelity"
    results = document["results"]
    assert isinstance(results, dict)
    assert results["high_fidelity_evaluations"] == 40
    assert results["multi_fidelity_evaluations"] == result.multi_fidelity_evaluations


def test_multi_fidelity_latin_hypercube_costs_its_designs() -> None:
    """The Latin hypercube branch fits once and costs exactly its designs.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    One Latin hypercube sample of 12 designs is evaluated once and fitted once with a
    linear polynomial, so the training costs 12 rows and leaves no active-learning record.

    Regression: the one-shot branch fails or counts another cost.
    """
    result = multi_fidelity_lesson(
        training_method="latin-hypercube",
        training_sample_count=12,
        surrogate_degree=1,
        iterations=1,
        number_samples=10,
        calibration_candidate_count=10,
        calibration_maximum_evaluations=10,
        calibration_batch_size=10,
        validation_sample_count=10,
        results_folder=None,
        show_figures=False,
    )
    assert result.training_designs.shape == (12, 3)
    assert result.training_evaluations == 12
    assert result.active_learning is None
    assert result.surrogate_degree == 1


def test_multi_fidelity_network_rejects_a_polynomial_degree(tmp_path: Path) -> None:
    """A degree with the network raises before the run folder exists.

    Parameters
    ----------
    tmp_path : Path
        Temporary parent that the failed call must leave empty.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The cascade-forward network has no polynomial degree, so an explicit degree is an input
    error, not an ignored value.

    Regression: a degree accepted for a model without one, or a run folder created before
    the check.
    """
    with pytest.raises(
        ValueError,
        match=(
            "surrogate_degree applies only to surrogate_model='polynomial'; omit it for "
            "surrogate_model='cascade-forward-network'"
        ),
    ):
        multi_fidelity_lesson(
            surrogate_model="cascade-forward-network",
            surrogate_degree=2,
            results_folder=tmp_path,
            show_figures=False,
        )
    assert not list(tmp_path.iterdir())


def test_multi_fidelity_lesson_replaces_every_query_without_observed_errors() -> None:
    """Without an observed calibration error, the conservative policy replaces every row.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    In ``[-1, 1]**3`` every true distance is at most ``sqrt(3) < 5``, and the quadratic fit
    predicts far below 5 there, so calibration observes no wrong label and the threshold is
    unavailable. The multi-fidelity search then sends every one of its ``2 * 1 * 10 = 20``
    rows to the true model.

    Regression: an unavailable threshold treated as trust (no replacement) instead of the
    conservative policy.
    """
    result = multi_fidelity_lesson(
        training_method="latin-hypercube",
        training_sample_count=40,
        iterations=1,
        number_samples=10,
        calibration_candidate_count=50,
        calibration_maximum_evaluations=20,
        calibration_batch_size=10,
        calibration_region=Box(np.full(3, -1.0), np.full(3, 1.0)),
        validation_sample_count=100,
        results_folder=None,
        show_figures=False,
    )
    assert result.calibration.status == "NoErrorsObserved"
    assert result.score_threshold is None
    summary = result.multi_fidelity.operation_summary
    assert summary is not None
    assert result.replaced_evaluations == summary.total_evaluations == 2 * 1 * 10
