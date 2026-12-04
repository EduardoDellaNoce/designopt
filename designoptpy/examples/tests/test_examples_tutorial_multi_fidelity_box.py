# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the multi-fidelity box lesson of tutorial 04: costs, calibration policy, and inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from designoptpy.core.geometry import Box
from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from examples.tutorials.tutorial_04_multi_fidelity import run as multi_fidelity_lesson

PNG_SIGNATURE = b"\x89PNG"


def test_multi_fidelity_lesson_counts_the_true_model_evaluations(tmp_path: Path) -> None:
    """Each cost counts its true-model rows, and both figures and the results are saved."""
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
    # High fidelity: two fixed iterations of 10 samples per phase. Training: two active-learning
    # rounds of one design after 10 initial designs. Validation rows never count.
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
        # The analytical cube has the side 10 / sqrt(3).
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
    """The Latin hypercube branch fits once and costs exactly its designs."""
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
    """A degree with the network raises before the run folder exists."""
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
    """Without an observed calibration error, the conservative policy replaces every row."""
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
    # In [-1, 1]**3 every true distance is at most sqrt(3) < 5, and the fit predicts far below 5, so
    # calibration sees no wrong label.
    assert result.calibration.status == "NoErrorsObserved"
    assert result.score_threshold is None
    summary = result.multi_fidelity.operation_summary
    assert summary is not None
    assert result.replaced_evaluations == summary.total_evaluations == 2 * 1 * 10
