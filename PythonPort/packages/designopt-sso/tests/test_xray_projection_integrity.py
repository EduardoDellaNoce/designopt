"""Test bounded projection evidence and association of result batches with sample rows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from designopt.sso.models import Box, DesignEvaluation
from designopt.sso.plotting import evaluate_selective_projection, plot_selective_projection


def _analytic(samples: np.ndarray) -> DesignEvaluation:
    """Return deficits from a weighted sum plus a constant, with distinct raw values for each
    sample.

    A weighted sum plus a constant is an affine map. Its known relation between raw values and
    deficits supplies an analytic reference.
    """
    raw = 2 * samples[:, :1] + 3
    return DesignEvaluation(
        samples[:, :1] - 0.5, np.empty((len(samples), 0)), {"performance_measure": raw}
    )


@pytest.mark.parametrize("batch_size", [1, 2, 7])
def test_affine_channels_are_chunk_invariant(batch_size: int) -> None:
    """Raw output arrays and deficits preserve their weighted-sum relation for different batch
    sizes.
    """
    (projection,) = evaluate_selective_projection(
        _analytic,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=7,
        maximum_evaluation_batch_size=batch_size,
        rng=np.random.default_rng(12),
    )
    np.testing.assert_allclose(
        projection.performance_deficit, projection.samples[:, :1] - 0.5, atol=1e-12
    )
    np.testing.assert_allclose(
        projection.performance_measure, 2 * projection.samples[:, :1] + 3, atol=1e-12
    )
    np.testing.assert_array_equal(projection.is_good, projection.samples[:, 0] <= 0.5)


def test_canceling_raw_channel_rows_fail_before_aggregation() -> None:
    """Too few raw rows in one chunk cannot cancel extra rows in another."""

    def malformed(samples: np.ndarray) -> DesignEvaluation:
        """Emit mismatched raw rows whose total would otherwise look correct."""
        rows = 1 if len(samples) == 2 else 2
        return DesignEvaluation(
            samples[:, :1] - 0.5,
            np.empty((len(samples), 0)),
            {"performance_measure": np.zeros((rows, 1))},
        )

    with pytest.raises(ValueError, match="performance_measure"):
        evaluate_selective_projection(
            malformed,
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            number_samples=3,
            maximum_evaluation_batch_size=2,
        )


def test_total_work_cap_precedes_sampling() -> None:
    """Bounded chunks do not permit unbounded total projection work."""

    def forbidden(*args: object, **kwargs: object) -> np.ndarray:
        """Fail if initial validation calls the sampler."""
        raise AssertionError("sampler ran before work validation")

    with pytest.raises(ValueError, match="maximum_total_samples"):
        evaluate_selective_projection(
            _analytic,
            Box([0, 0, 0], [1, 1, 1]),
            Box([0, 0, 0], [1, 1, 1]),
            number_samples=2,
            maximum_total_samples=5,
            sampling_method=forbidden,
        )


def test_reduced_evidence_is_honest_and_renders_nonfirst_pair() -> None:
    """Reduced samples carry only plotted coordinates and mark raw arrays unavailable."""
    figure, projections = plot_selective_projection(
        _analytic,
        Box([0, 10, 100], [1, 20, 200]),
        Box([0, 10, 100], [1, 20, 200]),
        desired_pairs=((1, 2),),
        number_samples=3,
        retain_full_evidence=False,
        maximum_evaluation_batch_size=1,
    )
    try:
        (projection,) = projections
        assert projection.samples_are_projected
        assert projection.performance_measure is None
        assert projection.performance_deficit is None
        assert projection.evaluator_output is None
        assert np.all((projection.samples[:, 0] >= 10) & (projection.samples[:, 0] <= 20))
        assert np.all((projection.samples[:, 1] >= 100) & (projection.samples[:, 1] <= 200))
        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_nested_four_variable_exports_preserve_existing_bytes(tmp_path: Path) -> None:
    """Nested duplicate labels and natural suffixes cannot replace existing output."""
    from designopt.sso._figure_export import _retain_figure
    from designopt.sso.plotting import plot_projection

    box = Box([0, 10, 100, 1000], [1, 20, 200, 2000])
    projections = evaluate_selective_projection(_analytic, box, box, number_samples=2)
    labels = ("x", "q/shared", "q/shared", "q/shared_1")
    figures = []
    try:
        for projection in projections:
            figure, axes = plt.subplots()
            plot_projection(axes, projection)
            first, second = projection.dimensions
            _retain_figure(
                figures, figure, tmp_path, f"{labels[first]}_{labels[second]}", False, {"dpi": 50}
            )
        paths = tuple(tmp_path.rglob("*.png"))
        assert len(paths) == len(projections)
        assert len({path.resolve() for path in paths}) == len(projections)
        before = {path: path.read_bytes() for path in paths}
        for projection, figure in zip(projections, figures.copy(), strict=True):
            first, second = projection.dimensions
            _retain_figure(
                figures, figure, tmp_path, f"{labels[first]}_{labels[second]}", False, {"dpi": 50}
            )
        assert all(path.read_bytes() == data for path, data in before.items())
        assert len(tuple(tmp_path.rglob("*.png"))) == 2 * len(projections)
    finally:
        for figure in figures:
            plt.close(figure)


@pytest.mark.parametrize("stage", ["evaluation", "render", "formatter", "save"])
def test_owned_projection_failure_releases_created_figure(stage: str, tmp_path: Path) -> None:
    """Evaluator, artist, formatter and save errors cannot leak a newly owned figure."""
    prior = set(plt.get_fignums())

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Return all-good rows unless the controlled evaluation fails."""
        if stage == "evaluation":
            raise RuntimeError("controlled evaluation failure")
        return DesignEvaluation(np.zeros((len(samples), 1)), np.empty((len(samples), 0)))

    def formatter(figure: Figure) -> None:
        """Raise only at the formatting boundary."""
        raise RuntimeError("controlled formatter failure")

    options: dict[str, Any] = {}
    if stage == "render":
        options["projection_options"] = {"good_options": {"invalid_artist_option": 1}}
    elif stage == "formatter":
        options["figure_formatter"] = formatter
    elif stage == "save":
        options["save_folder"] = tmp_path
        options["save_options"] = {"formats": "unsupported"}
    try:
        with pytest.raises((RuntimeError, AttributeError, ValueError)):
            plot_selective_projection(
                evaluator, Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), number_samples=2, **options
            )
        assert set(plt.get_fignums()) == prior
    finally:
        for number in set(plt.get_fignums()) - prior:
            plt.close(number)


def test_projection_formatter_failure_preserves_borrowed_figure() -> None:
    """Cleanup may release its own canvas while leaving a caller-owned canvas alive."""
    figure = plt.figure()

    def formatter(target: Figure) -> None:
        """Raise after rendering into the caller-supplied figure."""
        raise RuntimeError("controlled formatter failure")

    try:
        with pytest.raises(RuntimeError):
            plot_selective_projection(
                _analytic,
                Box([0, 0], [1, 1]),
                Box([0, 0], [1, 1]),
                number_samples=2,
                figure=figure,
                figure_formatter=formatter,
            )
        assert plt.fignum_exists(figure.number)
        figure.canvas.draw()
    finally:
        plt.close(figure)
