"""Test cross-validation folds, weights, predictor counts, and model-selection losses.

Affine responses give exact held-out predictions. Literal fold assignments and weights
give hand-calculated weighted means and losses.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.surrogate import (
    FitMetadataPolicy,
    GaussianProcessSurrogate,
    LinearSurrogate,
    ModelSelectionPolicy,
    cross_validate,
)


def test_cross_validation_is_reproducible() -> None:
    """Repeated seeded partitions predict the held-out linear response correctly.

    The remaining folds determine a linear model that exactly represents this response.
    Equal generator seeds give both runs the same held-out partitions.
    """
    x = np.arange(12, dtype=float)[:, None]
    y = 2 * x + 1
    first = cross_validate(
        LinearSurrogate, x, y, data_validation_partition=3, rng=np.random.default_rng(4)
    )
    second = cross_validate(
        LinearSurrogate, x, y, data_validation_partition=3, rng=np.random.default_rng(4)
    )
    np.testing.assert_array_equal(first.fold_index, second.fold_index)
    assert_allclose(first.predictions, y, atol=1e-10)


def test_cross_validation_preserves_explicit_fold_data_and_compact_metrics() -> None:
    """Explicit fold assignments control held-out predictions and compact output."""
    x = np.arange(4, dtype=float)[:, None]
    y = np.column_stack((2.0 * x[:, 0] + 1.0, 4.0 - x[:, 0]))
    partition = np.array([7, 3, 7, 3])
    full = cross_validate(LinearSurrogate, x, y, data_validation_partition=partition)
    np.testing.assert_array_equal(full.fold_index, [0, 1, 0, 1])
    assert len(full.folds) == 2
    assert_allclose(full.folds[0].design_training, [[1.0], [3.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(full.folds[0].design_validation, [[0.0], [2.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(full.folds[0].predicted_measure_validation, y[[0, 2]])
    assert_allclose(full.fold_metrics[0].mae, 0.0, atol=1e-12)
    assert_allclose(full.model.predict(x).mean, y, atol=1e-12)
    compact = cross_validate(
        LinearSurrogate,
        x,
        y,
        data_validation_partition=partition,
        save_only_performance_metrics=True,
    )
    assert compact.folds == ()
    assert len(compact.fold_metrics) == 2
    assert compact.save_only_performance_metrics


@pytest.mark.parametrize(
    "partition,rows,token",
    [
        ([7, 7, 7, 7], 4, "partition assignments"),
        (2, 3, "one row"),
        (1, 4, "between two"),
        ([1, 2], 4, "partition assignments"),
    ],
)
def test_cross_validation_rejects_invalid_partitions(
    partition: object, rows: int, token: str
) -> None:
    """One fold, mismatched rows, a single fold count, and short assignments all fail."""
    x = np.arange(4, dtype=float)[:, None]
    y = np.column_stack((2.0 * x[:, 0] + 1.0, 4.0 - x[:, 0]))
    with pytest.raises(ValueError, match=token):
        cross_validate(LinearSurrogate, x, y[:rows], data_validation_partition=partition)


@pytest.mark.parametrize("level,emits", [("info", True), (None, False), ("off", False)])
def test_cross_validation_logging_level_controls_fold_progress_records(
    caplog: pytest.LogCaptureFixture, level: str | None, emits: bool
) -> None:
    """An info level reports fold progress; None and off report nothing at any severity."""
    caplog.set_level(logging.DEBUG, logger="designopt.surrogate.validation")
    x = np.arange(4.0)[:, None]
    cross_validate(
        LinearSurrogate, x, 2.0 * x + 1.0, data_validation_partition=2, logging_level=level
    )
    records = [r for r in caplog.records if r.name == "designopt.surrogate.validation"]
    assert bool(records) is emits


def test_cross_validation_uses_model_or_caller_predictor_count() -> None:
    """Linear adjusted R-squared agrees with its formula-based one-predictor value."""
    x = np.arange(8.0)[:, None]
    result = cross_validate(
        LinearSurrogate, x, x * x, data_validation_partition=[1, 1, 1, 1, 2, 2, 2, 2]
    )
    assert_allclose(
        [fold.adjusted_r_squared[0] for fold in result.fold_metrics],
        [-40.26530612244898, -2.320197044334975],
        atol=1e-10,
    )
    explicit = cross_validate(
        LinearSurrogate,
        x,
        x * x,
        data_validation_partition=[1, 1, 1, 1, 2, 2, 2, 2],
        n_predictors=0,
    )
    assert_allclose(
        explicit.fold_metrics[0].adjusted_r_squared, explicit.fold_metrics[0].r_squared, atol=1e-12
    )


def test_unknown_cv_predictor_count_keeps_adjusted_metric_unavailable() -> None:
    """R-squared remains available while unknown adjusted degrees are explicit NaN."""

    class UnknownCountLinear(LinearSurrogate):
        """Fitted linear test model that reports an unavailable predictor count."""

        @property
        def n_predictors(self) -> None:  # type: ignore[override]
            """Report that the caller has not established the count."""
            return None

    x = np.arange(8.0)[:, None]
    result = cross_validate(
        UnknownCountLinear, x, x * x, data_validation_partition=[1, 1, 1, 1, 2, 2, 2, 2]
    )
    assert np.isnan(result.fold_metrics[0].adjusted_r_squared).all()
    assert np.isfinite(result.fold_metrics[0].r_squared).all()


@pytest.mark.parametrize("covariance", [False, True])
def test_weighted_cv_subsets_training_and_diagnostic_weights(covariance: bool) -> None:
    """Each fold, final fit, and report preserve original-row weight association."""
    weights = np.array([1.0, 3.0, 1.0, 3.0])
    result = cross_validate(
        LinearSurrogate,
        np.zeros((4, 1)),
        [0.0, 4.0, 4.0, 0.0],
        data_validation_partition=[1, 1, 2, 2],
        training_weights=np.diag(weights) if covariance else weights,
        diagnostic_weights=np.array([1.0, 0.0, 3.0, 0.0]),
    )
    assert_allclose(result.predictions, [[1.0], [1.0], [3.0], [3.0]], atol=1e-12)
    assert_allclose(result.model.predict([[0.0]]).mean, [[2.0]], atol=1e-12)
    assert_allclose(result.metrics.mse, [1.0], atol=1e-12)


def test_cv_fit_adapter_receives_aligned_metadata_and_covariance() -> None:
    """A generic fit adapter yields the literal weighted adjusted-mean solution."""

    def adapter(
        model: LinearSurrogate,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        metadata: FitMetadataPolicy,
    ) -> LinearSurrogate:
        """Fit adjusted observations using the already-subset covariance matrix."""
        adjusted = y + np.asarray(metadata.row_metadata["offset"])[:, None]
        return model.fit(x, adjusted, sample_weights=weights)

    result = cross_validate(
        LinearSurrogate,
        np.zeros((4, 1)),
        np.ones(4),
        data_validation_partition=[1, 1, 2, 2],
        training_weights=np.diag([1.0, 3.0, 1.0, 3.0]),
        fit_metadata=FitMetadataPolicy(row_metadata={"offset": [0.0, 4.0, 4.0, 0.0]}),
        fit_adapter=adapter,
    )
    assert_allclose(result.predictions, [[2.0], [2.0], [4.0], [4.0]], atol=1e-12)
    assert_allclose(result.model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)


def test_cross_validation_checks_every_diagnostic_fold_before_model_creation() -> None:
    """A predictable zero-mass held-out fold fails before any factory or fitting work."""

    def forbidden() -> LinearSurrogate:
        """Fail if an invalid diagnostic fold reaches model creation."""
        pytest.fail("invalid diagnostic weights reached model factory")

    with pytest.raises(ValueError, match=r"diagnostic_weights.*fold"):
        cross_validate(
            forbidden,
            np.arange(4.0)[:, None],
            np.arange(4.0),
            data_validation_partition=[1, 2, 2, 1],
            diagnostic_weights=np.array([1.0, 0.0, 0.0, 1.0]),
        )


def test_cross_validation_keeps_zero_entries_when_each_fold_has_positive_mass() -> None:
    """Per-observation zeros remain valid when both held-out folds can report metrics."""
    result = cross_validate(
        LinearSurrogate,
        np.arange(4.0)[:, None],
        np.array([1.0, 2.0, 3.0, 4.0]),
        data_validation_partition=[1, 2, 2, 1],
        diagnostic_weights=np.array([1.0, 0.0, 2.0, 0.0]),
    )
    assert_allclose(result.predictions[:, 0], [1, 2, 3, 4], atol=1e-12)
    assert_allclose(result.metrics.rmse, [0], atol=1e-12)


def test_model_selection_groups_and_weighted_loss_have_independent_expectations() -> None:
    """Groups stay together, and the weighted second-output squared error is 7.

    The effective rows 0 and 2 have weights 1 and 3 and squared errors 1 and 9.
    Their normalized weighted mean is (1 + 27) / 4 = 7.
    """
    policy = ModelSelectionPolicy(
        partition=[4, 4, 9, 9],
        sample_weights=np.array([1.0, 0.0, 3.0, 0.0]),
        output_weights=np.array([0.0, 1.0]),
    )
    x = np.arange(4.0)[:, None]
    y = np.zeros((4, 2))
    for training, validation in policy.splits(x, y, 2):
        assert not set(training) & set(validation)
        assert set(validation) in ({0, 1}, {2, 3})
    assert policy.score(
        y, np.array([[100.0, 1.0], [0.0, 9.0], [100.0, 3.0], [0.0, 9.0]])
    ) == pytest.approx(7.0)
    model = GaussianProcessSurrogate(
        basis_candidates=("zero", "linear"),
        model_selection_policy=ModelSelectionPolicy(partition=[1, 1, 2, 2]),
        optimize_hyperparameters=False,
        standardize=False,
        noise=0.1,
    ).fit(x, 1.0 + 2.0 * x)
    assert model.selected_basis == "linear"
    assert_allclose(model.predict([[1.5]]).mean, [[4.0]], atol=1e-8)
    # Two basis candidates over two groups give four selection fits.
    assert model.model_selection_fit_count == 4


def test_selection_weight_scaling_and_zero_exclusion_preserve_literal_loss() -> None:
    """Finite large weights normalize safely and zero-weight outliers are excluded."""
    policy = ModelSelectionPolicy(
        sample_weights=np.array([1e308, 1e308, 0.0]), output_weights=np.array([1e308, 0.0])
    )
    loss = policy.score(np.zeros((3, 2)), np.array([[1.0, 1e308], [3.0, -1e308], [1e308, 1e308]]))
    # The two effective first-output squared errors 1 and 9 have equal weight.
    assert loss == pytest.approx(5.0)


def test_gp_output_weight_policy_changes_selected_basis_for_competing_outputs() -> None:
    """Weighted selection targets the formula-based linear output over a larger noisy one."""
    x = np.array([[-1.0], [-0.5], [0.5], [1.0]])
    y = np.column_stack((2.0 + x[:, 0], [10.0, -10.0, 10.0, -10.0]))
    options: dict[str, object] = dict(
        basis_candidates=("zero", "linear"),
        length_scale=1.0,
        optimize_hyperparameters=False,
        standardize=False,
        noise=0.1,
        model_selection_folds=2,
    )
    default = GaussianProcessSurrogate(**options).fit(x, y)  # type: ignore[arg-type]
    targeted = GaussianProcessSurrogate(
        **options,  # type: ignore[arg-type]
        model_selection_policy=ModelSelectionPolicy(output_weights=np.array([1.0, 0.0])),
    ).fit(x, y)
    assert default.selected_basis == "zero"
    assert targeted.selected_basis == "linear"
    assert_allclose(targeted.predict([[0.25]]).mean[:, 0], [2.25], atol=1e-8)
