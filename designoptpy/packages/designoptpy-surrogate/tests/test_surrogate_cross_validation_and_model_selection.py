# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test cross-validation folds, weights, and predictor counts, and model-selection losses."""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.surrogate import (
    FitMetadataPolicy,
    GaussianProcessSurrogate,
    LinearSurrogate,
    ModelSelectionPolicy,
    cross_validate,
)
from designoptpy.surrogate.model_protocols import TrainableModel


def test_cross_validation_is_reproducible() -> None:
    """Equal seeds give equal folds and exact held-out predictions of an affine response."""
    # The remaining folds determine a linear model that represents this response exactly.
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
    """Explicit folds keep row association, metrics, and the all-data fit, also in compact mode."""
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
    assert full.model is not None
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
    partition: list[int] | int, rows: int, token: str
) -> None:
    """One fold, mismatched rows, a fold count of one, and short assignments raise ValueError."""
    x = np.arange(4, dtype=float)[:, None]
    y = np.column_stack((2.0 * x[:, 0] + 1.0, 4.0 - x[:, 0]))
    with pytest.raises(ValueError, match=token):
        cross_validate(LinearSurrogate, x, y[:rows], data_validation_partition=partition)


@pytest.mark.parametrize(
    "refit_all_rows,final_messages",
    [(True, ["Training the final model on all 4 rows"]), (False, [])],
)
def test_cross_validation_reports_each_fold_and_the_final_fit(
    caplog: pytest.LogCaptureFixture, refit_all_rows: bool, final_messages: list[str]
) -> None:
    """Each fold fit, and the final fit only when it runs, emits one INFO progress record."""
    caplog.set_level(logging.INFO, logger="designoptpy.surrogate.validation")
    # Four rows in two folds give two fold fits; the final fit uses all four rows.
    x = np.arange(4.0)[:, None]
    cross_validate(
        LinearSurrogate,
        x,
        2.0 * x + 1.0,
        data_validation_partition=2,
        refit_all_rows=refit_all_rows,
    )
    records = [r for r in caplog.records if r.name == "designoptpy.surrogate.validation"]
    assert all(record.levelno == logging.INFO for record in records)
    assert [record.getMessage() for record in records] == [
        "Training cross-validation fold 1/2",
        "Training cross-validation fold 2/2",
        *final_messages,
    ]


@pytest.mark.parametrize("pool", ["thread", "process"])
def test_cross_validation_with_an_executor_matches_the_sequential_folds(pool: str) -> None:
    """Thread and process executors give the sequential predictions, metrics, and fold order."""
    # The linear model is deterministic and the partition is fixed before any fit, so the
    # executor changes only where the fits run. The process pool also checks that the fit
    # job and the model class can be sent to a worker process.
    # Positive responses keep the logarithmic metrics available.
    x = np.column_stack((np.arange(6.0), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]))
    y = np.column_stack((x[:, 0] + 2.0 * x[:, 1] + 1.0, x[:, 0] ** 2 + 30.0))
    partition = [1, 2, 3, 1, 2, 3]
    sequential = cross_validate(LinearSurrogate, x, y, data_validation_partition=partition)
    executor_type = ThreadPoolExecutor if pool == "thread" else ProcessPoolExecutor
    with executor_type(max_workers=2) as executor:
        concurrent = cross_validate(
            LinearSurrogate, x, y, data_validation_partition=partition, executor=executor
        )
    np.testing.assert_array_equal(concurrent.predictions, sequential.predictions)
    np.testing.assert_array_equal(concurrent.fold_index, sequential.fold_index)
    for left, right in zip(concurrent.folds, sequential.folds, strict=True):
        assert left.fold == right.fold
        np.testing.assert_array_equal(left.design_validation, right.design_validation)
        np.testing.assert_array_equal(left.metrics.mae, right.metrics.mae)
    assert concurrent.model is not None and sequential.model is not None
    np.testing.assert_array_equal(
        concurrent.model.predict(x).mean, sequential.model.predict(x).mean
    )


def test_cross_validation_uses_model_or_caller_predictor_count() -> None:
    """Adjusted R-squared uses the model predictor count, or the explicit caller count."""
    x = np.arange(8.0)[:, None]
    # A shift keeps extrapolations positive without changing adjusted R-squared.
    y = x * x + 32.0
    result = cross_validate(
        LinearSurrogate, x, y, data_validation_partition=[1, 1, 1, 1, 2, 2, 2, 2]
    )
    # Formula-based adjusted R-squared values for one predictor.
    assert_allclose(
        [fold.adjusted_r_squared[0] for fold in result.fold_metrics],
        [-40.26530612244898, -2.320197044334975],
        atol=1e-10,
    )
    explicit = cross_validate(
        LinearSurrogate,
        x,
        y,
        data_validation_partition=[1, 1, 1, 1, 2, 2, 2, 2],
        n_predictors=0,
    )
    assert_allclose(
        explicit.fold_metrics[0].adjusted_r_squared, explicit.fold_metrics[0].r_squared, atol=1e-12
    )


def test_cross_validation_without_refit_uses_the_common_fold_predictor_count() -> None:
    """No-refit mode returns no model; unequal fold predictor counts give NaN adjusted R-squared."""

    class RowCountLinear(LinearSurrogate):
        """Linear test model that reports its training row count as its predictor count."""

        @property
        def n_predictors(self) -> int:
            """Return the training row count, which differs between unequal folds."""
            assert self.design_samples is not None
            return int(self.design_samples.shape[0])

    # Every fold of the one-input linear model reports one predictor, as the all-rows model
    # does, so the aggregate metrics equal those of the default call.
    # The offset 40 keeps every response and held-out prediction positive.
    x = np.arange(8.0)[:, None]
    partition = [1, 1, 1, 1, 2, 2, 2, 2]
    default = cross_validate(LinearSurrogate, x, x * x + 40.0, data_validation_partition=partition)
    metrics_only = cross_validate(
        LinearSurrogate,
        x,
        x * x + 40.0,
        data_validation_partition=partition,
        refit_all_rows=False,
    )
    assert metrics_only.model is None
    assert_allclose(
        metrics_only.metrics.adjusted_r_squared, default.metrics.adjusted_r_squared, atol=0.0
    )
    # Folds with 4 and 2 training rows report counts 4 and 2. Either count alone would give a
    # finite adjusted R-squared on 6 rows, but no single count describes the aggregate.
    unequal = cross_validate(
        RowCountLinear,
        np.arange(6.0)[:, None],
        np.arange(6.0)[:, None] ** 2 + 40.0,
        data_validation_partition=[1, 1, 2, 2, 2, 2],
        refit_all_rows=False,
    )
    assert np.isnan(unequal.metrics.adjusted_r_squared).all()
    assert np.isfinite(unequal.metrics.r_squared).all()


def test_unknown_cv_predictor_count_keeps_adjusted_metric_unavailable() -> None:
    """An unknown predictor count gives a NaN adjusted R-squared and a finite R-squared."""

    class UnknownCountLinear(LinearSurrogate):
        """Fitted linear test model that reports an unavailable predictor count."""

        @property
        def n_predictors(self) -> None:
            """Return None: the predictor count is unknown."""
            return None

    x = np.arange(8.0)[:, None]
    result = cross_validate(
        UnknownCountLinear, x, x * x + 32.0, data_validation_partition=[1, 1, 1, 1, 2, 2, 2, 2]
    )
    assert np.isnan(result.fold_metrics[0].adjusted_r_squared).all()
    assert np.isfinite(result.fold_metrics[0].r_squared).all()


@pytest.mark.parametrize("covariance", [False, True])
def test_weighted_cv_subsets_training_and_diagnostic_weights(covariance: bool) -> None:
    """Folds, final fit, and metrics keep training and diagnostic weights on their rows."""
    # Fold 1 trains on rows 2 and 3: (1 * 4 + 3 * 0) / 4 = 1. Fold 2 trains on rows 0 and 1:
    # (1 * 0 + 3 * 4) / 4 = 3. The all-rows weighted mean is 16 / 8 = 2.
    # Diagnostic weights keep rows 0 and 2, each with squared error 1, so the MSE is 1.
    weights = np.array([1.0, 3.0, 1.0, 3.0])
    result = cross_validate(
        LinearSurrogate,
        np.zeros((4, 1)),
        np.array([0.0, 4.0, 4.0, 0.0]),
        data_validation_partition=[1, 1, 2, 2],
        training_weights=np.diag(weights) if covariance else weights,
        diagnostic_weights=np.array([1.0, 0.0, 3.0, 0.0]),
    )
    assert_allclose(result.predictions, [[1.0], [1.0], [3.0], [3.0]], atol=1e-12)
    assert result.model is not None
    assert_allclose(result.model.predict(np.array([[0.0]])).mean, [[2.0]], atol=1e-12)
    assert_allclose(result.metrics.mse, [1.0], atol=1e-12)


def test_cv_fit_adapter_receives_aligned_metadata_and_covariance() -> None:
    """A fit adapter receives fold-subset metadata and covariance and gives the weighted means."""

    def adapter(
        model: TrainableModel,
        x: FloatArray,
        y: FloatArray,
        weights: FloatArray | None,
        metadata: FitMetadataPolicy,
    ) -> LinearSurrogate:
        """Fit the responses plus the fold row offsets with the fold covariance."""
        assert isinstance(model, LinearSurrogate)
        assert weights is not None
        adjusted = y + np.asarray(metadata.row_metadata["offset"])[:, None]
        return model.fit(x, adjusted, sample_weight=weights)

    # The adjusted responses are 1, 5, 5, and 1, with weights 1, 3, 1, and 3. The two
    # training-fold weighted means are 2 and 4. Their all-data weighted mean is 3.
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
    assert result.model is not None
    assert_allclose(result.model.predict(np.array([[0.0]])).mean, [[3.0]], atol=1e-12)


def test_cross_validation_checks_every_diagnostic_fold_before_model_creation() -> None:
    """A held-out fold with zero diagnostic mass fails before model creation or fitting."""

    def forbidden() -> Never:
        """Fail the test if cross-validation calls the model factory."""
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
    """Zero diagnostic weights stay valid when each held-out fold has positive diagnostic mass."""
    result = cross_validate(
        LinearSurrogate,
        np.arange(4.0)[:, None],
        np.array([1.0, 2.0, 3.0, 4.0]),
        data_validation_partition=[1, 2, 2, 1],
        diagnostic_weights=np.array([1.0, 0.0, 2.0, 0.0]),
    )
    assert_allclose(result.predictions[:, 0], [1, 2, 3, 4], atol=1e-12)
    assert_allclose(result.metrics.rmse, [0], atol=1e-12)


def test_model_selection_forwards_score_options_to_the_custom_loss() -> None:
    """A custom model-selection scorer receives score_options unchanged."""

    def scaled_absolute_error(true: np.ndarray, predicted: np.ndarray, *, scale: float) -> float:
        """Return scale times the mean absolute error of aligned real measure matrices."""
        return float(scale * np.mean(np.abs(true - predicted)))

    policy = ModelSelectionPolicy(scorer=scaled_absolute_error, score_options={"scale": 3.0})
    assert policy.score(np.array([[1.0], [3.0]]), np.array([[2.0], [6.0]])) == 6.0


def test_model_selection_groups_and_weighted_loss_have_independent_expectations() -> None:
    """Grouped folds keep groups together, and the weighted selection loss is the literal value."""
    policy = ModelSelectionPolicy(
        partition=[4, 4, 9, 9],
        sample_weight=np.array([1.0, 0.0, 3.0, 0.0]),
    )
    x = np.arange(4.0)[:, None]
    y = np.zeros((4, 1))
    for training, validation in policy.splits(x, y, 2):
        assert not set(training) & set(validation)
        assert set(validation) in ({0, 1}, {2, 3})
    # The effective rows 0 and 2 have weights 1 and 3 and squared errors 1 and 9.
    # Their normalized weighted mean is (1 + 27) / 4 = 7.
    assert policy.score(y, np.array([[1.0], [9.0], [3.0], [9.0]])) == pytest.approx(7.0)
    model = GaussianProcessSurrogate(
        kernel_candidates=None,
        basis_candidates=("zero", "linear"),
        model_selection_policy=ModelSelectionPolicy(partition=[1, 1, 2, 2]),
        optimize_hyperparameters=False,
        standardize=False,
        noise_standard_deviation=np.sqrt(0.1),
    ).fit(x, 1.0 + 2.0 * x)
    assert model.selected_basis == ("linear",)
    assert_allclose(model.predict(np.array([[1.5]])).mean, np.array([[4.0]]), atol=1e-8)
    # Two basis candidates over two groups give four selection fits.
    assert model.model_selection_fit_count == (4,)


def test_selection_weight_scaling_and_zero_exclusion_preserve_literal_loss() -> None:
    """Large finite weights do not overflow, and zero-weight outliers do not change the loss."""
    policy = ModelSelectionPolicy(sample_weight=np.array([1e308, 1e308, 0.0]))
    loss = policy.score(np.zeros((3, 1)), np.array([[1.0], [3.0], [1e308]]))
    # The two effective squared errors 1 and 9 have equal weight.
    assert loss == pytest.approx(5.0)


def test_gp_selects_the_basis_of_each_output_separately() -> None:
    """Gaussian-process basis selection picks the best basis of each output independently."""
    # The first output 2 + x is exact for the linear basis on held-out rows. The second output
    # alternates 10 and -10, so each held-out fold has the opposite sign of its training fold.
    # The zero basis predicts about 0 there and the linear basis about the wrong sign, so the
    # zero basis wins for that output only.
    x = np.array([[-1.0], [-0.5], [0.5], [1.0]])
    y = np.column_stack((2.0 + x[:, 0], [10.0, -10.0, 10.0, -10.0]))
    model = GaussianProcessSurrogate(
        kernel_candidates=None,
        basis_candidates=("zero", "linear"),
        length_scale=1.0,
        optimize_hyperparameters=False,
        standardize=False,
        noise_standard_deviation=np.sqrt(0.1),
        model_selection_folds=2,
    ).fit(x, y)
    assert model.selected_basis == ("linear", "zero")
    assert_allclose(model.predict(np.array([[0.25]])).mean[:, 0], np.array([2.25]), atol=1e-8)
