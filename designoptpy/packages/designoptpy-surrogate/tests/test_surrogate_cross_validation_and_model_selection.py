# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test cross-validation folds, weights, predictor counts, and model-selection losses.

Affine responses give exact held-out predictions. Literal fold assignments and weights
give hand-calculated weighted means and losses.
"""

from __future__ import annotations

import logging
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.surrogate import (
    FitMetadataPolicy,
    GaussianProcessSurrogate,
    LinearSurrogate,
    ModelSelectionPolicy,
    cross_validate,
)


def test_cross_validation_is_reproducible() -> None:
    """Repeated seeded partitions predict the held-out linear response correctly.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The remaining folds determine a linear model that exactly represents this response. Equal
    generator seeds give both runs the same held-out partitions.

    Regression: Prevent seeded fold generation from changing partitions or exact held-out affine
    predictions.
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
    """Explicit fold assignments control held-out predictions and compact output.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent explicit folds or compact reporting from losing row association, metrics, or
    the all-data fit.
    """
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
    partition: list[int] | int, rows: int, token: str
) -> None:
    """One fold, mismatched rows, a single fold count, and short assignments all fail.

    Parameters
    ----------
    partition : list[int] | int
        Case value: ``[7, 7, 7, 7]``, ``2``, ``1``, ``[1, 2]``.
    rows : int
        Case value: ``4``, ``3``.
    token : str
        Case value: ``'partition assignments'``, ``'one row'``, ``'between two'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid fold counts or assignments from entering cross-validation.
    """
    x = np.arange(4, dtype=float)[:, None]
    y = np.column_stack((2.0 * x[:, 0] + 1.0, 4.0 - x[:, 0]))
    with pytest.raises(ValueError, match=token):
        cross_validate(LinearSurrogate, x, y[:rows], data_validation_partition=partition)


@pytest.mark.parametrize("level,emits", [("info", True), (None, False), ("off", False)])
def test_cross_validation_logging_level_controls_fold_progress_records(
    caplog: pytest.LogCaptureFixture, level: str | None, emits: bool
) -> None:
    """An info level reports fold progress; None and off report nothing at any severity.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        Pytest fixture that captures emitted logging records and restores its logging changes.
    level : str | None
        Case value: ``'info'``, ``None``, ``'off'``.
    emits : bool
        Case value: ``True``, ``False``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent disabled logging from emitting fold progress or enabled logging from
    suppressing it.
    """
    caplog.set_level(logging.DEBUG, logger="designoptpy.surrogate.validation")
    x = np.arange(4.0)[:, None]
    cross_validate(
        LinearSurrogate, x, 2.0 * x + 1.0, data_validation_partition=2, logging_level=level
    )
    records = [r for r in caplog.records if r.name == "designoptpy.surrogate.validation"]
    assert bool(records) is emits


def test_cross_validation_uses_model_or_caller_predictor_count() -> None:
    """Linear adjusted R-squared agrees with its formula-based one-predictor value.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent cross-validation from ignoring model-provided or explicit predictor counts
    in adjusted R-squared.
    """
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
    """R-squared remains available while unknown adjusted degrees are explicit not a number (NaN).

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent unknown predictor counts from inventing adjusted cross-validation metrics.
    """

    class UnknownCountLinear(LinearSurrogate):
        """Fitted linear test model that reports an unavailable predictor count."""

        @property
        def n_predictors(self) -> None:  # type: ignore[override]
            """Report that the caller has not established the count.

            No inputs beyond the instance.

            Returns
            -------
            None
                No return value.
            """
            return None

    x = np.arange(8.0)[:, None]
    result = cross_validate(
        UnknownCountLinear, x, x * x, data_validation_partition=[1, 1, 1, 1, 2, 2, 2, 2]
    )
    assert np.isnan(result.fold_metrics[0].adjusted_r_squared).all()
    assert np.isfinite(result.fold_metrics[0].r_squared).all()


@pytest.mark.parametrize("covariance", [False, True])
def test_weighted_cv_subsets_training_and_diagnostic_weights(covariance: bool) -> None:
    """Each fold, final fit, and report preserve original-row weight association.

    Parameters
    ----------
    covariance : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent training and diagnostic weights from becoming misaligned with fold rows.
    """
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
    """A generic fit adapter yields the literal weighted adjusted-mean solution.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent fit-adapter metadata or covariance subsetting from changing the weighted
    adjusted-mean response.

    The adjusted responses are 1, 5, 5, and 1, with weights 1, 3, 1, and 3. The two training-fold
    weighted means are 2 and 4. Their all-data weighted mean is 3.
    """

    def adapter(
        model: LinearSurrogate,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        metadata: FitMetadataPolicy,
    ) -> LinearSurrogate:
        """Fit adjusted observations using the already-subset covariance matrix.

        Parameters
        ----------
        model : LinearSurrogate
            Controlled fitted or unfitted model required by the behavior described above.
        x : np.ndarray
            Finite real design matrix, with one row per observation or query.
        y : np.ndarray
            Real response values aligned with the design rows.
        weights : np.ndarray
            Observation weights aligned with the current response rows.
        metadata : FitMetadataPolicy
            Row-associated fit metadata already selected for the current training fold.

        Returns
        -------
        LinearSurrogate
            ``model.fit(x, adjusted, sample_weight=weights)``.
        """
        adjusted = y + np.asarray(metadata.row_metadata["offset"])[:, None]
        return model.fit(x, adjusted, sample_weight=weights)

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
    """A predictable zero-mass held-out fold fails before any factory or fitting work.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a zero-mass diagnostic fold from reaching model creation or fitting.
    """

    def forbidden() -> Never:
        """Fail if an invalid diagnostic fold reaches model creation.

        No inputs.

        Returns
        -------
        Never
            Does not return. Raises pytest.fail.Exception when invoked.

        Raises
        ------
        pytest.fail.Exception
            The deliberate failure occurs whenever this callback is invoked.
        """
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
    """Per-observation zeros remain valid when both held-out folds can report metrics.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent valid zero-weight observations from invalidating folds with positive
    diagnostic mass.
    """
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
    """Apply custom loss settings to aligned prediction rows.

    No inputs. The test returns None after checking a scaled absolute-error loss.
    Regression: A custom scorer must receive score_options unchanged.
    """

    def scaled_absolute_error(true: np.ndarray, predicted: np.ndarray, *, scale: float) -> float:
        """Return scale times the mean absolute error of aligned real measure matrices."""
        return float(scale * np.mean(np.abs(true - predicted)))

    policy = ModelSelectionPolicy(scorer=scaled_absolute_error, score_options={"scale": 3.0})
    assert policy.score(np.array([[1.0], [3.0]]), np.array([[2.0], [6.0]])) == 6.0


def test_model_selection_groups_and_weighted_loss_have_independent_expectations() -> None:
    """Groups stay together, and the weighted squared error of one output is 7.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The effective rows 0 and 2 have weights 1 and 3 and squared errors 1 and 9. Their normalized
    weighted mean is (1 + 27) / 4 = 7.

    Regression: Prevent grouped folds from splitting groups or weighted model selection from
    using the wrong literal loss.
    """
    policy = ModelSelectionPolicy(
        partition=[4, 4, 9, 9],
        sample_weight=np.array([1.0, 0.0, 3.0, 0.0]),
    )
    x = np.arange(4.0)[:, None]
    y = np.zeros((4, 1))
    for training, validation in policy.splits(x, y, 2):
        assert not set(training) & set(validation)
        assert set(validation) in ({0, 1}, {2, 3})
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
    assert_allclose(model.predict([[1.5]]).mean, [[4.0]], atol=1e-8)
    # Two basis candidates over two groups give four selection fits.
    assert model.model_selection_fit_count == (4,)


def test_selection_weight_scaling_and_zero_exclusion_preserve_literal_loss() -> None:
    """Finite large weights normalize safely and zero-weight outliers are excluded.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent weight overflow or zero-weight outliers from changing model-selection loss.
    """
    policy = ModelSelectionPolicy(sample_weight=np.array([1e308, 1e308, 0.0]))
    loss = policy.score(np.zeros((3, 1)), np.array([[1.0], [3.0], [1e308]]))
    # The two effective squared errors 1 and 9 have equal weight.
    assert loss == pytest.approx(5.0)


def test_gp_selects_the_basis_of_each_output_separately() -> None:
    """Each output keeps its own best basis, whatever the other outputs prefer.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first output is the affine response 2 + x, which the linear basis predicts exactly on
    held-out rows. The second output alternates between 10 and -10, so each held-out fold has the
    opposite sign of its training fold. The zero basis predicts about 0 there and the linear basis
    about the wrong sign, so the zero basis wins for that output only.

    Regression: Prevent one Gaussian-process output's basis preference from controlling another
    output.
    """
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
    assert_allclose(model.predict([[0.25]]).mean[:, 0], [2.25], atol=1e-8)
