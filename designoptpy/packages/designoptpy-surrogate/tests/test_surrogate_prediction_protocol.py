# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the shared prediction record, output selection, and public package exports."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

import designoptpy.surrogate as surrogate
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    CandidateMode,
    CandidateRequest,
    GaussianProcessSurrogate,
    LimitCandidateStrategy,
    Prediction,
    SklearnRegressorSurrogate,
    predict_measures,
    select_prediction,
    svm_regression_surrogate,
    validate_prediction_batch,
)
from designoptpy.surrogate.model_protocols import MeasureSelection
from designoptpy.surrogate.top_down import AcquisitionModel


class AffinePredictor:
    """Provide only the minimal prediction protocol for the outputs 1 + 2x and 3 - x."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the outputs 1 + 2x and 3 - x without uncertainty."""
        return Prediction(np.column_stack((1 + 2 * designs[:, 0], 3 - designs[:, 0])))


class KeywordUncertaintyModel:
    """Accept an uncertainty keyword without the latent prediction method."""

    def predict(
        self,
        designs: FloatArray,
        *,
        uncertainty_kind: Literal["latent", "response"] = "response",
    ) -> Prediction:
        """Return deviation 0.2 for latent and 0.5 for response uncertainty."""
        deviation = 0.2 if uncertainty_kind == "latent" else 0.5
        return Prediction(designs + 1.0, np.full_like(designs, deviation), uncertainty_kind)


class LatentCapableModel:
    """Provide response deviation 0.5 and latent deviation 0.2 through separate methods."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the response deviation 0.5, which includes observation noise."""
        return Prediction(designs + 1.0, np.full_like(designs, 0.5), "response")

    def predict_latent(self, designs: FloatArray) -> Prediction:
        """Return the latent deviation 0.2, which excludes observation noise."""
        return Prediction(designs + 1.0, np.full_like(designs, 0.2), "latent")


class MeanOnlyModel:
    """Provide the minimal protocol with the single output x + 1."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the output x + 1 without uncertainty."""
        return Prediction(designs + 1.0)


def acquired_prediction(
    model: MeanOnlyModel | KeywordUncertaintyModel | LatentCapableModel,
) -> Prediction:
    """Return the prediction that a limit acquisition receives for the design x = 1."""
    received: list[Prediction] = []

    def acquisition(
        prediction: Prediction, lower: FloatArray, upper: FloatArray, factor: float
    ) -> FloatArray:
        """Record the acquisition input and rank by the first mean column."""
        received.append(prediction)
        return prediction.mean[:, 0]

    strategy = LimitCandidateStrategy(
        number_candidates=1,
        sampler=lambda box, count, rng: np.array([[1.0]]),
        acquisition_function=acquisition,
    )
    strategy(
        CandidateRequest(
            model,  # type: ignore[arg-type]
            Box([0.0], [2.0]),
            np.array([-np.inf]),
            np.array([np.inf]),
            1,
            CandidateMode.LIMIT,
            np.random.default_rng(0),
        )
    )
    return received[0]


def test_public_import_routes_fit_and_select_linear_outputs() -> None:
    """The package root fits 2x + 1 and 3 - x and selects the second output unchanged."""
    model = surrogate.LinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]])
    )
    full = surrogate.predict_measures(model, np.array([[0.5], [1.5]]))
    selected = surrogate.select_prediction(model.predict(np.array([[3.0]])), 1)
    assert_allclose(full.mean, [[2.0, 2.5], [4.0, 1.5]], atol=1e-12)
    assert full.standard_deviation is None
    assert_allclose(selected.mean, [[0.0]], atol=1e-12)


def test_prediction_equality_compares_values_and_uncertainty_kind() -> None:
    """Equal predictions compare by value and uncertainty kind without ambiguous-array errors."""
    assert Prediction([[1.0], [2.0]], [[0.1], [0.2]], "latent") == Prediction(
        [[1.0], [2.0]], [[0.1], [0.2]], "latent"
    )
    assert Prediction([[1.0]], [[0.1]], "latent") != Prediction([[1.0]], [[0.1]], "response")


def test_prediction_masks_keep_available_uncertainty_and_default_selection() -> None:
    """Masks, repeated indices, and default selections keep means and matching deviations."""
    prediction = Prediction(
        np.array([[1.0, 10.0], [2.0, 20.0]]),
        np.array([[0.1, 1.0], [0.2, 2.0]]),
        "latent",
    )
    empty = select_prediction(prediction, [False, False])
    assert empty.mean.shape == (2, 0)
    assert empty.standard_deviation is not None
    assert empty.standard_deviation.shape == (2, 0)
    assert empty.uncertainty_kind == "latent"
    selected = select_prediction(prediction, [False, True])
    assert_allclose(selected.mean, [[10.0], [20.0]], atol=1e-12)
    assert_allclose(selected.standard_deviation, [[1.0], [2.0]], atol=1e-12)
    ordered = select_prediction(prediction, [1, 0, 1])
    assert_allclose(ordered.mean, [[10.0, 1.0, 10.0], [20.0, 2.0, 20.0]], atol=1e-12)
    assert_allclose(ordered.standard_deviation, [[1.0, 0.1, 1.0], [2.0, 0.2, 2.0]], atol=1e-12)
    for default in (None, []):
        assert_allclose(select_prediction(prediction, default).mean, [[1.0, 10.0], [2.0, 20.0]])


@pytest.mark.parametrize("selection", [True, [False], [[False, False]], 0.9, np.inf])
def test_prediction_selection_rejects_invalid_indices_and_masks(
    selection: bool | list[bool] | list[list[bool]] | float,
) -> None:
    """Scalar, short, matrix, fractional, and infinite selections are rejected."""
    with pytest.raises(ValueError, match="measure_index"):
        select_prediction(Prediction(np.array([[1.0, 2.0]])), selection)  # type: ignore[arg-type]


@pytest.mark.parametrize("selection", [[1], [False, True]])
def test_minimal_predictor_supports_integer_and_boolean_selection(
    selection: list[int] | list[bool],
) -> None:
    """A predictor with only a positional predict supports integer and Boolean selection."""
    prediction = predict_measures(
        AffinePredictor(),
        np.array([[0.5], [1.5]]),
        selection,  # type: ignore[arg-type]
    )
    assert_allclose(prediction.mean, [[2.5], [1.5]], atol=1e-12)
    assert prediction.standard_deviation is None


def test_positional_selection_parameter_keeps_minimal_prediction_protocol() -> None:
    """An unrelated positional-only parameter does not trigger keyword prediction calls."""

    class PositionalPredictor:
        """Keep an optional positional selection parameter outside the shared keyword protocol."""

        def predict(
            self, designs: np.ndarray, measure_index: MeasureSelection = None, /
        ) -> Prediction:
            """Return both affine outputs and ignore the positional selection."""
            del measure_index
            return Prediction(np.column_stack((1 + 2 * designs[:, 0], 3 - designs[:, 0])))

    prediction = predict_measures(PositionalPredictor(), np.array([[0.5]]), [False, True])
    assert_allclose(prediction.mean, [[2.5]], atol=1e-12)


def test_predict_selected_supplies_the_selected_outputs() -> None:
    """A model's ``predict_selected`` computes the requested columns instead of ``predict``."""

    class SelectingModel:
        """Compute only the requested output columns of y = (x, 10 x)."""

        def predict(self, designs: FloatArray) -> Never:
            """Fail if the full prediction replaces the selective prediction."""
            raise AssertionError("predict_measures must use predict_selected")

        def predict_selected(
            self, designs: FloatArray, measure_index: MeasureSelection
        ) -> Prediction:
            """Return the selected columns of y = (x, 10 x)."""
            full = np.column_stack((designs[:, 0], 10.0 * designs[:, 0]))
            return Prediction(full[:, np.atleast_1d(np.asarray(measure_index))])

    selected = predict_measures(SelectingModel(), np.array([[1.0], [2.0]]), [1])
    assert_allclose(selected.mean, [[10.0], [20.0]], atol=1e-12)


def test_selected_latent_prediction_matches_the_full_latent_column() -> None:
    """Selected latent predictions, also through ``AcquisitionModel``, equal the full column."""
    x = np.linspace(0.0, 1.0, 7)[:, None]
    y = np.column_stack((np.sin(3.0 * x[:, 0]), x[:, 0] ** 2))
    gp = GaussianProcessSurrogate(length_scale=0.4, optimize_hyperparameters=False).fit(x, y)
    query = np.array([[0.15], [0.55], [0.95]])
    full = gp.predict_latent(query)
    assert full.standard_deviation is not None
    # Each Gaussian process output has its own fit and arithmetic, so the selected column is
    # bit-identical. The positive fitted noise makes a response deviation fail this check.
    for selected in (
        gp.predict_latent_selected(query, 1),
        predict_measures(AcquisitionModel(gp), query, 1),
    ):
        assert selected.uncertainty_kind == "latent"
        assert selected.standard_deviation is not None
        np.testing.assert_array_equal(selected.mean, full.mean[:, 1:2])
        np.testing.assert_array_equal(selected.standard_deviation, full.standard_deviation[:, 1:2])


@pytest.mark.parametrize(
    "model,kind,deviation",
    [
        (MeanOnlyModel(), None, None),
        # An uncertainty keyword alone keeps the ordinary response deviation 0.5.
        (KeywordUncertaintyModel(), "response", 0.5),
        (LatentCapableModel(), "latent", 0.2),
    ],
)
def test_acquisition_uses_latent_uncertainty_only_from_predict_latent(
    model: MeanOnlyModel | KeywordUncertaintyModel | LatentCapableModel,
    kind: str | None,
    deviation: float | None,
) -> None:
    """Acquisition receives latent deviation only from a model with ``predict_latent``."""
    prediction = acquired_prediction(model)
    assert_allclose(prediction.mean, [[2.0]], atol=1e-12)
    assert prediction.uncertainty_kind == kind
    if deviation is None:
        assert prediction.standard_deviation is None
    else:
        assert_allclose(prediction.standard_deviation, [[deviation]], atol=1e-12)


@pytest.mark.parametrize("route", ["acquisition", "selection"])
def test_predictor_type_error_propagates_without_protocol_fallback(route: str) -> None:
    """A model's own TypeError propagates without a protocol fallback."""

    class ModelFailureError(TypeError):
        """Identify a failure inside prediction, after argument validation."""

    class FailingModel:
        """Provide both optional methods and fail during their prediction work."""

        def predict(self, designs: FloatArray) -> Never:
            """Fail if an optional-method failure falls back to the minimal call."""
            raise AssertionError("an optional-method failure must not fall back to predict")

        def predict_latent(self, designs: FloatArray) -> Never:
            """Raise the model's own failure."""
            raise ModelFailureError("model computation")

        def predict_selected(self, designs: FloatArray, measure_index: MeasureSelection) -> Never:
            """Raise the model's own failure."""
            raise ModelFailureError("model computation")

    with pytest.raises(ModelFailureError):
        if route == "acquisition":
            acquired_prediction(FailingModel())
        else:
            predict_measures(FailingModel(), np.array([[1.0]]), [0])


def test_prediction_batch_validation_rejects_misaligned_rows_and_outputs() -> None:
    """Prediction batches with misaligned row or output counts are rejected."""

    class UndersizedPredictor:
        """Return one fixed two-output prediction row to test requested-batch row validation."""

        def predict(self, designs: np.ndarray) -> Prediction:
            """Return one row regardless of the query size."""
            return Prediction([[1.0, 2.0]])

    with pytest.raises(ValueError, match="prediction_batch"):
        predict_measures(UndersizedPredictor(), np.zeros((2, 1)), [1])
    with pytest.raises(ValueError, match="prediction_batch"):
        validate_prediction_batch(Prediction(np.empty((0, 2))), 0, 1)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
        lambda: svm_regression_surrogate(kernel="linear"),
    ],
)
def test_empty_selection_does_not_hide_unfitted_models(
    factory: Callable[[], GaussianProcessSurrogate | SklearnRegressorSurrogate],
) -> None:
    """Selecting zero outputs still requires a fitted model."""
    with pytest.raises(RuntimeError, match="fitted"):
        predict_measures(factory(), np.empty((0, 1)), [False, False])
