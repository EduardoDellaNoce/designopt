"""Test the shared prediction record, output selection, and public package exports.

Small affine predictors give literal expected means. Optional prediction capabilities
change only the calls that the documented protocol names.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose

import designopt.surrogate as surrogate
from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.surrogate import (
    CandidateMode,
    CandidateRequest,
    GaussianProcessSurrogate,
    LimitCandidateStrategy,
    Prediction,
    predict_measures,
    select_prediction,
    svm_regression_surrogate,
    validate_prediction_batch,
)
from designopt.surrogate import models as model_exports
from designopt.surrogate.model_protocols import MeasureSelection


class AffinePredictor:
    """Provide only the minimal prediction protocol for the outputs 1 + 2x and 3 - x."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return two analytic outputs without uncertainty."""
        return Prediction(np.column_stack((1 + 2 * designs[:, 0], 3 - designs[:, 0])))


class KeywordUncertaintyModel:
    """Accept an uncertainty keyword without the latent prediction method."""

    def predict(
        self,
        designs: FloatArray,
        *,
        uncertainty_kind: Literal["latent", "response"] = "response",
    ) -> Prediction:
        """Use a smaller deviation for the fitted function than for noisy responses."""
        deviation = 0.2 if uncertainty_kind == "latent" else 0.5
        return Prediction(designs + 1.0, np.full_like(designs, deviation), uncertainty_kind)


class LatentCapableModel:
    """Provide response deviation 0.5 and latent deviation 0.2 through separate methods."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the response deviation, which includes observation noise."""
        return Prediction(designs + 1.0, np.full_like(designs, 0.5), "response")

    def predict_latent(self, designs: FloatArray) -> Prediction:
        """Return the latent deviation, which excludes observation noise."""
        return Prediction(designs + 1.0, np.full_like(designs, 0.2), "latent")


class MeanOnlyModel:
    """Provide the minimal protocol with the single output x + 1."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return one analytic output without uncertainty."""
        return Prediction(designs + 1.0)


def acquired_prediction(model: object) -> Prediction:
    """Return the prediction that a limit acquisition receives for the design x = 1."""
    received: list[Prediction] = []

    def acquisition(
        prediction: Prediction, lower: FloatArray, upper: FloatArray, factor: float
    ) -> FloatArray:
        """Record the acquisition input and rank by the mean."""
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


@pytest.mark.parametrize("api", [surrogate, model_exports])
def test_public_import_routes_fit_and_select_linear_outputs(api: ModuleType) -> None:
    """Both public import routes fit 2x + 1 and 3 - x and select the second output."""
    model = api.LinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]])
    )
    full = api.predict_measures(model, np.array([[0.5], [1.5]]))
    selected = api.select_prediction(model.predict(np.array([[3.0]])), 1)
    assert_allclose(full.mean, [[2.0, 2.5], [4.0, 1.5]], atol=1e-12)
    assert full.standard_deviation is None
    assert_allclose(selected.mean, [[0.0]], atol=1e-12)


def test_interactive_discovery_lists_prediction_and_plotting_capabilities() -> None:
    """Completion exposes useful names without requesting their values."""
    assert {"Prediction", "LinearSurrogate", "plot_surrogate_sections"}.issubset(dir(surrogate))


def test_unknown_public_export_reports_the_requested_name() -> None:
    """An unavailable capability raises AttributeError with its stable name token."""
    name = "unavailable_export"
    with pytest.raises(AttributeError, match="unavailable_export"):
        getattr(surrogate, name)


def test_prediction_equality_compares_values_and_uncertainty_kind() -> None:
    """Independent equal predictions compare by value without ambiguous arrays."""
    assert Prediction([[1.0], [2.0]], [[0.1], [0.2]], "latent") == Prediction(
        [[1.0], [2.0]], [[0.1], [0.2]], "latent"
    )
    assert Prediction([[1.0]], [[0.1]], "latent") != Prediction([[1.0]], [[0.1]], "response")


def test_prediction_masks_keep_available_uncertainty_and_default_selection() -> None:
    """Boolean masks select columns while empty numeric selections keep all columns."""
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
def test_prediction_selection_rejects_invalid_indices_and_masks(selection: object) -> None:
    """Scalar, short, matrix, fractional, and infinite selections cannot pick unintended outputs."""
    with pytest.raises(ValueError, match="measure_index"):
        select_prediction(Prediction(np.array([[1.0, 2.0]])), selection)  # type: ignore[arg-type]


@pytest.mark.parametrize("selection", [[1], [False, True]])
def test_minimal_predictor_supports_integer_and_boolean_selection(selection: object) -> None:
    """Third-party predictors need only their existing positional prediction method."""
    prediction = predict_measures(
        AffinePredictor(),
        np.array([[0.5], [1.5]]),
        selection,  # type: ignore[arg-type]
    )
    assert_allclose(prediction.mean, [[2.5], [1.5]], atol=1e-12)
    assert prediction.standard_deviation is None


def test_positional_selection_parameter_keeps_minimal_prediction_protocol() -> None:
    """An unrelated positional-only parameter does not require a keyword prediction interface."""

    class PositionalPredictor:
        """Keep an optional positional selection parameter outside the shared keyword protocol."""

        def predict(self, designs: np.ndarray, measure_index: object = None, /) -> Prediction:
            """Return both affine outputs using the existing positional method."""
            del measure_index
            return Prediction(np.column_stack((1 + 2 * designs[:, 0], 3 - designs[:, 0])))

    prediction = predict_measures(PositionalPredictor(), np.array([[0.5]]), [False, True])
    assert_allclose(prediction.mean, [[2.5]], atol=1e-12)


def test_predict_selected_supplies_the_selected_outputs() -> None:
    """A model that provides predict_selected computes the requested columns itself."""

    class SelectingModel:
        """Compute only the requested output columns of y = (x, 10 x)."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Fail if the full prediction replaces the selective prediction."""
            raise AssertionError("predict_measures must use predict_selected")

        def predict_selected(
            self, designs: FloatArray, measure_index: MeasureSelection
        ) -> Prediction:
            """Return the selected columns of the manually defined responses."""
            full = np.column_stack((designs[:, 0], 10.0 * designs[:, 0]))
            return Prediction(full[:, np.atleast_1d(np.asarray(measure_index))])

    selected = predict_measures(SelectingModel(), np.array([[1.0], [2.0]]), [1])
    assert_allclose(selected.mean, [[10.0], [20.0]], atol=1e-12)


@pytest.mark.parametrize(
    "model,kind,deviation",
    [
        (MeanOnlyModel(), None, None),
        (KeywordUncertaintyModel(), "response", 0.5),
        (LatentCapableModel(), "latent", 0.2),
    ],
)
def test_acquisition_uses_latent_uncertainty_only_from_predict_latent(
    model: object, kind: str | None, deviation: float | None
) -> None:
    """Acquisition receives latent deviation 0.2 only from a model with predict_latent.

    A model with an uncertainty keyword alone keeps its ordinary response deviation 0.5.
    """
    prediction = acquired_prediction(model)
    assert_allclose(prediction.mean, [[2.0]], atol=1e-12)
    assert prediction.uncertainty_kind == kind
    if deviation is None:
        assert prediction.standard_deviation is None
    else:
        assert_allclose(prediction.standard_deviation, [[deviation]], atol=1e-12)


@pytest.mark.parametrize("route", ["acquisition", "selection"])
def test_predictor_type_error_propagates_without_protocol_fallback(route: str) -> None:
    """A model failure remains the model's error instead of changing its call convention."""

    class ModelFailureError(TypeError):
        """Identify a failure inside prediction, after argument validation."""

    class FailingModel:
        """Provide both optional methods and fail during their prediction work."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Fail if an optional-method failure falls back to the minimal call."""
            raise AssertionError("an optional-method failure must not fall back to predict")

        def predict_latent(self, designs: FloatArray) -> Prediction:
            """Expose the collaborator's own failure."""
            raise ModelFailureError("model computation")

        def predict_selected(
            self, designs: FloatArray, measure_index: MeasureSelection
        ) -> Prediction:
            """Expose the collaborator's own failure."""
            raise ModelFailureError("model computation")

    with pytest.raises(ModelFailureError):
        if route == "acquisition":
            acquired_prediction(FailingModel())
        else:
            predict_measures(FailingModel(), np.array([[1.0]]), [0])


def test_prediction_batch_validation_rejects_misaligned_rows_and_outputs() -> None:
    """A one-row result for two queries and a two-output result for one output both fail."""

    class UndersizedPredictor:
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
def test_empty_selection_does_not_hide_unfitted_models(factory: Callable[[], object]) -> None:
    """Selecting zero outputs still requires an available fitted model."""
    with pytest.raises(RuntimeError, match="fitted"):
        predict_measures(factory(), np.empty((0, 1)), [False, False])
