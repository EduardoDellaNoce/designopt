"""Check optional prediction capabilities without changing the minimal prediction protocol.

Acquisition queries use latent uncertainty only from a model that provides predict_latent.
Latent uncertainty describes the fitted function, excluding modeled observation noise.
Output selection uses predict_selected only when the model provides it.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.surrogate.model_protocols import (
    MeasureSelection,
    Prediction,
    _acquisition_prediction,
    predict_measures,
)


class _MinimalModel:
    """Provide only the minimal prediction protocol."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Predict two manually defined affine responses."""
        return Prediction(np.column_stack((designs[:, 0] + 1.0, 2.0 * designs[:, 0])))


class _KeywordUncertaintyModel:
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


class _LatentCapableModel:
    """Provide response deviation 0.5 and latent deviation 0.2 through separate methods."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the response deviation, which includes observation noise."""
        return Prediction(designs + 1.0, np.full_like(designs, 0.5), "response")

    def predict_latent(self, designs: FloatArray) -> Prediction:
        """Return the latent deviation, which excludes observation noise."""
        return Prediction(designs + 1.0, np.full_like(designs, 0.2), "latent")


class _SelectingModel:
    """Compute only the requested output columns of y = (x, 10 x)."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Fail if the full prediction replaces the selective prediction."""
        raise AssertionError("predict_measures must use predict_selected")

    def predict_selected(self, designs: FloatArray, measure_index: MeasureSelection) -> Prediction:
        """Return the selected columns of the manually defined responses."""
        full = np.column_stack((designs[:, 0], 10.0 * designs[:, 0]))
        return Prediction(full[:, np.atleast_1d(np.asarray(measure_index))])


def test_minimal_predictor_receives_the_ordinary_call() -> None:
    """A model without optional methods supports output selection and acquisition queries."""
    model = _MinimalModel()
    query = np.array([[1.0], [3.0]])
    selected = predict_measures(model, query, [1])
    acquired = _acquisition_prediction(model, query)
    assert_allclose(selected.mean, [[2.0], [6.0]], atol=1e-12)
    assert_allclose(acquired.mean, [[2.0, 2.0], [4.0, 6.0]], atol=1e-12)
    assert acquired.standard_deviation is None


def test_uncertainty_keyword_without_predict_latent_keeps_the_predictor_default() -> None:
    """An uncertainty keyword alone does not change the acquisition call."""
    prediction = _acquisition_prediction(_KeywordUncertaintyModel(), np.array([[1.0]]))
    assert prediction.uncertainty_kind == "response"
    assert_allclose(prediction.standard_deviation, [[0.5]], atol=1e-12)


def test_predict_latent_supplies_acquisition_uncertainty() -> None:
    """A model that provides predict_latent gives the acquisition its latent deviation."""
    prediction = _acquisition_prediction(_LatentCapableModel(), np.array([[1.0]]))
    assert prediction.uncertainty_kind == "latent"
    assert_allclose(prediction.mean, [[2.0]], atol=1e-12)
    assert_allclose(prediction.standard_deviation, [[0.2]], atol=1e-12)


def test_predict_selected_supplies_the_selected_outputs() -> None:
    """A model that provides predict_selected computes the requested columns itself."""
    selected = predict_measures(_SelectingModel(), np.array([[1.0], [2.0]]), [1])
    assert_allclose(selected.mean, [[10.0], [20.0]], atol=1e-12)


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
            _acquisition_prediction(FailingModel(), np.array([[1.0]]))
        else:
            predict_measures(FailingModel(), np.array([[1.0]]), [0])
