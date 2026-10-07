"""Check explicit optional controls without changing minimal prediction protocols.

Acquisition queries request latent uncertainty only through a declared keyword.
Latent uncertainty describes the fitted function, excluding modeled observation noise.
Signature inspection reads accepted argument forms before model work occurs.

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
    Prediction,
    _acquisition_prediction,
    predict_measures,
)


class _OpaquePredictor:
    """Expose a valid positional query whose callable has no usable signature."""

    @property
    def __signature__(self) -> object:
        """Report that optional capability inspection is unavailable."""
        raise ValueError("signature unavailable")

    def __call__(self, designs: FloatArray) -> Prediction:
        """Predict two manually defined affine responses."""
        return Prediction(np.column_stack((designs[:, 0] + 1.0, 2.0 * designs[:, 0])))


class _OpaqueModel:
    """Provide the minimal model protocol through an opaque callable."""

    predict = _OpaquePredictor()


class _PositionalUncertaintyModel:
    """Keep an optional positional uncertainty convention owned by the model."""

    def predict(
        self,
        designs: FloatArray,
        uncertainty_kind: Literal["latent", "response"] = "response",
        /,
    ) -> Prediction:
        """Retain response uncertainty unless the positional option is supplied."""
        return Prediction(designs + 1.0, np.full_like(designs, 0.5), uncertainty_kind)


class _KeywordUncertaintyModel:
    """Declare the keyword control used by acquisition queries."""

    def predict(
        self,
        designs: FloatArray,
        *,
        uncertainty_kind: Literal["latent", "response"] = "response",
    ) -> Prediction:
        """Use a smaller deviation for the fitted function than for noisy responses."""
        deviation = 0.2 if uncertainty_kind == "latent" else 0.5
        return Prediction(designs + 1.0, np.full_like(designs, deviation), uncertainty_kind)


def test_opaque_predictor_keeps_minimal_query_and_output_selection() -> None:
    """Unavailable inspection does not prevent ordinary prediction or selected outputs."""
    model = _OpaqueModel()
    query = np.array([[1.0], [3.0]])
    selected = predict_measures(model, query, [1])
    acquired = _acquisition_prediction(model, query)
    assert_allclose(selected.mean, [[2.0], [6.0]], atol=1e-12)
    assert_allclose(acquired.mean, [[2.0, 2.0], [4.0, 6.0]], atol=1e-12)
    assert acquired.standard_deviation is None


def test_positional_uncertainty_keeps_the_predictor_default() -> None:
    """A positional-only option is never supplied as an acquisition keyword."""
    prediction = _acquisition_prediction(_PositionalUncertaintyModel(), np.array([[1.0]]))
    assert prediction.uncertainty_kind == "response"
    assert_allclose(prediction.mean, [[2.0]], atol=1e-12)
    assert_allclose(prediction.standard_deviation, [[0.5]], atol=1e-12)


def test_declared_keyword_requests_latent_uncertainty() -> None:
    """An explicit keyword control preserves latent acquisition semantics."""
    prediction = _acquisition_prediction(_KeywordUncertaintyModel(), np.array([[1.0]]))
    assert prediction.uncertainty_kind == "latent"
    assert_allclose(prediction.standard_deviation, [[0.2]], atol=1e-12)


@pytest.mark.parametrize("route", ["acquisition", "selection"])
def test_predictor_type_error_propagates_without_protocol_fallback(route: str) -> None:
    """A model failure remains the model's error instead of changing its call convention."""

    class ModelFailureError(TypeError):
        """Identify a failure inside prediction, after argument validation."""

    class FailingModel:
        """Advertise uncertainty support and fail during its prediction work."""

        def predict(
            self,
            designs: FloatArray,
            *,
            uncertainty_kind: str = "response",
            measure_index: object = None,
        ) -> Prediction:
            """Expose the collaborator's own failure."""
            raise ModelFailureError("model computation")

    with pytest.raises(ModelFailureError):
        if route == "acquisition":
            _acquisition_prediction(FailingModel(), np.array([[1.0]]))
        else:
            predict_measures(FailingModel(), np.array([[1.0]]), [0])
