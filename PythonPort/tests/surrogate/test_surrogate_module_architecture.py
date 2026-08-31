"""Architecture contracts for decomposed surrogate model capabilities.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from unittest import TestCase

import designopt.surrogate as surrogate_api
import designopt.surrogate.models as model_facade
from designopt.surrogate.cascade_models import CascadeForwardSurrogate
from designopt.surrogate.gaussian_process import (
    GaussianProcessSurrogate,
    gaussian_process_search_surrogate,
)
from designopt.surrogate.linear_models import LinearSurrogate
from designopt.surrogate.model_protocols import (
    Prediction,
    SurrogateModel,
    predict_measures,
    select_prediction,
)
from designopt.surrogate.nonlinear_models import NonlinearSurrogate, quadratic_response
from designopt.surrogate.polynomial_models import PolynomialSurrogate


class SurrogateModuleArchitectureTests(TestCase):
    """Keep the public façade stable and concrete model families independent."""

    def test_legacy_and_package_reexports_retain_symbol_identity(self) -> None:
        """Every established public import resolves to its capability implementation."""

        expected = {
            "CascadeForwardSurrogate": CascadeForwardSurrogate,
            "GaussianProcessSurrogate": GaussianProcessSurrogate,
            "LinearSurrogate": LinearSurrogate,
            "NonlinearSurrogate": NonlinearSurrogate,
            "PolynomialSurrogate": PolynomialSurrogate,
            "Prediction": Prediction,
            "SurrogateModel": SurrogateModel,
            "gaussian_process_search_surrogate": gaussian_process_search_surrogate,
            "predict_measures": predict_measures,
            "quadratic_response": quadratic_response,
            "select_prediction": select_prediction,
        }
        for name, implementation in expected.items():
            self.assertIs(getattr(model_facade, name), implementation)
            self.assertIs(getattr(surrogate_api, name), implementation)
