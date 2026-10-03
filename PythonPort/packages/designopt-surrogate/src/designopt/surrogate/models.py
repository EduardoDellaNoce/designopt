"""Export concrete surrogate model families through a shared import module.

Each family uses designopt.surrogate.model_protocols for shared interfaces.
Families do not import this export module or another concrete family.
Existing public imports remain available through these exports.
An export makes a name available for import from this module.
The shared interfaces specify required methods without selecting a particular model implementation.
An export makes a name available for import from this module.
The shared interfaces specify required fitting and prediction methods without selecting a particular
model implementation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.surrogate.cascade_models import CascadeForwardSurrogate
from designopt.surrogate.gaussian_process import (
    GaussianBasisFunction,
    GaussianBasisName,
    GaussianKernelFunction,
    GaussianKernelName,
    GaussianProcessSurrogate,
    gaussian_process_search_surrogate,
)
from designopt.surrogate.linear_models import LinearSurrogate
from designopt.surrogate.model_protocols import (
    FitFailureKind,
    Prediction,
    SurrogateModel,
    predict_measures,
    select_prediction,
)
from designopt.surrogate.nonlinear_models import (
    NonlinearModelFunction,
    NonlinearSurrogate,
    quadratic_response,
)
from designopt.surrogate.polynomial_models import (
    PolynomialSurrogate,
    polynomial_exponents,
    polynomial_features,
)

__all__ = [
    "CascadeForwardSurrogate",
    "FitFailureKind",
    "GaussianBasisFunction",
    "GaussianBasisName",
    "GaussianKernelFunction",
    "GaussianKernelName",
    "GaussianProcessSurrogate",
    "LinearSurrogate",
    "NonlinearModelFunction",
    "NonlinearSurrogate",
    "PolynomialSurrogate",
    "Prediction",
    "SurrogateModel",
    "gaussian_process_search_surrogate",
    "polynomial_exponents",
    "polynomial_features",
    "predict_measures",
    "quadratic_response",
    "select_prediction",
]
