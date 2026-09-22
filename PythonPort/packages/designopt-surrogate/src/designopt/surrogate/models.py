"""Compatibility façade for surrogate model families.

Concrete implementations live in cohesive sibling modules. Dependency flow is
one-way: every family may depend on :mod:`designopt.surrogate.model_protocols`,
while the protocol module and concrete families never depend on this façade or
on another concrete family. Existing imports from this module remain stable.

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
