"""Numerical differentiation, integration, filtering, and model recovery.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.numerics.coefficients import (
    AffineCoefficients,
    ProgramCoefficients,
    QuadraticCoefficients,
    extract_affine_coefficients,
    extract_program_coefficients,
    extract_quadratic_coefficients,
)
from designopt.numerics.differentiation import (
    DerivativeResult,
    finite_difference_coefficients,
    gradient,
    gradient_from_function_values,
    hessian,
    signal_derivative,
)
from designopt.numerics.integration import OdeResult, RungeKuttaMethod, integrate_runge_kutta
from designopt.numerics.signals import (
    derivative_with_low_pass_filter,
    low_pass_filter_first_order,
    spencer_smoothing,
)

__all__: list[str] = [
    "AffineCoefficients",
    "DerivativeResult",
    "OdeResult",
    "ProgramCoefficients",
    "QuadraticCoefficients",
    "RungeKuttaMethod",
    "derivative_with_low_pass_filter",
    "extract_affine_coefficients",
    "extract_program_coefficients",
    "extract_quadratic_coefficients",
    "finite_difference_coefficients",
    "gradient",
    "gradient_from_function_values",
    "hessian",
    "integrate_runge_kutta",
    "low_pass_filter_first_order",
    "signal_derivative",
    "spencer_smoothing",
]
