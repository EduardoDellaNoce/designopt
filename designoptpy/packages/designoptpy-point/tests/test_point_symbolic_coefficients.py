# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check exact symbolic recovery of linear and quadratic program coefficients with SymPy."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from designoptpy.point.coefficients import (
    extract_program_coefficients,
    extract_program_coefficients_symbolic,
)


@pytest.fixture
def sympy_installed() -> None:
    """Fail with a message that names SymPy when the optional dependency is absent."""
    if importlib.util.find_spec("sympy") is None:
        pytest.fail(
            "SymPy is not installed; install designoptpy-point[symbolic] to run this test.",
            pytrace=False,
        )


def _hidden_degree_polynomial(
    points: NDArray[np.float64] | NDArray[np.object_],
) -> NDArray[np.float64] | NDArray[np.object_]:
    """Evaluate a numeric or symbolic degree-five polynomial that is zero at each numeric probe."""
    x = points[:, 0]
    # The roots are the numeric probes 0 and 1 and, within rounding, the three off-center
    # validation designs of one coordinate with unit scale.
    return x * (x - 1.0) * (x + 0.73) * (x - 0.4893) * (x + 0.7191)


@pytest.mark.usefixtures("sympy_installed")
def test_symbolic_route_recovers_the_hessian_and_affine_constraint_rows() -> None:
    """Symbolic extraction keeps the cross-term Hessian and the signs of affine constraint rows."""
    # The objective has the Hessian [[2, 1], [1, 0]]. The residuals x0 - 2 and -x1 - 1 give
    # A @ x <= b with b = (2, 1), and x0 + x1 - 4 gives one equality row.
    coefficients = extract_program_coefficients_symbolic(
        lambda x: x[:, 0] ** 2 + x[:, 0] * x[:, 1] + 3.0,
        lambda x: np.column_stack((x[:, 0] - 2.0, -x[:, 1] - 1.0)),
        [lambda x: x[:, 0] + x[:, 1] - 4.0],
        2,
        programming="quadratic",
    )
    assert coefficients.quadratic is not None
    assert_allclose(coefficients.quadratic, [[2.0, 1.0], [1.0, 0.0]], rtol=0.0, atol=0.0)
    assert_allclose(coefficients.linear, [0.0, 0.0], rtol=0.0, atol=0.0)
    assert coefficients.constant == 3.0
    assert_allclose(coefficients.inequality, [[1.0, 0.0], [0.0, -1.0]], rtol=0.0, atol=0.0)
    assert_allclose(coefficients.inequality_bound, [2.0, 1.0], rtol=0.0, atol=0.0)
    assert_allclose(coefficients.equality, [[1.0, 1.0]], rtol=0.0, atol=0.0)
    assert_allclose(coefficients.equality_bound, [4.0], rtol=0.0, atol=0.0)


@pytest.mark.usefixtures("sympy_installed")
def test_symbolic_route_rejects_a_degree_that_numeric_probes_cannot_see() -> None:
    """The symbolic route rejects a degree-five polynomial that numeric probes accept as affine."""
    numeric = extract_program_coefficients(_hidden_degree_polynomial, None, None, 1)
    assert_allclose(numeric.linear, [0.0], rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="not affine"):
        extract_program_coefficients_symbolic(_hidden_degree_polynomial, None, None, 1)
    with pytest.raises(ValueError, match="inequality constraint 0 is not affine"):
        extract_program_coefficients_symbolic(lambda x: x[:, 0], _hidden_degree_polynomial, None, 1)


def test_symbolic_route_names_the_missing_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without SymPy, the error names the package and the extra that installs it."""
    monkeypatch.setitem(sys.modules, "sympy", None)
    with pytest.raises(ImportError, match=r"sympy.*designoptpy-point\[symbolic\]"):
        extract_program_coefficients_symbolic(lambda x: x[:, 0], None, None, 1)
