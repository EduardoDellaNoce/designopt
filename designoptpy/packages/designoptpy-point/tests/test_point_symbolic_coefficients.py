# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check exact symbolic recovery of linear and quadratic program coefficients.

Callbacks written with arithmetic operations receive real SymPy symbols. A constant gradient
proves an affine expression, and a constant Hessian proves a quadratic expression, for every
design. Finite numeric probes cannot prove the degree: a degree-5 polynomial that vanishes at
every numeric probe and validation point passes the numeric route but fails the symbolic route.
The tests that run SymPy fail with a message that names it when the optional extra is absent.
"""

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
    """Fail with a message that names SymPy when the optional dependency is not
    installed.

    This function takes no arguments.

    Returns
    -------
    None
        No return value. Fail the requesting test with installation guidance when
        SymPy is unavailable.

    Notes
    -----
    Only tests that need symbolic execution request this fixture. Dependency failure
    names SymPy instead of silently skipping coverage.
    """
    if importlib.util.find_spec("sympy") is None:
        pytest.fail(
            "SymPy is not installed; install designoptpy-point[symbolic] to run this test.",
            pytrace=False,
        )


def _hidden_degree_polynomial(
    points: NDArray[np.float64] | NDArray[np.object_],
) -> NDArray[np.float64] | NDArray[np.object_]:
    """Return x (x - 1) (x + 0.73) (x - 0.4893) (x + 0.7191) for numeric or symbolic
    rows.

    Parameters
    ----------
    points : NDArray[np.float64] | NDArray[np.object_]
        Design rows of shape (n_rows, 1), containing real numeric coordinates or
        real SymPy symbols.

    Returns
    -------
    NDArray[np.float64] | NDArray[np.object_]
        One degree-five polynomial value per row, shape (n_rows,). Symbolic input
        preserves SymPy expressions in an object array.

    Notes
    -----
    The roots are the numeric recovery probes 0 and 1 and, within rounding, the
    three off-center validation designs of one coordinate with unit scale.

    The literal output is ``x * (x - 1.0) * (x + 0.73) * (x - 0.4893) * (x +
    0.7191)``.
    """
    x = points[:, 0]
    return x * (x - 1.0) * (x + 0.73) * (x - 0.4893) * (x + 0.7191)


@pytest.mark.usefixtures("sympy_installed")
def test_symbolic_route_recovers_the_hessian_and_affine_constraint_rows() -> None:
    """Exact derivatives give the Hessian, the constraint rows, and the bounds.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The objective x0**2 + x0*x1 + 3 has the Hessian [[2, 1], [1, 0]]. The residuals
    x0 - 2 and -x1 - 1 give the rows of A @ x <= b with b = (2, 1). The residual
    x0 + x1 - 4 gives one equality row.

    The sympy_installed fixture requires the optional SymPy dependency and fails
    with installation guidance when it is unavailable.

    Regression: Prevent symbolic extraction from losing cross curvature or residual signs.
    """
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
    """The numeric route accepts the zero affine model; the symbolic gradient depends
    on x.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A degree-five polynomial can vanish at every finite numeric probe without being
    affine. A symbolic gradient that depends on x disproves an affine model
    globally.

    The sympy_installed fixture requires the optional SymPy dependency and fails
    with installation guidance when it is unavailable.

    Regression: Prevent numeric probes from falsely proving that a polynomial is affine.
    """
    numeric = extract_program_coefficients(_hidden_degree_polynomial, None, None, 1)
    assert_allclose(numeric.linear, [0.0], rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="not affine"):
        extract_program_coefficients_symbolic(_hidden_degree_polynomial, None, None, 1)
    with pytest.raises(ValueError, match="inequality constraint 0 is not affine"):
        extract_program_coefficients_symbolic(lambda x: x[:, 0], _hidden_degree_polynomial, None, 1)


def test_symbolic_route_names_the_missing_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without SymPy, the error names the package and the extra that installs it.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture that restores the simulated missing SymPy module after this
        test.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The test injects a missing SymPy entry through monkeypatch, which restores
    module state. Numeric optimization remains independent of this optional symbolic
    extra.

    Regression: Prevent missing SymPy from failing without installation guidance.
    """
    monkeypatch.setitem(sys.modules, "sympy", None)
    with pytest.raises(ImportError, match=r"sympy.*designoptpy-point\[symbolic\]"):
        extract_program_coefficients_symbolic(lambda x: x[:, 0], None, None, 1)
