"""Test candidate acceptance and validation before any state changes in solution-space optimization
(SSO).

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso import Box, DesignVariable, XRayDomain
from designopt.sso.family.component_optimization import _validated_optimization_result
from designopt.sso.family.search_adapters import _validate_optimizer_candidate
from designopt.sso.family.search_state import OptimizationResult


@pytest.mark.parametrize(
    ("design", "cost", "residual", "accepted"),
    [
        (0.5, 2.0, None, True),
        (-5e-11, 2.0, None, True),
        (1.0 + 5e-11, 2.0, None, True),
        (-2e-10, 2.0, None, False),
        (1.0 + 2e-10, 2.0, None, False),
        (0.5, np.inf, None, False),
        (0.5, 2.0, 1e-8, True),
        (0.5, 2.0, 1.01e-8, False),
        (0.5, 2.0, np.nan, False),
        (0.5, 2.0, -np.inf, True),
    ],
)
def test_candidate_acceptance_preserves_bounds_cost_and_constraint_tolerances(
    design: float, cost: float, residual: float | None, accepted: bool
) -> None:
    """Only finite designs/costs with tolerated bound and residual errors survive."""
    output = object()
    constraint = None if residual is None else lambda _point: np.array([residual])
    result = _validate_optimizer_candidate(
        OptimizationResult(np.array([design]), cost, output),
        np.array([0.0]),
        np.array([1.0]),
        constraint,
    )
    assert result.output is output
    if accepted:
        assert result.design is not None
        np.testing.assert_allclose(result.design, [design], atol=1e-12)
        assert result.cost == pytest.approx(2.0)
    else:
        assert result.design is None
        assert np.isposinf(result.cost)


def test_candidate_width_error_precedes_constraint_evaluation() -> None:
    """Malformed proposals cannot be forwarded to a domain-specific constraint."""

    def constraint(_point: np.ndarray) -> np.ndarray:
        """Reject any call: width validation must happen before the configured function."""
        pytest.fail("constraint received an incompatible design")

    with pytest.raises(ValueError, match="width"):
        _validate_optimizer_candidate(
            OptimizationResult(np.array([0.5, 0.5]), 1.0),
            np.array([0.0]),
            np.array([1.0]),
            constraint,
        )


def test_unavailable_design_preserves_failure_cost_and_backend_output() -> None:
    """Both acceptance paths retain the constructor-normalized unavailable result."""
    output = object()
    proposal = OptimizationResult(None, 7.0, output)
    lower, upper = np.array([0.0]), np.array([1.0])
    box = _validate_optimizer_candidate(proposal, lower, upper, None)
    component = _validated_optimization_result(proposal, lower, upper, lambda _x: np.zeros(1))
    assert box.design is None and component.design is None
    assert np.isposinf(box.cost)
    assert np.isposinf(component.cost)
    assert box.output is output and component.output is output


@pytest.mark.parametrize(
    ("method", "attribute", "value", "invalid"),
    [
        ("update_design_box_lower_bounds", "box_lower", 3.0, 9.0),
        ("update_design_box_upper_bounds", "box_upper", 7.0, 1.0),
        ("update_design_space_lower_bounds", "lower", -1.0, 3.0),
        ("update_design_space_upper_bounds", "upper", 11.0, 7.0),
    ],
)
def test_variable_bound_updates_are_indexed_and_atomic(
    method: str, attribute: str, value: float, invalid: float
) -> None:
    """All four public setters preserve unselected variables and reject partial updates."""
    domain = XRayDomain(
        variables=tuple(DesignVariable(name, 0.0, 10.0, 2.0, 8.0) for name in ("a", "b", "c"))
    )
    original = domain.variables
    setter = getattr(domain, method)
    setter([value, value + 0.5], [2, 0])
    assert getattr(domain.variables[2], attribute) == pytest.approx(value)
    assert getattr(domain.variables[0], attribute) == pytest.approx(value + 0.5)
    assert domain.variables[1] == original[1]
    prior, revision = domain.variables, domain.revision
    with pytest.raises(ValueError, match="bound"):
        setter([value, invalid], [2, 0])
    assert domain.variables == prior
    assert domain.revision == revision
    with pytest.raises(ValueError, match="finite"):
        setter(np.nan)
    assert domain.variables == prior
    setter(value)
    np.testing.assert_allclose(
        [getattr(variable, attribute) for variable in domain.variables],
        [value, value, value],
        atol=1e-12,
    )


def test_solution_box_proposal_validation_leaves_live_domain_unchanged() -> None:
    """Validated records are returned for staging without committing a new revision."""
    domain = XRayDomain(variables=(DesignVariable("x", 0.0, 10.0, 2.0, 8.0),))
    original, revision = domain.variables, domain.revision
    proposed = domain._solution_variables(Box([3.0], [7.0]))
    assert proposed[0].box_lower == pytest.approx(3.0)
    assert proposed[0].box_upper == pytest.approx(7.0)
    assert domain.variables == original and domain.revision == revision
    with pytest.raises(ValueError, match="design space"):
        domain._solution_variables(Box([-1.0], [7.0]))
    assert domain.variables == original and domain.revision == revision
