"""Test product-family optimization over assignment schemes.

Exhaustive optimization solves one bounded design problem for each assignment scheme. The
metaheuristic searches assignment schemes with a genetic algorithm. The family workflow checks
each solver proposal against raw costs, constraints, region membership, and bounds before it
accepts the proposal.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.sso import AnalyticalRegion, RegionDefinition
from designopt.sso.family import (
    AssignmentGeneticOptions,
    AssignmentGeneticOutput,
    AssignmentMetaheuristicResult,
    AssignmentScheme,
    CommonDesignOptions,
    CommonDesignResult,
    SearchCache,
    SearchOutcome,
    SubproblemResult,
    component_cumulative_score,
    component_product_family_constraints,
    find_common_design,
    genetic_assignment_metaheuristic,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
    scipy_bounded_optimizer,
)
from designopt.sso.regions import BoundingBoxRegion, RegionClassification


@dataclass(frozen=True)
class BoxRegion:
    """Small family adapter: one exact box that implements the RegionQuery members."""

    lower_bounds: NDArray[np.float64]
    upper_bounds: NDArray[np.float64]

    @property
    def bounds(self) -> Box:
        """Return the box as the declared domain."""
        return Box(self.lower_bounds, self.upper_bounds)

    @property
    def membership_box(self) -> Box:
        """Return the box; classify accepts no design outside it."""
        return self.bounds

    def classify(self, designs: NDArray[np.float64]) -> RegionClassification:
        """Classify designs against the box, inclusively."""
        return RegionClassification(*self.bounds.classify(designs))


def interval_score(
    designs: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
) -> NDArray[np.float64]:
    """Return exact continuous interval membership scores."""

    return np.maximum(feasible_lower - designs[:, 0], designs[:, 0] - feasible_upper)


def analytical_interval_region(
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
    definition_samples: NDArray[np.float64],
) -> AnalyticalRegion:
    """Build one analytical interval with optional retained inside evidence."""

    definition = (
        None
        if definition_samples.shape[0] == 0
        else RegionDefinition(
            definition_samples,
            np.ones(definition_samples.shape[0], dtype=bool),
        )
    )
    return AnalyticalRegion(
        Box(lower_bounds, upper_bounds),
        score_function=interval_score,
        score_parameters=(feasible_lower, feasible_upper),
        definition=definition,
    )


def midpoint_optimizer(
    objective: Callable[[NDArray[np.float64]], float],
    initial_design: NDArray[np.float64],
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> SubproblemResult:
    """Return the supplied midpoint while exercising the caller-supplied input and result rules."""

    del lower_bounds, upper_bounds
    if constraint is not None and np.any(constraint(initial_design) > 0.0):
        return SubproblemResult(None, np.inf, "infeasible")
    return SubproblemResult(initial_design.copy(), objective(initial_design), "midpoint")


class ThresholdRegion:
    """Accept x through .5 within unit bounds and retain a small engineering score."""

    def __init__(self, scale: float) -> None:
        """Set the score scale independently of the physical membership boundary."""
        self.bounds = Box([0.0], [1.0])
        self.membership_box = self.bounds
        self.scale = scale

    def classify(self, samples: np.ndarray) -> RegionClassification:
        """Return physical membership and the signed distance times its scale."""
        inside = (samples[:, 0] >= 0.0) & (samples[:, 0] <= 0.5)
        return RegionClassification(inside, (samples[:, 0] - 0.5) * self.scale)


def propose_point(
    objective: Callable[[np.ndarray], float],
    initial: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    constraint: object,
) -> SubproblemResult:
    """Propose .9 in every coordinate without claiming constraint feasibility."""
    point = np.full(initial.shape, 0.9)
    return SubproblemResult(point, objective(point))


@dataclass(frozen=True)
class PhysicalInterval:
    """Reject x above .8 independently of the satisfying performance ranking score."""

    @property
    def bounds(self) -> Box:
        """Return the one-dimensional design domain."""
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box:
        """Return the domain, which contains the accepted interval [0, 0.8]."""
        return self.bounds

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return authoritative physical membership and a satisfying performance score."""
        return RegionClassification(designs[:, 0] <= 0.8, np.full(len(designs), -1.0))


def _propose_invalid(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    **options: object,
) -> SubproblemResult:
    """Return x=.9 after checking that numerical collaborators receive finite values.

    The deliberately fabricated solver cost cannot qualify the proposal. The family workflow
    must check the raw objective, requirements, and region membership independently.
    """
    proposal = np.full_like(initial, 0.9)
    assert np.isfinite(objective(proposal))
    if constraint is not None:
        assert np.all(np.isfinite(constraint(proposal)))
    return SubproblemResult(proposal, -100.0)


def _return_initial(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable | None,
    **options: object,
) -> SubproblemResult:
    """Return a repeatable initial witness with its evaluated cost."""
    return SubproblemResult(initial, objective(initial))


def test_scipy_bounded_optimizer_finds_a_bounded_quadratic_minimum() -> None:
    """The adapter minimizes a convex objective within supplied bounds."""
    result = scipy_bounded_optimizer(
        lambda design: float((design[0] - 0.25) ** 2),
        np.array([0.9]),
        np.array([0.0]),
        np.array([1.0]),
        None,
    )
    # The analytic minimizer of (x - 0.25)**2 on [0, 1] is x = 0.25 with cost 0.
    np.testing.assert_allclose(result.design, [0.25], atol=1e-6)
    assert result.cost == pytest.approx(0.0, abs=1e-10)


def test_slsqp_adapter_validates_controls_and_enforces_an_iteration_cap() -> None:
    """Unknown solver settings fail clearly and an explicit iteration cap is honored.

    Sequential least squares programming (SLSQP) must stop after at most one solver iteration.
    """
    with pytest.raises(ValueError, match="unsupported"):
        scipy_bounded_optimizer(lambda x: x[0] ** 2, [0.5], [0], [1], None, options={"unknown": 3})
    result = scipy_bounded_optimizer(
        lambda x: x[0] ** 2, [0.5], [0], [1], None, options={"maxiter": 1}
    )
    assert result.output.nit <= 1


def test_direct_scipy_adapter_retains_failed_proposal_for_caller_qualification() -> None:
    """An impossible constraint retains a failed proposal and its solver diagnostics."""
    result = scipy_bounded_optimizer(
        lambda point: float(point @ point),
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        lambda point: np.array([1.0]),
        options={"maxiter": 2},
    )
    assert result.design is not None
    assert np.isfinite(result.cost)
    assert not result.output.success


@pytest.mark.parametrize("family", ["box", "component"])
def test_default_family_optimizer_accepts_scoped_slsqp_settings(family: str) -> None:
    """Box and component paths solve a bounded quadratic with optimum at one quarter.

    Sequential least squares programming (SLSQP) receives the selected finite-difference
    Jacobian rule, accuracy target, and thirty-iteration cap.
    """
    kwargs = dict(
        assignment_schemes=[AssignmentScheme((0,))],
        optimizer_options={"options": {"maxiter": 30, "ftol": 1e-10}, "jacobian": "3-point"},
    )

    def cost(x: np.ndarray, a: AssignmentScheme) -> float:
        """Return a bounded quadratic with analytic optimum at one quarter."""
        return float((x[0] - 0.25) ** 2)

    if family == "box":
        result = optimize_box_product_family_exhaustive(
            cost,
            np.array([[[0]], [[1]]]),
            assignment_schemes_by_component=[kwargs["assignment_schemes"]],
            optimizer_options=kwargs["optimizer_options"],
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost, [BoundingBoxRegion(Box([0], [1]))], **kwargs
        )
    assert result.best.optimization.cost == pytest.approx(0, abs=1e-8)
    np.testing.assert_allclose(result.best.optimization.design, [0.25], atol=1e-4)


@pytest.mark.parametrize("family", ["box", "component"])
def test_family_tuple_constraints_share_inequality_and_equality_semantics(family: str) -> None:
    """Both family workflows solve the same equality-constrained quadratic."""
    kwargs = dict(
        constraint_function=lambda x: (np.array([-1.0]), np.array([x[0] - 0.75])),
        optimizer_options={"options": {"maxiter": 50, "ftol": 1e-10}},
    )
    if family == "box":
        result = optimize_box_product_family_exhaustive(
            lambda x, a: float(x[0] ** 2),
            np.array([[[0]], [[1]]]),
            assignment_schemes_by_component=[[AssignmentScheme((0,))]],
            **kwargs,
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            lambda x, a: float(x[0] ** 2),
            [BoundingBoxRegion(Box([0], [1]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0], [1])],
            **kwargs,
        )
    assert result.best.optimization.design is not None
    np.testing.assert_allclose(result.best.optimization.design, [0.75], atol=3e-8)


def test_public_family_workflows_preflight_automatic_enumeration() -> None:
    """Box and component exhaustive programming interfaces reject Bell growth before optimizers
    run.
    """

    optimizer_calls = 0

    def optimizer(*args: object, **kwargs: object) -> SubproblemResult:
        nonlocal optimizer_calls
        optimizer_calls += 1
        raise AssertionError("optimizer called before exhaustive preflight")

    boxes = np.stack((np.zeros((1, 4)), np.ones((1, 4))))
    with pytest.raises(OverflowError, match="limit"):
        optimize_box_product_family_exhaustive(
            lambda design, assignment: float(np.sum(design) + assignment.number_of_groups),
            boxes,
            optimizer=optimizer,
            maximum_schemes=14,
        )
    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(4))
    with pytest.raises(OverflowError, match="limit"):
        optimize_component_product_family_exhaustive(
            lambda design, assignment: float(np.sum(design) + assignment.number_of_groups),
            regions,
            optimizer=optimizer,
            maximum_schemes=14,
        )
    assert optimizer_calls == 0


def test_box_exhaustive_selects_global_assignment_optimum() -> None:
    """The shared design at one has zero quadratic cost and pays one group penalty.

    The separate assignment pays two group penalties. The supplied midpoint solver reaches
    the analytic optimum for both bounded subproblems in this fixture.
    """
    boxes = np.array([[[0.0, 0.0]], [[2.0, 2.0]]])

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        return float(np.sum((design - 1.0) ** 2) + assignment.number_of_groups)

    result = optimize_box_product_family_exhaustive(
        cost,
        boxes,
        optimizer=midpoint_optimizer,
    )
    assert result.components[0].best.assignment.groups == (0, 0)
    assert result.components[0].best.optimization.cost == pytest.approx(1.0, abs=1e-12)
    assert len(result.components[0].candidates) == 2


def test_box_optimizer_forwards_optimizer_and_constraint_options() -> None:
    """Box exhaustive optimization expands both configured function option mappings."""

    observed_tokens: set[int] = set()

    def optimizer(
        objective: Callable[[NDArray[np.float64]], float],
        initial: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        *,
        token: int,
    ) -> SubproblemResult:
        del lower, upper
        assert constraint is not None
        violation = float(constraint(initial)[0])
        observed_tokens.add(token)
        assert violation == pytest.approx(-0.5, abs=1e-7)
        return SubproblemResult(initial, objective(initial), token)

    result = optimize_box_product_family_exhaustive(
        lambda design, assignment: float(design.sum() + assignment.number_of_groups),
        np.array([[[0.0, 0.0]], [[1.0, 1.0]]]),
        optimizer=optimizer,
        optimizer_options={"token": 17},
        constraint_function=lambda design, *, limit: design - limit,
        constraint_options={"limit": 1.0},
    )
    assert observed_tokens == {17}
    best = result.best_by_component[0].optimization
    assert best.output == 17
    np.testing.assert_allclose(best.design, [0.5], atol=1e-12)
    assert best.cost == pytest.approx(1.5, abs=1e-7)


def test_box_exhaustive_accepts_precomputed_assignment_bounds() -> None:
    """Prepared box bounds supply the exhaustive solver's group-specific domains."""

    def optimizer(
        objective: Callable[[NDArray[np.float64]], float],
        initial: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        *,
        sentinel: int,
    ) -> SubproblemResult:
        del lower, upper
        violation = np.empty(0, dtype=np.float64) if constraint is None else constraint(initial)
        return SubproblemResult(
            initial, objective(initial), {"sentinel": sentinel, "constraint": violation}
        )

    schemes = (AssignmentScheme((0, 0)), AssignmentScheme((0, 1)))
    result = optimize_box_product_family_exhaustive(
        lambda design, assignment: float(
            np.sum(design) + 10 * assignment.number_of_groups + assignment.groups[1]
        ),
        np.array([[[0.0, 0.0]], [[12.0, 12.0]]]),
        optimizer=optimizer,
        optimizer_options={"sentinel": 7},
        assignment_schemes_by_component=(schemes,),
        assignment_bounds_by_component=(
            (
                (np.array([0.0]), np.array([2.0])),
                (np.array([0.0, 10.0]), np.array([2.0, 12.0])),
            ),
        ),
        constraint_function=lambda design, *, offset: design - offset,
        constraint_options={"offset": 5.0},
    )
    candidates = {
        candidate.assignment.groups: candidate.optimization
        for candidate in result.components[0].candidates
    }
    feasible = candidates[(0, 0)]
    np.testing.assert_allclose(feasible.design, [1.0], atol=1e-12)
    assert feasible.cost == pytest.approx(11.0, abs=1e-7)
    assert feasible.output["sentinel"] == 7
    residuals = feasible.output["constraint"]
    assert np.all(residuals <= 0.0)
    assert float(np.min(residuals)) == pytest.approx(-4.0, abs=1e-7)
    unavailable = candidates[(0, 1)]
    assert unavailable.design is None
    assert np.isposinf(unavailable.cost)
    assert unavailable.output["sentinel"] == 7
    residuals = unavailable.output["constraint"]
    assert float(np.min(residuals)) == pytest.approx(-4.0, abs=1e-7)
    assert float(np.max(residuals)) == pytest.approx(6.0, abs=1e-7)


def test_supplied_family_bounds_must_restrict_variant_intersections() -> None:
    """Prepared assignment bounds cannot override the source variant domain."""
    with pytest.raises(ValueError, match="intersections"):
        optimize_box_product_family_exhaustive(
            lambda x, assignment: float(x[0]),
            np.array([[[0.0]], [[1.0]]]),
            assignment_schemes_by_component=((AssignmentScheme((0,)),),),
            assignment_bounds_by_component=(((np.array([2.0]), np.array([3.0])),),),
        )


def test_component_exhaustive_rejects_infeasible_sharing() -> None:
    """Disjoint intervals cannot share a design, so two separate groups cost two.

    An empty common interval certifies that the shared assignment is infeasible.
    """
    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([2.0]), np.array([3.0])),
    )

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        del design
        return float(assignment.number_of_groups)

    result = optimize_component_product_family_exhaustive(
        cost,
        regions,
        optimizer=midpoint_optimizer,
    )
    assert np.isinf(result.candidates[0].optimization.cost)
    assert result.best.assignment.groups == (0, 1)
    assert result.best.optimization.cost == pytest.approx(2.0, abs=1e-12)


def test_component_exhaustive_accepts_precomputed_bounds_and_initial_designs() -> None:
    """Prepared subproblem inputs bypass commonality discovery."""

    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.5])),
    )
    schemes = (AssignmentScheme((0, 0)), AssignmentScheme((0, 1)))
    starts = (np.array([0.75]), np.array([0.25, 1.25]))
    result = optimize_component_product_family_exhaustive(
        lambda design, assignment: float(np.sum(design) + 10 * assignment.number_of_groups),
        regions,
        optimizer=midpoint_optimizer,
        assignment_schemes=schemes,
        assignment_bounds=(
            (np.array([0.5]), np.array([1.0])),
            (np.array([0.0, 0.5]), np.array([1.0, 1.5])),
        ),
        initial_designs=starts,
        use_variant_score=False,
    )
    np.testing.assert_allclose(result.candidates[0].optimization.design, starts[0])
    np.testing.assert_allclose(result.candidates[1].optimization.design, starts[1])
    assert result.candidates[0].optimization.cost == pytest.approx(10.75, abs=1e-12)
    assert result.candidates[1].optimization.cost == pytest.approx(21.5, abs=1e-12)


def test_component_constraints_include_region_and_user_parts() -> None:
    """The public constraint builder vectorizes each assignment block."""

    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.0]), np.array([1.0])),
    )
    constraints = component_product_family_constraints(
        np.array([[0.5], [2.0]]),
        regions,
        AssignmentScheme((0, 0)),
        constraint_function=lambda design, *, limit: design - limit,
        constraint_options={"limit": 0.75},
    )
    assert constraints.shape == (2, 2)
    assert constraints[0, 0] < 0.0
    assert constraints[1, 0] > 0.0
    np.testing.assert_allclose(constraints, [[-0.5, -0.25], [np.sqrt(2.0), 1.25]], atol=1e-12)


def test_component_constraints_place_coverage_before_excess_constraints() -> None:
    """All solution space columns precede every user-constraint column."""

    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.5])),
        BoxRegion(np.array([2.0]), np.array([3.0])),
    )
    constraints = component_product_family_constraints(
        np.array([0.75, 2.5]),
        regions,
        AssignmentScheme((0, 0, 1)),
        constraint_function=lambda design, *, limit: design - limit,
        constraint_options={"limit": 2.0},
        use_variant_score=False,
    )
    np.testing.assert_allclose(
        constraints,
        [[-0.25, -0.5, -1.25, 0.5]],
    )


@pytest.mark.parametrize("kind", ["box", "component"])
def test_exhaustive_partial_prefix_is_distinct_and_honest(kind: str) -> None:
    """A bounded prefix returns useful feasible assignments and incomplete status."""

    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """Return analytic squared design cost."""
        return float(x @ x)

    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost,
            np.array([[[0, 0, 0]], [[1, 1, 1]]]),
            optimizer=_return_initial,
            evaluation_budget=2,
        ).components[0]
    else:
        regions = [AnalyticalRegion(Box([0], [1])) for _ in range(3)]
        result = optimize_component_product_family_exhaustive(
            cost,
            regions,
            optimizer=_return_initial,
            common_design=CommonDesignOptions(score_optimizer=_return_initial),
            evaluation_budget=2,
        )
    assert not result.complete
    assert result.stop_reason == "budget-exhausted"
    assert {candidate.assignment.groups for candidate in result.candidates} == {
        (0, 0, 0),
        (0, 0, 1),
    }
    for candidate in result.candidates:
        assert np.all(candidate.optimization.design >= 0)
        assert np.all(candidate.optimization.design <= 1)


@pytest.mark.parametrize(
    ("design", "accepted"),
    [(-5e-11, True), (1.0 + 5e-11, True), (-2e-10, False), (1.0 + 2e-10, False)],
)
def test_box_family_accepts_proposals_only_within_the_bound_tolerance(
    design: float, accepted: bool
) -> None:
    """A proposal may leave the unit interval by at most 1e-10; otherwise the midpoint remains.

    The cost -|x - 0.5| prefers either interval end to the feasible midpoint 0.5.
    """

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Propose the controlled boundary design with an arbitrary advertised cost."""
        return SubproblemResult(np.array([design]), 0.0)

    result = optimize_box_product_family_exhaustive(
        lambda x, assignment: -abs(float(x[0]) - 0.5),
        np.array([[[0.0]], [[1.0]]]),
        optimizer=optimizer,
    ).components[0]
    np.testing.assert_allclose(
        result.best.optimization.design, [design if accepted else 0.5], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("kind", ["box", "component"])
def test_unavailable_proposal_keeps_infinite_cost_and_solver_output(kind: str) -> None:
    """A missing design remains unavailable with infinite cost and the solver's own output.

    The constraint rejects every design, so the feasible-incumbent fallback cannot apply.
    """
    output = object()

    def unavailable(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Report no design together with solver diagnostics."""
        return SubproblemResult(None, 7.0, output)

    settings = {"optimizer": unavailable, "constraint_function": lambda x: np.array([1.0])}
    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            lambda x, a: 1.0, np.array([[[0.0]], [[1.0]]]), **settings
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            lambda x, a: 1.0,
            [AnalyticalRegion(Box([0.0], [1.0]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0.0], [1.0])],
            **settings,
        )
    candidate = result.candidates[0].optimization
    assert candidate.design is None
    assert np.isposinf(candidate.cost)
    assert candidate.output is output


@pytest.mark.parametrize("kind", ["box", "component"])
def test_proposal_width_error_precedes_constraint_evaluation(kind: str) -> None:
    """A proposal with the wrong width fails before a constraint receives it."""

    def wide(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Propose a two-coordinate design for a one-coordinate problem."""
        return SubproblemResult(np.array([0.5, 0.5]), 1.0)

    def checked(point: FloatArray) -> FloatArray:
        """Fail if a design with the wrong width reaches the constraint."""
        if np.asarray(point).shape != (1,):
            pytest.fail("constraint received an incompatible design")
        return np.array([-1.0])

    with pytest.raises(ValueError, match="width"):
        if kind == "box":
            optimize_box_product_family_exhaustive(
                lambda x, a: 1.0,
                np.array([[[0.0]], [[1.0]]]),
                optimizer=wide,
                constraint_function=checked,
            )
        else:
            optimize_component_product_family_exhaustive(
                lambda x, a: 1.0,
                [AnalyticalRegion(Box([0.0], [1.0]))],
                assignment_schemes=[AssignmentScheme((0,))],
                assignment_bounds=[([0.0], [1.0])],
                optimizer=wide,
                constraint_function=checked,
            )


@pytest.mark.parametrize("scale", [1e-9, 1e-12])
@pytest.mark.parametrize("use_variant_score", [False, True])
def test_component_proposal_requires_membership_at_small_score_scales(
    scale: float, use_variant_score: bool
) -> None:
    """Reject .9 and retain .5 although the outside positive score is below solver tolerance."""
    region = ThresholdRegion(scale)
    result = optimize_component_product_family_exhaustive(
        lambda point, assignment: -float(point[0]),
        [region],
        assignment_schemes=[AssignmentScheme((0,))],
        assignment_bounds=[([0.0], [1.0])],
        optimizer=propose_point,
        use_variant_score=use_variant_score,
    )
    np.testing.assert_allclose(result.best.optimization.design, [0.5], atol=1e-12)
    assert result.best.optimization.cost == pytest.approx(-0.5)
    np.testing.assert_allclose(
        component_cumulative_score([[0.9]], [region], use_variant_score=False),
        [0.4 * scale],
        rtol=1e-12,
        atol=1e-25,
    )
    residuals = component_product_family_constraints(
        [[0.5], [0.9]], [region], AssignmentScheme((0,))
    )
    assert np.all(residuals[0] <= 0.0)
    assert np.any(residuals[1] > 0.0)


def test_component_membership_cannot_be_overridden_by_negative_performance_score() -> None:
    """Physical rejection prevents accepting .9 although its performance score is negative."""
    result = optimize_component_product_family_exhaustive(
        lambda x, assignment: -float(x[0]),
        [PhysicalInterval()],
        assignment_schemes=[AssignmentScheme((0,))],
        assignment_bounds=[([0], [1])],
        optimizer=_propose_invalid,
    )
    np.testing.assert_allclose(result.best.optimization.design, [0.5], atol=1e-12)
    residuals = component_product_family_constraints(
        [[0.5], [0.9]], [PhysicalInterval()], AssignmentScheme((0,))
    )
    assert np.all(residuals[0] <= 0)
    assert np.any(np.isposinf(residuals[1]))


@pytest.mark.parametrize("kind", ["box", "component"])
@pytest.mark.parametrize("rejection", ["objective", "constraint"])
def test_family_rejects_raw_infinite_proposal_and_keeps_feasible_initial(
    kind: str, rejection: str
) -> None:
    """Both family workflows retain x=.5 when a solver proposes an explicitly rejected x=.9."""

    def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
        """Favor larger x except when the physical objective explicitly rejects it."""
        return np.inf if rejection == "objective" and design[0] > 0.8 else -float(design[0])

    def constraint(design: FloatArray) -> FloatArray:
        """Expose an inactive channel and an optional explicit physical rejection."""
        return np.array(
            [-np.inf, np.inf if rejection == "constraint" and design[0] > 0.8 else -1.0]
        )

    settings = {"optimizer": _propose_invalid, "constraint_function": constraint}
    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost, np.array([[[0]], [[1]]]), **settings
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost,
            [AnalyticalRegion(Box([0], [1]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0], [1])],
            **settings,
        )
    np.testing.assert_allclose(result.best.optimization.design, [0.5], atol=1e-12)
    assert result.best.optimization.cost == pytest.approx(-0.5)


@pytest.mark.parametrize("kind", ["box", "component"])
def test_nonfinite_true_cost_preserves_finite_incumbent(kind: str) -> None:
    """A proposal with a fabricated finite cost cannot replace the feasible midpoint."""

    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """The midpoint costs .25; the proposed .9 has no finite objective."""
        return float(x @ x) if np.all(x <= 0.8) else np.nan

    def fabricated(
        objective: Callable,
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable | None,
    ) -> SubproblemResult:
        """Return a finite advertised cost with an invalid true cost."""
        return SubproblemResult(np.full_like(initial, 0.9), -100)

    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost, np.array([[[0]], [[1]]]), optimizer=fabricated
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost,
            [AnalyticalRegion(Box([0], [1]))],
            optimizer=fabricated,
            common_design=CommonDesignOptions(score_optimizer=_return_initial),
        )
    np.testing.assert_allclose(result.best.optimization.design, [0.5], atol=1e-12)
    assert result.best.optimization.cost == pytest.approx(0.25)


@pytest.mark.parametrize("kind", ["box", "component"])
@pytest.mark.parametrize("residual", [-1.5e-8, -0.5e-8, 0.5e-8, 1e-8, 1.5e-8])
def test_final_family_equality_applies_absolute_tolerance_once(kind: str, residual: float) -> None:
    """Final family acceptance uses absolute equality residual at most 1e-8 in both routes."""

    def constraint(point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return one satisfied inequality and the controlled signed equality."""
        return np.array([-1.0]), np.array([residual])

    settings = {"optimizer": propose_point, "constraint_function": constraint}
    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            lambda point, assignment: -float(point[0]), np.array([[[0.0]], [[1.0]]]), **settings
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            lambda point, assignment: -float(point[0]),
            [AnalyticalRegion(Box([0.0], [1.0]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0.0], [1.0])],
            **settings,
        )
    if abs(residual) <= 1e-8:
        np.testing.assert_allclose(result.best.optimization.design, [0.9], atol=1e-12)
    else:
        assert result.candidates[0].optimization.design is None
        assert np.isposinf(result.candidates[0].optimization.cost)
    common = find_common_design(
        [AnalyticalRegion(Box([0.0], [1.0]))],
        CommonDesignOptions(
            known_designs=[[0.9]], check_score_optimization=False, constraint_function=constraint
        ),
    )
    assert common.feasible == (abs(residual) <= 1e-8)


@pytest.mark.parametrize("kind", ["box", "component"])
@pytest.mark.parametrize("residual", [1e-8, 1.01e-8])
def test_final_family_retains_existing_inequality_tolerance(kind: str, residual: float) -> None:
    """A plain inequality keeps its existing 1e-8 final acceptance allowance."""
    settings = {
        "optimizer": propose_point,
        "constraint_function": lambda point: np.array([residual]),
    }

    def cost(point: np.ndarray, assignment: AssignmentScheme) -> float:
        """Favor the proposed larger coordinate when its inequality is accepted."""
        return -float(point[0])

    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost, np.array([[[0.0]], [[1.0]]]), **settings
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost,
            [AnalyticalRegion(Box([0.0], [1.0]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0.0], [1.0])],
            **settings,
        )
    assert (result.candidates[0].optimization.design is not None) == (residual <= 1e-8)


def test_cache_rebinding_recomputes_changed_objective() -> None:
    """A cache cannot reuse an optimum from a different objective."""
    region = AnalyticalRegion(Box([0.0], [1.0]))

    def optimizer(
        objective: Callable[[np.ndarray], float],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        constraint: object,
    ) -> SubproblemResult:
        """Evaluate a feasible bounded best result so far."""
        return SubproblemResult(initial, objective(initial))

    kwargs = dict(
        assignment_schemes=[AssignmentScheme((0,))],
        assignment_bounds=[(np.array([0.0]), np.array([1.0]))],
        optimizer=optimizer,
        cache=SearchCache(),
    )
    first = optimize_component_product_family_exhaustive(lambda x, a: 1.0, [region], **kwargs)
    second = optimize_component_product_family_exhaustive(lambda x, a: 99.0, [region], **kwargs)
    assert first.best.optimization.cost == pytest.approx(1)
    assert second.best.optimization.cost == pytest.approx(99)


@pytest.mark.parametrize("prepared_change", ["bounds", "initial"])
def test_prepared_collection_reuses_answers_and_invalidates_only_changed_assignment(
    prepared_change: str,
) -> None:
    """Reuse both prepared answers. Changed bounds or starts recompute only their assignment."""
    regions = [AnalyticalRegion(Box([0.0], [1.0])) for _ in range(2)]
    cache = SearchCache()
    bounds = [(np.array([0.0]), np.array([1.0])), (np.array([0.0, 0.0]), np.array([1.0, 1.0]))]

    def optimizer(
        objective: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        constraint: object,
    ) -> SubproblemResult:
        """Return the feasible prepared initial design with its analytic squared cost."""
        return SubproblemResult(initial, objective(initial))

    settings = {
        "assignment_schemes": [AssignmentScheme((0, 0)), AssignmentScheme((0, 1))],
        "assignment_bounds": bounds,
        "optimizer": optimizer,
        "cache": cache,
        "rng": np.random.default_rng(14),
    }
    initial = [np.array([0.5]), np.array([0.5, 0.5])]
    if prepared_change == "initial":
        settings["initial_designs"] = initial

    def cost(point: np.ndarray, assignment: AssignmentScheme) -> float:
        """Return the analytic squared coordinate norm for cache invalidation checks."""
        return float(point @ point)

    first = optimize_component_product_family_exhaustive(cost, regions, **settings)
    second = optimize_component_product_family_exhaustive(cost, regions, **settings)
    assert (
        first.diagnostics.assignment_evaluations == second.diagnostics.assignment_evaluations == 2
    )
    assert second.diagnostics.cache_hits == 2
    np.testing.assert_allclose(second.candidates[1].optimization.design, [0.5, 0.5], atol=1e-12)
    stored = cache.get_subproblem(AssignmentScheme((0, 1)))
    assert stored is not None
    np.testing.assert_allclose(stored.design, [0.5, 0.5], atol=1e-12)
    if prepared_change == "bounds":
        bounds[1][0][0] = 0.2
    else:
        initial[1][0] = 0.6
    changed = optimize_component_product_family_exhaustive(cost, regions, **settings)
    assert changed.diagnostics.assignment_evaluations == 3
    np.testing.assert_allclose(changed.candidates[1].optimization.design, [0.6, 0.5], atol=1e-12)
    assert changed.candidates[1].optimization.cost == pytest.approx(0.61)
    regions[0] = AnalyticalRegion(Box([0.0], [0.4]))
    invalidated = optimize_component_product_family_exhaustive(cost, regions, **settings)
    assert invalidated.diagnostics.assignment_evaluations == 5
    assert all(candidate.optimization.design is None for candidate in invalidated.candidates)


@pytest.mark.parametrize(
    "mode_kind",
    [
        "scalar",
        "nested_value",
        "nested_key",
        "sequence",
        "record",
        "object_array",
        "set",
        "float_integer",
        "signed_zero",
    ],
)
def test_family_cache_invalidates_type_sensitive_constraint_policy(mode_kind: str) -> None:
    """Invalidate equal-valued options when their types change current constraint feasibility."""

    @dataclass(frozen=True)
    class EnabledPolicy:
        """One supported policy type with a Boolean field."""

        enabled: bool = True

    @dataclass(frozen=True)
    class UnsupportedPolicy:
        """A distinct policy type with the same field value."""

        enabled: bool = True

    allowed_modes: dict[str, object] = {
        "scalar": True,
        "nested_value": {"enabled": True},
        "nested_key": {True: "enabled"},
        "sequence": [True],
        "record": EnabledPolicy(),
        "object_array": np.array([{"enabled": True}], dtype=object),
        "set": {True},
        "float_integer": 1.0,
        "signed_zero": -0.0,
    }
    changed_modes: dict[str, object] = {
        "scalar": 1,
        "nested_value": {"enabled": 1},
        "nested_key": {1: "enabled"},
        "sequence": (True,),
        "record": UnsupportedPolicy(),
        "object_array": allowed_modes["object_array"],
        "set": allowed_modes["set"],
        "float_integer": 1,
        "signed_zero": 0.0,
    }

    def constraint(point: np.ndarray, mode: object) -> np.ndarray:
        """Accept the first policy representation and reject its later equal-valued alternative."""
        if mode_kind == "scalar":
            accepted = type(mode) is bool
        elif mode_kind == "nested_value":
            accepted = type(mode["enabled"]) is bool
        elif mode_kind == "nested_key":
            accepted = type(next(iter(mode))) is bool
        elif mode_kind == "sequence":
            accepted = isinstance(mode, list)
        elif mode_kind == "record":
            accepted = isinstance(mode, EnabledPolicy)
        elif mode_kind == "object_array":
            accepted = type(mode[0]["enabled"]) is bool
        elif mode_kind == "set":
            accepted = type(next(iter(mode))) is bool
        elif mode_kind == "float_integer":
            accepted = type(mode) is float
        else:
            accepted = bool(np.signbit(mode))
        return np.array([-1.0 if accepted else 1.0])

    def optimizer(
        objective: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        constraint: object,
    ) -> SubproblemResult:
        """Return the midpoint proposal for independent coordinator qualification."""
        return SubproblemResult(initial, objective(initial))

    def cost(point: np.ndarray, assignment: AssignmentScheme) -> float:
        """Return a finite analytic squared coordinate cost."""
        return float(point @ point)

    regions = [AnalyticalRegion(Box([0.0], [1.0]))]
    constraint_options = {"mode": allowed_modes[mode_kind]}
    settings = {
        "assignment_schemes": [AssignmentScheme((0,))],
        "assignment_bounds": [([0.0], [1.0])],
        "optimizer": optimizer,
        "constraint_function": constraint,
        "constraint_options": constraint_options,
        "cache": SearchCache(),
        "rng": np.random.default_rng(31),
    }
    first = optimize_component_product_family_exhaustive(cost, regions, **settings)
    repeated = optimize_component_product_family_exhaustive(cost, regions, **settings)
    np.testing.assert_allclose(first.candidates[0].optimization.design, [0.5], atol=1e-12)
    assert repeated.diagnostics.assignment_evaluations == 1
    assert repeated.diagnostics.cache_hits == 1
    if mode_kind == "object_array":
        allowed_modes["object_array"][0]["enabled"] = 1
    elif mode_kind == "set":
        allowed_modes["set"].clear()
        allowed_modes["set"].add(1)
    constraint_options["mode"] = changed_modes[mode_kind]
    changed = optimize_component_product_family_exhaustive(cost, regions, **settings)
    assert changed.diagnostics.assignment_evaluations == 2
    assert changed.candidates[0].optimization.design is None
    assert np.isposinf(changed.candidates[0].optimization.cost)


def test_failed_pattern_invalidates_shared_superset() -> None:
    """A certified empty intersection makes each containing group infeasible."""

    cache = SearchCache()
    cache.store_common_design(
        (0, 1),
        CommonDesignResult(
            False,
            None,
            np.inf,
            1,
            outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
            certificate="test-proof",
        ),
    )
    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([2.0]), np.array([3.0])),
        BoxRegion(np.array([0.0]), np.array([3.0])),
    )

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        return CommonDesignResult(
            True,
            np.array([0.5]),
            -1.0,
            1,
            selected[0].lower_bounds,
            selected[0].upper_bounds,
        )

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        del design, assignment
        return 0.0

    result = optimize_component_product_family_exhaustive(
        cost,
        regions,
        optimizer=midpoint_optimizer,
        assignment_schemes=(AssignmentScheme((0, 0, 0)),),
        common_design=finder,
        cache=cache,
    )
    with pytest.raises(ValueError, match="feasible"):
        _ = result.best
    assert result.candidates[0].optimization.design is None
    assert np.isposinf(result.candidates[0].optimization.cost)
    assert cache.is_failed_superset((0, 1, 2))


def test_search_miss_is_retried_and_can_become_feasible() -> None:
    """A bounded miss is neither cached nor promoted to an infeasibility proof."""

    cache = SearchCache()
    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(2))
    available = False

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        if not available:
            return CommonDesignResult(
                False,
                None,
                np.inf,
                1,
                outcome=SearchOutcome.SEARCH_MISS,
                reason="test-budget-exhausted",
                budget=1,
            )
        return CommonDesignResult(
            True,
            np.array([0.5]),
            -1.0,
            2,
            selected[0].lower_bounds,
            selected[0].upper_bounds,
            budget=2,
        )

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        del assignment
        return float(np.sum(design**2))

    kwargs = {
        "optimizer": midpoint_optimizer,
        "assignment_schemes": (AssignmentScheme((0, 0)),),
        "common_design": finder,
        "cache": cache,
    }
    first = optimize_component_product_family_exhaustive(cost, regions, **kwargs)
    available = True
    second = optimize_component_product_family_exhaustive(cost, regions, **kwargs)

    with pytest.raises(ValueError, match="feasible"):
        _ = first.best
    np.testing.assert_allclose(second.best.optimization.design, [0.5], atol=1e-12)
    assert second.best.optimization.cost == pytest.approx(0.25, abs=1e-7)
    assert not cache.is_failed_superset((0, 1))


def test_metaheuristic_is_injected_and_reuses_subproblem_cache() -> None:
    """Repeated compatible public calls retain the feasible assignment and true cost."""
    regions = tuple(BoxRegion(np.array([0.0]), np.array([2.0])) for _ in range(3))
    cache = SearchCache()
    allow_optimization = True

    def cached_optimizer(*args: object, **kwargs: object) -> SubproblemResult:
        """Fail if a repeated public call recomputes cached subproblem work."""
        if not allow_optimization:
            raise AssertionError("cached subproblem was optimized again")
        return midpoint_optimizer(*args, **kwargs)

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        return float(assignment.number_of_groups + np.sum((design - 1.0) ** 2))

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        return CommonDesignResult(True, np.array([1.0]), -1.0, 1)

    def metaheuristic(
        objective: Callable[[NDArray[np.int64]], float],
        lower_bounds: NDArray[np.int64],
        upper_bounds: NDArray[np.int64],
    ) -> AssignmentMetaheuristicResult:
        np.testing.assert_array_equal(lower_bounds, [0, 0])
        np.testing.assert_array_equal(upper_bounds, [1, 2])
        candidate = np.array([0, 0], dtype=np.int64)
        assert objective(candidate) == pytest.approx(1.0, abs=1e-7)
        return AssignmentMetaheuristicResult(candidate, "injected")

    for _ in range(2):
        result = optimize_component_product_family_metaheuristic(
            cost,
            regions,
            metaheuristic=metaheuristic,
            optimizer=cached_optimizer,
            common_design=finder,
            cache=cache,
        )
        assert result.candidate.assignment.groups == (0, 0, 0)
        assert result.metaheuristic_output == "injected"
        np.testing.assert_allclose(result.candidate.optimization.design, [1.0], atol=1e-12)
        assert result.candidate.optimization.cost == pytest.approx(1.0, abs=1e-7)
        for region in regions:
            assert region.classify(result.candidate.optimization.design[None, :]).is_inside[0]
        allow_optimization = False


def test_metaheuristic_forwards_all_solver_options_and_fills_caller_cache_mappings() -> None:
    """Outer, commonality, cost, and constraint options remain independent."""

    regions = (
        analytical_interval_region(np.array([0.0]), np.array([3.0]), 0.0, 1.0, np.empty((0, 1))),
        analytical_interval_region(np.array([0.0]), np.array([3.0]), 0.5, 1.5, np.empty((0, 1))),
        analytical_interval_region(np.array([0.0]), np.array([3.0]), 2.0, 3.0, np.empty((0, 1))),
    )
    observed: dict[str, set[int]] = {"outer": set(), "commonality": set(), "cost": set()}

    def outer(
        objective: Callable[[NDArray[np.int64]], float],
        lower: NDArray[np.int64],
        upper: NDArray[np.int64],
        *,
        marker: int,
    ) -> AssignmentMetaheuristicResult:
        observed["outer"].add(marker)
        np.testing.assert_array_equal(lower, [0, 0])
        np.testing.assert_array_equal(upper, [1, 2])
        candidate = np.array([0, 1], dtype=np.int64)
        objective(candidate)
        return AssignmentMetaheuristicResult(candidate, {"marker": marker})

    def commonality_optimizer(
        objective: Callable[[NDArray[np.float64]], float],
        initial: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        *,
        marker: int,
    ) -> SubproblemResult:
        observed["commonality"].add(marker)
        candidates = np.array([[0.75], [2.5]])
        candidates = candidates[np.all((candidates >= lower) & (candidates <= upper), axis=1)]
        candidate_costs = np.asarray(
            [objective(candidate) for candidate in candidates],
            dtype=np.float64,
        )
        design = candidates[int(np.argmin(candidate_costs))]
        assert constraint is not None
        assert np.all(constraint(design) <= 0.0)
        return SubproblemResult(design, objective(design), initial.copy())

    def cost_optimizer(
        objective: Callable[[NDArray[np.float64]], float],
        initial: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        *,
        token: int,
    ) -> SubproblemResult:
        del lower, upper
        observed["cost"].add(token)
        assert constraint is not None
        assert np.all(constraint(initial) <= 0.0)
        return SubproblemResult(initial, objective(initial), {"token": token})

    subproblems: dict[tuple[int, ...], SubproblemResult] = {}
    commonality: dict[tuple[int, ...], CommonDesignResult] = {}
    result = optimize_component_product_family_metaheuristic(
        lambda design, assignment: float(10 * assignment.number_of_groups + np.sum(design)),
        regions,
        metaheuristic=outer,
        metaheuristic_options={"marker": 9},
        optimizer=cost_optimizer,
        optimizer_options={"token": 42},
        common_design=CommonDesignOptions(
            score_optimizer=commonality_optimizer, score_optimizer_options={"marker": 31}
        ),
        constraint_function=lambda design, *, limit: design - limit,
        constraint_options={"limit": 3.0},
        use_variant_score=False,
        cache=SearchCache(common_designs=commonality, subproblem_optimizations=subproblems),
    )
    assert result.candidate.assignment.groups == (0, 0, 1)
    assert result.metaheuristic_output == {"marker": 9}
    assert observed == {"outer": {9}, "commonality": {31}, "cost": {42}}
    np.testing.assert_allclose(result.candidate.optimization.design, [0.75, 2.5], atol=1e-12)
    assert result.candidate.optimization.cost == pytest.approx(23.25, abs=1e-7)
    for index, region in enumerate(regions):
        group = result.candidate.assignment.groups[index]
        point = result.candidate.optimization.design[group : group + 1][None, :]
        assert region.classify(point).is_inside[0]
    assert subproblems[(0, 0, 1)].cost == pytest.approx(23.25, abs=1e-7)


@pytest.mark.parametrize(
    "family_owned",
    [
        {"constraint_function": lambda design: design - 1.0},
        {"constraint_options": {"limit": 1.0}},
        {"use_variant_score": False},
    ],
)
@pytest.mark.parametrize(
    "route",
    [optimize_component_product_family_exhaustive, optimize_component_product_family_metaheuristic],
)
def test_family_optimization_rejects_common_design_options_that_set_family_fields(
    route: Callable, family_owned: dict[str, object]
) -> None:
    """Constraints and the score transform are set once, on the family operation."""

    def optimizer(*args: object, **kwargs: object) -> SubproblemResult:
        raise AssertionError("optimizer called before the configuration check")

    with pytest.raises(ValueError, match="constraint_function"):
        route(
            lambda design, assignment: 0.0,
            [AnalyticalRegion(Box([0.0], [1.0]))],
            optimizer=optimizer,
            common_design=CommonDesignOptions(**family_owned),
        )


def test_metaheuristic_component_proposal_preserves_verified_initial_witness() -> None:
    """The nested family solver rejects .9 and retains the feasible .25 common-design witness."""
    region = ThresholdRegion(1e-12)

    def finder(regions: object) -> CommonDesignResult:
        """Supply the manually feasible quarter-interval witness."""
        return CommonDesignResult(True, np.array([0.25]), -0.25e-12, 0)

    def outer(
        objective: Callable, lower: np.ndarray, upper: np.ndarray
    ) -> AssignmentMetaheuristicResult:
        """Select the sole single-variant assignment and evaluate its cost."""
        labels = np.array([], dtype=np.int64)
        objective(labels)
        return AssignmentMetaheuristicResult(labels)

    result = optimize_component_product_family_metaheuristic(
        lambda point, assignment: -float(point[0]),
        [region],
        optimizer=propose_point,
        metaheuristic=outer,
        common_design=finder,
    )
    np.testing.assert_allclose(result.candidate.optimization.design, [0.25], atol=1e-12)


def test_native_assignment_ga_is_default_and_improves_on_its_seeded_rows() -> None:
    """The default genetic algorithm finds (0, 1, 1), which neither seeded row encodes.

    The cost counts squared label differences from the target assignment (0, 1, 1), so that
    assignment is the unique optimum with cost 0. The algorithm seeds its population with the
    reduced-label bounds [0, 0] and [1, 2], that is, (0, 0, 0) with cost 2 and (0, 1, 2) with
    cost 1. With this seed the rest of the initial population also misses the optimum, so the
    best cost must fall through the generations. A method that only kept its seeded rows fails.
    """

    regions = tuple(BoxRegion(np.array([0.0]), np.array([2.0])) for _ in range(3))
    target = np.array([0, 1, 1])

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        lower = np.max(np.vstack([region.lower_bounds for region in selected]), axis=0)
        upper = np.min(np.vstack([region.upper_bounds for region in selected]), axis=0)
        return CommonDesignResult(
            True,
            (lower + upper) / 2.0,
            -1.0,
            1,
            lower,
            upper,
        )

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Return squared label differences from the target plus the design distance from 1."""
        labels = np.asarray(assignment.groups)
        return float(np.sum((labels - target) ** 2) + np.sum((design - 1.0) ** 2))

    result = optimize_component_product_family_metaheuristic(
        cost,
        regions,
        metaheuristic_options=AssignmentGeneticOptions(
            population_size=6,
            generations=4,
        ),
        optimizer=midpoint_optimizer,
        common_design=finder,
        rng=np.random.default_rng(13),
    )
    assert result.candidate.assignment.groups == (0, 1, 1)
    assert result.candidate.optimization.cost == pytest.approx(0.0, abs=1e-12)
    output = result.metaheuristic_output
    assert isinstance(output, AssignmentGeneticOutput)
    assert output.generations == 4
    assert output.evaluations > 0
    history = output.best_cost_history
    assert np.all(np.diff(history) <= 0.0)
    assert history[-1] < history[0]
    assert history[-1] == pytest.approx(0.0, abs=1e-12)
    assert history.shape == (5,)
    assert output.final_population.shape == (6, 2)
    assert output.termination_reason == "maximum-generations"


def test_native_assignment_ga_handles_fixed_single_variant() -> None:
    """The empty reduced assignment is evaluated exactly once."""

    result = genetic_assignment_metaheuristic(
        lambda values: float(values.size + 7),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
    )
    np.testing.assert_array_equal(result.assignment_values, [])
    output = result.output
    assert isinstance(output, AssignmentGeneticOutput)
    assert output.evaluations == 1
    assert output.generations == 0
    assert output.termination_reason == "fixed-assignment"
    assert output.best_cost == pytest.approx(7.0, abs=1e-7)
    np.testing.assert_allclose(output.best_cost_history, [7.0], atol=1e-12)


def test_native_assignment_ga_reports_observed_objective_work() -> None:
    """The public evaluation count equals work performed by the caller-supplied objective."""
    observed = 0

    def objective(values: NDArray[np.int64]) -> float:
        """Count completed scalar objective requests without replaying genetic draws."""
        nonlocal observed
        observed += 1
        return float(np.sum(values**2))

    result = genetic_assignment_metaheuristic(
        objective,
        np.array([0, 0]),
        np.array([1, 2]),
        options=AssignmentGeneticOptions(population_size=4, generations=3),
        rng=np.random.default_rng(21),
    )
    output = result.output
    assert isinstance(output, AssignmentGeneticOutput)
    assert observed > 0
    assert output.evaluations == observed
    assert np.all(np.diff(output.best_cost_history) <= 1e-12)


@pytest.mark.parametrize("bounds", [[0.5], [True], [np.nan], [2**63]])
def test_genetic_bounds_reject_nonintegral_or_out_of_range_inputs(bounds: object) -> None:
    """Integer bounds are validated without truncation or Boolean coercion."""
    with pytest.raises(ValueError, match="lower_bounds"):
        genetic_assignment_metaheuristic(
            lambda x: 0, bounds, [2], options=AssignmentGeneticOptions(generations=1)
        )


def test_genetic_search_handles_the_inclusive_int64_maximum() -> None:
    """Sampling an upper int64 endpoint does not overflow an upper-plus-one bound."""
    maximum = np.iinfo(np.int64).max
    result = genetic_assignment_metaheuristic(
        lambda x: float(maximum - x[0]),
        [maximum - 1],
        [maximum],
        options=AssignmentGeneticOptions(generations=1),
        rng=np.random.default_rng(4),
    )
    assert result.assignment_values[0] == maximum


def test_genetic_records_restore_immutable_array_snapshots_after_pickle() -> None:
    """Trace and assignment values own their evidence before and after restoration."""
    population = np.array([[0], [1]])
    output = AssignmentGeneticOutput(
        1, 2, 0, np.array([0.0]), population, np.array([1.0, 0.0]), "maximum-generations"
    )
    values = np.array([1])
    result = AssignmentMetaheuristicResult(values, output)
    population[:] = 9
    values[:] = 9
    restored = pickle.loads(pickle.dumps(result))
    np.testing.assert_array_equal(restored.assignment_values, [1])
    np.testing.assert_array_equal(restored.output.final_population, [[0], [1]])
    with pytest.raises(ValueError):
        restored.output.final_costs[0] = 9
    with pytest.raises(ValueError):
        restored.assignment_values[0] = 9


@pytest.mark.parametrize("value", [[0.9], [np.inf], [np.nan], [True], [1 + 1j], [2**63]])
def test_typed_assignment_rejects_values_before_conversion(value: object) -> None:
    """Malformed discrete proposals never silently become a different assignment."""
    with pytest.raises(ValueError, match="assignment_values"):
        AssignmentMetaheuristicResult(np.asarray(value))


def test_typed_assignment_snapshot_survives_caller_mutation() -> None:
    """Assignment values are an independent read-only snapshot."""
    original = np.array([0], dtype=np.int64)
    result = AssignmentMetaheuristicResult(original)
    original[0] = 1
    np.testing.assert_array_equal(result.assignment_values, [0])
    with pytest.raises(ValueError):
        result.assignment_values[0] = 1
