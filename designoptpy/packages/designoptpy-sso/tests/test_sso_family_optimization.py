# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test product-family optimization: assignment searches and verification of proposals."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Never

import numpy as np
import pytest
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.sso import AnalyticalRegion, PlanarCut, PlanarRegion, RegionDefinition
from designoptpy.sso.family import (
    AssignmentGeneticOptions,
    AssignmentGeneticOutput,
    AssignmentMetaheuristicResult,
    AssignmentResult,
    AssignmentScheme,
    CommonDesignOptions,
    CommonDesignResult,
    ExhaustiveFamilyResult,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    SearchDiagnostics,
    SearchOutcome,
    SubproblemResult,
    component_cumulative_score,
    component_product_family_constraints,
    find_common_design,
    genetic_assignment_metaheuristic,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
    optimize_component_product_family_metaheuristic_runs,
    scipy_bounded_optimizer,
)
from designoptpy.sso.regions import BoundingBoxRegion, RegionClassification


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
    """Return the signed interval score, positive outside the accepted interval."""

    return np.maximum(feasible_lower - designs[:, 0], designs[:, 0] - feasible_upper)


def analytical_interval_region(
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
    definition_samples: NDArray[np.float64],
) -> AnalyticalRegion:
    """Build one analytical interval; zero definition_samples rows omit the definition."""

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
    equality_constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> SubproblemResult:
    """Propose the start unchanged, or no design when the start violates the inequality."""

    del lower_bounds, upper_bounds
    if constraint is not None and np.any(constraint(initial_design) > 0.0):
        return SubproblemResult(None, np.inf, "infeasible")
    return SubproblemResult(initial_design.copy(), objective(initial_design), "midpoint")


class ThresholdRegion:
    """Accept x in [0, 0.5] and score the signed distance to 0.5 times a scale."""

    def __init__(self, scale: float) -> None:
        """Set the score scale independently of the physical membership boundary."""
        self.bounds = Box([0.0], [1.0])
        self.membership_box = self.bounds
        self.scale = scale

    def classify(self, samples: np.ndarray) -> RegionClassification:
        """Return membership of [0, 0.5] and the signed distance to 0.5 times the scale."""
        inside = (samples[:, 0] >= 0.0) & (samples[:, 0] <= 0.5)
        return RegionClassification(inside, (samples[:, 0] - 0.5) * self.scale)


def propose_point(
    objective: Callable[[np.ndarray], float],
    initial: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    equality_constraint: Callable[[FloatArray], FloatArray] | None,
) -> SubproblemResult:
    """Propose .9 in every coordinate without claiming constraint feasibility."""
    point = np.full(initial.shape, 0.9)
    return SubproblemResult(point, objective(point))


@dataclass(frozen=True)
class PhysicalInterval:
    """Reject x above .8 independently of the satisfying performance ranking score."""

    @property
    def bounds(self) -> Box:
        """Return the one-dimensional design domain [0, 1]."""
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box:
        """Return the domain, which contains the accepted interval [0, 0.8]."""
        return self.bounds

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return membership of [0, 0.8] and the satisfying performance score -1."""
        return RegionClassification(designs[:, 0] <= 0.8, np.full(len(designs), -1.0))


def _propose_invalid(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    equality_constraint: Callable[[FloatArray], FloatArray] | None,
    **options: object,
) -> SubproblemResult:
    """Propose x=.9 with a fabricated cost after checking its residuals are finite."""
    proposal = np.full_like(initial, 0.9)
    if constraint is not None:
        assert np.all(np.isfinite(constraint(proposal)))
    # The fabricated cost cannot qualify the proposal; the workflow checks the raw cost.
    return SubproblemResult(proposal, -100.0)


def _return_initial(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    equality_constraint: Callable[[FloatArray], FloatArray] | None,
    **options: object,
) -> SubproblemResult:
    """Propose the start unchanged with its evaluated cost."""
    return SubproblemResult(initial, objective(initial))


def test_scipy_bounded_optimizer_finds_a_bounded_quadratic_minimum() -> None:
    """The SciPy adapter finds the interior minimum x = 0.25 of a bounded quadratic."""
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
    """Sequential least squares programming (SLSQP) rejects unknown options, honors maxiter."""
    with pytest.raises(ValueError, match="unsupported"):
        scipy_bounded_optimizer(lambda x: x[0] ** 2, [0.5], [0], [1], None, options={"unknown": 3})
    result = scipy_bounded_optimizer(
        lambda x: x[0] ** 2, [0.5], [0], [1], None, options={"maxiter": 1}
    )
    assert result.output.nit <= 1


def test_direct_scipy_adapter_retains_failed_proposal_for_caller_qualification() -> None:
    """A solve that fails an impossible constraint keeps its proposal and diagnostics."""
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
    """Box and component workflows accept scoped SLSQP options and reach x = 0.25."""
    kwargs = dict(
        assignment_schemes=[AssignmentScheme((0,))],
        optimizer_options={"options": {"maxiter": 30, "ftol": 1e-10}, "jacobian": "3-point"},
    )

    def cost(x: np.ndarray, a: AssignmentScheme) -> float:
        """Return (x[0] - 0.25)**2, which is zero at x[0] = 0.25."""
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
def test_family_equalities_reach_the_solver_as_equalities(family: str) -> None:
    """Family equalities reach the solver as equalities; a per-group tuple return raises."""
    kwargs = dict(
        family_constraint_function=lambda x, a: (np.array([-1.0]), np.array([x[0] - 0.75])),
        optimizer_options={"options": {"maxiter": 50, "ftol": 1e-10}},
    )

    def solve(**settings: object) -> ExhaustiveFamilyResult:
        """Run the selected family workflow on the single-variant quadratic x**2."""
        if family == "box":
            return optimize_box_product_family_exhaustive(
                lambda x, a: float(x[0] ** 2),
                np.array([[[0]], [[1]]]),
                assignment_schemes_by_component=[[AssignmentScheme((0,))]],
                **settings,
            ).components[0]
        return optimize_component_product_family_exhaustive(
            lambda x, a: float(x[0] ** 2),
            [BoundingBoxRegion(Box([0], [1]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0], [1])],
            **settings,
        )

    # The midpoint start 0.5 violates x = 0.75, so only the solver proposal can pass.
    result = solve(**kwargs)
    assert result.best.optimization.design is not None
    np.testing.assert_allclose(result.best.optimization.design, [0.75], atol=1e-8)
    assert result.best.optimization.evidence.source == "candidate"
    with pytest.raises(TypeError, match="family_constraint_function"):
        solve(constraint_function=lambda x: (np.array([-1.0]), np.array([x[0] - 0.75])))


@pytest.mark.parametrize("kind", ["box", "component"])
def test_zero_evaluation_budget_returns_an_empty_partial_result(kind: str) -> None:
    """A zero evaluation budget returns an empty partial result and calls no optimizer."""

    def optimizer(*args: object, **kwargs: object) -> Never:
        """Fail when the workflow starts a continuous solve."""
        raise AssertionError("optimizer called despite a zero evaluation budget")

    def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
        """Return sum(design) plus the number of groups."""
        return float(np.sum(design) + assignment.number_of_groups)

    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost,
            np.stack((np.zeros((1, 4)), np.ones((1, 4)))),
            optimizer=optimizer,
            evaluation_budget=0,
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost,
            tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(4)),
            optimizer=optimizer,
            evaluation_budget=0,
        )
    assert result.candidates == ()
    assert not result.complete
    assert result.stop_reason == "evaluation-budget"


def test_box_exhaustive_selects_global_assignment_optimum() -> None:
    """Exhaustive box search selects the shared assignment, which pays one group penalty."""
    boxes = np.array([[[0.0, 0.0]], [[2.0, 2.0]]])

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Return the squared distance from one plus one penalty per group."""
        return float(np.sum((design - 1.0) ** 2) + assignment.number_of_groups)

    # The midpoint 1 of [0, 2] is the optimum of both subproblems, so the separate
    # assignment costs two and the shared assignment costs one.
    result = optimize_box_product_family_exhaustive(
        cost,
        boxes,
        optimizer=midpoint_optimizer,
    )
    assert result.components[0].best.assignment.groups == (0, 0)
    assert result.components[0].best.optimization.cost == pytest.approx(1.0, abs=1e-12)
    assert len(result.components[0].candidates) == 2
    assert result.components[0].stop_reason == "completed"


def test_box_optimizer_forwards_optimizer_and_constraint_options() -> None:
    """Box exhaustive optimization forwards the optimizer and constraint option mappings."""

    observed_tokens: set[int] = set()

    def optimizer(
        objective: Callable[[NDArray[np.float64]], float],
        initial: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        equality_constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        *,
        token: int,
    ) -> SubproblemResult:
        """Check the forwarded token and inequality, then propose the start with its cost."""
        del lower, upper
        assert constraint is not None
        assert equality_constraint is None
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
    """Box exhaustive optimization uses prepared assignment bounds as group domains."""

    def optimizer(
        objective: Callable[[NDArray[np.float64]], float],
        initial: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        equality_constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        *,
        sentinel: int,
    ) -> SubproblemResult:
        """Propose the start and report the sentinel and its inequality residuals."""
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
    """Prepared assignment bounds outside the variant intersection raise."""
    with pytest.raises(ValueError, match="intersections"):
        optimize_box_product_family_exhaustive(
            lambda x, assignment: float(x[0]),
            np.array([[[0.0]], [[1.0]]]),
            assignment_schemes_by_component=((AssignmentScheme((0,)),),),
            assignment_bounds_by_component=(((np.array([2.0]), np.array([3.0])),),),
        )


def test_component_exhaustive_rejects_infeasible_sharing() -> None:
    """Disjoint intervals cannot share a design, so the separate assignment wins at cost two."""
    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([2.0]), np.array([3.0])),
    )

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Charge one cost unit for each assignment group."""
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
    assert result.complete and result.stop_reason == "completed"


def test_component_exhaustive_accepts_precomputed_bounds_and_initial_designs() -> None:
    """Prepared component bounds and starts are used as given, without commonality discovery."""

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


def test_box_exhaustive_starts_at_a_validated_initial_design() -> None:
    """A supplied packed start replaces the midpoint, and a start outside its bounds raises."""
    starts: list[FloatArray] = []

    def recorder(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Record the start and propose it unchanged."""
        starts.append(initial.copy())
        return SubproblemResult(initial, objective(initial))

    settings = dict(
        optimizer=recorder,
        assignment_schemes_by_component=((AssignmentScheme((0,)),),),
    )
    result = optimize_box_product_family_exhaustive(
        lambda x, a: float(x[0]),
        np.array([[[0.0]], [[1.0]]]),
        initial_designs_by_component=(([0.25],),),
        **settings,
    ).components[0]
    np.testing.assert_allclose(starts, [[0.25]], atol=1e-12)
    np.testing.assert_allclose(result.best.optimization.design, [0.25], atol=1e-12)
    with pytest.raises(ValueError, match="initial designs"):
        optimize_box_product_family_exhaustive(
            lambda x, a: float(x[0]),
            np.array([[[0.0]], [[1.0]]]),
            initial_designs_by_component=(([1.5],),),
            **settings,
        )


def test_component_constraints_include_region_and_user_parts() -> None:
    """The constraint builder keeps region and user residuals for each row of designs."""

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
    """A budgeted exhaustive prefix returns feasible assignments and reports no completion."""

    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """Return the squared norm x @ x."""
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
    assert result.stop_reason == "evaluation-budget"
    assert {candidate.assignment.groups for candidate in result.candidates} == {
        (0, 0, 0),
        (0, 0, 1),
    }
    for candidate in result.candidates:
        assert np.all(candidate.optimization.design >= 0)
        assert np.all(candidate.optimization.design <= 1)


def _verified_proposal(kind: str, proposal: float, **settings: object) -> SubproblemResult:
    """Return the verified single-variant result when a solver proposes ``proposal``."""

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Propose the controlled design with an arbitrary reported cost."""
        return SubproblemResult(np.array([proposal]), 0.0)

    # -|x - 0.5| prefers the proposal to the midpoint start 0.5, so the returned design
    # shows whether the proposal passed the verification.
    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """Return -|x[0] - 0.5|, which prefers either interval end to the midpoint."""
        return -abs(float(x[0]) - 0.5)

    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost, np.array([[[0.0]], [[1.0]]]), optimizer=optimizer, **settings
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost,
            [AnalyticalRegion(Box([0.0], [1.0]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0.0], [1.0])],
            optimizer=optimizer,
            **settings,
        )
    return result.candidates[0].optimization


@pytest.mark.parametrize("kind", ["box", "component"])
def test_family_verification_uses_exact_bounds_and_one_feasibility_tolerance(kind: str) -> None:
    """Proposal bounds are exact, and residuals pass at the default tolerance but not at zero."""
    # A proposal 5e-11 below the lower bound is rejected, so the midpoint start remains.
    outside = _verified_proposal(kind, -5e-11)
    np.testing.assert_allclose(outside.design, [0.5], rtol=0, atol=1e-12)
    assert outside.evidence is not None
    assert outside.evidence.candidate is not None
    assert outside.evidence.candidate.rejection_reason == "bounds"
    # Residuals 5e-9 and 5e-7 pass at the default tolerance 1e-6. A zero tolerance rejects
    # both the start and the proposal, so no design is available.
    residuals = {
        "constraint_function": lambda x: np.array([5e-9]),
        "family_constraint_function": lambda x, a: (np.array([-1.0]), np.array([5e-7])),
    }
    for name, function in residuals.items():
        accepted = _verified_proposal(kind, 0.9, **{name: function})
        np.testing.assert_allclose(accepted.design, [0.9], rtol=0, atol=1e-12)
        strict = _verified_proposal(kind, 0.9, feasibility_tolerance=0.0, **{name: function})
        assert strict.design is None
        assert np.isposinf(strict.cost)


@pytest.mark.parametrize("kind", ["box", "component"])
def test_unavailable_proposal_keeps_infinite_cost_and_solver_output(kind: str) -> None:
    """An unavailable proposal keeps infinite cost and the solver's own output."""
    output = object()

    def unavailable(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Report no design together with solver diagnostics."""
        return SubproblemResult(None, 7.0, output)

    # The constraint rejects every design, so no feasible start can replace the proposal.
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
    """A proposal with the wrong width raises before a constraint receives it."""

    def wide(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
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
    """Failed membership rejects .9 although its positive score is below solver tolerance."""
    # Boolean membership is authoritative: a positive score of any scale is outside.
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
    """Physical rejection of .9 holds although its performance score is negative."""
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
    """A raw infinite objective or constraint rejects x=.9 and keeps the feasible start .5."""

    def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
        """Return -x, or +inf above 0.8 when the objective channel rejects."""
        return np.inf if rejection == "objective" and design[0] > 0.8 else -float(design[0])

    def constraint(design: FloatArray) -> FloatArray:
        """Return an inactive -inf residual and an optional +inf rejection above 0.8."""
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
    """A fabricated finite solver cost cannot hide a NaN true cost and replace the midpoint."""

    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """Return x @ x up to 0.8 and NaN above, so .9 has no finite cost."""
        return float(x @ x) if np.all(x <= 0.8) else np.nan

    def fabricated(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Propose .9 with a finite advertised cost whose true cost is NaN."""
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
@pytest.mark.parametrize("residual", [-1.5e-6, -0.5e-6, 0.5e-6, 1e-6, 1.5e-6])
def test_family_equality_tolerance_applies_once_to_the_absolute_residual(
    kind: str, residual: float
) -> None:
    """A family equality residual passes exactly when its magnitude is at most 1e-6."""
    result = _verified_proposal(
        kind, 0.9, family_constraint_function=lambda x, a: (np.array([-1.0]), np.array([residual]))
    )
    assert (result.design is not None) == (abs(residual) <= 1e-6)


@pytest.mark.parametrize("residual", [1e-6, 1.01e-6])
def test_inequality_tolerance_is_shared_by_cost_and_common_design_stages(residual: float) -> None:
    """Cost and common-design stages accept an inequality residual exactly up to 1e-6."""
    accepted = residual <= 1e-6
    for kind in ("box", "component"):
        result = _verified_proposal(kind, 0.9, constraint_function=lambda x: np.array([residual]))
        assert (result.design is not None) == accepted
    common = find_common_design(
        [AnalyticalRegion(Box([0.0], [1.0]))],
        CommonDesignOptions(
            known_designs=[[0.9]],
            check_score_optimization=False,
            constraint_function=lambda x: np.array([residual]),
        ),
    )
    assert common.feasible == accepted


@pytest.mark.parametrize("kind", ["box", "component"])
def test_equal_recomputed_cost_keeps_the_verified_start(kind: str) -> None:
    """An equal-cost proposal stays accepted but does not replace the verified start."""
    # -|x - 0.5| is zero at both the midpoint start and the proposal 0.5.
    result = _verified_proposal(kind, 0.5)
    assert result.evidence is not None
    assert result.evidence.source == "incumbent"
    assert result.evidence.candidate is not None
    assert result.evidence.candidate.accepted


def test_reported_infinite_cost_does_not_reject_a_valid_proposal() -> None:
    """The recomputed cost decides acceptance; an infinite reported cost is ignored."""

    def report_infinity(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Propose the feasible 0.1 with an infinite reported cost."""
        return SubproblemResult(np.array([0.1]), np.inf)

    result = optimize_box_product_family_exhaustive(
        lambda x, a: float(x[0]), np.array([[[0.0]], [[1.0]]]), optimizer=report_infinity
    ).components[0]
    np.testing.assert_allclose(result.best.optimization.design, [0.1], atol=1e-12)
    assert result.best.optimization.cost == pytest.approx(0.1)
    assert result.best.optimization.evidence.source == "candidate"


@pytest.mark.parametrize("trust", [False, True])
def test_finder_infeasible_pair_prunes_a_containing_group_only_when_trusted(trust: bool) -> None:
    """A finder infeasibility claim stops its own group; it prunes supersets only when trusted."""
    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3))
    searched: list[int] = []

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        """Claim every pair infeasible; witness every other group at 0.5."""
        searched.append(len(selected))
        if len(selected) == 2:
            return CommonDesignResult(
                False,
                None,
                np.inf,
                1,
                outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
                certificate="unchecked-claim",
            )
        return CommonDesignResult(True, np.array([0.5]), -1.0, 1)

    result = optimize_component_product_family_exhaustive(
        lambda design, assignment: 0.0,
        regions,
        optimizer=midpoint_optimizer,
        assignment_schemes=(AssignmentScheme((0, 0, 1)), AssignmentScheme((0, 0, 0))),
        common_design=finder,
        trust_finder_infeasibility=trust,
    )
    pair, triple = result.candidates
    assert pair.optimization.evidence is not None
    assert pair.optimization.evidence.reason == "finder-infeasible-group"
    stored = {entry.members: entry.result for entry in result.subset_results}
    assert stored[(0, 1)].outcome is SearchOutcome.FINDER_INFEASIBLE
    if trust:
        assert 3 not in searched
        assert triple.optimization.evidence is not None
        assert triple.optimization.evidence.reason == "finder-infeasible-group"
        assert stored[(0, 1, 2)].reason == "finder-infeasible-subset"
    else:
        assert 3 in searched
        np.testing.assert_allclose(triple.optimization.design, [0.5])


def test_witness_search_miss_still_reaches_the_cost_solver() -> None:
    """A witness search miss does not prune the exhaustive cost solve of that assignment."""
    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(2))
    solves = 0

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Check the prepared bounds and start, then propose the start."""
        nonlocal solves
        solves += 1
        np.testing.assert_allclose([lower, upper, initial], [[0.0], [1.0], [0.5]], atol=1e-12)
        return SubproblemResult(initial, objective(initial))

    # The cost solve starts at the midpoint 0.5 of [0, 1] and keeps it with cost 0.25.
    result = optimize_component_product_family_exhaustive(
        lambda design, assignment: float(np.sum(design**2)),
        regions,
        optimizer=optimizer,
        assignment_schemes=(AssignmentScheme((0, 0)),),
        common_design=lambda selected: CommonDesignResult(False, None, np.inf, 1),
    )
    assert solves == 1
    np.testing.assert_allclose(result.best.optimization.design, [0.5], atol=1e-12)
    assert result.best.optimization.cost == pytest.approx(0.25, abs=1e-12)


@pytest.mark.parametrize("kind", ["box", "component"])
def test_observation_reuse_keeps_family_results_with_fewer_constraint_calls(kind: str) -> None:
    """Observation reuse keeps every family result and needs fewer constraint calls."""

    def solve(reuse: bool) -> tuple[list[tuple[tuple[int, ...], float, FloatArray | None]], int]:
        """Run the selected route and count the constraint calls."""
        calls = 0

        def constraint(design: FloatArray) -> FloatArray:
            """Return the residual ``x0 + x1 - 1.5`` of one group block and count it."""
            nonlocal calls
            calls += 1
            return np.array([design[0] + design[1] - 1.5])

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Return a separable quadratic cost with a distinct target per coordinate."""
            del assignment
            return float(np.sum((design - 0.1 * np.arange(design.size)) ** 2))

        if kind == "box":
            boxes = np.array([[[0.0, 0.2], [0.0, 0.1]], [[1.0, 1.0], [0.9, 1.0]]])
            box_result = optimize_box_product_family_exhaustive(
                cost,
                boxes,
                component_indices=((0, 1),),
                constraint_function=constraint,
                reuse_observations=reuse,
            )
            candidates = box_result.components[0].candidates
        else:
            regions = [
                BoxRegion(np.array([0.0, 0.0]), np.array([1.0, 0.9])),
                BoxRegion(np.array([0.2, 0.1]), np.array([1.0, 1.0])),
            ]
            component_result = optimize_component_product_family_exhaustive(
                cost, regions, constraint_function=constraint, reuse_observations=reuse
            )
            candidates = component_result.candidates
        rows = [
            (entry.assignment.groups, entry.optimization.cost, entry.optimization.design)
            for entry in candidates
        ]
        return rows, calls

    # In the two-group assignment, each SLSQP finite-difference step changes one
    # coordinate, so it repeats the block of the other group.
    reused, reused_calls = solve(True)
    fresh, fresh_calls = solve(False)
    assert [row[:2] for row in reused] == [row[:2] for row in fresh]
    assert all(
        (first is None and second is None)
        or (first is not None and second is not None and np.array_equal(first, second))
        for (_, _, first), (_, _, second) in zip(reused, fresh, strict=True)
    )
    assert any(row[2] is not None for row in reused)
    assert reused_calls < fresh_calls


def test_start_and_proposal_checks_are_independent_only_without_observation_reuse() -> None:
    """Checks read the solver's observations with reuse and call the cost again without it."""

    def solve(reuse: bool) -> SubproblemResult:
        """Run a one-variant box family with a model that changes after the solve."""
        changed = False

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Return ``(x - 0.3) ** 2`` before the change and positive infinity after it."""
            del assignment
            return np.inf if changed else float((design[0] - 0.3) ** 2)

        def optimizer(
            objective: Callable[[FloatArray], float],
            initial: FloatArray,
            lower: FloatArray,
            upper: FloatArray,
            constraint: Callable[[FloatArray], FloatArray] | None,
            equality_constraint: Callable[[FloatArray], FloatArray] | None,
        ) -> SubproblemResult:
            """Evaluate the start and the proposal 0.3, then change the model."""
            nonlocal changed
            del lower, upper, constraint, equality_constraint
            objective(initial)
            proposal = np.array([0.3])
            value = objective(proposal)
            changed = True
            return SubproblemResult(proposal, value)

        result = optimize_box_product_family_exhaustive(
            cost, np.array([[[0.0]], [[1.0]]]), optimizer=optimizer, reuse_observations=reuse
        )
        return result.components[0].candidates[0].optimization

    # The cost becomes +inf after the solve. Reuse keeps the observed finite costs; fresh
    # checks call the changed model and reject both points.
    reused = solve(True)
    assert reused.evidence is not None and reused.evidence.source == "candidate"
    assert reused.cost == 0.0
    fresh = solve(False)
    assert fresh.design is None
    assert fresh.evidence is not None and fresh.evidence.candidate is not None
    assert fresh.evidence.candidate.rejection_reason == "invalid-cost"


def test_observation_reuse_keeps_residuals_of_a_callback_that_reuses_its_buffer() -> None:
    """Observation reuse keeps true residuals of a family constraint that reuses its buffer."""
    buffer = np.zeros(1)

    def family_constraint(
        design: FloatArray, assignment: AssignmentScheme
    ) -> tuple[FloatArray, FloatArray]:
        """Write the residual ``x - 0.1`` into the shared buffer and return the buffer."""
        del assignment
        buffer[0] = design[0] - 0.1
        return np.empty(0), buffer

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Evaluate the equality at the proposal 0.8, then at the start, and propose 0.8."""
        del lower, upper, constraint
        assert equality_constraint is not None
        proposal = np.array([0.8])
        equality_constraint(proposal)
        equality_constraint(initial)
        return SubproblemResult(proposal, objective(proposal))

    # Only the start 0.1 satisfies x - 0.1 = 0. The optimizer evaluates the start last, so
    # a stored buffer reference would give the proposal 0.8 a zero residual.
    result = optimize_box_product_family_exhaustive(
        lambda design, assignment: -float(design[0]),
        np.array([[[0.0]], [[1.0]]]),
        optimizer=optimizer,
        assignment_schemes_by_component=((AssignmentScheme((0,)),),),
        initial_designs_by_component=(([0.1],),),
        family_constraint_function=family_constraint,
    )
    optimization = result.components[0].candidates[0].optimization
    assert np.array_equal(optimization.design, [0.1])
    assert optimization.evidence is not None and optimization.evidence.candidate is not None
    assert optimization.evidence.candidate.rejection_reason == "nonlinear-equality"
    assert np.array_equal(optimization.evidence.candidate.equality, [0.8 - 0.1])


@pytest.mark.parametrize("kind", ["box", "component"])
def test_dropped_diagnostics_keep_every_exhaustive_design_and_cost(kind: str) -> None:
    """Dropping solver output and evidence keeps every candidate design and cost."""

    def run(keep: bool) -> tuple[FamilyOptimizationCandidate, ...]:
        """Run the selected route with both retention options set to ``keep``."""
        settings = {"keep_solver_output": keep, "keep_evidence": keep}
        cost = lambda design, assignment: float(np.sum((design - 0.5) ** 2))  # noqa: E731
        if kind == "box":
            boxes = np.array([[[0.0, 0.6]], [[0.4, 1.0]]])
            return (
                optimize_box_product_family_exhaustive(cost, boxes, **settings)
                .components[0]
                .candidates
            )
        regions = [
            BoxRegion(np.array([0.0]), np.array([0.4])),
            BoxRegion(np.array([0.6]), np.array([1.0])),
        ]
        return optimize_component_product_family_exhaustive(cost, regions, **settings).candidates

    # [0, 0.4] and [0.6, 1] are disjoint, so (0, 0) has no solve and (0, 1) has one.
    kept, dropped = run(True), run(False)
    assert [entry.assignment for entry in kept] == [entry.assignment for entry in dropped]
    for full, lean in zip(kept, dropped, strict=True):
        assert full.optimization.cost == lean.optimization.cost
        assert (full.optimization.design is None) == (lean.optimization.design is None)
        if full.optimization.design is not None:
            assert np.array_equal(full.optimization.design, lean.optimization.design)
            assert full.optimization.output is not None
        assert full.optimization.evidence is not None
        assert lean.optimization.output is None and lean.optimization.evidence is None


def test_search_miss_reuse_keeps_outcomes_and_searches_each_missed_group_once() -> None:
    """Search-miss reuse keeps outcomes and searches each missed group once per call."""
    regions = [BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3)]

    def solve(reuse: bool) -> tuple[ExhaustiveFamilyResult, int]:
        """Run the exhaustive route with a counting finder that always misses."""
        calls = 0

        def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
            """Return a search miss for every subset and count the call."""
            nonlocal calls
            calls += 1
            del selected
            return CommonDesignResult(False, None, np.inf, 1)

        result = optimize_component_product_family_exhaustive(
            lambda design, assignment: float(np.sum((design - 0.25) ** 2)),
            regions,
            common_design=finder,
            reuse_search_misses=reuse,
        )
        return result, calls

    reused, reused_calls = solve(True)
    fresh, fresh_calls = solve(False)
    # Three variants give five assignments with ten group queries over seven groups.
    assert (fresh_calls, reused_calls) == (10, 7)
    assert [entry.optimization.cost for entry in reused.candidates] == [
        entry.optimization.cost for entry in fresh.candidates
    ]
    assert reused.subset_results == fresh.subset_results == ()
    assert reused.diagnostics.common_design_evaluations == 7
    assert reused.diagnostics.cache_hits - fresh.diagnostics.cache_hits == 3


def test_certificate_core_prunes_the_other_supersets_of_an_empty_pair() -> None:
    """A proved certificate core prunes later supersets without changing any outcome."""
    # The half-planes x + y >= 1.2 and x + y <= 0.8 share no design. The group of all
    # three is queried first, and its certificate proves the core (0, 1).
    square = Box([0.0, 0.0], [1.0, 1.0])
    regions = [
        PlanarRegion(square, (PlanarCut([0.6, 0.6], [1.0, 1.0], [1.0, 1.0]),)),
        PlanarRegion(square, (PlanarCut([0.4, 0.4], [-1.0, -1.0], [1.0, 1.0]),)),
        BoundingBoxRegion(square),
    ]
    results = [
        optimize_component_product_family_exhaustive(
            lambda design, assignment: float(np.sum((design - 0.5) ** 2)),
            regions,
            optimizer=midpoint_optimizer,
            common_design=CommonDesignOptions(
                check_existing_samples=False,
                check_score_optimization=False,
                store_certificate_core=flag,
            ),
        )
        for flag in (False, True)
    ]
    default, core = results
    assert any(np.isfinite(entry.optimization.cost) for entry in default.candidates)
    assert [entry.optimization.cost for entry in core.candidates] == [
        entry.optimization.cost for entry in default.candidates
    ]
    stored = {entry.members: entry.result for entry in core.subset_results}
    assert stored[(0, 1)].certified_infeasible
    assert stored[(0, 1)].reason == "linear-program-certificate"
    assert (
        core.diagnostics.common_design_evaluations < default.diagnostics.common_design_evaluations
    )


def test_metaheuristic_is_injected_and_reuses_answers_within_one_call() -> None:
    """Equivalent assignments of one metaheuristic call share one solve and one answer."""
    regions = tuple(BoxRegion(np.array([0.0]), np.array([2.0])) for _ in range(3))
    solves = 0

    def counting_optimizer(*args: object, **kwargs: object) -> SubproblemResult:
        """Count the subproblem solves and delegate to midpoint_optimizer."""
        nonlocal solves
        solves += 1
        return midpoint_optimizer(*args, **kwargs)

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Return the group count plus the squared distance from one."""
        return float(assignment.number_of_groups + np.sum((design - 1.0) ** 2))

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        """Supply the shared one-dimensional witness x = 1 for the selected regions."""
        return CommonDesignResult(True, np.array([1.0]), -1.0, 1)

    def metaheuristic(
        objective: Callable[[NDArray[np.int64]], float],
        lower_bounds: NDArray[np.int64],
        upper_bounds: NDArray[np.int64],
    ) -> AssignmentMetaheuristicResult:
        """Evaluate the same reduced assignment twice, then return it with a trace marker."""
        np.testing.assert_array_equal(lower_bounds, [0, 0])
        np.testing.assert_array_equal(upper_bounds, [1, 2])
        candidate = np.array([0, 0], dtype=np.int64)
        assert objective(candidate) == pytest.approx(1.0, abs=1e-7)
        assert objective(candidate) == pytest.approx(1.0, abs=1e-7)
        return AssignmentMetaheuristicResult(candidate, "injected")

    result = optimize_component_product_family_metaheuristic(
        cost,
        regions,
        metaheuristic=metaheuristic,
        optimizer=counting_optimizer,
        common_design=finder,
    )
    # The metaheuristic evaluates (0, 0) twice and the final step solves it again; only
    # the first evaluation runs the solver.
    assert solves == 1
    assert result.candidate.assignment.groups == (0, 0, 0)
    assert result.metaheuristic_output == "injected"
    np.testing.assert_allclose(result.candidate.optimization.design, [1.0], atol=1e-12)
    assert result.candidate.optimization.cost == pytest.approx(1.0, abs=1e-7)
    for region in regions:
        assert region.classify(result.candidate.optimization.design[None, :]).is_inside[0]
    assert result.assignment_results == (
        AssignmentResult(AssignmentScheme((0, 0, 0)), 1.0, SearchOutcome.FEASIBLE),
    )


@pytest.mark.parametrize("share", [False, True])
def test_repeated_metaheuristic_runs_return_the_results_of_separate_calls(share: bool) -> None:
    """Repeated runs equal separate calls, and shared runs solve each assignment once."""
    # Every group that holds variants 0 and 2 is certified infeasible.
    regions = tuple(
        BoxRegion(np.array([lower]), np.array([upper]))
        for lower, upper in ((0.0, 1.0), (0.5, 2.0), (1.5, 3.0), (0.0, 3.0))
    )
    solves = 0

    def counting_optimizer(*args: object, **kwargs: object) -> SubproblemResult:
        """Count the cost solves and run the default SciPy optimizer."""
        nonlocal solves
        solves += 1
        return scipy_bounded_optimizer(*args, **kwargs)

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Return the group count plus the squared distance of each block from 1.2."""
        return float(assignment.number_of_groups + np.sum((design - 1.2) ** 2))

    options = AssignmentGeneticOptions(population_size=4, generations=3)
    seeds = (1, 2, 3)
    separate = []
    for seed in seeds:
        separate.append(
            optimize_component_product_family_metaheuristic(
                cost,
                regions,
                metaheuristic_options=options,
                optimizer=counting_optimizer,
                rng=seed,
            )
        )
    separate_solves, solves = solves, 0
    started: list[int] = []
    repeated = optimize_component_product_family_metaheuristic_runs(
        cost,
        regions,
        rngs=seeds,
        share_solved_assignments=share,
        metaheuristic_options=options,
        optimizer=counting_optimizer,
        run_started=started.append,
    )
    assert started == [0, 1, 2]
    assert len(repeated) == len(seeds)
    for alone, together in zip(separate, repeated, strict=True):
        assert together.candidate.assignment == alone.candidate.assignment
        assert together.candidate.optimization.cost == alone.candidate.optimization.cost
        np.testing.assert_array_equal(
            together.candidate.optimization.design, alone.candidate.optimization.design
        )
        assert isinstance(together.metaheuristic_output, AssignmentGeneticOutput)
        assert isinstance(alone.metaheuristic_output, AssignmentGeneticOutput)
        np.testing.assert_array_equal(
            together.metaheuristic_output.best_cost_history,
            alone.metaheuristic_output.best_cost_history,
        )
        assert together.assignment_results == alone.assignment_results
        elapsed = together.diagnostics.elapsed_seconds
        assert elapsed is not None and elapsed >= 0.0
    # The searches are deterministic, so a stored answer equals a new solve. Every run
    # starts with the all-unshared assignment, so sharing saves repeated solves.
    if not share:
        assert solves == separate_solves
        return
    solved = {
        answer.assignment
        for run in repeated
        for answer in run.assignment_results
        if np.isfinite(answer.cost)
    }
    assert solves == len(solved) < separate_solves
    assert sum(run.diagnostics.assignment_evaluations for run in repeated) < sum(
        run.diagnostics.assignment_evaluations for run in separate
    )


@pytest.mark.parametrize("share", [False, True])
def test_cancellation_before_a_later_run_leaves_that_run_without_a_design(share: bool) -> None:
    """A cancellation requested before the second run leaves that run without a design."""
    regions = tuple(BoundingBoxRegion(Box([0.0], [1.0])) for _ in range(2))
    cancelled = False

    def cancellation() -> bool:
        """Return whether the second run has started."""
        return cancelled

    def started(run: int) -> None:
        """Request cancellation when the second run starts."""
        nonlocal cancelled
        cancelled = cancelled or run == 1

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Return the squared norm of the packed design."""
        return float(np.sum(design**2))

    # Both regions are [0, 1], so the first run solves its assignments. The cancellation
    # then stops every witness search of the second run.
    runs = optimize_component_product_family_metaheuristic_runs(
        cost,
        regions,
        rngs=[1, 1],
        share_solved_assignments=share,
        metaheuristic_options=AssignmentGeneticOptions(population_size=4, generations=1),
        common_design=CommonDesignOptions(cancellation=cancellation),
        run_started=started,
    )
    first, second = (run.candidate.optimization for run in runs)
    assert first.design is not None and np.isfinite(first.cost)
    assert second.design is None
    assert second.cost == np.inf
    assert second.evidence is not None and second.evidence.reason == "search-miss-group"
    assert runs[1].assignment_results == ()


def _unused_metaheuristic(*args: object, **kwargs: object) -> AssignmentMetaheuristicResult:
    """Fail when called: the empty-run validation must not start an outer search."""
    raise AssertionError("the outer search must not start")


@pytest.mark.parametrize(
    ("metaheuristic", "metaheuristic_options", "error", "message"),
    [
        (None, {"population_size": 0}, ValueError, "population_size"),
        (_unused_metaheuristic, AssignmentGeneticOptions(), TypeError, "typed"),
    ],
)
def test_empty_run_sequence_validates_the_outer_search_options(
    metaheuristic: Callable[..., AssignmentMetaheuristicResult] | None,
    metaheuristic_options: AssignmentGeneticOptions | dict[str, int],
    error: type[Exception],
    message: str,
) -> None:
    """An empty run sequence rejects the outer-search options that one run rejects."""

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Fail when called: validation must not evaluate the family cost."""
        raise AssertionError("validation must not evaluate the cost")

    regions = (BoundingBoxRegion(Box([0.0], [1.0])),)
    with pytest.raises(error, match=message):
        optimize_component_product_family_metaheuristic_runs(
            cost,
            regions,
            rngs=[],
            metaheuristic=metaheuristic,
            metaheuristic_options=metaheuristic_options,
        )


def test_metaheuristic_returns_an_empty_family_result_without_model_calls() -> None:
    """A family without variants returns the empty-family result and calls no model."""
    calls: list[str] = []

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Record a cost call."""
        calls.append("cost")
        return 0.0

    def metaheuristic(*args: object, **kwargs: object) -> AssignmentMetaheuristicResult:
        """Record an outer-search call."""
        calls.append("metaheuristic")
        return AssignmentMetaheuristicResult(np.zeros(0, dtype=np.int64), None)

    def constraint(design: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record a constraint call."""
        calls.append("constraint")
        return np.zeros(1)

    def finder(regions: Sequence[object]) -> CommonDesignResult:
        """Record a finder call."""
        calls.append("finder")
        return CommonDesignResult(False, None, np.inf, 0)

    single = optimize_component_product_family_metaheuristic(
        cost, [], metaheuristic=metaheuristic, constraint_function=constraint, common_design=finder
    )
    assert single.final_status == "empty-family"
    assert single.candidate.assignment == AssignmentScheme(())
    optimization = single.candidate.optimization
    assert optimization.design is None and np.isposinf(optimization.cost)
    assert optimization.evidence is not None and optimization.evidence.reason == "empty-family"
    assert single.metaheuristic_output is None
    assert single.diagnostics == SearchDiagnostics()
    assert single.assignment_results == () and single.subset_results == ()
    started: list[int] = []
    runs = optimize_component_product_family_metaheuristic_runs(
        cost,
        [],
        rngs=[1, 2],
        metaheuristic=metaheuristic,
        constraint_function=constraint,
        common_design=finder,
        run_started=started.append,
    )
    assert [run.final_status for run in runs] == ["empty-family", "empty-family"]
    assert started == [0, 1]
    assert all(run.diagnostics.elapsed_seconds is not None for run in runs)
    assert calls == []
    with pytest.raises(ValueError, match="feasibility_tolerance"):
        optimize_component_product_family_metaheuristic(cost, [], feasibility_tolerance=-1.0)
    with pytest.raises(TypeError, match="share_solved_assignments"):
        optimize_component_product_family_metaheuristic_runs(
            cost,
            [],
            rngs=[1],
            share_solved_assignments=1,  # type: ignore[arg-type]
        )


def test_metaheuristic_final_status_names_the_selected_outcome() -> None:
    """The final status names the selected outcome: feasible, an infeasibility, or a miss."""

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Return the squared norm of the packed design."""
        return float(np.sum(design**2))

    def shared(
        objective: Callable[[NDArray[np.int64]], float], *args: object, **kwargs: object
    ) -> AssignmentMetaheuristicResult:
        """Evaluate and select the shared group of the two variants."""
        objective(np.array([0], dtype=np.int64))
        return AssignmentMetaheuristicResult(np.array([0], dtype=np.int64), "shared")

    domain = Box([0.0], [1.0])
    overlapping = [
        BoundingBoxRegion(domain, Box([0.0], [0.6])),
        BoundingBoxRegion(domain, Box([0.4], [1.0])),
    ]
    disjoint = [
        BoundingBoxRegion(domain, Box([0.0], [0.2])),
        BoundingBoxRegion(domain, Box([0.6], [1.0])),
    ]
    feasible = optimize_component_product_family_metaheuristic(cost, overlapping, rng=0)
    assert feasible.final_status == "feasible"
    assert feasible.candidate.optimization.design is not None
    # The disjoint bounds certify the shared group infeasible, and the memo stores it.
    certified = optimize_component_product_family_metaheuristic(
        cost, disjoint, metaheuristic=shared
    )
    assert certified.final_status == "certified-infeasible"
    assert certified.candidate.assignment == AssignmentScheme((0, 0))
    assert certified.candidate.optimization.design is None
    assert (
        AssignmentResult(AssignmentScheme((0, 0)), np.inf, SearchOutcome.CERTIFIED_INFEASIBLE)
        in certified.assignment_results
    )
    # A finder claim on the shared group is stored as an unchecked infeasibility.
    claimed = optimize_component_product_family_metaheuristic(
        cost,
        overlapping,
        metaheuristic=shared,
        common_design=lambda regions: CommonDesignResult(
            False, None, np.inf, 0, outcome=SearchOutcome.CERTIFIED_INFEASIBLE
        ),
    )
    assert claimed.final_status == "finder-infeasible"
    assert claimed.assignment_results == (
        AssignmentResult(AssignmentScheme((0, 0)), np.inf, SearchOutcome.FINDER_INFEASIBLE),
    )
    # A finder that always misses leaves search misses, which the memo does not store.
    missed = optimize_component_product_family_metaheuristic(
        cost,
        overlapping,
        metaheuristic=shared,
        common_design=lambda regions: CommonDesignResult(False, None, np.inf, 0),
    )
    assert missed.final_status == "search-miss"
    assert missed.candidate.optimization.design is None
    assert missed.assignment_results == ()


def test_metaheuristic_forwards_all_solver_options_and_reports_assignment_answers() -> None:
    """Outer, commonality, cost, and constraint option channels stay independent."""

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
        """Record the outer marker and evaluate the reduced assignment [0, 1]."""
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
        equality_constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        *,
        marker: int,
    ) -> SubproblemResult:
        """Choose the cheaper in-bounds witness from 0.75 and 2.5, and record its marker."""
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
        equality_constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        *,
        token: int,
    ) -> SubproblemResult:
        """Record the cost-solver token and propose the feasible start with its true cost."""
        del lower, upper
        observed["cost"].add(token)
        assert constraint is not None
        assert np.all(constraint(initial) <= 0.0)
        return SubproblemResult(initial, objective(initial), {"token": token})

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
    assert [answer.assignment.groups for answer in result.assignment_results] == [(0, 0, 1)]
    assert result.assignment_results[0].cost == pytest.approx(23.25, abs=1e-7)
    assert {answer.members for answer in result.subset_results} == {(0, 1), (2,)}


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
    route: Callable[..., ExhaustiveFamilyResult | MetaheuristicFamilyResult],
    family_owned: dict[str, object],
) -> None:
    """Common-design options that set family-owned constraints or score settings raise."""

    def optimizer(*args: object, **kwargs: object) -> Never:
        """Fail if conflicting family-owned settings reach continuous optimization."""
        raise AssertionError("optimizer called before the configuration check")

    with pytest.raises(ValueError, match="constraint_function"):
        route(
            lambda design, assignment: 0.0,
            [AnalyticalRegion(Box([0.0], [1.0]))],
            optimizer=optimizer,
            common_design=CommonDesignOptions(**family_owned),
        )


@pytest.mark.parametrize(
    "route",
    [optimize_component_product_family_exhaustive, optimize_component_product_family_metaheuristic],
)
def test_family_optimization_rejects_a_second_common_design_tolerance(
    route: Callable[..., ExhaustiveFamilyResult | MetaheuristicFamilyResult],
) -> None:
    """A common-design tolerance that conflicts with the family tolerance raises."""

    def optimizer(*args: object, **kwargs: object) -> Never:
        """Fail if conflicting feasibility tolerances reach continuous optimization."""
        raise AssertionError("optimizer called before the configuration check")

    with pytest.raises(ValueError, match="feasibility_tolerance"):
        route(
            lambda design, assignment: 0.0,
            [AnalyticalRegion(Box([0.0], [1.0]))],
            optimizer=optimizer,
            common_design=CommonDesignOptions(feasibility_tolerance=1e-3),
        )


def test_metaheuristic_component_proposal_preserves_verified_initial_witness() -> None:
    """The nested cost solver rejects .9 and keeps the verified .25 common-design witness."""
    region = ThresholdRegion(1e-12)

    def finder(regions: Sequence[ThresholdRegion]) -> CommonDesignResult:
        """Supply the feasible witness x = 0.25."""
        return CommonDesignResult(True, np.array([0.25]), -0.25e-12, 0)

    def outer(
        objective: Callable[[NDArray[np.int64]], float], lower: np.ndarray, upper: np.ndarray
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
    """The default genetic algorithm improves on its seeded rows and finds (0, 1, 1)."""

    regions = tuple(BoxRegion(np.array([0.0]), np.array([2.0])) for _ in range(3))
    target = np.array([0, 1, 1])

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        """Intersect the selected box bounds and return their midpoint as a shared witness."""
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
        """Return squared label differences from the target plus the distance from 1."""
        labels = np.asarray(assignment.groups)
        return float(np.sum((labels - target) ** 2) + np.sum((design - 1.0) ** 2))

    # (0, 1, 1) is the unique optimum with cost 0. The seeded rows [0, 0] and [1, 2] are
    # (0, 0, 0) with cost 2 and (0, 1, 2) with cost 1. With seed 13 the rest of the
    # initial population also misses the optimum, so the best cost must fall.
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
    """A fixed single-variant assignment is evaluated once, with no generations."""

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
    """The reported genetic evaluation count equals the observed objective calls."""
    observed = 0

    def objective(values: NDArray[np.int64]) -> float:
        """Count the objective calls and return the sum of squared labels."""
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


def test_reused_elite_costs_keep_the_genetic_search_and_save_elite_calls() -> None:
    """Elite-cost reuse keeps the genetic search unchanged and saves one call per elite."""

    def run(reuse: bool) -> tuple[AssignmentMetaheuristicResult, int]:
        """Run the seeded genetic search and count the objective calls."""
        calls = 0

        def objective(values: NDArray[np.int64]) -> float:
            """Return a separable integer cost and count the call."""
            nonlocal calls
            calls += 1
            return float(np.sum((values - np.array([1, 2, 0, 3])) ** 2))

        result = genetic_assignment_metaheuristic(
            objective,
            np.zeros(4, dtype=np.int64),
            np.full(4, 3, dtype=np.int64),
            options=AssignmentGeneticOptions(
                population_size=6, generations=10, elite_count=2, reuse_elite_costs=reuse
            ),
            rng=7,
        )
        return result, calls

    reused, reused_calls = run(True)
    fresh, fresh_calls = run(False)
    assert isinstance(reused.output, AssignmentGeneticOutput)
    assert isinstance(fresh.output, AssignmentGeneticOutput)
    assert np.array_equal(reused.assignment_values, fresh.assignment_values)
    assert np.array_equal(reused.output.best_cost_history, fresh.output.best_cost_history)
    assert np.array_equal(reused.output.final_population, fresh.output.final_population)
    assert np.array_equal(reused.output.final_costs, fresh.output.final_costs)
    assert (reused.output.evaluations, fresh.output.evaluations) == (reused_calls, fresh_calls)
    # The objective draws no random numbers, so both runs share one random stream. Ten
    # generations with two elites save twenty calls.
    assert fresh_calls - reused_calls == 20


@pytest.mark.parametrize("bounds", [[0.5], [True], [np.nan], [2**63]])
def test_genetic_bounds_reject_nonintegral_or_out_of_range_inputs(
    bounds: list[float | int | bool],
) -> None:
    """Genetic bounds reject fractions, Boolean values, NaN, and values outside int64."""
    with pytest.raises(ValueError, match="lower_bounds"):
        genetic_assignment_metaheuristic(
            lambda x: 0, bounds, [2], options=AssignmentGeneticOptions(generations=1)
        )


def test_genetic_search_handles_the_inclusive_int64_maximum() -> None:
    """Sampling the inclusive int64 maximum does not overflow."""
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
    """Pickled genetic records restore read-only snapshots, independent of caller arrays."""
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
def test_typed_assignment_rejects_values_before_conversion(
    value: list[float | int | bool | complex],
) -> None:
    """Malformed assignment values raise instead of converting to another assignment."""
    with pytest.raises(ValueError, match="assignment_values"):
        AssignmentMetaheuristicResult(np.asarray(value))


def test_typed_assignment_snapshot_survives_caller_mutation() -> None:
    """Typed assignment values are a read-only snapshot that ignores caller mutation."""
    original = np.array([0], dtype=np.int64)
    result = AssignmentMetaheuristicResult(original)
    original[0] = 1
    np.testing.assert_array_equal(result.assignment_values, [0])
    with pytest.raises(ValueError):
        result.assignment_values[0] = 1


# Rows of the two sharing assignments of two variants with one coordinate in [0, 1]: one shared
# design x >= 0.8, or two designs with x0 + x1 >= 1.2.
_ASSIGNMENT_ROWS = {
    AssignmentScheme((0, 0)): ([[-1.0]], [-0.8]),
    AssignmentScheme((0, 1)): ([[-1.0, -1.0]], [-1.2]),
}
_ROW_REGIONS = (BoundingBoxRegion(Box([0.0], [1.0])), BoundingBoxRegion(Box([0.0], [1.0])))


def _summed_cost(design: FloatArray, assignment: AssignmentScheme) -> float:
    """Return the sum of the packed design, the cost of the linear-row fixture."""
    return float(np.sum(design))


def _select_shared_group(
    objective: Callable[[NDArray[np.int64]], float], *args: object, **kwargs: object
) -> AssignmentMetaheuristicResult:
    """Evaluate and select the shared group of the two variants."""
    objective(np.array([0], dtype=np.int64))
    return AssignmentMetaheuristicResult(np.array([0], dtype=np.int64), "shared")


def _rows_by_search(search: str) -> dict[AssignmentScheme, SubproblemResult]:
    """Run one family cost search of the linear-row fixture and return its results.

    Parameters
    ----------
    search : str
        ``"box-exhaustive"``, ``"component-exhaustive"``, or ``"metaheuristic"``.
    """
    if search == "box-exhaustive":
        box = optimize_box_product_family_exhaustive(
            _summed_cost,
            np.array([[[0.0, 0.0]], [[1.0, 1.0]]]),
            linear_inequalities_by_component=[_ASSIGNMENT_ROWS],
        )
        return {item.assignment: item.optimization for item in box.components[0].candidates}
    if search == "component-exhaustive":
        component = optimize_component_product_family_exhaustive(
            _summed_cost, _ROW_REGIONS, linear_inequalities=_ASSIGNMENT_ROWS
        )
        return {item.assignment: item.optimization for item in component.candidates}
    selected = optimize_component_product_family_metaheuristic(
        _summed_cost,
        _ROW_REGIONS,
        metaheuristic=_select_shared_group,
        linear_inequalities=_ASSIGNMENT_ROWS,
    )
    return {selected.candidate.assignment: selected.candidate.optimization}


@pytest.mark.parametrize("search", ["box-exhaustive", "component-exhaustive", "metaheuristic"])
def test_family_cost_searches_apply_the_linear_rows_of_each_assignment(search: str) -> None:
    """Every family cost search applies the linear rows of each assignment."""
    # The cost is sum(design), so without rows every cost is zero. The row of (0, 0) asks
    # x >= 0.8, and the row of (0, 1) asks x0 + x1 >= 1.2.
    results = _rows_by_search(search)
    shared = results[AssignmentScheme((0, 0))]
    assert shared.design is not None
    np.testing.assert_allclose(shared.design, [0.8], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(shared.cost, 0.8, rtol=0.0, atol=1e-6)
    if search != "metaheuristic":
        separate = results[AssignmentScheme((0, 1))]
        assert separate.design is not None
        np.testing.assert_allclose(separate.cost, 1.2, rtol=0.0, atol=1e-6)
        assert np.sum(separate.design) >= 1.2 - 1e-6
    # The box search starts at the midpoint 0.5, which violates the rows by 0.3 and 0.2.
    # These are the box cases of the reference vector G349-family-linear-rows.json.
    if search == "box-exhaustive":
        for assignment, residual in (
            (AssignmentScheme((0, 0)), 0.3),
            (AssignmentScheme((0, 1)), 0.2),
        ):
            evidence = results[assignment].evidence
            assert evidence is not None
            assert evidence.incumbent.rejection_reason == "linear-inequality"
            assert evidence.incumbent.linear_inequality is not None
            np.testing.assert_allclose(evidence.incumbent.linear_inequality, [residual], atol=1e-12)


def test_family_linear_rows_are_checked_before_any_solve() -> None:
    """Malformed rows and common-design rows of a family search raise before any cost call."""
    # The packed design of (0, 1) has two columns, so a one-column row is malformed.
    malformed = {AssignmentScheme((0, 1)): ([[1.0]], [0.5])}
    with pytest.raises(ValueError, match="packed design variable"):
        optimize_box_product_family_exhaustive(
            _forbidden_family_cost,
            np.array([[[0.0, 0.0]], [[1.0, 1.0]]]),
            linear_inequalities_by_component=[malformed],
        )
    with pytest.raises(ValueError, match="packed design variable"):
        optimize_component_product_family_exhaustive(
            _forbidden_family_cost, _ROW_REGIONS, linear_inequalities=malformed
        )
    # Family searches take rows per assignment, so common-design rows are an input error.
    with pytest.raises(ValueError, match="linear rows"):
        optimize_component_product_family_exhaustive(
            _forbidden_family_cost,
            _ROW_REGIONS,
            common_design=CommonDesignOptions(linear_inequalities=([[1.0]], [0.5])),
        )


def _forbidden_family_cost(design: FloatArray, assignment: AssignmentScheme) -> Never:
    """Fail when a family cost runs after an input error should have stopped the search."""
    raise AssertionError("the family cost must not run")
