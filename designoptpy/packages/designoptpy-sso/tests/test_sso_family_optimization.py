# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test product-family optimization over assignment schemes.

Exhaustive optimization solves one bounded design problem for each assignment scheme. The
metaheuristic searches assignment schemes with a genetic algorithm. The family workflow verifies
the start and each solver proposal against raw costs, constraints, region membership, and bounds
before it returns a design.
"""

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
        """Return the box as the declared domain.

        No call-time inputs.

        No parameters.

        Returns
        -------
        Box
            Finite coordinate bounds of the controlled region.
        """
        return Box(self.lower_bounds, self.upper_bounds)

    @property
    def membership_box(self) -> Box:
        """Return the box; classify accepts no design outside it.

        No call-time inputs.

        No parameters.

        Returns
        -------
        Box
            Finite coordinate bounds of the controlled region.
        """
        return self.bounds

    def classify(self, designs: NDArray[np.float64]) -> RegionClassification:
        """Classify designs against the box, inclusively.

        Parameters
        ----------
        designs : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        RegionClassification
            One Boolean membership and one separate ranking score per queried design. The stated
            membership rule owns acceptance.
        """
        return RegionClassification(*self.bounds.classify(designs))


def interval_score(
    designs: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
) -> NDArray[np.float64]:
    """Return exact continuous interval membership scores.

    Parameters
    ----------
    designs : numpy.ndarray
        Finite real design matrix with one design per row.
    feasible_lower : float
        Finite lower endpoint of the accepted interval.
    feasible_upper : float
        Finite upper endpoint of the accepted interval, at least feasible_lower.

    Returns
    -------
    numpy.ndarray
        Real vector with one controlled score per deficit or design row, computed by the
        stated formula.
    """

    return np.maximum(feasible_lower - designs[:, 0], designs[:, 0] - feasible_upper)


def analytical_interval_region(
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
    definition_samples: NDArray[np.float64],
) -> AnalyticalRegion:
    """Build one analytical interval with optional retained inside evidence.

    Parameters
    ----------
    lower_bounds : numpy.ndarray
        Finite lower coordinate or integer-assignment bounds.
    upper_bounds : numpy.ndarray
        Finite upper coordinate or integer-assignment bounds.
    feasible_lower : float
        Finite lower endpoint of the accepted interval.
    feasible_upper : float
        Finite upper endpoint of the accepted interval, at least feasible_lower.
    definition_samples : numpy.ndarray
        Finite inside-evidence matrix; zero rows omit the region definition.

    Returns
    -------
    AnalyticalRegion
        Read-only analytical interval using the supplied continuous signed membership score
        and optional evidence.
    """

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
    """Return the supplied midpoint while exercising the caller-supplied input and result
    rules.

    Parameters
    ----------
    objective : callable
        Scalar objective callback for a real design vector or integer assignment vector.
    initial_design : numpy.ndarray
        Finite initial design vector inside the supplied coordinate bounds.
    lower_bounds : numpy.ndarray
        Finite lower coordinate or integer-assignment bounds. Unused by this callback.
    upper_bounds : numpy.ndarray
        Finite upper coordinate or integer-assignment bounds. Unused by this callback.
    constraint : callable
        Optional inequality callback; nonpositive residuals satisfy each constraint.
    equality_constraint : callable
        Optional equality callback; zero residuals satisfy each equality. Unused by this
        callback.

    Returns
    -------
    SubproblemResult
        Proposed design and cost, with any stated solver diagnostics; design=None and
        cost=inf denote an unavailable feasible result.

    Notes
    -----
    A solver proposal does not certify feasibility. The family workflow verifies the raw
    objective, constraints, bounds, and component membership before accepting a design.
    """

    del lower_bounds, upper_bounds
    if constraint is not None and np.any(constraint(initial_design) > 0.0):
        return SubproblemResult(None, np.inf, "infeasible")
    return SubproblemResult(initial_design.copy(), objective(initial_design), "midpoint")


class ThresholdRegion:
    """Accept x through .5 within unit bounds and retain a small engineering score."""

    def __init__(self, scale: float) -> None:
        """Set the score scale independently of the physical membership boundary.

        Parameters
        ----------
        scale : float
            Finite coordinate or objective scale used by the controlled numerical fixture.

        Returns
        -------
        None
            No return value.
        """
        self.bounds = Box([0.0], [1.0])
        self.membership_box = self.bounds
        self.scale = scale

    def classify(self, samples: np.ndarray) -> RegionClassification:
        """Return physical membership and the signed distance times its scale.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        RegionClassification
            One Boolean membership and one separate ranking score per queried design. The stated
            membership rule owns acceptance.
        """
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
    """Propose .9 in every coordinate without claiming constraint feasibility.

    Parameters
    ----------
    objective : callable
        Scalar objective callback for a real design vector or integer assignment vector.
    initial : numpy.ndarray
        Finite initial design vector supplied by the selected workflow.
    lower : numpy.ndarray
        Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
    upper : numpy.ndarray
        Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
    constraint : callable
        Optional inequality callback; nonpositive residuals satisfy each constraint. Unused
        by this callback.
    equality_constraint : callable
        Optional equality callback; zero residuals satisfy each equality. Unused by this
        callback.

    Returns
    -------
    SubproblemResult
        Proposed design and cost, with any stated solver diagnostics; design=None and
        cost=inf denote an unavailable feasible result.

    Notes
    -----
    A solver proposal does not certify feasibility. The family workflow verifies the raw
    objective, constraints, bounds, and component membership before accepting a design.
    """
    point = np.full(initial.shape, 0.9)
    return SubproblemResult(point, objective(point))


@dataclass(frozen=True)
class PhysicalInterval:
    """Reject x above .8 independently of the satisfying performance ranking score."""

    @property
    def bounds(self) -> Box:
        """Return the one-dimensional design domain.

        No call-time inputs.

        No parameters.

        Returns
        -------
        Box
            Finite coordinate bounds of the controlled region.
        """
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box:
        """Return the domain, which contains the accepted interval [0, 0.8].

        No call-time inputs.

        No parameters.

        Returns
        -------
        Box
            Finite coordinate bounds of the controlled region.
        """
        return self.bounds

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return authoritative physical membership and a satisfying performance score.

        Parameters
        ----------
        designs : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        RegionClassification
            One Boolean membership and one separate ranking score per queried design. The stated
            membership rule owns acceptance.
        """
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
    """Return x=.9 after checking that the solver receives finite inequality residuals.

    Parameters
    ----------
    objective : callable
        Scalar objective callback for a real design vector or integer assignment vector.
        Unused by this callback.
    initial : numpy.ndarray
        Finite initial design vector supplied by the selected workflow.
    lower : numpy.ndarray
        Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
    upper : numpy.ndarray
        Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
    constraint : callable
        Optional inequality callback; nonpositive residuals satisfy each constraint.
    equality_constraint : callable
        Optional equality callback; zero residuals satisfy each equality. Unused by this
        callback.
    **options : object
        Keyword options forwarded to the selected controlled collaborator. Unused by this
        callback.

    Returns
    -------
    SubproblemResult
        Proposed design and cost, with any stated solver diagnostics; design=None and
        cost=inf denote an unavailable feasible result.

    Notes
    -----
    The cost objective reaches the solver raw, so it can be positive infinity. The
    deliberately fabricated solver cost cannot qualify the proposal. The family workflow
    must check the raw objective, requirements, and region membership independently.

    A solver proposal does not certify feasibility. The family workflow verifies the raw
    objective, constraints, bounds, and component membership before accepting a design.
    """
    proposal = np.full_like(initial, 0.9)
    if constraint is not None:
        assert np.all(np.isfinite(constraint(proposal)))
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
    """Return a repeatable initial witness with its evaluated cost.

    Parameters
    ----------
    objective : callable
        Scalar objective callback for a real design vector or integer assignment vector.
    initial : numpy.ndarray
        Finite initial design vector supplied by the selected workflow.
    lower : numpy.ndarray
        Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
    upper : numpy.ndarray
        Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
    constraint : callable
        Optional inequality callback; nonpositive residuals satisfy each constraint. Unused
        by this callback.
    equality_constraint : callable
        Optional equality callback; zero residuals satisfy each equality. Unused by this
        callback.
    **options : object
        Keyword options forwarded to the selected controlled collaborator. Unused by this
        callback.

    Returns
    -------
    SubproblemResult
        Proposed design and cost, with any stated solver diagnostics; design=None and
        cost=inf denote an unavailable feasible result.

    Notes
    -----
    A solver proposal does not certify feasibility. The family workflow verifies the raw
    objective, constraints, bounds, and component membership before accepting a design.
    """
    return SubproblemResult(initial, objective(initial))


def test_scipy_bounded_optimizer_finds_a_bounded_quadratic_minimum() -> None:
    """The adapter minimizes a convex objective within supplied bounds.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the SciPy adapter from missing a simple bounded quadratic optimum.

    The objective (x - 0.25)**2 is convex and reaches zero at the interior point x = 0.25.
    """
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

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents unknown solver controls or ignored iteration caps.

    Sequential least squares programming (SLSQP) must stop after at most one solver
    iteration.
    """
    with pytest.raises(ValueError, match="unsupported"):
        scipy_bounded_optimizer(lambda x: x[0] ** 2, [0.5], [0], [1], None, options={"unknown": 3})
    result = scipy_bounded_optimizer(
        lambda x: x[0] ** 2, [0.5], [0], [1], None, options={"maxiter": 1}
    )
    assert result.output.nit <= 1


def test_direct_scipy_adapter_retains_failed_proposal_for_caller_qualification() -> None:
    """An impossible constraint retains a failed proposal and its solver diagnostics.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents failed solver proposals from losing their original diagnostics.
    """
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

    Parameters
    ----------
    family : str
        Box or component product-family workflow selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents default family solvers from ignoring scoped SLSQP options.

    Sequential least squares programming (SLSQP) receives the selected finite-difference
    Jacobian rule, accuracy target, and thirty-iteration cap.
    """
    kwargs = dict(
        assignment_schemes=[AssignmentScheme((0,))],
        optimizer_options={"options": {"maxiter": 30, "ftol": 1e-10}, "jacobian": "3-point"},
    )

    def cost(x: np.ndarray, a: AssignmentScheme) -> float:
        """Return a bounded quadratic with analytic optimum at one quarter.

        Parameters
        ----------
        x : numpy.ndarray
            Finite packed design vector supplied to the controlled objective.
        a : AssignmentScheme
            Assignment scheme that groups product variants into shared designs. Unused by this
            callback.

        Returns
        -------
        float
            Nonnegative cost (x[0] - 0.25)**2, with its minimum zero at x[0] = 0.25.
        """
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
    """Both family workflows solve min x**2 subject to the family equality x = 0.75.

    Parameters
    ----------
    family : str
        Box or component product-family workflow selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents family equality constraints from being treated as inequalities.

    The midpoint start 0.5 violates the equality, so only the solver proposal can pass. A
    per-group function that returns an ``(inequality, equality)`` tuple raises and names the
    complete-family channel.
    """
    kwargs = dict(
        family_constraint_function=lambda x, a: (np.array([-1.0]), np.array([x[0] - 0.75])),
        optimizer_options={"options": {"maxiter": 50, "ftol": 1e-10}},
    )

    def solve(**settings: object) -> ExhaustiveFamilyResult:
        """Run the requested family workflow on the single-variant quadratic.

        Parameters
        ----------
        **settings : object
            Option mapping supplied to the constructor or selected controlled workflow.

        Returns
        -------
        ExhaustiveFamilyResult
            Verified assignment candidates and completion evidence for the selected single-
            variant family workflow.
        """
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

    result = solve(**kwargs)
    assert result.best.optimization.design is not None
    np.testing.assert_allclose(result.best.optimization.design, [0.75], atol=1e-8)
    assert result.best.optimization.evidence.source == "candidate"
    with pytest.raises(TypeError, match="family_constraint_function"):
        solve(constraint_function=lambda x: (np.array([-1.0]), np.array([x[0] - 0.75])))


@pytest.mark.parametrize("kind", ["box", "component"])
def test_zero_evaluation_budget_returns_an_empty_partial_result(kind: str) -> None:
    """A zero budget processes no assignment and calls no optimizer, without a preflight.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents zero assignment budgets from starting continuous optimization.
    """

    def optimizer(*args: object, **kwargs: object) -> Never:
        """Fail when the workflow starts a continuous solve.

        Parameters
        ----------
        *args : object
            Positional arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.
        **kwargs : object
            Keyword arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("optimizer called despite a zero evaluation budget")

    def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
        """Return a finite analytic cost.

        Parameters
        ----------
        design : numpy.ndarray
            Finite packed vector containing one design block per assignment group.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs.

        Returns
        -------
        float
            Finite scalar sum(design) + assignment.number_of_groups.
        """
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
    """The shared design at one has zero quadratic cost and pays one group penalty.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents exhaustive box search from missing the cheaper shared assignment.

    The separate assignment pays two group penalties. The supplied midpoint solver reaches
    the analytic optimum for both bounded subproblems in this fixture. The full traversal
    reports ``stop_reason="completed"``.
    """
    boxes = np.array([[[0.0, 0.0]], [[2.0, 2.0]]])

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Add squared distance from design one to the number of assignment groups.

        Parameters
        ----------
        design : numpy.ndarray
            Finite packed vector containing one design block per assignment group.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs.

        Returns
        -------
        float
            Sum of squared coordinate distances from one, plus one penalty for each assignment
            group.
        """
        return float(np.sum((design - 1.0) ** 2) + assignment.number_of_groups)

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
    """Box exhaustive optimization expands both configured function option mappings.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents box solver and constraint option mappings from being dropped.
    """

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
        """Check the forwarded token and inequality, then return the supplied start and its true
        cost.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality.
        token : int
            Integer option marker forwarded to the controlled solver.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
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
    """Prepared box bounds supply the exhaustive solver's group-specific domains.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents prepared assignment bounds from being ignored during qualification.
    """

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
        """Return the start with its objective, sentinel, and evaluated inequality residuals.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.
        sentinel : int
            Integer option marker retained in the solver output.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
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
    """Prepared assignment bounds cannot override the source variant domain.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents prepared bounds from escaping source variant intersections.
    """
    with pytest.raises(ValueError, match="intersections"):
        optimize_box_product_family_exhaustive(
            lambda x, assignment: float(x[0]),
            np.array([[[0.0]], [[1.0]]]),
            assignment_schemes_by_component=((AssignmentScheme((0,)),),),
            assignment_bounds_by_component=(((np.array([2.0]), np.array([3.0])),),),
        )


def test_component_exhaustive_rejects_infeasible_sharing() -> None:
    """Disjoint intervals cannot share a design, so two separate groups cost two.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents disjoint component intervals from sharing an infeasible design.

    An empty common interval certifies that the shared assignment is infeasible. The full
    traversal reports ``stop_reason="completed"``.
    """
    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([2.0]), np.array([3.0])),
    )

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Charge one cost unit for each distinct assignment group.

        Parameters
        ----------
        design : numpy.ndarray
            Finite packed vector containing one design block per assignment group. Unused by
            this callback.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs.

        Returns
        -------
        float
            Number of distinct assignment groups converted to a floating-point cost.
        """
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
    """Prepared subproblem inputs bypass commonality discovery.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents prepared component starts and bounds from being rediscovered or ignored.
    """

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
    """A supplied packed start replaces the midpoint; a start outside its bounds raises.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents packed initial designs from being ignored or accepted outside bounds.
    """
    starts: list[FloatArray] = []

    def recorder(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Record the start and propose it unchanged.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint. Unused
            by this callback.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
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
    """The public constraint builder vectorizes each assignment block.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents component constraint assembly from losing region or user residuals.
    """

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
    """All solution space columns precede every user-constraint column.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents user constraints from preceding solution space coverage columns.
    """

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
    """A bounded prefix returns useful feasible assignments and incomplete status.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents budgeted exhaustive prefixes from claiming a completed search.
    """

    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """Return analytic squared design cost.

        Parameters
        ----------
        x : numpy.ndarray
            Finite packed design vector supplied to the controlled objective.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs. Unused by this
            callback.

        Returns
        -------
        float
            Nonnegative squared Euclidean norm x @ x of the packed design.
        """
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
    """Return the verified single-variant result when a solver proposes ``proposal``.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.
    proposal : float
        Finite one-dimensional coordinate returned by the controlled solver.
    **settings : object
        Option mapping supplied to the constructor or selected controlled workflow.

    Returns
    -------
    SubproblemResult
        Proposed design and cost, with any stated solver diagnostics; design=None and
        cost=inf denote an unavailable feasible result.

    Notes
    -----
    The cost ``-|x - 0.5|`` prefers the proposal to the midpoint start 0.5, so the returned
    design shows whether the proposal passed the verification.

    A solver proposal does not certify feasibility. The family workflow verifies the raw
    objective, constraints, bounds, and component membership before accepting a design.
    """

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Propose the controlled design with an arbitrary reported cost.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
            Unused by this callback.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint. Unused
            by this callback.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
        return SubproblemResult(np.array([proposal]), 0.0)

    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """Return the cost that prefers both interval ends to the midpoint.

        Parameters
        ----------
        x : numpy.ndarray
            Finite packed design vector supplied to the controlled objective.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs. Unused by this
            callback.

        Returns
        -------
        float
            Nonpositive cost -abs(x[0] - 0.5), which favors either interval endpoint over the
            midpoint.
        """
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
    """Bounds are exact; residuals of 5e-9 and 5e-7 pass at the default tolerance 1e-6.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents relaxed bounds or repeated tolerance from admitting proposals.

    A proposal 5e-11 below the lower bound is rejected, so the midpoint start remains. An
    inequality residual of 5e-9 and an equality residual of 5e-7 pass at the default
    tolerance, so the proposal 0.9 is returned. With ``feasibility_tolerance=0`` both
    residuals reject the start and the proposal, so no design is available.
    """
    outside = _verified_proposal(kind, -5e-11)
    np.testing.assert_allclose(outside.design, [0.5], rtol=0, atol=1e-12)
    assert outside.evidence is not None
    assert outside.evidence.candidate is not None
    assert outside.evidence.candidate.rejection_reason == "bounds"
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
    """A missing design remains unavailable with infinite cost and the solver's own output.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents unavailable proposals from receiving finite cost or losing solver output.

    The constraint rejects every design, so the feasible-incumbent fallback cannot apply.
    """
    output = object()

    def unavailable(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Report no design together with solver diagnostics.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
            Unused by this callback.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint. Unused
            by this callback.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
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
    """A proposal with the wrong width fails before a constraint receives it.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents malformed proposal widths from reaching user constraints.
    """

    def wide(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Propose a two-coordinate design for a one-coordinate problem.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
            Unused by this callback.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint. Unused
            by this callback.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
        return SubproblemResult(np.array([0.5, 0.5]), 1.0)

    def checked(point: FloatArray) -> FloatArray:
        """Fail if a design with the wrong width reaches the constraint.

        Parameters
        ----------
        point : numpy.ndarray
            Finite design vector supplied as a proposed redundancy witness.

        Returns
        -------
        numpy.ndarray
            One-element inequality vector [-1], which satisfies the controlled constraint.
        """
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
    """Reject .9 and retain .5 although the outside positive score is below solver tolerance.

    Parameters
    ----------
    scale : float
        Finite coordinate or objective scale used by the controlled numerical fixture.
    use_variant_score : bool
        Whether constraint construction requests variant scores alongside authoritative
        membership.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents small positive scores from overriding failed component membership.

    A positive distance scaled below solver tolerance still denotes an outside point. The
    Boolean membership result remains authoritative.
    """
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
    """Physical rejection prevents accepting .9 although its performance score is negative.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents negative performance ranks from overriding physical rejection.
    """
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
    """Both family workflows retain x=.5 when a solver proposes an explicitly rejected x=.9.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.
    rejection : str
        Raw rejection channel: objective or constraint.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents infinite raw objective or constraint rejection from losing the incumbent.
    """

    def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
        """Favor larger x except when the physical objective explicitly rejects it.

        Parameters
        ----------
        design : numpy.ndarray
            Finite packed vector containing one design block per assignment group.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs. Unused by this
            callback.

        Returns
        -------
        float
            Cost -design[0], except +inf above 0.8 when objective rejection is selected.
        """
        return np.inf if rejection == "objective" and design[0] > 0.8 else -float(design[0])

    def constraint(design: FloatArray) -> FloatArray:
        """Expose an inactive channel and an optional explicit physical rejection.

        Parameters
        ----------
        design : numpy.ndarray
            Finite packed vector containing one design block per assignment group.

        Returns
        -------
        numpy.ndarray
            Two inequality residuals: an inactive -inf column and a finite or +inf physical-
            rejection column.
        """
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
    """A proposal with a fabricated finite cost cannot replace the feasible midpoint.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents fabricated solver costs from hiding a nonfinite true objective.
    """

    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """The midpoint costs .25; the proposed .9 has no finite objective.

        Parameters
        ----------
        x : numpy.ndarray
            Finite packed design vector supplied to the controlled objective.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs. Unused by this
            callback.

        Returns
        -------
        float
            Squared Euclidean norm when every coordinate is at most 0.8, or NaN when any
            coordinate exceeds 0.8.
        """
        return float(x @ x) if np.all(x <= 0.8) else np.nan

    def fabricated(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Return a finite advertised cost with an invalid true cost.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
            Unused by this callback.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint. Unused
            by this callback.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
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
    """A family equality residual passes exactly when its magnitude is at most 1e-6.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.
    residual : float
        Finite constant constraint residual near the default feasibility tolerance 1e-6.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents family equality residuals from receiving tolerance more than once.
    """
    result = _verified_proposal(
        kind, 0.9, family_constraint_function=lambda x, a: (np.array([-1.0]), np.array([residual]))
    )
    assert (result.design is not None) == (abs(residual) <= 1e-6)


@pytest.mark.parametrize("residual", [1e-6, 1.01e-6])
def test_inequality_tolerance_is_shared_by_cost_and_common_design_stages(residual: float) -> None:
    """One inequality residual passes in every stage exactly when it is at most 1e-6.

    Parameters
    ----------
    residual : float
        Finite constant constraint residual near the default feasibility tolerance 1e-6.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents common-design and cost stages from using different inequality tolerances.
    """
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
    """The start is checked first; a proposal must strictly lower the recomputed cost.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents equal-cost proposals from replacing the verified starting design.

    The cost ``-|x - 0.5|`` is zero at the midpoint start and at the proposal 0.5. The start
    is therefore returned with source ``"incumbent"``, and the proposal stays accepted.
    """
    result = _verified_proposal(kind, 0.5)
    assert result.evidence is not None
    assert result.evidence.source == "incumbent"
    assert result.evidence.candidate is not None
    assert result.evidence.candidate.accepted


def test_reported_infinite_cost_does_not_reject_a_valid_proposal() -> None:
    """Only the recomputed cost is evidence; the solver's reported cost is ignored.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents advertised infinite cost from rejecting a valid recomputed proposal.
    """

    def report_infinity(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Propose the feasible 0.1 with an infinite reported cost.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
            Unused by this callback.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint. Unused
            by this callback.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
        return SubproblemResult(np.array([0.1]), np.inf)

    result = optimize_box_product_family_exhaustive(
        lambda x, a: float(x[0]), np.array([[[0.0]], [[1.0]]]), optimizer=report_infinity
    ).components[0]
    np.testing.assert_allclose(result.best.optimization.design, [0.1], atol=1e-12)
    assert result.best.optimization.cost == pytest.approx(0.1)
    assert result.best.optimization.evidence.source == "candidate"


def test_certified_pair_prunes_a_containing_group_within_one_call() -> None:
    """A certified-infeasible pair makes every containing group infeasible without a search.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents certified-infeasible pairs from being searched again in containing groups.

    The finder certifies the pair {0, 1} for assignment (0, 0, 1). For the next assignment
    (0, 0, 0), the call's memo proves the triple infeasible, so the finder never sees it.
    """
    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3))
    searched: list[int] = []

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        """Certify every pair infeasible; witness every other group at 0.5.

        Parameters
        ----------
        selected : Sequence[BoxRegion]
            Nonempty sequence of controlled box regions whose shared design is requested.

        Returns
        -------
        CommonDesignResult
            Controlled shared-design witness or explicit infeasibility evidence for the selected
            regions.
        """
        searched.append(len(selected))
        if len(selected) == 2:
            return CommonDesignResult(
                False,
                None,
                np.inf,
                1,
                outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
                certificate="test-proof",
            )
        return CommonDesignResult(True, np.array([0.5]), -1.0, 1)

    result = optimize_component_product_family_exhaustive(
        lambda design, assignment: 0.0,
        regions,
        optimizer=midpoint_optimizer,
        assignment_schemes=(AssignmentScheme((0, 0, 1)), AssignmentScheme((0, 0, 0))),
        common_design=finder,
    )
    assert 3 not in searched
    for candidate in result.candidates:
        assert candidate.optimization.design is None
        assert np.isposinf(candidate.optimization.cost)
        assert candidate.optimization.evidence is not None
        assert candidate.optimization.evidence.reason == "certified-infeasible-group"
    with pytest.raises(ValueError, match="feasible"):
        _ = result.best


def test_witness_search_miss_still_reaches_the_cost_solver() -> None:
    """A search miss proves nothing, so the exhaustive route solves the assignment anyway.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents inconclusive witness searches from pruning exhaustive cost solves.

    The finder misses the shared group. The cost solve starts at the midpoint 0.5 of the
    common bounds [0, 1] and returns the verified start with cost 0.25.
    """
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
        """Check the prepared inputs and propose the start.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint. Unused
            by this callback.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
        nonlocal solves
        solves += 1
        np.testing.assert_allclose([lower, upper, initial], [[0.0], [1.0], [0.5]], atol=1e-12)
        return SubproblemResult(initial, objective(initial))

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
    """Exact observation reuse returns the same verified designs with fewer constraint calls.

    Parameters
    ----------
    kind : str
        Workflow selected by pytest: the box or the component exhaustive route.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the default reuse of repeated group blocks from changing a family
    result, and prevents ``reuse_observations=False`` from skipping solver requests.

    Two variants of two coordinates give the assignments ``(0, 0)`` and ``(0, 1)``. In the
    two-group assignment, each finite-difference step of SLSQP changes one coordinate, so it
    repeats the block of the other group. The deterministic constraint then needs fewer calls
    with reuse, and every cost and design is bit-identical.
    """

    def solve(reuse: bool) -> tuple[list[tuple[tuple[int, ...], float, FloatArray | None]], int]:
        """Run the selected route and count the constraint calls.

        Parameters
        ----------
        reuse : bool
            Value of ``reuse_observations``.

        Returns
        -------
        tuple[list[tuple[tuple[int, ...], float, FloatArray | None]], int]
            Assignment labels, cost, and design of every candidate, and the call count.
        """
        calls = 0

        def constraint(design: FloatArray) -> FloatArray:
            """Return the linear residual ``x0 + x1 - 1.5`` of one group block and count it.

            Parameters
            ----------
            design : FloatArray
                Group block of two coordinates.

            Returns
            -------
            FloatArray
                One residual; nonpositive values are satisfied.
            """
            nonlocal calls
            calls += 1
            return np.array([design[0] + design[1] - 1.5])

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Return a separable quadratic cost with a distinct target per coordinate.

            Parameters
            ----------
            design : FloatArray
                Packed group design.
            assignment : AssignmentScheme
                Grouping of the design; unused by this cost.

            Returns
            -------
            float
                Squared distance to the targets ``0.1 * index``.
            """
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
    """With reuse the checks read the solver's observations; without it they call again.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ``reuse_observations=False`` from losing the independent checks of
    the start and the proposal, and prevents the default from calling the cost again.

    The cost model changes after the solver has evaluated the start and its proposal: every
    later call returns positive infinity. With reuse, the checks read the finite costs that
    the solver observed and accept the proposal. Without reuse, the checks call the changed
    model and reject both points with ``"invalid-cost"``.
    """

    def solve(reuse: bool) -> SubproblemResult:
        """Run a one-variant box family with a model that changes after the solve.

        Parameters
        ----------
        reuse : bool
            Value of ``reuse_observations``.

        Returns
        -------
        SubproblemResult
            Verified result of the only assignment.
        """
        changed = False

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Return ``(x - 0.3) ** 2`` before the change and positive infinity after it.

            Parameters
            ----------
            design : FloatArray
                Design of one coordinate.
            assignment : AssignmentScheme
                Grouping; unused.

            Returns
            -------
            float
                Cost of the current model.
            """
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
            """Evaluate the start and the proposal 0.3, then change the model.

            Parameters
            ----------
            objective : callable
                Raw family cost.
            initial : FloatArray
                Start design.
            lower, upper : FloatArray
                Bounds; unused.
            constraint, equality_constraint : callable or None
                Residual functions; unused.

            Returns
            -------
            SubproblemResult
                The proposal 0.3 with its observed cost.
            """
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

    reused = solve(True)
    assert reused.evidence is not None and reused.evidence.source == "candidate"
    assert reused.cost == 0.0
    fresh = solve(False)
    assert fresh.design is None
    assert fresh.evidence is not None and fresh.evidence.candidate is not None
    assert fresh.evidence.candidate.rejection_reason == "invalid-cost"


def test_observation_reuse_keeps_residuals_of_a_callback_that_reuses_its_buffer() -> None:
    """A family constraint that writes every result into one buffer keeps its true residuals.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the default observation reuse from storing a reference to a callback
    buffer. The next call then overwrote the stored equality residual of an earlier design, and
    the check accepted an infeasible proposal.

    The equality residual is ``x - 0.1``, so only the start ``0.1`` is feasible. The optimizer
    evaluates the proposal ``0.8`` first and the start second, so the buffer holds the start's
    residual zero when the checks run. The proposal has the lower cost but must stay rejected.
    """
    buffer = np.zeros(1)

    def family_constraint(
        design: FloatArray, assignment: AssignmentScheme
    ) -> tuple[FloatArray, FloatArray]:
        """Write the equality residual ``x - 0.1`` into the shared buffer and return it.

        Parameters
        ----------
        design : FloatArray
            Design of one coordinate.
        assignment : AssignmentScheme
            Grouping; unused.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            No inequality residuals, and the shared buffer as the equality residuals.
        """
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
        """Evaluate the equality at the proposal 0.8 and then at the start, and propose 0.8.

        Parameters
        ----------
        objective : callable
            Raw family cost.
        initial : FloatArray
            Start design.
        lower, upper : FloatArray
            Bounds; unused.
        constraint : callable or None
            Inequality residuals; unused.
        equality_constraint : callable or None
            Equality residuals of the family constraint.

        Returns
        -------
        SubproblemResult
            The proposal 0.8 with its cost.
        """
        del lower, upper, constraint
        assert equality_constraint is not None
        proposal = np.array([0.8])
        equality_constraint(proposal)
        equality_constraint(initial)
        return SubproblemResult(proposal, objective(proposal))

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
    """Without solver output and evidence, every candidate keeps its design and cost.

    Parameters
    ----------
    kind : str
        Workflow selected by pytest: the box or the component exhaustive route.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the retention options from changing a result, and prevents them from
    keeping the diagnostics that they drop.

    The variant intervals ``[0, 0.4]`` and ``[0.6, 1]`` do not intersect, so the assignment
    ``(0, 0)`` has no solve and the assignment ``(0, 1)`` has one.
    """

    def run(keep: bool) -> tuple[FamilyOptimizationCandidate, ...]:
        """Run the selected route with both retention options set to ``keep``.

        Parameters
        ----------
        keep : bool
            Value of ``keep_solver_output`` and ``keep_evidence``.

        Returns
        -------
        tuple[FamilyOptimizationCandidate, ...]
            Candidates in traversal order.
        """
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
    """With ``reuse_search_misses``, a missed group is searched once per call, not per query.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the opt-in miss reuse from changing exhaustive outcomes, from storing
    a miss as a conclusive answer, and from searching a missed group again.

    Three variants have five assignments with ten group queries over seven distinct groups.
    A finder that always misses is searched ten times without reuse and seven times with it.
    Every assignment still gets its cost solve from the midpoint, so the candidates agree.
    """
    regions = [BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3)]

    def solve(reuse: bool) -> tuple[ExhaustiveFamilyResult, int]:
        """Run the exhaustive route with a counting finder that always misses.

        Parameters
        ----------
        reuse : bool
            Value of ``reuse_search_misses``.

        Returns
        -------
        tuple[ExhaustiveFamilyResult, int]
            The result and the number of finder calls.
        """
        calls = 0

        def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
            """Return a search miss for every subset and count the call.

            Parameters
            ----------
            selected : Sequence[BoxRegion]
                Regions of the queried subset.

            Returns
            -------
            CommonDesignResult
                Search miss without a design.
            """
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
    assert (fresh_calls, reused_calls) == (10, 7)
    assert [entry.optimization.cost for entry in reused.candidates] == [
        entry.optimization.cost for entry in fresh.candidates
    ]
    assert reused.subset_results == fresh.subset_results == ()
    assert reused.diagnostics.common_design_evaluations == 7
    assert reused.diagnostics.cache_hits - fresh.diagnostics.cache_hits == 3


def test_certificate_core_prunes_the_other_supersets_of_an_empty_pair() -> None:
    """A proved certificate core prunes later supersets without changing any outcome.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ``store_certificate_core`` from storing an unproved core or from
    changing a family outcome.

    The half-planes ``x + y >= 1.2`` and ``x + y <= 0.8`` share the unit square as their box
    but no design; a third region is the unit square. The exhaustive route queries the group of
    all three first. Its certificate rests on the two half-planes, so the core ``(0, 1)`` is
    proved and stored, and the later query of that pair needs no search.
    """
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
            common_design=CommonDesignOptions(
                check_existing_samples=False, store_certificate_core=flag
            ),
        )
        for flag in (False, True)
    ]
    default, core = results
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
    """Equivalent proposals of one call share one subproblem solve and one recorded answer.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents repeated equivalent assignments from causing duplicate subproblem work.

    The injected metaheuristic evaluates the reduced labels (0, 0) twice, and the final step
    solves the selected assignment once more. Only the first evaluation runs the solver.
    """
    regions = tuple(BoxRegion(np.array([0.0]), np.array([2.0])) for _ in range(3))
    solves = 0

    def counting_optimizer(*args: object, **kwargs: object) -> SubproblemResult:
        """Count actual subproblem solves.

        Parameters
        ----------
        *args : object
            Inputs forwarded unchanged to midpoint_optimizer after incrementing the captured
            solve counter.
        **kwargs : object
            Inputs forwarded unchanged to midpoint_optimizer after incrementing the captured
            solve counter.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
        nonlocal solves
        solves += 1
        return midpoint_optimizer(*args, **kwargs)

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Add the group count to squared distance from design one.

        Parameters
        ----------
        design : numpy.ndarray
            Finite packed vector containing one design block per assignment group.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs.

        Returns
        -------
        float
            One penalty per assignment group plus the sum of squared coordinate distances from
            one.
        """
        return float(assignment.number_of_groups + np.sum((design - 1.0) ** 2))

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        """Supply the shared one-dimensional witness x = 1 for the selected regions.

        Parameters
        ----------
        selected : Sequence[BoxRegion]
            Nonempty sequence of controlled box regions whose shared design is requested. Unused
            by this callback.

        Returns
        -------
        CommonDesignResult
            Controlled shared-design witness or explicit infeasibility evidence for the selected
            regions.
        """
        return CommonDesignResult(True, np.array([1.0]), -1.0, 1)

    def metaheuristic(
        objective: Callable[[NDArray[np.int64]], float],
        lower_bounds: NDArray[np.int64],
        upper_bounds: NDArray[np.int64],
    ) -> AssignmentMetaheuristicResult:
        """Evaluate the same reduced assignment twice, then return it with a trace marker.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
        lower_bounds : numpy.ndarray
            Finite lower coordinate or integer-assignment bounds.
        upper_bounds : numpy.ndarray
            Finite upper coordinate or integer-assignment bounds.

        Returns
        -------
        AssignmentMetaheuristicResult
            Selected integer reduced assignment and any stated outer-solver diagnostics.

        Notes
        -----
        The two equal objective requests expose whether the family operation reuses a solved
        assignment.
        """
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
    """Repeated runs equal separate calls; with sharing, each assignment is solved once.

    Parameters
    ----------
    share : bool
        Value of ``share_solved_assignments``.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents repeated runs from changing a genetic decision, a cost, or the list of
    answers of a run, and prevents a shared run from solving an assignment again.

    The four interval regions [0, 1], [0.5, 2], [1.5, 3], and [0, 3] make every group that
    holds variants 0 and 2 certified infeasible. The cost search (SLSQP) and the witness search
    are deterministic, so a stored answer equals a new solve. Every genetic run starts with
    the all-shared and the all-unshared assignment, so the three runs request at least the
    all-unshared assignment three times. Without sharing, the runs solve as often as separate
    calls; with sharing, each finite-cost assignment is solved once.
    """
    regions = tuple(
        BoxRegion(np.array([lower]), np.array([upper]))
        for lower, upper in ((0.0, 1.0), (0.5, 2.0), (1.5, 3.0), (0.0, 3.0))
    )
    solves = 0

    def counting_optimizer(*args: object, **kwargs: object) -> SubproblemResult:
        """Count the cost solves and run the default SciPy optimizer.

        Parameters
        ----------
        *args : object
            Inputs forwarded unchanged to scipy_bounded_optimizer.
        **kwargs : object
            Inputs forwarded unchanged to scipy_bounded_optimizer.

        Returns
        -------
        SubproblemResult
            Proposal of scipy_bounded_optimizer; the family workflow verifies it.
        """
        nonlocal solves
        solves += 1
        return scipy_bounded_optimizer(*args, **kwargs)

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Add one complexity cost per group to the squared distance of each block from 1.2.

        Parameters
        ----------
        design : numpy.ndarray
            Finite packed vector containing one design block per assignment group.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs.

        Returns
        -------
        float
            Group count plus the sum of squared coordinate distances from 1.2.
        """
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
    """A cancellation requested before the second run leaves that run unresolved.

    Parameters
    ----------
    share : bool
        Value of ``share_solved_assignments``.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a run that shares solved assignments from returning the stored design
    of an earlier run after a cancellation request, where an independent run returns a
    cancelled search miss.

    The two regions are the same unit interval, so the first run solves its assignments. The
    ``run_started`` callback requests cancellation before the second run starts. Every witness
    search of the second run then stops, so its selected assignment has no design.
    """
    regions = tuple(BoundingBoxRegion(Box([0.0], [1.0])) for _ in range(2))
    cancelled = False

    def cancellation() -> bool:
        """Return whether the second run has started.

        Returns
        -------
        bool
            The cancellation request of the witness searches.
        """
        return cancelled

    def started(run: int) -> None:
        """Request cancellation when the second run starts.

        Parameters
        ----------
        run : int
            Zero-based index of the run that starts.

        Returns
        -------
        None
            No return value.
        """
        nonlocal cancelled
        cancelled = cancelled or run == 1

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Return the squared norm of the packed design.

        Parameters
        ----------
        design : numpy.ndarray
            Finite packed vector with one design block per assignment group.
        assignment : AssignmentScheme
            Assignment of the design; the cost does not read it.

        Returns
        -------
        float
            Sum of the squared design entries.
        """
        return float(np.sum(design**2))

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
    """Fail when called: the empty-run validation must not start an outer search.

    Parameters
    ----------
    *args : object
        Objective and label bounds of the outer search.
    **kwargs : object
        Keyword options of the outer search.

    Returns
    -------
    AssignmentMetaheuristicResult
        Never returns.

    Raises
    ------
    AssertionError
        Always.
    """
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
    """An empty run sequence rejects the outer-search options that one run rejects.

    Parameters
    ----------
    metaheuristic : Callable[..., AssignmentMetaheuristicResult] | None
        Outer search, or ``None`` for the built-in genetic algorithm.
    metaheuristic_options : AssignmentGeneticOptions | dict[str, int]
        Invalid options for ``metaheuristic``.
    error : type[Exception]
        Error that a run with these options raises.
    message : str
        Text that the error message contains.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ``rngs=[]`` from returning an empty tuple for a population size
    below two, or for typed genetic options with a supplied metaheuristic, which a run rejects.
    The cost function fails when called, so the validation calls no numerical callback.
    """

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Fail when called: validation must not evaluate the family cost.

        Parameters
        ----------
        design : numpy.ndarray
            Packed design.
        assignment : AssignmentScheme
            Assignment of the design.

        Returns
        -------
        float
            Never returns.

        Raises
        ------
        AssertionError
            Always.
        """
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
    """A family without product variants returns the empty-family result and calls no model.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    With no variant, no assignment exists to search. Both metaheuristic functions check the
    inputs that need no region, then return the empty assignment without a design and with
    zero counters. The cost, the metaheuristic, the constraint, and the finder record each call,
    and the record must stay empty. The runs function still reports each run start, and it
    measures each run time. An invalid tolerance or flag still raises.

    Regression: An empty family raises, runs a callback, or skips its input checks.
    """
    calls: list[str] = []

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Record a cost call.

        Parameters
        ----------
        design : numpy.ndarray
            Packed design.
        assignment : AssignmentScheme
            Assignment of the design.

        Returns
        -------
        float
            Zero.
        """
        calls.append("cost")
        return 0.0

    def metaheuristic(*args: object, **kwargs: object) -> AssignmentMetaheuristicResult:
        """Record an outer-search call.

        Parameters
        ----------
        *args : object
            Objective and label bounds.
        **kwargs : object
            Keyword options.

        Returns
        -------
        AssignmentMetaheuristicResult
            An empty label vector.
        """
        calls.append("metaheuristic")
        return AssignmentMetaheuristicResult(np.zeros(0, dtype=np.int64), None)

    def constraint(design: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record a constraint call.

        Parameters
        ----------
        design : numpy.ndarray
            Group design.

        Returns
        -------
        numpy.ndarray
            One satisfied residual.
        """
        calls.append("constraint")
        return np.zeros(1)

    def finder(regions: Sequence[object]) -> CommonDesignResult:
        """Record a finder call.

        Parameters
        ----------
        regions : Sequence[object]
            Regions of a subset.

        Returns
        -------
        CommonDesignResult
            A search miss.
        """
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
    """The final status describes the selected assignment: feasible, certified, or a miss.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The intervals ``[0, 0.6]`` and ``[0.4, 1]`` overlap, so every assignment has a verified
    design and the status is ``"feasible"``. The intervals ``[0, 0.2]`` and ``[0.6, 1]`` are
    disjoint: an outer search that selects the shared group (reduced label ``[0]``) selects an
    assignment whose group the bounds certify infeasible, and the memo stores it without a design.
    A finder that never finds a witness leaves the selected groups as search misses, which the
    memo does not store, so that status is ``"search-miss"``.

    Regression: The status claims a design that the selection lacks, or reports a search miss as
    a certified infeasibility.
    """

    def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
        """Return the squared norm of the packed design.

        Parameters
        ----------
        design : numpy.ndarray
            Packed design.
        assignment : AssignmentScheme
            Assignment of the design.

        Returns
        -------
        float
            Squared Euclidean norm.
        """
        return float(np.sum(design**2))

    def shared(
        objective: Callable[[NDArray[np.int64]], float], *args: object, **kwargs: object
    ) -> AssignmentMetaheuristicResult:
        """Evaluate and select the shared group of the two variants.

        Parameters
        ----------
        objective : Callable[[numpy.ndarray], float]
            Assignment objective of the family search.
        *args : object
            Label bounds.
        **kwargs : object
            Keyword options.

        Returns
        -------
        AssignmentMetaheuristicResult
            The reduced label ``[0]``.
        """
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
    """Outer, commonality, cost, and constraint options remain independent.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents nested solver option channels from overwriting one another.
    """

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
        """Record the outer marker and evaluate the reduced assignment [0, 1].

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds.
        marker : int
            Factory identity or option marker retained by the controlled collaborator.

        Returns
        -------
        AssignmentMetaheuristicResult
            Selected integer reduced assignment and any stated outer-solver diagnostics.
        """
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
        """Choose the cheaper in-bounds witness from 0.75 and 2.5, and record its marker.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.
        marker : int
            Factory identity or option marker retained by the controlled collaborator.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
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
        """Record the cost-solver token and return the feasible start with its true cost.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        constraint : callable
            Optional inequality callback; nonpositive residuals satisfy each constraint.
        equality_constraint : callable
            Optional equality callback; zero residuals satisfy each equality. Unused by this
            callback.
        token : int
            Integer option marker forwarded to the controlled solver.

        Returns
        -------
        SubproblemResult
            Proposed design and cost, with any stated solver diagnostics; design=None and
            cost=inf denote an unavailable feasible result.

        Notes
        -----
        A solver proposal does not certify feasibility. The family workflow verifies the raw
        objective, constraints, bounds, and component membership before accepting a design.
        """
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
    """Constraints and the score transform are set once, on the family operation.

    Parameters
    ----------
    route : callable
        Public workflow callable or route selected by pytest for the same behavior.
    family_owned : dict
        Common-design settings that conflict with the family-owned constraint channel.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents common-design options from duplicating family-owned constraints.
    """

    def optimizer(*args: object, **kwargs: object) -> Never:
        """Fail if conflicting family-owned settings reach continuous optimization.

        Parameters
        ----------
        *args : object
            Positional arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.
        **kwargs : object
            Keyword arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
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
    """A witness-search tolerance of 1e-3 conflicts with the family default 1e-6 and raises.

    Parameters
    ----------
    route : callable
        Public workflow callable or route selected by pytest for the same behavior.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents conflicting feasibility tolerances within one family run.

    One family run decides feasibility with one tolerance, so the conflict raises before any
    search instead of a silent replacement.
    """

    def optimizer(*args: object, **kwargs: object) -> Never:
        """Fail if conflicting feasibility tolerances reach continuous optimization.

        Parameters
        ----------
        *args : object
            Positional arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.
        **kwargs : object
            Keyword arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("optimizer called before the configuration check")

    with pytest.raises(ValueError, match="feasibility_tolerance"):
        route(
            lambda design, assignment: 0.0,
            [AnalyticalRegion(Box([0.0], [1.0]))],
            optimizer=optimizer,
            common_design=CommonDesignOptions(feasibility_tolerance=1e-3),
        )


def test_metaheuristic_component_proposal_preserves_verified_initial_witness() -> None:
    """The nested family solver rejects .9 and retains the feasible .25 common-design witness.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents nested cost proposals from replacing a verified feasible witness.
    """
    region = ThresholdRegion(1e-12)

    def finder(regions: Sequence[ThresholdRegion]) -> CommonDesignResult:
        """Supply the manually feasible quarter-interval witness.

        Parameters
        ----------
        regions : Sequence[ThresholdRegion]
            Candidate-region sequence in the order specified by the component layout. Unused by
            this callback.

        Returns
        -------
        CommonDesignResult
            Controlled shared-design witness or explicit infeasibility evidence for the selected
            regions.
        """
        return CommonDesignResult(True, np.array([0.25]), -0.25e-12, 0)

    def outer(
        objective: Callable[[NDArray[np.int64]], float], lower: np.ndarray, upper: np.ndarray
    ) -> AssignmentMetaheuristicResult:
        """Select the sole single-variant assignment and evaluate its cost.

        Parameters
        ----------
        objective : callable
            Scalar objective callback for a real design vector or integer assignment vector.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.

        Returns
        -------
        AssignmentMetaheuristicResult
            Selected integer reduced assignment and any stated outer-solver diagnostics.
        """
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

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the default genetic search from merely returning its seeded assignments.

    The cost counts squared label differences from the target assignment (0, 1, 1), so that
    assignment is the unique optimum with cost 0. The algorithm seeds its population with
    the reduced-label bounds [0, 0] and [1, 2]. These are (0, 0, 0) with cost 2 and (0, 1, 2)
    with cost 1. With this seed the rest of the initial population also misses the optimum,
    so the best cost must fall through the generations. A method that only kept its seeded
    rows fails.
    """

    regions = tuple(BoxRegion(np.array([0.0]), np.array([2.0])) for _ in range(3))
    target = np.array([0, 1, 1])

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        """Intersect the selected box bounds and return their midpoint as a shared witness.

        Parameters
        ----------
        selected : Sequence[BoxRegion]
            Nonempty sequence of controlled box regions whose shared design is requested.

        Returns
        -------
        CommonDesignResult
            Controlled shared-design witness or explicit infeasibility evidence for the selected
            regions.
        """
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
        """Return squared label differences from the target plus the design distance from 1.

        Parameters
        ----------
        design : numpy.ndarray
            Finite packed vector containing one design block per assignment group.
        assignment : AssignmentScheme
            Assignment scheme that groups product variants into shared designs.

        Returns
        -------
        float
            Squared distance of assignment labels from the captured target plus squared distance
            of design coordinates from one.
        """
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
    """The empty reduced assignment is evaluated exactly once.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents fixed single-variant assignments from causing unnecessary generations.
    """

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
    """The public evaluation count equals work performed by the caller-supplied objective.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents genetic evaluation totals from differing from observed objective work.
    """
    observed = 0

    def objective(values: NDArray[np.int64]) -> float:
        """Count completed scalar objective requests without replaying genetic draws.

        Parameters
        ----------
        values : numpy.ndarray
            Integer reduced-assignment vector supplied to the counted genetic objective.

        Returns
        -------
        float
            Nonnegative sum of squared integer assignment values. The captured counter increases
            once for this request.
        """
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
    """An elite keeps its cost: the search is unchanged, with one call less per elite.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the default elite-cost reuse from changing the genetic search, and
    prevents ``evaluations`` from counting calls that did not run.

    The objective is deterministic and draws no random numbers, so both runs see the same
    costs and the same random stream. Ten generations with two elites save twenty calls.
    """

    def run(reuse: bool) -> tuple[AssignmentMetaheuristicResult, int]:
        """Run the seeded genetic search and count the objective calls.

        Parameters
        ----------
        reuse : bool
            Value of ``reuse_elite_costs``.

        Returns
        -------
        tuple[AssignmentMetaheuristicResult, int]
            The result and the number of objective calls.
        """
        calls = 0

        def objective(values: NDArray[np.int64]) -> float:
            """Return a separable integer cost and count the call.

            Parameters
            ----------
            values : ndarray of int64
                Chromosome of four genes in ``[0, 3]``.

            Returns
            -------
            float
                Squared distance to ``(1, 2, 0, 3)``.
            """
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
    assert fresh_calls - reused_calls == 20


@pytest.mark.parametrize("bounds", [[0.5], [True], [np.nan], [2**63]])
def test_genetic_bounds_reject_nonintegral_or_out_of_range_inputs(
    bounds: list[float | int | bool],
) -> None:
    """Integer bounds are validated without truncation or Boolean coercion.

    Parameters
    ----------
    bounds : list
        Invalid lower-bound list containing a fraction, Boolean, NaN, or integer outside
        int64.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents genetic bounds from truncating nonintegers or coercing Boolean values.
    """
    with pytest.raises(ValueError, match="lower_bounds"):
        genetic_assignment_metaheuristic(
            lambda x: 0, bounds, [2], options=AssignmentGeneticOptions(generations=1)
        )


def test_genetic_search_handles_the_inclusive_int64_maximum() -> None:
    """Sampling an upper int64 endpoint does not overflow an upper-plus-one bound.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents inclusive int64 endpoint sampling from overflowing its upper bound.
    """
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
    """Trace and assignment values own their evidence before and after restoration.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents restored genetic records from exposing caller-mutated arrays.
    """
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
    """Malformed discrete proposals never silently become a different assignment.

    Parameters
    ----------
    value : list
        Invalid assignment list containing a fraction, nonfinite value, Boolean, complex
        value, or out-of-range integer.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents malformed assignment values from being silently converted.
    """
    with pytest.raises(ValueError, match="assignment_values"):
        AssignmentMetaheuristicResult(np.asarray(value))


def test_typed_assignment_snapshot_survives_caller_mutation() -> None:
    """Assignment values are an independent read-only snapshot.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents caller mutation from changing typed assignment snapshots.
    """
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
    """Return the sum of the packed design, the cost of the linear-row fixture.

    Parameters
    ----------
    design : FloatArray
        Packed family design.
    assignment : AssignmentScheme
        Assignment of the design; unused.

    Returns
    -------
    float
        ``sum(design)``.
    """
    return float(np.sum(design))


def _select_shared_group(
    objective: Callable[[NDArray[np.int64]], float], *args: object, **kwargs: object
) -> AssignmentMetaheuristicResult:
    """Evaluate and select the shared group of the two variants.

    Parameters
    ----------
    objective : Callable[[numpy.ndarray], float]
        Assignment objective of the family search.
    *args : object
        Label bounds.
    **kwargs : object
        Keyword options.

    Returns
    -------
    AssignmentMetaheuristicResult
        The reduced label ``[0]``, the assignment ``(0, 0)``.
    """
    objective(np.array([0], dtype=np.int64))
    return AssignmentMetaheuristicResult(np.array([0], dtype=np.int64), "shared")


def _rows_by_search(search: str) -> dict[AssignmentScheme, SubproblemResult]:
    """Run one family cost search of the linear-row fixture and return its results.

    Parameters
    ----------
    search : str
        ``"box-exhaustive"``, ``"component-exhaustive"``, or ``"metaheuristic"``.

    Returns
    -------
    dict[AssignmentScheme, SubproblemResult]
        The verified subproblem result of each assignment that the search returned.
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
    """Every family cost search applies the linear rows of each assignment.

    Parameters
    ----------
    search : str
        The cost search: the box exhaustive search, the component exhaustive search, or the
        component metaheuristic with a stub that selects the shared assignment ``(0, 0)``.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The cost is the sum of the packed design. Without rows every cost is zero. The row of
    ``(0, 0)`` asks ``x >= 0.8``, so its optimum is ``0.8``. The row of ``(0, 1)`` asks
    ``x0 + x1 >= 1.2``, so every optimum lies on that line with cost ``1.2``. The box search
    starts at the box midpoint, so its start violates the rows by ``0.3`` and ``0.2``, and the
    check reports these residuals. These are the box cases of the reference vector
    ``G349-family-linear-rows.json``.

    Regression: a cost search ignores the rows, applies the rows of another assignment, or
    keeps a start that violates its rows.
    """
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
    """Malformed rows and common-design rows of a family search raise before any cost call.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The assignment ``(0, 1)`` has two groups of one coordinate, so its packed design has two
    columns; a one-column row is malformed. The family searches take their rows per
    assignment, so rows in their common-design options are an input error. The cost function
    raises if it runs, so both errors must come before any solve.

    Regression: a malformed row set reaches a solve, or the witness search alone applies rows
    that the cost check ignores.
    """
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
    with pytest.raises(ValueError, match="linear rows"):
        optimize_component_product_family_exhaustive(
            _forbidden_family_cost,
            _ROW_REGIONS,
            common_design=CommonDesignOptions(linear_inequalities=([[1.0]], [0.5])),
        )


def _forbidden_family_cost(design: FloatArray, assignment: AssignmentScheme) -> Never:
    """Fail when a family cost runs after an input error should have stopped the search.

    Parameters
    ----------
    design : FloatArray
        Packed family design.
    assignment : AssignmentScheme
        Assignment of the design.

    Returns
    -------
    Never
        Does not return.

    Raises
    ------
    AssertionError
        Always.
    """
    raise AssertionError("the family cost must not run")
