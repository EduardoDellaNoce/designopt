"""Find and evaluate designs shared by component-family regions.

The search checks known sample rows before optional score optimization.
Region membership and user constraints determine feasibility. Region scores rank candidate designs.
A feasible point is a witness for the intersection. A bounded search miss does not prove an empty
intersection.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.evaluation import deficit_to_label_score, finite_solver_residuals
from designopt.sso.family.component_regions import (
    CandidateRegion,
    _candidate_matrix,
    _constraint_values,
    _region_classification,
    _region_existing_samples,
    _validate_regions,
    common_bounds,
)
from designopt.sso.family.search_adapters import (
    BoundedOptimizer,
    _finite_solver_constraint,
    _finite_solver_objective,
)
from designopt.sso.family.search_state import (
    CommonDesignResult,
    OptimizationResult,
    SearchOutcome,
)

ScoreFunction = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True, eq=False)
class ConstraintPenaltyPolicy(ImmutableArrayRecord):
    """Quadratic exterior-penalty weight and positive constraint divisors.

    Normalize each constraint residual by a positive divisor. Sum the squares of positive normalized
    residuals and multiply by weight. Satisfied nonpositive residuals contribute zero.

    Parameters
    ----------
    weight : float, default=1e6
        Multiplier of squared positive normalized residuals.
    normalization : float or array-like, default=1
        Positive finite scalar or one divisor per normalized constraint entry.
        Inequalities use ``residual <= 0``; tuple equalities use the shared
        family absolute tolerance of ``1e-8`` before normalization.

    Raises
    ------
    ValueError
        A weight or divisor is nonpositive, NaN or infinite or complex.
    """

    weight: float = 1e6
    normalization: object = 1.0

    def __post_init__(self) -> None:
        """Validate numerical controls and snapshot caller-owned divisors."""
        weight = as_float_array(self.weight, name="penalty weight")
        if isinstance(self.weight, bool) or weight.ndim or not np.isfinite(weight) or weight <= 0:
            raise ValueError("penalty weight must be finite and positive")
        scale = as_float_array(self.normalization, name="constraint normalization")
        if scale.ndim > 1 or not scale.size or np.any(~np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("constraint normalization must contain finite positive divisors")
        object.__setattr__(self, "normalization", scale)
        object.__setattr__(self, "weight", float(weight))
        ImmutableArrayRecord.__post_init__(self)

    def penalty(self, residual: FloatArray) -> float:
        """Return the weighted square of positive normalized constraint residuals.

        Parameters
        ----------
        residual : FloatArray
            One-dimensional nonpositive-feasible residual vector.

        Returns
        -------
        float
            Zero for an empty vector or satisfied constraints.

        Raises
        ------
        ValueError
            The configured divisor vector does not match the number of constraint entries.
        """
        scale = np.asarray(self.normalization)
        if scale.ndim and scale.size not in (1, residual.size):
            raise ValueError("constraint normalization width must match constraint channels")
        return self.weight * float(np.sum(np.maximum(residual / scale, 0.0) ** 2))


_DEFAULT_CONSTRAINT_PENALTY = ConstraintPenaltyPolicy()


class _CommonDesignLimitError(RuntimeError):
    """Signal an owned score budget or cooperative cancellation boundary."""


def _validate_search_controls(
    maximum_evaluations: int | None, cancellation: Callable[[], bool] | None
) -> None:
    """Validate optional score-row and cooperative cancellation controls."""
    if maximum_evaluations is not None and (
        isinstance(maximum_evaluations, bool)
        or not isinstance(maximum_evaluations, int)
        or maximum_evaluations < 0
    ):
        raise ValueError("maximum_evaluations must be a nonnegative integer or None")
    if cancellation is not None and not callable(cancellation):
        raise TypeError("cancellation must be callable or None")


class CommonDesignFinder(Protocol):
    """Caller-supplied shared-design evaluator used by cached family searches.

    Accept a region collection and return a CommonDesignResult. The result distinguishes a verified
    feasible witness from a proven empty intersection or an unresolved search miss.

    A function or object supporting function-call syntax is callable. Objects qualify by supplying
    the required call method, an example of structural typing. Python Protocol declares that
    interface.
    """

    def __call__(self, regions: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Find one design shared by all supplied regions.

        Parameters
        ----------
        regions : sequence of CandidateRegion
            Ordered regions with one shared coordinate dimension.

        Returns
        -------
        CommonDesignResult
            Verified witness, certified infeasibility, or unresolved search miss.
            Family workflows independently qualify claimed witnesses before reuse.
        """


@dataclass(frozen=True, slots=True, eq=False)
class CommonDesignOptions(ImmutableArrayRecord):
    """Configure known-design checks, score optimization, constraints, and search limits.

    Known designs can supply a verified witness before continuous optimization. Otherwise the solver
    searches for a nonpositive cumulative score. Membership and user constraints independently
    determine whether the candidate is feasible.
    Differential evolution updates a population using scaled differences between candidate vectors.
    A witness is one design verified inside all requested regions. The search need not prove an
    empty intersection.

    Attributes
    ----------
    known_designs : FloatArray | None
        Optional previously evaluated full-design rows used before optimization.
    score_function : ScoreFunction | None
        Optional function returning one score per row. Positive infinity rejects that row;
        negative infinity represents an inactive score. NaN remains an error.
    check_existing_samples : bool
        Whether retained region-definition samples join the initial candidate pool.
        Explicit ``known_designs`` are checked regardless of this flag.
    stop_when_existing_feasible : bool
        Whether an already feasible known design ends the search.
    check_score_optimization : bool
        Whether continuous score optimization is attempted after known designs.
    score_optimizer : Callable[..., OptimizationResult] | None
        Optional bounded optimizer used for continuous common-design search.
    score_optimizer_options : Mapping[str, object] | None
        With a supplied ``score_optimizer``, forward these keyword arguments directly to that
        solver.
        With ``score_optimizer=None``, forward them to ``scipy.optimize.differential_evolution``.
        Supplied ``maxiter``, ``polish``, and ``seed`` override automatic defaults:
        ``maximum_iterations``, ``True``, and a seed drawn from ``rng``.
    use_variant_score : bool
        Whether to apply the shared deficit-to-variant-score transform before aggregation.
    constraint_function : Callable[..., object] | None
        Return an inequality array or a two-item inequality/equality tuple for one design.
        Inequalities must be nonpositive. Absolute equality residuals may be at most 1e-8.
    constraint_options : Mapping[str, object] | None
        Keyword arguments forwarded to the constraint function or object that can be called.
    rng : np.random.Generator | None
        Random generator used by operations that draw random samples.
    maximum_iterations : int
        Default differential-evolution generation limit, unless ``score_optimizer_options`` supplies
        ``maxiter``.
        ``CommonDesignResult.budget`` records this value even when ``maxiter`` overrides it.
        A supplied score optimizer receives only its option mapping, without this automatic limit.
    constraint_penalty : ConstraintPenaltyPolicy
        Owned weight and positive divisors for the default exterior penalty.
    maximum_evaluations : int or None
        Total score-row cap across known designs, optimization and final checks.
        None preserves the unrestricted default. Configured function-internal work and
        feasibility classification are excluded from this score-row count.
    cancellation : callable or None
        Cooperative predicate checked before each score row. A stopped search
        retains its best verified feasible witness or returns SEARCH_MISS.

    Raises
    ------
    TypeError
        constraint_penalty or cancellation has the wrong type.
    ValueError
        maximum_evaluations is Boolean, noninteger, or negative.
    """

    known_designs: FloatArray | None = None
    score_function: ScoreFunction | None = None
    check_existing_samples: bool = True
    stop_when_existing_feasible: bool = False
    check_score_optimization: bool = True
    score_optimizer: Callable[..., OptimizationResult] | None = None
    score_optimizer_options: Mapping[str, object] | None = None
    use_variant_score: bool = True
    constraint_function: Callable[..., object] | None = None
    constraint_options: Mapping[str, object] | None = None
    rng: np.random.Generator | None = None
    maximum_iterations: int = 100
    constraint_penalty: ConstraintPenaltyPolicy = field(default_factory=ConstraintPenaltyPolicy)
    maximum_evaluations: int | None = None
    cancellation: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        """Validate the owned penalty policy and snapshot configured option data."""
        if not isinstance(self.constraint_penalty, ConstraintPenaltyPolicy):
            raise TypeError("constraint_penalty must be ConstraintPenaltyPolicy")
        _validate_search_controls(self.maximum_evaluations, self.cancellation)
        ImmutableArrayRecord.__post_init__(self)

    def bind(self) -> CommonDesignFinder:
        """Return a finder that uses this options object for every region collection.

        The closure retains these settings and exposes them as common_design_options. Cache binding
        can inspect that configuration to distinguish different search policies.

        Returns
        -------
        CommonDesignFinder
            Function or object that can be called that accepts regions and returns their
            common-design search result.
        """

        def finder(regions: Sequence[CandidateRegion]) -> CommonDesignResult:
            """Search the supplied regions with the bound options.

            Retain the parent settings and apply them directly to the common-design search.
            The configuration attribute lets cache owners inspect the same search policy.
            """
            return find_common_design(
                regions,
                known_designs=self.known_designs,
                score_function=self.score_function,
                check_existing_samples=self.check_existing_samples,
                stop_when_existing_feasible=self.stop_when_existing_feasible,
                check_score_optimization=self.check_score_optimization,
                score_optimizer=self.score_optimizer,
                score_optimizer_options=self.score_optimizer_options,
                use_variant_score=self.use_variant_score,
                constraint_function=self.constraint_function,
                constraint_options=self.constraint_options,
                rng=self.rng,
                maximum_iterations=self.maximum_iterations,
                constraint_penalty=self.constraint_penalty,
                maximum_evaluations=self.maximum_evaluations,
                cancellation=self.cancellation,
            )

        finder.common_design_options = self  # type: ignore[attr-defined]
        return finder


def find_common_design(
    regions: Sequence[CandidateRegion],
    *,
    known_designs: FloatArray | None = None,
    score_function: ScoreFunction | None = None,
    check_existing_samples: bool = True,
    stop_when_existing_feasible: bool = False,
    check_score_optimization: bool = True,
    score_optimizer: Callable[..., OptimizationResult] | None = None,
    score_optimizer_options: Mapping[str, object] | None = None,
    use_variant_score: bool = True,
    constraint_function: Callable[..., object] | None = None,
    constraint_options: Mapping[str, object] | None = None,
    rng: np.random.Generator | None = None,
    maximum_iterations: int = 100,
    constraint_penalty: ConstraintPenaltyPolicy = _DEFAULT_CONSTRAINT_PENALTY,
    maximum_evaluations: int | None = None,
    cancellation: Callable[[], bool] | None = None,
) -> CommonDesignResult:
    """Find a point contained in all regions.

    Accept a design only after checking membership in every region, its aggregate score, and
    optional user constraints. A low score guides the search but does not replace membership
    validation. Failure within a finite budget remains a search miss unless bounds prove an empty
    intersection.

    Existing active/definition samples are pooled and ranked by their worst
    region score before the optional continuous score search.  Configured function option
    mappings are expanded as keyword arguments.

    The best verified candidate retained so far is the incumbent. An unsuccessful refinement cannot
    replace its verified feasibility with an unverified claim.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    known_designs : FloatArray | None
        Optional previously evaluated full-design rows used before optimization.
    score_function : ScoreFunction | None
        Optional function that returns one ranking score per candidate design row.
        Positive infinity rejects the row. Negative infinity is an inactive score.
        NaN remains an error. Numerical solvers receive finite placeholders only.
    check_existing_samples : bool
        Include retained region-definition samples before continuous optimization.
        Explicit ``known_designs`` are checked regardless of this flag.
    stop_when_existing_feasible : bool
        Whether an already feasible known design ends the search.
    check_score_optimization : bool
        Run continuous score optimization after checking existing samples.
    score_optimizer : Callable[..., OptimizationResult] | None
        Optional bounded optimizer for the common-design score search. ``None`` selects the default
        optimizer.
    score_optimizer_options : Mapping[str, object] | None
        With a supplied ``score_optimizer``, forward these keyword arguments directly to that
        solver.
        With ``score_optimizer=None``, forward them to ``scipy.optimize.differential_evolution``.
        Supplied ``maxiter``, ``polish``, and ``seed`` override automatic defaults:
        ``maximum_iterations``, ``True``, and a seed drawn from ``rng``.
    use_variant_score : bool
        Whether to convert per-region deficits to the standard variant score.
    constraint_function : Callable[..., object] | None
        Return an inequality array or a two-item inequality/equality tuple for one design.
        Inequalities must be nonpositive. Absolute equality residuals may be at most 1e-8.
        Negative infinity is inactive. Positive infinity rejects the design.
        Numerical placeholders never replace the raw final qualification.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state. If omitted, create a new
        generator without a specified seed.
    maximum_iterations : int
        Default differential-evolution generation limit, unless ``score_optimizer_options`` supplies
        ``maxiter``.
        The result's ``budget`` records this argument even when ``maxiter`` overrides it.
        A supplied score optimizer receives only its option mapping, without this automatic limit.
    constraint_penalty : ConstraintPenaltyPolicy
        Quadratic exterior weight and positive per-constraint divisors. Only the default
        optimizer uses this policy; caller-supplied optimizers receive built-in Python constraints.
    maximum_evaluations : int or None
        Optional total score-row cap, including known designs and final scoring.
        Configured function-internal allocations and region feasibility checks are excluded.
    cancellation : callable or None
        Cooperative predicate checked before every score row. Budget stops retain
        a verified feasible best result so far; absence of one is a search miss.

    Returns
    -------
    CommonDesignResult
        Common-design search result for the selected region indices.
        ``budget`` records ``maximum_iterations``, including after a score-row cap or cancellation.
        It does not report an overriding ``score_optimizer_options['maxiter']`` value.
        ``evaluations`` counts score rows. ``reason`` identifies the stopping condition.

    Raises
    ------
    TypeError
        A region, penalty policy, or cancellation predicate lacks the required capability.
    ValueError
        Search controls, region data, scores, constraints, or solver proposals are invalid.
    """

    if not isinstance(constraint_penalty, ConstraintPenaltyPolicy):
        raise TypeError("constraint_penalty must be ConstraintPenaltyPolicy")
    _validate_search_controls(maximum_evaluations, cancellation)
    if not regions:
        return CommonDesignResult(
            False,
            None,
            np.inf,
            0,
            outcome=SearchOutcome.SEARCH_MISS,
            reason="no-regions",
        )
    _validate_regions(regions)
    if (
        isinstance(maximum_iterations, bool)
        or not isinstance(maximum_iterations, int)
        or maximum_iterations <= 0
    ):
        raise ValueError("maximum_iterations must be a positive integer")
    bounds = common_bounds(regions)
    if bounds is None:
        return CommonDesignResult(
            False,
            None,
            np.inf,
            0,
            outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
            reason="disjoint-bounds",
            budget=maximum_iterations,
            certificate="empty-bounding-box-intersection",
        )
    lower, upper = bounds
    evaluations = 0
    best_design: FloatArray | None = None
    best_score = np.inf

    def feasibility(designs: FloatArray) -> NDArray[np.bool_]:
        """Return the Boolean feasibility mask for candidate designs.

        Require every row to lie inside the common bounds and every selected region. This geometric
        mask is independent of the ranking score and optional user residuals.

        Parameters
        ----------
        designs : FloatArray
            Design values with one candidate design per row.

        Returns
        -------
        NDArray[np.bool_]
            Whether the candidate design satisfies every selected region.
        """
        matrix = np.atleast_2d(np.asarray(designs, dtype=np.float64))
        return (
            np.all(matrix >= lower, axis=1)
            & np.all(matrix <= upper, axis=1)
            & np.all(
                np.column_stack([_region_classification(region, matrix)[0] for region in regions]),
                axis=1,
            )
        )

    def objective(design: FloatArray) -> float:
        """Score one row within the budget and retain a verified best result so far.

        Check cancellation and the score-row cap before evaluating one row. Prefer a verified
        feasible design over an infeasible best result so far, then compare scores among equally
        feasible
        candidates. This preserves usable evidence when search stops.




        """
        nonlocal evaluations, best_design, best_score
        if cancellation is not None and cancellation():
            raise _CommonDesignLimitError("cancelled")
        if maximum_evaluations is not None and evaluations >= maximum_evaluations:
            raise _CommonDesignLimitError("maximum-evaluations")
        evaluations += 1
        matrix = np.atleast_2d(design)
        values = (
            component_cumulative_score(matrix, regions, use_variant_score=use_variant_score)
            if score_function is None
            else as_float_array(score_function(matrix), name="score_function")
        )
        flattened = values.reshape(-1)
        if flattened.size != 1 or np.any(np.isnan(flattened)):
            raise ValueError("score_function must return one score per design without NaN")
        score = float(flattened[0])
        feasible = bool(score <= 0 and feasibility(design)[0] and np.all(constraint(design) <= 0))
        incumbent_feasible = bool(
            best_design is not None
            and best_score <= 0
            and feasibility(best_design)[0]
            and np.all(constraint(best_design) <= 0)
        )
        if (
            best_design is None
            or (feasible and not incumbent_feasible)
            or (feasible == incumbent_feasible and score < best_score)
        ):
            best_design, best_score = np.asarray(design).copy(), score
        return score

    constraint_kwargs = dict(constraint_options or {})

    def constraint(design: FloatArray) -> FloatArray:
        """Return optimizer constraint values for one candidate design.

        Parameters
        ----------
        design : FloatArray
            One candidate design vector.

        Returns
        -------
        FloatArray
            Constraint values using the package's nonpositive-feasibility convention.
        """
        if constraint_function is None:
            return np.empty(0, dtype=np.float64)
        return _constraint_values(constraint_function(design, **constraint_kwargs))

    def stopped_result(reason: str) -> CommonDesignResult:
        """Return the best evaluated candidate without claiming infeasibility.

        Recheck the retained candidate and return FEASIBLE only if its membership, score, and user
        constraints still pass. Otherwise return SEARCH_MISS. A resource stop supplies no
        empty-intersection proof.




        """
        feasible = bool(
            best_design is not None
            and best_score <= 0
            and feasibility(best_design)[0]
            and np.all(constraint(best_design) <= 0)
        )
        return CommonDesignResult(
            feasible,
            best_design,
            best_score,
            evaluations,
            lower,
            upper,
            outcome=SearchOutcome.FEASIBLE if feasible else SearchOutcome.SEARCH_MISS,
            reason=reason,
            budget=maximum_iterations,
        )

    candidate_parts: list[FloatArray] = []
    if known_designs is not None:
        candidate_parts.append(_candidate_matrix(known_designs, lower.size, "known_designs"))
    if check_existing_samples:
        candidate_parts.extend(
            samples
            for region in regions
            if (samples := _region_existing_samples(region, lower.size)).shape[0]
        )
    if candidate_parts:
        candidates = np.vstack(candidate_parts)
        if candidates.size:
            try:
                scores = np.asarray([objective(point) for point in candidates])
            except _CommonDesignLimitError as limit:
                return stopped_result(str(limit))
            valid = feasibility(candidates) & (scores <= 0)
            valid &= np.asarray([np.all(constraint(point) <= 0) for point in candidates])
            ranked = np.flatnonzero(valid) if np.any(valid) else np.arange(candidates.shape[0])
            best_index = int(ranked[np.argmin(scores[ranked])])
            best_design = candidates[best_index].copy()
            best_score = float(scores[best_index])
            existing_feasible = bool(valid[best_index])
            if existing_feasible and stop_when_existing_feasible:
                return CommonDesignResult(
                    True,
                    best_design,
                    best_score,
                    evaluations,
                    lower,
                    upper,
                    outcome=SearchOutcome.FEASIBLE,
                    reason="existing-design",
                    budget=maximum_iterations,
                )

    if not check_score_optimization:
        feasible = bool(
            best_design is not None
            and bool(feasibility(best_design)[0])
            and best_score <= 0
            and np.all(constraint(best_design) <= 0)
        )
        return CommonDesignResult(
            feasible,
            best_design,
            best_score,
            evaluations,
            lower,
            upper,
            outcome=(SearchOutcome.FEASIBLE if feasible else SearchOutcome.SEARCH_MISS),
            reason="existing-design" if feasible else "score-search-disabled",
            budget=maximum_iterations,
        )

    initial_design = (
        (lower + upper) / 2 if best_design is None else np.clip(best_design, lower, upper)
    )
    solver_objective = _finite_solver_objective(objective, allow_inactive_score=True)

    if score_optimizer is None:
        generator = np.random.default_rng() if rng is None else rng
        optimizer_kwargs = dict(score_optimizer_options or {})
        optimizer_kwargs.setdefault("maxiter", maximum_iterations)
        optimizer_kwargs.setdefault("polish", True)
        optimizer_kwargs.setdefault("seed", int(generator.integers(0, np.iinfo(np.uint32).max)))

        def penalized_objective(design: FloatArray) -> float:
            """Add a quadratic exterior penalty to violated constraints.

            Parameters
            ----------
            design : FloatArray
                One candidate design vector.

            Returns
            -------
            float
                Objective plus a quadratic penalty for positive constraint violations.
            """
            value = solver_objective(design)
            violations = constraint(design)
            if violations.size:
                finite = finite_solver_residuals(violations[None, :])[0]
                value += constraint_penalty.penalty(finite)
            return value

        try:
            solution = differential_evolution(
                penalized_objective,
                list(zip(lower, upper, strict=True)),
                **optimizer_kwargs,
            )
        except _CommonDesignLimitError as limit:
            return stopped_result(str(limit))
        optimized_design = np.asarray(solution.x, dtype=np.float64)
    else:
        try:
            optimization = score_optimizer(
                solver_objective,
                initial_design,
                lower,
                upper,
                _finite_solver_constraint(constraint) if constraint_function is not None else None,
                **dict(score_optimizer_options or {}),
            )
        except _CommonDesignLimitError as limit:
            return stopped_result(str(limit))
        if optimization.design is None:
            optimized_design = initial_design.copy()
        else:
            optimized_design = optimization.design.copy()

    incumbent_feasible = bool(
        best_design is not None
        and best_score <= 0
        and feasibility(best_design)[0]
        and np.all(constraint(best_design) <= 0)
    )
    candidate_valid = bool(
        optimized_design.shape == lower.shape
        and np.all(np.isfinite(optimized_design))
        and np.all(optimized_design >= lower)
        and np.all(optimized_design <= upper)
    )
    if not candidate_valid:
        if incumbent_feasible and best_design is not None:
            optimized_design = best_design.copy()
        else:
            raise ValueError("score_optimizer must return a finite design within bounds")
    try:
        optimized_score = objective(optimized_design)
    except _CommonDesignLimitError as limit:
        return stopped_result(str(limit))
    if (
        incumbent_feasible
        and best_design is not None
        and (
            best_score <= optimized_score
            or optimized_score > 0
            or not feasibility(optimized_design)[0]
            or not np.all(constraint(optimized_design) <= 0)
        )
    ):
        optimized_design, optimized_score = best_design, best_score
    feasible = bool(
        feasibility(optimized_design)[0]
        and optimized_score <= 0.0
        and np.all(constraint(optimized_design) <= 0.0)
    )
    return CommonDesignResult(
        feasible,
        optimized_design,
        optimized_score,
        evaluations,
        lower,
        upper,
        outcome=(SearchOutcome.FEASIBLE if feasible else SearchOutcome.SEARCH_MISS),
        reason="optimized-design" if feasible else "search-budget-exhausted",
        budget=maximum_iterations,
    )


def component_cumulative_score(
    designs: object,
    regions: Sequence[CandidateRegion],
    *,
    use_variant_score: bool = True,
) -> FloatArray:
    """Aggregate candidate-region scores for each supplied design.

    Return one value per design row. Direct mode takes the worst region score. Variant-score mode
    converts region deficits through the shared good/bad transform before aggregation.

    With ``use_variant_score=True``, individual region scores are interpreted
    as deficits and converted using the toolbox's standard good/bad scoring
    rule. Positive deficits contribute their Euclidean norm.
    For satisfied finite deficits, use the negative geometric mean of their margins.
    Negative infinity is inactive; an all-inactive row receives -1.
    Positive infinity rejects the row.
    With ``use_variant_score=False``, return the worst region score directly.
    These scores guide ranking. Region membership remains an independent qualification check.

    Parameters
    ----------
    designs : object
        Design values with one candidate design per row.
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    use_variant_score : bool
        Whether to apply the standard variant-score transform; default True.

    Returns
    -------
    FloatArray
        One cumulative score per design row.

    Raises
    ------
    TypeError
        A region lacks the required bounds or membership capabilities.
    ValueError
        Designs or region data are invalid, or no regions are supplied.
    """

    matrix = np.asarray(designs, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or np.any(~np.isfinite(matrix)):
        raise ValueError("designs must be a finite sample-major matrix")
    if not regions:
        raise ValueError("at least one candidate region is required")
    _validate_regions(regions)
    scores = np.column_stack([_region_classification(region, matrix)[1] for region in regions])
    if use_variant_score:
        return deficit_to_label_score(scores)[1]
    return np.max(scores, axis=1)


def _run_bounded_optimizer(
    optimizer: BoundedOptimizer | Callable[..., OptimizationResult],
    objective: Callable[[FloatArray], float],
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    options: Mapping[str, object] | None,
) -> OptimizationResult:
    """Invoke a bounded optimizer with the objective, initial design, bounds, and constraint.

    Expand the options mapping as keyword arguments. Present explicit infinite rejection and
    inactive signals as finite placeholders to the solver. Independently qualify its returned
    proposal against raw values at the caller. Ordinary malformed NaN values remain errors.
    """
    configurable_optimizer = cast(Callable[..., OptimizationResult], optimizer)
    return configurable_optimizer(
        _finite_solver_objective(objective),
        initial_design,
        lower_bounds,
        upper_bounds,
        _finite_solver_constraint(constraint),
        **dict(options or {}),
    )
