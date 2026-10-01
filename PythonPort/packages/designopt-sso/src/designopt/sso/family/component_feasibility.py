"""Shared-design feasibility evaluation for component product families.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.evaluation import deficit_to_label_score
from designopt.sso.family.component_regions import (
    CandidateRegion,
    _candidate_matrix,
    _constraint_values,
    _region_classification,
    _region_existing_samples,
    _validate_regions,
    common_bounds,
)
from designopt.sso.family.search_adapters import BoundedOptimizer
from designopt.sso.family.search_state import (
    CommonDesignResult,
    OptimizationResult,
    SearchOutcome,
)

ScoreFunction = Callable[[FloatArray], FloatArray]


class CommonDesignFinder(Protocol):
    """Injected shared-design evaluator used by cached family searches."""

    def __call__(self, regions: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Find one design shared by all supplied regions."""


@dataclass(frozen=True, slots=True)
class CommonDesignOptions(ImmutableArrayRecord):
    """Complete native-Python configuration for a shared-design search.

    Attributes
    ----------
    known_designs : FloatArray | None
        Optional previously evaluated full-design rows used before optimization.
    score_function : ScoreFunction | None
        Optional callable returning one finite score per design row.
    check_existing_samples : bool
        Whether ``known_designs`` are tested before continuous optimization.
    stop_when_existing_feasible : bool
        Whether an already feasible known design ends the search.
    check_score_optimization : bool
        Whether continuous score optimization is attempted after known designs.
    score_optimizer : Callable[..., OptimizationResult] | None
        Optional bounded optimizer used for continuous common-design search.
    score_optimizer_options : Mapping[str, object] | None
        Keyword arguments forwarded to the score optimizer.
    use_variant_score : bool
        Whether each region's variant score replaces its ordinary score.
    constraint_function : Callable[..., object] | None
        Optional nonpositive-feasible constraint callable.
    constraint_options : Mapping[str, object] | None
        Keyword arguments forwarded to the constraint callable.
    rng : np.random.Generator | None
        Random generator used by stochastic operations.
    maximum_iterations : int
        Maximum continuous common-design optimization iterations.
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

    def bind(self) -> CommonDesignFinder:
        """Bind these options into a finder accepted by every grouping workflow.

        Returns
        -------
        CommonDesignFinder
            Callable with this assignment scheme fixed as its first argument.
        """

        def finder(regions: Sequence[CandidateRegion]) -> CommonDesignResult:
            """Invoke the configured common-design search for candidate regions.

            Parameters
            ----------
            regions : Sequence[CandidateRegion]
                Candidate regions in component order.

            Returns
            -------
            CommonDesignResult
                Callable that searches for a common design for supplied region indices.
            """
            return _find_common_design_with_options(regions, self)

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
) -> CommonDesignResult:
    """Find a point contained in all regions.

    Existing active/definition samples are pooled and ranked by their worst
    region score before the optional continuous score search.  Callback option
    mappings are expanded as keyword arguments.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    known_designs : FloatArray | None
        Optional previously evaluated full-design rows used before optimization.
    score_function : ScoreFunction | None
        Scalar or row-aligned score values used for ranking.
    check_existing_samples : bool
        Sample data or sampling control in sample-major convention.
    stop_when_existing_feasible : bool
        Whether an already feasible known design ends the search.
    check_score_optimization : bool
        Scalar or row-aligned score values used for ranking.
    score_optimizer : Callable[..., OptimizationResult] | None
        Scalar or row-aligned score values used for ranking.
    score_optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to ``score_optimizer``.
    use_variant_score : bool
        Whether to convert per-region deficits to the standard variant score.
    constraint_function : Callable[..., object] | None
        Optional nonpositive-feasible constraint callable.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.
    maximum_iterations : int
        Count or limit controlling maximum iterations.

    Returns
    -------
    CommonDesignResult
        Common-design search result for the selected region indices.
    """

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

        Parameters
        ----------
        designs : FloatArray
            Sample-major design values; rows index candidate designs.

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

    if score_function is None:

        def objective(design: FloatArray) -> float:
            """Return built-in cumulative region score for one design.

            Parameters
            ----------
            design : FloatArray
                One candidate design vector.

            Returns
            -------
            float
                Scalar cumulative component score for ``design``.
            """
            nonlocal evaluations
            evaluations += 1
            return float(
                component_cumulative_score(
                    np.atleast_2d(design),
                    regions,
                    use_variant_score=use_variant_score,
                )[0]
            )
    else:

        def objective(design: FloatArray) -> float:
            """Return the validated custom score for one design.

            Parameters
            ----------
            design : FloatArray
                One candidate design vector.

            Returns
            -------
            float
                Finite scalar produced by the user-supplied score function.
            """
            nonlocal evaluations
            evaluations += 1
            values = np.asarray(score_function(np.atleast_2d(design)), dtype=np.float64)
            flattened = values.reshape(-1)
            if flattened.size != 1 or not np.all(np.isfinite(flattened)):
                raise ValueError("score_function must return one finite score per design")
            return float(flattened[0])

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
            scores = np.asarray([objective(point) for point in candidates])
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
            value = objective(design)
            violations = constraint(design)
            if violations.size:
                value += 1e6 * float(np.sum(np.maximum(violations, 0.0) ** 2))
            return value

        solution = differential_evolution(
            penalized_objective,
            list(zip(lower, upper, strict=True)),
            **optimizer_kwargs,
        )
        optimized_design = np.asarray(solution.x, dtype=np.float64)
    else:
        optimization = score_optimizer(
            objective,
            initial_design,
            lower,
            upper,
            constraint if constraint_function is not None else None,
            **dict(score_optimizer_options or {}),
        )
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
    optimized_score = objective(optimized_design)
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

    With ``use_variant_score=True``, individual region scores are interpreted
    as deficits and converted using the toolbox's standard good/bad scoring
    rule.  Otherwise the worst region score is returned directly.

    Parameters
    ----------
    designs : object
        Sample-major design values; rows index candidate designs.
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    use_variant_score : bool
        Whether to use the standard variant-score transform; ``None`` selects the default.

    Returns
    -------
    FloatArray
        One cumulative score per design row.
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
    """Run the internal bounded optimizer step."""
    configurable_optimizer = cast(Callable[..., OptimizationResult], optimizer)
    return configurable_optimizer(
        objective,
        initial_design,
        lower_bounds,
        upper_bounds,
        constraint,
        **dict(options or {}),
    )


def _find_common_design_with_options(
    regions: Sequence[CandidateRegion],
    options: CommonDesignOptions,
) -> CommonDesignResult:
    """Find common design with options for the current candidate data."""
    return find_common_design(
        regions,
        known_designs=options.known_designs,
        score_function=options.score_function,
        check_existing_samples=options.check_existing_samples,
        stop_when_existing_feasible=options.stop_when_existing_feasible,
        check_score_optimization=options.check_score_optimization,
        score_optimizer=options.score_optimizer,
        score_optimizer_options=options.score_optimizer_options,
        use_variant_score=options.use_variant_score,
        constraint_function=options.constraint_function,
        constraint_options=options.constraint_options,
        rng=options.rng,
        maximum_iterations=options.maximum_iterations,
    )
