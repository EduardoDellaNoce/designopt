"""Cached search-state and proof orchestration for component families.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence

import numpy as np

from designopt.core.arrays import FloatArray
from designopt.sso.family.component_feasibility import (
    CommonDesignFinder,
    CommonDesignOptions,
    ScoreFunction,
    find_common_design,
)
from designopt.sso.family.component_regions import CandidateRegion, common_bounds
from designopt.sso.family.search_state import (
    CommonDesignResult,
    OptimizationResult,
    SearchCache,
    SearchOutcome,
    VariantConstraint,
)


def _resolve_search_cache(
    cache: SearchCache | None,
    subproblems: MutableMapping[tuple[int, ...], OptimizationResult] | None,
    commonality: MutableMapping[tuple[int, ...], CommonDesignResult] | None,
) -> SearchCache:
    """Resolve search cache from explicit and default inputs."""
    if cache is None:
        return SearchCache(
            common_designs={} if commonality is None else commonality,
            subproblem_optimizations={} if subproblems is None else subproblems,
        )
    if subproblems is not None and subproblems is not cache.subproblem_optimizations:
        raise ValueError("subproblem_optimization_cache must be the mapping owned by cache")
    if commonality is not None and commonality is not cache.common_designs:
        raise ValueError("partial_commonality_pattern_cache must be the mapping owned by cache")
    return cache


def _configured_subproblem_finder(
    finder: CommonDesignFinder | None,
    options: CommonDesignOptions | None,
    optimizer: Callable[..., OptimizationResult] | None,
    optimizer_options: Mapping[str, object] | None,
    constraint_function: VariantConstraint | None,
    constraint_options: Mapping[str, object] | None,
    use_variant_score: bool,
    rng: np.random.Generator,
) -> CommonDesignFinder | None:
    """Configure subproblem finder for the current workflow."""
    if finder is not None:
        if options is not None or optimizer is not None or optimizer_options is not None:
            raise ValueError(
                "an injected common_design_finder cannot be combined with commonality options"
            )
        return finder
    settings = options or CommonDesignOptions()
    configured = CommonDesignOptions(
        known_designs=settings.known_designs,
        score_function=settings.score_function,
        check_existing_samples=settings.check_existing_samples,
        stop_when_existing_feasible=settings.stop_when_existing_feasible,
        check_score_optimization=settings.check_score_optimization,
        score_optimizer=optimizer if optimizer is not None else settings.score_optimizer,
        score_optimizer_options=(
            optimizer_options if optimizer_options is not None else settings.score_optimizer_options
        ),
        use_variant_score=use_variant_score,
        constraint_function=constraint_function,
        constraint_options=constraint_options,
        rng=rng if settings.rng is None else settings.rng,
        maximum_iterations=settings.maximum_iterations,
    )
    return configured.bind()


def _evaluate_common_pattern(
    regions: Sequence[CandidateRegion],
    members: tuple[int, ...],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
) -> CommonDesignResult:
    """Evaluate one internal candidate while preserving sample-major shape."""
    cached = cache.get_common_design(members)
    if cached is not None:
        return cached
    if cache.is_failed_superset(members):
        result = CommonDesignResult(
            False,
            None,
            np.inf,
            0,
            outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
            reason="certified-infeasible-subset",
            certificate="cached-failed-subset",
        )
        cache.store_common_design(members, result)
        return result
    selected = [regions[index] for index in members]
    if common_design_finder is None:
        score = score_function_factory(members) if score_function_factory is not None else None
        result = find_common_design(selected, score_function=score, rng=rng)
    else:
        result = common_design_finder(selected)
    cache.diagnostics.common_design_evaluations += 1
    cache.diagnostics.design_point_evaluations += result.evaluations
    if result.feasible and (result.lower_bounds is None or result.upper_bounds is None):
        bounds = common_bounds(selected)
        if bounds is None:
            raise ValueError("a feasible common-design finder returned disjoint bounds")
        result = CommonDesignResult(
            True,
            result.design,
            result.score,
            result.evaluations,
            bounds[0],
            bounds[1],
        )
    cache.store_common_design(members, result)
    return result


def _result_bounds(
    result: CommonDesignResult,
    regions: Sequence[CandidateRegion],
) -> tuple[FloatArray, FloatArray]:
    """Extract bounds from an optimization result."""
    if result.lower_bounds is not None and result.upper_bounds is not None:
        return result.lower_bounds, result.upper_bounds
    bounds = common_bounds(regions)
    if bounds is None:
        raise ValueError("feasible common design has no common bounding box")
    return bounds
