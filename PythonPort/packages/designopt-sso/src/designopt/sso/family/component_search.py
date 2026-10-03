"""Cached search-state and proof orchestration for component families.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import replace

import numpy as np

from designopt.core.arrays import FloatArray
from designopt.sso.family.component_feasibility import (
    CommonDesignFinder,
    CommonDesignOptions,
    ScoreFunction,
    component_cumulative_score,
    find_common_design,
)
from designopt.sso.family.component_regions import (
    CandidateRegion,
    _constraint_values,
    _region_bounds,
    _region_classification,
    common_bounds,
)
from designopt.sso.family.search_state import (
    CommonDesignResult,
    OptimizationResult,
    SearchCache,
    SearchOutcome,
    VariantConstraint,
    _configuration_key,
)
from designopt.sso.family.work import GroupingWorkState


def _common_problem_key(
    regions: Sequence[CandidateRegion],
    finder: CommonDesignFinder | None,
    score_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
) -> tuple[object, ...]:
    """Snapshot geometry and policy; mutable callback state needs cache.reset()."""
    settings = getattr(finder, "common_design_options", None)
    return (
        tuple(
            (
                id(region),
                getattr(region, "revision", None),
                _configuration_key(_region_bounds(region)),
                _configuration_key(getattr(region, "definition", None)),
                _configuration_key(getattr(region, "cuts", None)),
                _configuration_key(getattr(region, "score_function", None)),
            )
            for region in regions
        ),
        _configuration_key(settings) if settings is not None else id(finder),
        id(score_factory),
    )


def _bind_common_cache(
    cache: SearchCache,
    regions: Sequence[CandidateRegion],
    finder: CommonDesignFinder | None,
    score_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
) -> None:
    """Bind every public grouping cache to its complete problem context."""
    cache.bind_problem(_common_problem_key(regions, finder, score_factory))
    cache._problem_owners = (tuple(regions), finder, score_factory)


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
    configured = replace(
        settings,
        score_optimizer=optimizer if optimizer is not None else settings.score_optimizer,
        score_optimizer_options=(
            optimizer_options if optimizer_options is not None else settings.score_optimizer_options
        ),
        use_variant_score=use_variant_score,
        constraint_function=constraint_function,
        constraint_options=constraint_options,
        rng=rng if settings.rng is None else settings.rng,
    )
    return configured.bind()


def _evaluate_common_pattern(
    regions: Sequence[CandidateRegion],
    members: tuple[int, ...],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
    work: GroupingWorkState | None = None,
) -> CommonDesignResult:
    """Evaluate one internal candidate while preserving sample-major shape."""
    if work is not None:
        work.before_pattern()
    cached = cache.get_common_design(members)
    if cached is not None and not cached.feasible:
        return cached
    if cached is None and cache.is_failed_superset(members):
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
    if cached is not None:
        result = cached
    else:
        if work is not None:
            work.before_search()
        if common_design_finder is None:
            score = score_function_factory(members) if score_function_factory is not None else None
            result = find_common_design(selected, score_function=score, rng=rng)
        else:
            result = common_design_finder(selected)
        cache.diagnostics.common_design_evaluations += 1
        cache.diagnostics.design_point_evaluations += result.evaluations
    if result.feasible:
        bounds = common_bounds(selected)
        settings = getattr(common_design_finder, "common_design_options", None)
        design = result.design
        if (
            bounds is None
            or design is None
            or design.shape != bounds[0].shape
            or not np.all(np.isfinite(design))
            or np.any(design < bounds[0])
            or np.any(design > bounds[1])
            or not all(_region_classification(region, design[None, :])[0][0] for region in selected)
        ):
            raise ValueError("common_design_finder returned an invalid feasible witness")
        if settings is not None and settings.constraint_function is not None:
            constraints = _constraint_values(
                settings.constraint_function(design, **dict(settings.constraint_options or {}))
            )
            if np.any(constraints > 0):
                raise ValueError("common_design_finder witness violates constraint_function")
        score = settings.score_function if settings is not None else None
        if score is None and score_function_factory is not None:
            score = score_function_factory(members)
        if score is None:
            actual_score = component_cumulative_score(
                design[None, :],
                selected,
                use_variant_score=True if settings is None else settings.use_variant_score,
            )[0]
        else:
            values = np.asarray(score(design[None, :]), dtype=np.float64).reshape(-1)
            if values.size != 1:
                raise ValueError("score_function must return one finite score per design")
            actual_score = values[0]
        if not np.isfinite(actual_score) or actual_score > 0:
            raise ValueError("common_design_finder returned an invalid feasible score")
        result = replace(
            result, score=float(actual_score), lower_bounds=bounds[0], upper_bounds=bounds[1]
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
