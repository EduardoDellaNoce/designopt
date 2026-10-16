"""Find one design shared by several component regions, and reuse such answers across subsets.

A product family can use one component design for several variants only if that design lies in
every variant's region. Such a design is a witness of the shared feasibility.
:func:`find_common_design` searches for a witness in three steps:

1. Intersect the region bounding boxes. An empty box proves that no witness exists.
2. Score known designs and retained inside samples. Keep the best one as the incumbent.
3. Optionally minimize a cumulative region score inside the box, by default with SciPy
   differential evolution, and keep the better verified design.

A design is accepted only after its score is at most zero, every region accepts it, and the
user constraints hold. The score guides the search; region membership decides. A finite search
that finds no witness is a search miss: it proves nothing about the intersection.

Grouping and optimization workflows query many variant subsets. ``_SubsetSearch`` answers those
queries with :func:`find_common_design` or a caller-supplied finder, verifies every claimed
witness, and reuses conclusive answers through a :class:`SearchCache`.

The workflows accept regions in two forms. Built-in regions implement ``RegionQuery``, with bounds
and a classifier. A family-only adapter implements :class:`FamilyRegionQuery`, with
``lower_bounds``, ``upper_bounds``, and ``contains``; it may add its own ``classify`` score.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.evaluation import deficit_to_label_score, finite_solver_residuals
from designopt.sso._sample_contracts import _binary_labels
from designopt.sso.family.search_adapters import (
    _constraint_values,
    _finite_solver_constraint,
    _finite_solver_objective,
)
from designopt.sso.family.search_state import (
    CommonDesignResult,
    OptimizationResult,
    SearchCache,
    SearchOutcome,
    _configuration_key,
)
from designopt.sso.regions import RegionClassification, RegionQuery

type ScoreFunction = Callable[[FloatArray], FloatArray]


# ---------- regions


@runtime_checkable
class FamilyRegionQuery(Protocol):
    """Family-only region adapter with finite bounds and row-aligned membership.

    These capabilities support bounded intersection search without region sampling or trimming.
    Objects qualify by providing the listed members (structural typing).
    """

    @property
    def lower_bounds(self) -> FloatArray:
        """Return the lower design bound of every variable."""
        ...

    @property
    def upper_bounds(self) -> FloatArray:
        """Return the upper design bound of every variable."""
        ...

    def contains(self, designs: FloatArray) -> NDArray[np.bool_]:
        """Return one membership flag per design row."""
        ...


@runtime_checkable
class ScoredFamilyRegionQuery(FamilyRegionQuery, Protocol):
    """Family adapter that also supplies its own ranking score.

    Without ``classify``, the family workflows rank designs by a normalized bounding-box distance.
    """

    def classify(self, samples: object) -> RegionClassification | tuple[object, object]:
        """Return row-aligned membership and one real ranking score per row.

        Membership is authoritative; a satisfying score cannot override rejection.
        """
        ...


type CandidateRegion = RegionQuery | FamilyRegionQuery
"""Bounded read-only membership capability accepted by family algorithms."""


def common_bounds(regions: Sequence[CandidateRegion]) -> tuple[FloatArray, FloatArray] | None:
    """Return the axis-aligned intersection of the region bounds, or ``None`` when it is empty.

    Take the largest lower bound and the smallest upper bound of each coordinate. For nonconvex
    regions, a nonempty intersection box does not prove that a common design exists.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Regions with one shared coordinate dimension.

    Returns
    -------
    tuple[FloatArray, FloatArray] | None
        Lower and upper bounds of the intersection box.

    Raises
    ------
    TypeError
        A region lacks the bounds capability.
    ValueError
        No regions are supplied or their bound vectors are invalid or incompatible.
    """
    if not regions:
        raise ValueError("at least one candidate region is required")
    bounds = [_region_bounds(region) for region in regions]
    lower = np.max(np.vstack([entry[0] for entry in bounds]), axis=0)
    upper = np.min(np.vstack([entry[1] for entry in bounds]), axis=0)
    if np.any(lower > upper):
        return None
    return lower, upper


def all_inclusive_bounds(regions: Sequence[CandidateRegion]) -> tuple[FloatArray, FloatArray]:
    """Return the smallest axis-aligned box that contains every region's bounds.

    The envelope supports sampling across all regions, but it can contain points outside every
    region.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Regions with one shared coordinate dimension.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Lower and upper bounds of the envelope.

    Raises
    ------
    TypeError
        A region lacks the bounds capability.
    ValueError
        No regions are supplied or their bound vectors are invalid or incompatible.
    """
    if not regions:
        raise ValueError("at least one candidate region is required")
    return (
        np.min(np.vstack([_region_bounds(region)[0] for region in regions]), axis=0),
        np.max(np.vstack([_region_bounds(region)[1] for region in regions]), axis=0),
    )


def _region_bounds(region: CandidateRegion) -> tuple[FloatArray, FloatArray]:
    """Return finite ordered bounds from ``lower_bounds``/``upper_bounds`` or from ``bounds``."""
    if isinstance(region, FamilyRegionQuery):
        lower = as_float_array(region.lower_bounds, name="region lower_bounds")
        upper = as_float_array(region.upper_bounds, name="region upper_bounds")
    elif isinstance(region, (RegionQuery, ScoredFamilyRegionQuery)):
        lower = as_float_array(region.bounds.lower, name="region lower_bounds")
        upper = as_float_array(region.bounds.upper, name="region upper_bounds")
    else:
        raise TypeError("candidate regions must expose bounds or lower/upper_bounds")
    if (
        lower.ndim != 1
        or upper.shape != lower.shape
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(lower > upper)
    ):
        raise ValueError("candidate-region bounds must be finite ordered vectors")
    return lower, upper


def _validate_regions(regions: Sequence[CandidateRegion]) -> None:
    """Require valid bounds and one shared coordinate dimension for all regions."""
    dimension: int | None = None
    for region in regions:
        lower, _ = _region_bounds(region)
        if dimension is None:
            dimension = lower.size
        elif lower.size != dimension:
            raise ValueError("all candidate regions must have the same dimension")


def _region_classification(
    region: CandidateRegion,
    designs: FloatArray,
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Return a membership mask and a ranking score for every design row.

    Use ``classify`` when the region has it. Otherwise use ``contains`` and the normalized distance
    outside the bounding box, forced nonpositive for inside rows and at least one for outside rows.
    Membership is authoritative: a rejected row with a satisfying score receives positive infinity,
    so no score aggregation can hide the rejection.
    """
    if isinstance(region, (RegionQuery, ScoredFamilyRegionQuery)):
        result = region.classify(designs)
        if isinstance(result, RegionClassification):
            inside = _binary_labels(result.is_inside, designs.shape[0])
            score = as_float_array(result.score, name="region score").reshape(-1)
        elif isinstance(result, tuple) and len(result) >= 2:
            inside = _binary_labels(result[0], designs.shape[0])
            score = as_float_array(result[1], name="region score").reshape(-1)
        else:
            raise TypeError("region classify() must return membership and score")
    elif isinstance(region, FamilyRegionQuery):
        inside = _binary_labels(region.contains(designs), designs.shape[0])
        lower, upper = _region_bounds(region)
        scale = np.maximum(upper - lower, np.finfo(np.float64).eps)
        envelope_score = np.max(
            np.maximum((lower - designs) / scale, (designs - upper) / scale),
            axis=1,
        )
        score = np.where(inside, np.minimum(envelope_score, 0.0), np.maximum(envelope_score, 1.0))
    else:
        raise TypeError("candidate regions must expose contains() or classify()")
    if score.shape != inside.shape:
        raise ValueError("candidate region returned invalid classification arrays")
    if np.any(np.isnan(score)):
        raise ValueError("region score must not contain NaN")
    score = np.where(~inside & (score <= 0.0), np.inf, score)
    return inside & ~np.isposinf(score), score


def _candidate_matrix(value: object, dimension: int, name: str) -> FloatArray:
    """Return finite designs with one row each; one vector becomes one row."""
    candidates = as_float_array(value, name=name)
    if candidates.ndim == 2 and candidates.shape[1] != dimension:
        raise ValueError(f"{name} width must match the region dimension")
    if candidates.size == 0:
        return np.empty((0, dimension), dtype=np.float64)
    if candidates.ndim == 1:
        candidates = candidates[None, :]
    if candidates.ndim != 2 or candidates.shape[1] != dimension or np.any(~np.isfinite(candidates)):
        raise ValueError(f"{name} must be a finite sample-major matrix")
    return candidates


def _region_existing_samples(region: CandidateRegion, dimension: int) -> FloatArray:
    """Return the retained definition samples that the region labels inside, if any."""
    definition = getattr(region, "definition", None)
    if (
        definition is not None
        and hasattr(definition, "samples")
        and hasattr(definition, "is_inside")
    ):
        samples = _candidate_matrix(definition.samples, dimension, "region definition samples")
        return samples[_binary_labels(definition.is_inside, samples.shape[0])]
    return np.empty((0, dimension), dtype=np.float64)


def component_cumulative_score(
    designs: object,
    regions: Sequence[CandidateRegion],
    *,
    use_variant_score: bool = True,
) -> FloatArray:
    """Aggregate the region scores of each design row into one ranking score.

    With ``use_variant_score=False``, return the worst (largest) region score. With
    ``use_variant_score=True``, treat region scores as deficits and apply the toolbox's good/bad
    score transform: positive deficits contribute their Euclidean norm; satisfied finite deficits
    give the negative geometric mean of their margins. Negative infinity is inactive, and an
    all-inactive row receives ``-1``. Positive infinity rejects the row. These scores rank designs;
    region membership is checked separately.

    Parameters
    ----------
    designs : object
        Design values with one candidate design per row.
    regions : Sequence[CandidateRegion]
        Regions with one shared coordinate dimension.
    use_variant_score : bool
        Whether to apply the variant-score transform; default True.

    Returns
    -------
    FloatArray
        One cumulative score per design row.

    Raises
    ------
    TypeError
        A region lacks the bounds or membership capabilities.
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


# ---------- common-design search


@dataclass(frozen=True, slots=True, eq=False)
class ConstraintPenaltyPolicy(ImmutableArrayRecord):
    """Quadratic exterior-penalty weight and positive constraint divisors.

    Divide each constraint residual by its divisor, square the positive parts, sum them, and
    multiply by ``weight``. Satisfied residuals contribute zero. The default differential-evolution
    search adds this penalty to its score, because that solver has no constraint argument.

    Parameters
    ----------
    weight : float, default=1e6
        Multiplier of squared positive normalized residuals.
    normalization : float or array-like, default=1
        Positive finite scalar or one divisor per constraint residual.

    Raises
    ------
    ValueError
        A weight or divisor is nonpositive, NaN, infinite, or complex.
    """

    weight: float = 1e6
    normalization: object = 1.0

    def __post_init__(self) -> None:
        """Validate the numerical controls and store a read-only copy of the divisors."""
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
        """Return the weighted sum of squared positive normalized residuals.

        Raises
        ------
        ValueError
            The divisor vector does not match the number of residuals.
        """
        scale = np.asarray(self.normalization)
        if scale.ndim and scale.size not in (1, residual.size):
            raise ValueError("constraint normalization width must match constraint channels")
        return self.weight * float(np.sum(np.maximum(residual / scale, 0.0) ** 2))


class CommonDesignFinder(Protocol):
    """Caller-supplied replacement for :func:`find_common_design` in family workflows.

    The finder receives the regions of one variant subset and returns a
    :class:`CommonDesignResult`. The workflow verifies every claimed witness again.
    Objects qualify by supplying this call signature (structural typing).
    """

    def __call__(self, regions: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Return a verified witness, a certified infeasibility, or a search miss."""


@dataclass(frozen=True, slots=True, eq=False)
class CommonDesignOptions(ImmutableArrayRecord):
    """Settings of :func:`find_common_design`.

    Family grouping and optimization workflows take the same record through their
    ``common_design`` argument.

    Attributes
    ----------
    known_designs : FloatArray | None
        Designs checked before optimization, one per row.
    score_function : ScoreFunction | None
        Function returning one score per design row. Positive infinity rejects a row; negative
        infinity is an inactive score; NaN is an error. ``None`` uses
        :func:`component_cumulative_score`.
    check_existing_samples : bool, default=True
        Whether retained inside samples of the regions join the known designs.
    stop_when_existing_feasible : bool, default=False
        Whether a feasible known design ends the search.
    check_score_optimization : bool, default=True
        Whether continuous score optimization runs after the known designs.
    score_optimizer : Callable[..., OptimizationResult] | None
        Bounded optimizer with the :class:`BoundedOptimizer` signature. ``None`` uses SciPy
        differential evolution with the exterior penalty ``constraint_penalty``.
    score_optimizer_options : Mapping[str, object] | None
        Keyword arguments of the score optimizer. For differential evolution, supplied ``maxiter``,
        ``polish``, and ``seed`` replace the defaults ``maximum_iterations``, ``True``, and a seed
        drawn from ``rng``. A supplied optimizer receives the mapping unchanged.
    use_variant_score : bool, default=True
        Whether the default score applies the variant-score transform.
    constraint_function : Callable[..., object] | None
        Inequality array, or ``(inequality, equality)`` tuple, for one design. Inequalities must be
        at most zero; absolute equality residuals at most ``1e-8``.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    rng : np.random.Generator | None
        Generator that seeds differential evolution. ``None`` creates an unseeded generator.
    maximum_iterations : int, default=100
        Differential-evolution generation limit unless ``score_optimizer_options`` sets
        ``maxiter``. :attr:`CommonDesignResult.budget` reports this value in every case.
    constraint_penalty : ConstraintPenaltyPolicy
        Exterior-penalty weight and divisors of the default optimizer.
    maximum_evaluations : int | None
        Total score-row cap across known designs, optimization, and the final check. Region
        classification and work inside configured functions are not counted. ``None`` removes it.
    cancellation : callable | None
        Predicate checked before every score row. A stopped search keeps its best verified witness
        or returns a search miss.

    Raises
    ------
    TypeError
        constraint_penalty or cancellation has the wrong type.
    ValueError
        maximum_iterations or maximum_evaluations violates its input rule.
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
        """Validate the search controls and store read-only copies of option data."""
        if not isinstance(self.constraint_penalty, ConstraintPenaltyPolicy):
            raise TypeError("constraint_penalty must be ConstraintPenaltyPolicy")
        if (
            isinstance(self.maximum_iterations, bool)
            or not isinstance(self.maximum_iterations, int)
            or self.maximum_iterations <= 0
        ):
            raise ValueError("maximum_iterations must be a positive integer")
        if self.maximum_evaluations is not None and (
            isinstance(self.maximum_evaluations, bool)
            or not isinstance(self.maximum_evaluations, int)
            or self.maximum_evaluations < 0
        ):
            raise ValueError("maximum_evaluations must be a nonnegative integer or None")
        if self.cancellation is not None and not callable(self.cancellation):
            raise TypeError("cancellation must be callable or None")
        ImmutableArrayRecord.__post_init__(self)


class _CommonDesignLimitError(RuntimeError):
    """Signal an exhausted score-row cap or a cancellation request inside the search."""


def find_common_design(
    regions: Sequence[CandidateRegion],
    options: CommonDesignOptions | None = None,
) -> CommonDesignResult:
    """Find a design that lies in every region, or report why none was established.

    Steps:

    1. Intersect the region bounding boxes. An empty intersection returns
       ``CERTIFIED_INFEASIBLE`` with reason ``"disjoint-bounds"``.
    2. Pool ``known_designs`` and, optionally, the retained inside samples. Score every row and keep
       the best verified feasible row, or else the lowest score, as the incumbent. A feasible
       incumbent can end the search (``"existing-design"``).
    3. Unless disabled, minimize the score inside the box, starting from the incumbent or the box
       midpoint. The default solver is SciPy differential evolution with a quadratic exterior
       constraint penalty. A supplied solver receives finite placeholders and the raw constraint.
    4. Score the solver's design once more. Keep the incumbent if the new design is not a better
       verified witness.

    A design is feasible when its score is at most zero, every region accepts it, and every
    constraint residual is at most zero. A score-row cap or cancellation returns the best verified
    witness so far, or a search miss.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Regions with one shared coordinate dimension.
    options : CommonDesignOptions | None
        Search settings; ``None`` uses the defaults.

    Returns
    -------
    CommonDesignResult
        Witness or diagnostic proposal, score, bounds, outcome, and stopping reason.
        ``evaluations`` counts score rows. ``budget`` reports ``maximum_iterations``.
        Reasons: ``"no-regions"``, ``"disjoint-bounds"``, ``"existing-design"``,
        ``"score-search-disabled"``, ``"optimized-design"``, ``"search-budget-exhausted"``,
        ``"maximum-evaluations"``, and ``"cancelled"``.

    Raises
    ------
    TypeError
        A region lacks the required capability, or options has the wrong type.
    ValueError
        Region data, known designs, scores, constraints, or solver proposals are invalid.

    Notes
    -----
    Differential evolution evolves a population of designs; each trial adds a scaled difference of
    two members to a third. It needs no gradients but proves no global optimum. The incumbent rule
    keeps a verified witness when a later proposal fails, so an unsuccessful refinement cannot
    replace verified feasibility with an unverified claim.
    """
    settings = CommonDesignOptions() if options is None else options
    if not isinstance(settings, CommonDesignOptions):
        raise TypeError("options must be CommonDesignOptions or None")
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
    maximum_iterations = settings.maximum_iterations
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
    score_function = settings.score_function
    constraint_function = settings.constraint_function
    cancellation = settings.cancellation
    maximum_evaluations = settings.maximum_evaluations
    evaluations = 0
    best_design: FloatArray | None = None
    best_score = np.inf
    # Verified feasibility of best_design: score, membership, and user constraints.
    # It is computed once when the row is scored, so the incumbent is not classified again.
    best_feasible = False

    def feasibility(designs: FloatArray) -> NDArray[np.bool_]:
        """Return whether each row lies inside the common bounds and inside every region."""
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
        """Score one row within the row budget and update the incumbent.

        A verified feasible design replaces an infeasible incumbent. Among equally feasible
        designs, the lower score wins.
        """
        nonlocal evaluations, best_design, best_score, best_feasible
        if cancellation is not None and cancellation():
            raise _CommonDesignLimitError("cancelled")
        if maximum_evaluations is not None and evaluations >= maximum_evaluations:
            raise _CommonDesignLimitError("maximum-evaluations")
        evaluations += 1
        matrix = np.atleast_2d(design)
        values = (
            component_cumulative_score(
                matrix, regions, use_variant_score=settings.use_variant_score
            )
            if score_function is None
            else as_float_array(score_function(matrix), name="score_function")
        )
        flattened = values.reshape(-1)
        if flattened.size != 1 or np.any(np.isnan(flattened)):
            raise ValueError("score_function must return one score per design without NaN")
        score = float(flattened[0])
        feasible = bool(score <= 0 and feasibility(design)[0] and np.all(constraint(design) <= 0))
        if (
            best_design is None
            or (feasible and not best_feasible)
            or (feasible == best_feasible and score < best_score)
        ):
            best_design, best_score, best_feasible = np.asarray(design).copy(), score, feasible
        return score

    constraint_kwargs = dict(settings.constraint_options or {})

    def constraint(design: FloatArray) -> FloatArray:
        """Return the strict constraint residuals of one design (empty without constraints)."""
        if constraint_function is None:
            return np.empty(0, dtype=np.float64)
        return _constraint_values(constraint_function(design, **constraint_kwargs))

    def stopped_result(reason: str) -> CommonDesignResult:
        """Return the incumbent after a stop: FEASIBLE if it was verified, else SEARCH_MISS."""
        return CommonDesignResult(
            best_feasible,
            best_design,
            best_score,
            evaluations,
            lower,
            upper,
            outcome=SearchOutcome.FEASIBLE if best_feasible else SearchOutcome.SEARCH_MISS,
            reason=reason,
            budget=maximum_iterations,
        )

    # Step 2: known designs and retained inside samples.
    candidate_parts: list[FloatArray] = []
    if settings.known_designs is not None:
        candidate_parts.append(
            _candidate_matrix(settings.known_designs, lower.size, "known_designs")
        )
    if settings.check_existing_samples:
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
            best_feasible = bool(
                best_score <= 0
                and feasibility(best_design)[0]
                and np.all(constraint(best_design) <= 0)
            )
            if valid[best_index] and settings.stop_when_existing_feasible:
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

    if not settings.check_score_optimization:
        return CommonDesignResult(
            best_feasible,
            best_design,
            best_score,
            evaluations,
            lower,
            upper,
            outcome=(SearchOutcome.FEASIBLE if best_feasible else SearchOutcome.SEARCH_MISS),
            reason="existing-design" if best_feasible else "score-search-disabled",
            budget=maximum_iterations,
        )

    # Step 3: continuous score minimization inside the intersection box.
    initial_design = (
        (lower + upper) / 2 if best_design is None else np.clip(best_design, lower, upper)
    )
    solver_objective = _finite_solver_objective(objective, allow_inactive_score=True)

    if settings.score_optimizer is None:
        generator = np.random.default_rng() if settings.rng is None else settings.rng
        optimizer_kwargs = dict(settings.score_optimizer_options or {})
        optimizer_kwargs.setdefault("maxiter", maximum_iterations)
        optimizer_kwargs.setdefault("polish", True)
        optimizer_kwargs.setdefault("seed", int(generator.integers(0, np.iinfo(np.uint32).max)))

        def penalized_objective(design: FloatArray) -> float:
            """Return the finite score plus the exterior penalty of violated constraints."""
            value = solver_objective(design)
            violations = constraint(design)
            if violations.size:
                finite = finite_solver_residuals(violations[None, :])[0]
                value += settings.constraint_penalty.penalty(finite)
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
            optimization = settings.score_optimizer(
                solver_objective,
                initial_design,
                lower,
                upper,
                _finite_solver_constraint(constraint) if constraint_function is not None else None,
                **dict(settings.score_optimizer_options or {}),
            )
        except _CommonDesignLimitError as limit:
            return stopped_result(str(limit))
        if optimization.design is None:
            optimized_design = initial_design.copy()
        else:
            optimized_design = optimization.design.copy()

    # Step 4: verify the solver's design and keep the better verified witness.
    # Keep the incumbent's status from before the final scoring, which can replace best_design.
    incumbent_feasible = best_feasible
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


# ---------- subset queries


class GroupingLimitReachedError(RuntimeError):
    """Cooperative cancellation or an exact subset-query cap stopped a family search."""


@dataclass(slots=True)
class _SubsetSearch:
    """Answer common-design queries for subsets of one fixed region collection.

    A query names variant indices. The search reuses a conclusive cached answer, rejects a subset
    that contains a cached infeasible subset, or runs the configured search. It then verifies a
    claimed witness independently before caching it. Optional caps count subset queries
    (including cache hits) and actual searches separately; cancellation is checked before each.

    Attributes
    ----------
    regions : tuple[CandidateRegion, ...]
        One region per product variant.
    cache : SearchCache
        Store of conclusive answers and operation diagnostics.
    policy : CommonDesignOptions | CommonDesignFinder | None
        Configuration that identifies the search in cache keys; ``None`` for the default search.
    options : CommonDesignOptions | None
        Settings of :func:`find_common_design` and of witness verification, or ``None`` for a
        caller-supplied finder.
    finder : CommonDesignFinder | None
        Caller-supplied finder, or ``None`` for :func:`find_common_design`.
    maximum_pattern_checks, maximum_common_design_evaluations : int | None
        Optional caps on subset queries and on actual searches in this execution.
    cancellation : callable | None
        Optional predicate checked before every query and search.
    pattern_checks, common_design_evaluations : int
        Subset queries and actual searches in this execution.
    """

    regions: tuple[CandidateRegion, ...]
    cache: SearchCache
    policy: CommonDesignOptions | CommonDesignFinder | None
    options: CommonDesignOptions | None
    finder: CommonDesignFinder | None
    maximum_pattern_checks: int | None = None
    maximum_common_design_evaluations: int | None = None
    cancellation: Callable[[], bool] | None = None
    pattern_checks: int = 0
    common_design_evaluations: int = 0

    @classmethod
    def start(
        cls,
        regions: Sequence[CandidateRegion],
        common_design: CommonDesignOptions | CommonDesignFinder | None,
        cache: SearchCache | None,
        rng: np.random.Generator | None,
    ) -> _SubsetSearch:
        """Resolve the single common-design argument of a family workflow.

        ``None`` selects :func:`find_common_design` with default options seeded by ``rng``.
        A :class:`CommonDesignOptions` selects :func:`find_common_design` with those options and
        their own ``rng``. A function is a caller-supplied finder. Without ``cache``, use a new one.
        """
        if common_design is None:
            generator = np.random.default_rng() if rng is None else rng
            options: CommonDesignOptions | None = CommonDesignOptions(rng=generator)
            finder = None
        elif isinstance(common_design, CommonDesignOptions):
            options, finder = common_design, None
        elif callable(common_design):
            options, finder = None, common_design
        else:
            raise TypeError("common_design must be CommonDesignOptions, a finder, or None")
        _validate_regions(regions)
        working_cache = cache if cache is not None else SearchCache()
        return cls(tuple(regions), working_cache, common_design, options, finder)

    def problem_key(self, *problem: object) -> tuple[object, ...]:
        """Return a value snapshot of the geometry, the search policy, and extra problem parts.

        Region identity, revision, bounds, retained definition, cuts, and score function enter the
        snapshot. Options enter by value; a finder or a configured function by identity. If state
        inside a configured function changes, reset the cache explicitly.
        """
        policy = self.policy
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
                for region in self.regions
            ),
            _configuration_key(policy) if isinstance(policy, CommonDesignOptions) else id(policy),
            *problem,
        )

    def bind_cache(self, key: tuple[object, ...], owners: tuple[object, ...] = ()) -> None:
        """Bind the cache to ``key``; a different key discards the old answers."""
        self.cache.bind_problem(key, (self.regions, self.policy, *owners))

    def _check_limits(self, count: int, maximum: int | None, exhausted: str) -> None:
        """Raise GroupingLimitReachedError on cancellation or when ``count`` reached ``maximum``."""
        if self.cancellation is not None and self.cancellation():
            raise GroupingLimitReachedError("cancelled")
        if maximum is not None and count >= maximum:
            raise GroupingLimitReachedError(exhausted)

    def evaluate(self, members: tuple[int, ...]) -> CommonDesignResult:
        """Return a verified common-design result for one variant subset.

        A feasible result always carries the bounding-box intersection of its members.

        Raises
        ------
        GroupingLimitReachedError
            A cap or cancellation stops the query before work starts.
        ValueError
            A claimed witness fails bounds, membership, constraints, or the score check.
        """
        self._check_limits(
            self.pattern_checks, self.maximum_pattern_checks, "pattern-budget-exhausted"
        )
        self.pattern_checks += 1
        cache = self.cache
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
        selected = [self.regions[index] for index in members]
        if cached is not None:
            result = cached
        else:
            self._check_limits(
                self.common_design_evaluations,
                self.maximum_common_design_evaluations,
                "common-design-budget-exhausted",
            )
            self.common_design_evaluations += 1
            if self.finder is None:
                result = find_common_design(selected, self.options)
            else:
                result = self.finder(selected)
            cache.diagnostics.common_design_evaluations += 1
            cache.diagnostics.design_point_evaluations += result.evaluations
        if result.feasible:
            result = self._verified_witness(selected, result)
        cache.store_common_design(members, result)
        return result

    def _verified_witness(
        self, selected: list[CandidateRegion], result: CommonDesignResult
    ) -> CommonDesignResult:
        """Check a claimed witness and attach its recomputed score and common bounds.

        The witness must be finite, lie in the intersection box and in every region, satisfy the
        configured constraints, and have a score of at most zero. A caller-supplied finder is
        checked with the default cumulative score and no constraints.
        """
        bounds = common_bounds(selected)
        settings = self.options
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
            raise ValueError("common_design finder returned an invalid feasible witness")
        if settings is not None and settings.constraint_function is not None:
            constraints = _constraint_values(
                settings.constraint_function(design, **dict(settings.constraint_options or {}))
            )
            if np.any(constraints > 0):
                raise ValueError("common_design finder witness violates constraint_function")
        score = settings.score_function if settings is not None else None
        if score is None:
            actual_score = component_cumulative_score(
                design[None, :],
                selected,
                use_variant_score=True if settings is None else settings.use_variant_score,
            )[0]
        else:
            values = np.asarray(score(design[None, :]), dtype=np.float64).reshape(-1)
            if values.size != 1:
                raise ValueError("score_function must return one score per design")
            actual_score = values[0]
        if np.isnan(actual_score) or actual_score > 0:
            raise ValueError("common_design finder returned an invalid feasible score")
        return replace(
            result, score=float(actual_score), lower_bounds=bounds[0], upper_bounds=bounds[1]
        )


def _witness_bounds(result: CommonDesignResult) -> tuple[FloatArray, FloatArray]:
    """Return the intersection bounds that every verified feasible query result carries."""
    if result.lower_bounds is None or result.upper_bounds is None:
        raise ValueError("feasible common design has no common bounding box")
    return result.lower_bounds, result.upper_bounds
