"""Component-wise solution-space trimming and stochastic optimization.

The component SSO workflow factors a full design into disjoint component
coordinates, maintains one candidate region per component, and represents the
overall candidate as their Cartesian product.  Exploration grows all regions;
sampling, evaluation, cut generation, component selection, and trimming then
operate on aligned sample-major arrays.  Component/layout and sample indices
are zero based.  Region measures inherit geometric units; their product is the
full candidate-space measure.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord

from .box import (
    _adapt_growth,
    _change_ratio,
    _phase_indices,
    _phase_iteration_number,
    _stage_times,
    sample_box,
    trimming_order,
)
from .evaluation import DesignEvaluator, evaluate, label_evaluation
from .models import (
    BoolArray,
    Box,
    ComponentIterationRecord,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    DesignEvaluation,
    DesignLabels,
    FloatArray,
    IterationTimings,
    LeannessPolicy,
    OptimizationPhase,
    ShapeType,
    TrimmingOrderMode,
    TrimmingPasses,
    coerce_box,
)
from .regions import (
    CandidateRegion,
    CombinedRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingResult,
    sample_individual_feasible,
)

_LOGGER = logging.getLogger(__name__)

type SelectionCriterion = str | Callable[..., object]


@dataclass(frozen=True, slots=True)
class ComponentTrimResult(ImmutableArrayRecord):
    """Updated component regions, measures, selected cuts, and diagnostics.

    Tuple fields are ordered by component.  ``cuts`` contains ``None`` for a
    component that received no cut in the selected pass.  ``component_measure``
    has shape ``(n_components,)``.

    Attributes
    ----------
    regions : tuple[CandidateRegion, ...]
        Candidate regions in component order.
    component_measure : FloatArray
        Region measure for each component, in layout order.
    cuts : tuple[PlanarCut | CornerCut | None, ...]
        Selected or accumulated planar/corner cuts in component order.
    diagnostics : tuple[CutDiagnostics, ...]
        Per-cut or per-search diagnostics retained in execution order.
    """

    regions: tuple[CandidateRegion, ...]
    component_measure: FloatArray
    cuts: tuple[PlanarCut | CornerCut | None, ...]
    diagnostics: tuple[CutDiagnostics, ...] = ()


@dataclass(frozen=True, slots=True)
class CutDiagnostics:
    """Observed consequences of applying one candidate cut.

    Counts refer to the evaluated sample.  ``component_measure`` is local to
    the proposed region; ``total_measure`` is the product across components.

    Attributes
    ----------
    component_index : int
        Zero-based index of the component region to which ``cut`` applies.
    cut : PlanarCut | CornerCut
        Planar or corner cut being evaluated.
    viable_inside : int
        Number of viable samples retained by the proposed cut.
    excluded_inside : int
        Number of excluded samples remaining inside after the cut.
    excluded_removed : int
        Number of excluded samples removed by the cut.
    nonexcluded_inside : int
        Number of nonexcluded samples remaining inside.
    component_measure : float
        Region measure for each component, in layout order.
    total_measure : float
        Product of the component-region measures after the cut.
    """

    component_index: int
    cut: PlanarCut | CornerCut
    viable_inside: int
    excluded_inside: int
    excluded_removed: int
    nonexcluded_inside: int
    component_measure: float
    total_measure: float


class CutCostStrategy(Protocol):
    """Rank cuts proposed within one component; larger values are preferred."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Return a larger-is-better lexicographic ranking for one proposed cut."""
        ...


class ComponentChoiceStrategy(Protocol):
    """Rank the best proposals from different components."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Return a larger-is-better ranking for a component-level cut proposal."""
        ...


class TrimmingMethodStrategy(Protocol):
    """Generate candidate cuts for one rejected component point."""

    def __call__(
        self,
        region: CandidateRegion,
        remove: FloatArray,
        keep: FloatArray,
        slack: float,
    ) -> Sequence[PlanarCut | CornerCut]:
        """Generate type-compatible cuts that remove one rejected component point."""
        ...


class OptimalComponentChoiceStrategy(Protocol):
    """Return true when a candidate pass should replace the incumbent pass."""

    def __call__(
        self,
        incumbent: ComponentTrimResult | None,
        candidate: ComponentTrimResult,
    ) -> bool:
        """Return whether a candidate trimming pass should replace the incumbent."""
        ...


def _diagnostic_ranking(
    diagnostic: CutDiagnostics,
    selection_criteria: Sequence[SelectionCriterion],
    *,
    volume: float,
) -> tuple[float, ...]:
    """Translate named minimum-cost criteria to larger-is-better ranks."""

    values = {
        "numberinsideviable": float(diagnostic.viable_inside),
        "numberviable": float(diagnostic.viable_inside),
        "numberinsideexclude": float(diagnostic.excluded_removed),
        "numberexclude": float(diagnostic.excluded_removed),
        "numberinsidenotexclude": float(diagnostic.nonexcluded_inside),
        "volumeinsideviable": volume,
    }
    ranking: list[float] = []
    for criterion in selection_criteria:
        if callable(criterion):
            result = criterion(diagnostic)
            array = np.asarray(result, dtype=float)
            if array.size != 1 or not np.isfinite(array).all():
                raise ValueError("custom selection criteria must return one finite value")
            ranking.append(-float(array.reshape(-1)[0]))
            continue
        normalized = criterion.casefold().replace("_", "").replace("-", "")
        try:
            ranking.append(values[normalized])
        except KeyError as error:
            raise ValueError(f"unknown selection criterion: {criterion}") from error
    if not ranking:
        raise ValueError("selection_criteria must not be empty")
    return tuple(ranking)


def preserve_viable_cut_cost(
    diagnostic: CutDiagnostics,
    *,
    selection_criteria: Sequence[SelectionCriterion] | None = None,
) -> tuple[float, ...]:
    """Rank cuts lexicographically while prioritizing viable samples.

    Parameters
    ----------
    diagnostic : CutDiagnostics
        Consequences of one candidate cut.
    selection_criteria : sequence of str or callable, optional
        Named criteria or scalar custom costs.  Custom costs
        are negated because named criteria are costs while returned rankings
        use larger-is-better ordering.

    Returns
    -------
    tuple of float
        Lexicographic ranking, with larger tuples preferred.
    """

    if selection_criteria is None:
        return (
            float(diagnostic.viable_inside),
            float(diagnostic.excluded_removed),
            diagnostic.component_measure,
        )
    return _diagnostic_ranking(
        diagnostic,
        selection_criteria,
        volume=diagnostic.component_measure,
    )


def balanced_component_choice(
    diagnostic: CutDiagnostics,
    *,
    selection_criteria: Sequence[SelectionCriterion] | None = None,
) -> tuple[float, ...]:
    """Rank competing component cuts with a balanced lexicographic policy.

    The default prioritizes viable retention, then excluded removal, then total
    Cartesian measure.  ``selection_criteria`` follows
    :func:`preserve_viable_cut_cost`.

    Parameters
    ----------
    diagnostic : CutDiagnostics
        Structured diagnostic consumed by ``balanced_component_choice``.
    selection_criteria : Sequence[SelectionCriterion] | None
        Prioritized named criteria or custom scalar cost callables.

    Returns
    -------
    tuple[float, ...]
        Zero-based component index selected for each candidate row.
    """

    if selection_criteria is None:
        return (
            float(diagnostic.viable_inside),
            float(diagnostic.excluded_removed),
            diagnostic.total_measure,
        )
    return _diagnostic_ranking(
        diagnostic,
        selection_criteria,
        volume=diagnostic.total_measure,
    )


def choose_component_trim_result(
    incumbent: ComponentTrimResult | None,
    candidate: ComponentTrimResult,
    *,
    selection_criteria: Sequence[SelectionCriterion] = (
        "NumberInsideViable",
        "NumberInsideNotExclude",
    ),
) -> bool:
    """Choose whether a complete trimming pass replaces the incumbent.

    ``incumbent=None`` always accepts the candidate.  Otherwise aggregate
    diagnostics are ranked lexicographically by ``selection_criteria``.

    Returns
    -------
    bool
        True when ``candidate`` is preferred.

    Parameters
    ----------
    incumbent : ComponentTrimResult | None
        Currently selected trimming result, or ``None`` before the first candidate.
    candidate : ComponentTrimResult
        Candidate result being compared with the incumbent.
    selection_criteria : Sequence[SelectionCriterion]
        Prioritized named criteria or custom scalar cost callables.
    """

    def ranking(result: ComponentTrimResult) -> tuple[float, ...]:
        """Aggregate a pass into its configured lexicographic ranking.

        Parameters
        ----------
        result : ComponentTrimResult
            Complete trimming pass whose retained-sample counts and component
            measures are aggregated for comparison.

        Returns
        -------
        tuple[float, ...]
            Stable rank positions used to balance selections across components.
        """
        viable = float(sum(item.viable_inside for item in result.diagnostics))
        nonexcluded = float(sum(item.nonexcluded_inside for item in result.diagnostics))
        volume = float(np.prod(result.component_measure))
        values = {
            "numberinsideviable": viable,
            "numberinsidenotexclude": nonexcluded,
            "volumeinsideviable": volume,
        }
        ranked: list[float] = []
        for criterion in selection_criteria:
            if callable(criterion):
                value = np.asarray(criterion(result), dtype=float)
                if value.size != 1 or not np.isfinite(value).all():
                    raise ValueError("custom selection criteria must return one finite value")
                ranked.append(-float(value.reshape(-1)[0]))
            else:
                normalized = criterion.casefold().replace("_", "").replace("-", "")
                try:
                    ranked.append(values[normalized])
                except KeyError as error:
                    raise ValueError(f"unknown selection criterion: {criterion}") from error
        if not ranked:
            raise ValueError("selection_criteria must not be empty")
        return tuple(ranked)

    return incumbent is None or ranking(candidate) > ranking(incumbent)


def candidate_cut_method(
    region: CandidateRegion,
    remove: FloatArray,
    keep: FloatArray,
    slack: float,
    *,
    reference_designs: str = "keep",
    trimming_slack: float | None = None,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    tolerance: float | None = None,
    corners_to_test: str = "all",
    use_3d_operations: bool = False,
) -> Sequence[PlanarCut | CornerCut]:
    """Generate region-specific cuts for one rejected component point.

    ``remove`` has shape ``(component_dimension,)`` and ``keep`` has shape
    ``(n_keep, component_dimension)``.  Planar regions delegate to
    :func:`planar_trimming_candidates`, corner-removal regions delegate to
    :func:`corner_removal_candidates`, and unsupported region types return an
    empty sequence.

    Parameters
    ----------
    region : CandidateRegion
        Candidate region to query or update.
    remove : FloatArray
        Component design point(s) to remove during cut construction.
    keep : FloatArray
        Component design point(s) to keep during cut construction.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.
    reference_designs : str
        Design-variable values in the package's sample-major convention for reference designs.
    trimming_slack : float | None
        Fractional cut interpolation between rejected and retained evidence.
    consider_only_keep_in_slack : bool
        If true, only retained rows limit how far a candidate cut moves away
        from ``remove``; otherwise every row on the retained side may limit it.
    normalize_variables : bool
        If true, scale variables by their observed spans when constructing
        planar normals or corner distances.
    tolerance : float | None
        Nonnegative numerical tolerance; ``None`` selects a scale-aware default.
    corners_to_test : str
        Corner enumeration mode forwarded to corner-removal candidate generation.
    use_3d_operations : bool
        Whether to use the specialized three-dimensional cut implementation.

    Returns
    -------
    Sequence[PlanarCut | CornerCut]
        Candidate cuts proposed by the selected region-specific method.
    """

    effective_slack = slack if trimming_slack is None else trimming_slack
    points = np.vstack((np.asarray(remove, dtype=float), np.asarray(keep, dtype=float)))
    is_keep = np.arange(points.shape[0]) > 0
    if isinstance(region, PlanarRegion):
        _, planar_cuts = planar_trimming_candidates(
            points,
            0,
            is_keep,
            reference_designs=reference_designs,
            trimming_slack=effective_slack,
            consider_only_keep_in_slack=consider_only_keep_in_slack,
            normalize_variables=normalize_variables,
            tolerance=tolerance,
        )
        return planar_cuts
    if isinstance(region, CornerRemovalRegion):
        _, corner_cuts = corner_removal_candidates(
            points,
            0,
            is_keep,
            corners_to_test=corners_to_test,
            trimming_slack=effective_slack,
            consider_only_keep_in_slack=consider_only_keep_in_slack,
            normalize_variables=normalize_variables,
            use_vectorized_operations=use_3d_operations,
        )
        return corner_cuts
    return ()


def _strategy_ranking(
    strategy: CutCostStrategy | ComponentChoiceStrategy,
    diagnostic: CutDiagnostics,
    name: str,
) -> tuple[float, ...]:
    """Validate a strategy's nonempty finite lexicographic ranking."""
    ranking = strategy(diagnostic)
    if not ranking or any(not np.isfinite(value) for value in ranking):
        raise ValueError(f"{name} must return a nonempty finite tuple")
    return ranking


def planar_cut_candidates(
    remove: object,
    keep: object,
    *,
    slack: float = 0.5,
) -> tuple[PlanarCut, ...]:
    """Construct separating planes from a rejected point toward retained references.

    Parameters
    ----------
    remove : object
        Component design point(s) to remove during cut construction.
    keep : object
        Component design point(s) to keep during cut construction.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.

    Returns
    -------
    tuple[PlanarCut, ...]
        Candidate planar cuts together with their scalar selection costs.
    """

    rejected = np.asarray(remove, dtype=float)
    retained = np.asarray(keep, dtype=float)
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    if retained.shape[0] == 0:
        return ()
    center = np.mean(retained, axis=0)
    references = np.vstack((retained, center[None, :]))
    scale = np.ptp(retained, axis=0)
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    cuts: list[PlanarCut] = []
    for reference in references:
        normal = reference - rejected
        if np.linalg.norm(normal / scale) <= np.finfo(float).eps:
            continue
        anchor = rejected * slack + reference * (1 - slack)
        cuts.append(PlanarCut(anchor, normal, scale))
    return tuple(cuts)


def corner_cut_candidates(
    remove: object,
    keep: object,
    *,
    away_only: bool = True,
    slack: float = 0.5,
) -> tuple[CornerCut, ...]:
    """Construct corner-orthant cuts anchored between reject and keep center.

    Parameters
    ----------
    remove : object
        Component design point(s) to remove during cut construction.
    keep : object
        Component design point(s) to keep during cut construction.
    away_only : bool
        If true, generate only the corner directed away from the retained-row
        centroid; otherwise enumerate every orthant direction.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.

    Returns
    -------
    tuple[CornerCut, ...]
        Candidate corner cuts together with their scalar selection costs.
    """

    rejected = np.asarray(remove, dtype=float)
    retained = np.asarray(keep, dtype=float)
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if retained.shape[0] == 0:
        return ()
    center = np.mean(retained, axis=0)
    anchor = rejected * slack + center * (1 - slack)
    directions: tuple[BoolArray, ...]
    if away_only:
        directions = (rejected >= center,)
    else:
        from .regions import all_corner_directions

        directions = all_corner_directions(rejected.size)
    return tuple(CornerCut(anchor, direction) for direction in directions)


def planar_trimming_candidates(
    samples: object,
    remove_index: int,
    is_keep: object,
    *,
    reference_designs: str = "keep",
    trimming_slack: float = 0.5,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    tolerance: float | None = None,
) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
    """Return planar removal masks and definitions with every trimming option.

    Parameters
    ----------
    samples : object
        Sample-major values; the leading dimension indexes samples.
    remove_index : int
        Zero-based selector into the corresponding array or component sequence.
    is_keep : object
        Boolean mask with one entry per sample; true rows must be retained.
    reference_designs : str
        Design-variable values in the package's sample-major convention for reference designs.
    trimming_slack : float
        Fractional cut interpolation between rejected and retained evidence.
    consider_only_keep_in_slack : bool
        If true, only rows selected by ``is_keep`` limit plane displacement;
        otherwise every row on the retained side may limit it.
    normalize_variables : bool
        If true, divide planar distances by the retained rows' per-variable
        spans before constructing and positioning the cuts.
    tolerance : float | None
        Nonnegative numerical tolerance; ``None`` selects a scale-aware default.

    Returns
    -------
    tuple[BoolArray, tuple[PlanarCut, ...]]
        Planar cuts eligible for trimming and their ranking costs.
    """

    points = np.asarray(samples, dtype=float)
    keep = np.asarray(is_keep, dtype=bool).reshape(-1)
    if points.ndim != 2 or points.shape[0] == 0 or np.any(~np.isfinite(points)):
        raise ValueError("samples must be a nonempty finite matrix")
    if keep.shape != (points.shape[0],) or not np.any(keep):
        raise ValueError("is_keep must select at least one sample")
    if (
        not isinstance(remove_index, int)
        or isinstance(remove_index, bool)
        or remove_index < 0
        or remove_index >= points.shape[0]
    ):
        raise ValueError("remove_index is outside the sample rows")
    if not 0 <= trimming_slack <= 1:
        raise ValueError("trimming_slack must lie in [0, 1]")
    if not isinstance(consider_only_keep_in_slack, bool) or not isinstance(
        normalize_variables, bool
    ):
        raise TypeError("slack and normalization switches must be bool")

    retained = points[keep]
    scale = np.ptp(retained, axis=0) if normalize_variables else np.ones(points.shape[1])
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    mode = reference_designs.casefold().replace("_", "-")
    if mode == "all":
        references = np.delete(points, remove_index, axis=0)
    elif mode == "keep":
        references = retained
    elif mode in {"boundary", "boundary-center"}:
        boundary = np.unique(
            np.concatenate((np.argmin(retained, axis=0), np.argmax(retained, axis=0)))
        )
        references = retained[boundary]
    elif mode == "center":
        references = np.empty((0, points.shape[1]))
    else:
        raise ValueError(
            "reference_designs must be all, keep, boundary, boundary-center, or center"
        )
    references = np.vstack((references, np.mean(retained, axis=0)))
    remove = points[remove_index]
    normals = (references - remove) / scale
    norms = np.linalg.norm(normals, axis=1)
    normals = normals[norms > np.finfo(float).eps]
    norms = norms[norms > np.finfo(float).eps]
    normals = normals / norms[:, None]
    if points.shape[1] == 1:
        normals = np.unique(np.sign(normals), axis=0)
    if normals.shape[0] == 0:
        return np.empty((points.shape[0], 0), dtype=bool), ()

    distance = (remove - points) / scale
    dot_product = distance @ normals.T
    if tolerance is None:
        maximum = float(np.max(np.abs(distance))) if distance.size else 0.0
        offset = 10 * abs(float(np.spacing(maximum)))
    else:
        offset = float(tolerance)
        if not np.isfinite(offset):
            raise ValueError("tolerance must be finite or None")
    dot_product -= offset
    anchors = np.broadcast_to(remove, (normals.shape[0], remove.size)).copy()
    if trimming_slack < 1:
        allowed = dot_product <= 0
        if consider_only_keep_in_slack:
            allowed &= keep[:, None]
        allowed_distance = np.where(allowed, -dot_product, np.inf)
        slack_per_plane = np.min(allowed_distance, axis=0)
        slack_per_plane = np.where(np.isfinite(slack_per_plane), slack_per_plane, 0.0)
        displacement = (1 - trimming_slack) * slack_per_plane
        dot_product += displacement
        anchors += normals * displacement[:, None] * scale
    cuts = tuple(
        PlanarCut(anchor, normal, scale) for anchor, normal in zip(anchors, normals, strict=True)
    )
    return np.asarray(dot_product > 0, dtype=bool), cuts


def corner_removal_candidates(
    samples: object,
    remove_index: int,
    is_keep: object,
    *,
    corners_to_test: str = "all",
    trimming_slack: float = 0.5,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    use_vectorized_operations: bool = True,
) -> tuple[BoolArray, tuple[CornerCut, ...]]:
    """Return corner-removal masks and anchors with every trimming option.

    Parameters
    ----------
    samples : object
        Sample-major values; the leading dimension indexes samples.
    remove_index : int
        Zero-based selector into the corresponding array or component sequence.
    is_keep : object
        Boolean mask with one entry per sample; true rows must be retained.
    corners_to_test : str
        Corner enumeration mode, such as testing all corners or a restricted subset.
    trimming_slack : float
        Fractional cut interpolation between rejected and retained evidence.
    consider_only_keep_in_slack : bool
        If true, only rows selected by ``is_keep`` limit corner displacement;
        otherwise every row outside a proposed corner may limit it.
    normalize_variables : bool
        If true, divide corner distances by each variable's full sample span
        when determining limiting dimensions and slack.
    use_vectorized_operations : bool
        Whether to classify all candidate corners in one vectorized operation.

    Returns
    -------
    tuple[BoolArray, tuple[CornerCut, ...]]
        Per-corner removal mask and the corresponding corner cuts.
    """

    points = np.asarray(samples, dtype=float)
    keep = np.asarray(is_keep, dtype=bool).reshape(-1)
    if points.ndim != 2 or points.shape[0] == 0 or np.any(~np.isfinite(points)):
        raise ValueError("samples must be a nonempty finite matrix")
    if keep.shape != (points.shape[0],) or not np.any(keep):
        raise ValueError("is_keep must select at least one sample")
    if (
        not isinstance(remove_index, int)
        or isinstance(remove_index, bool)
        or remove_index < 0
        or remove_index >= points.shape[0]
    ):
        raise ValueError("remove_index is outside the sample rows")
    if not 0 <= trimming_slack <= 1:
        raise ValueError("trimming_slack must lie in [0, 1]")
    if not all(
        isinstance(value, bool)
        for value in (
            consider_only_keep_in_slack,
            normalize_variables,
            use_vectorized_operations,
        )
    ):
        raise TypeError("corner trimming switches must be bool")
    del use_vectorized_operations  # NumPy's vectorized path is always canonical.

    remove = points[remove_index]
    mode = corners_to_test.casefold().replace("_", "-")
    if mode == "all":
        from .regions import all_corner_directions

        directions = np.asarray(all_corner_directions(points.shape[1]), dtype=bool)
    elif mode == "away":
        directions = (remove >= np.mean(points[keep], axis=0))[None, :]
    else:
        raise ValueError("corners_to_test must be all or away")
    sign = np.where(directions, -1.0, 1.0)
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    scale = upper - lower if normalize_variables else np.ones(points.shape[1])
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    anchors = np.broadcast_to(remove, directions.shape).copy()

    def distances(current_anchors: FloatArray) -> tuple[FloatArray, np.ndarray]:
        """Return cut distances and their limiting dimensions.

        Parameters
        ----------
        current_anchors : FloatArray
            Row-aligned collection of current anchors.

        Returns
        -------
        tuple[FloatArray, np.ndarray]
            Per-sample/cut distances and limiting-dimension indices.
        """
        per_dimension = (
            (points[:, None, :] - current_anchors[None, :, :])
            * sign[None, :, :]
            / scale[None, None, :]
        )
        return np.max(per_dimension, axis=2), np.argmax(per_dimension, axis=2)

    maximum_distance, limiting_dimension = distances(anchors)
    if trimming_slack < 1:
        slack_to_bound = (upper - remove) * (sign > 0) + (remove - lower) * (sign < 0)
        allowed_sample = maximum_distance >= 0
        if consider_only_keep_in_slack:
            allowed_sample &= keep[:, None]
        allowed_slack = np.empty(directions.shape, dtype=float)
        for candidate in range(directions.shape[0]):
            for dimension in range(points.shape[1]):
                relevant = allowed_sample[:, candidate] & (
                    limiting_dimension[:, candidate] == dimension
                )
                available = (
                    float(np.min(maximum_distance[relevant, candidate])) * scale[dimension]
                    if np.any(relevant)
                    else np.inf
                )
                allowed_slack[candidate, dimension] = min(
                    available,
                    slack_to_bound[candidate, dimension],
                )
        allowed_slack = np.where(np.isfinite(allowed_slack), allowed_slack, 0.0)
        anchors = remove + (1 - trimming_slack) * allowed_slack * sign
        maximum_distance, _ = distances(anchors)
    cuts = tuple(
        CornerCut(anchor, direction) for anchor, direction in zip(anchors, directions, strict=True)
    )
    return np.asarray(maximum_distance < 0, dtype=bool), cuts


def _append_cuts(
    region: CandidateRegion,
    cuts: Sequence[PlanarCut | CornerCut],
    definition: RegionDefinition,
    *,
    prune_redundant: bool = True,
    detailed_redundancy: bool = True,
) -> CandidateRegion | None:
    """Append type-compatible cuts to a region, or return ``None``."""
    if not cuts:
        return None
    if isinstance(region, PlanarRegion) and all(isinstance(cut, PlanarCut) for cut in cuts):
        return region.updated(
            tuple(cuts),  # type: ignore[arg-type]
            definition,
            prune_redundant=prune_redundant,
            detailed_redundancy=detailed_redundancy,
        )
    if isinstance(region, CornerRemovalRegion) and all(isinstance(cut, CornerCut) for cut in cuts):
        return region.updated(
            tuple(cuts),  # type: ignore[arg-type]
            definition,
            prune_redundant=prune_redundant,
        )
    return None


def _append_cut(
    region: CandidateRegion,
    cut: PlanarCut | CornerCut,
    definition: RegionDefinition,
    *,
    prune_redundant: bool = True,
    detailed_redundancy: bool = True,
) -> CandidateRegion | None:
    """Append a type-compatible cut to a region, or return ``None``."""
    return _append_cuts(
        region,
        (cut,),
        definition,
        prune_redundant=prune_redundant,
        detailed_redundancy=detailed_redundancy,
    )


def _candidate_selection(
    candidate_count: int,
    ineligible: object | None,
    criteria: Sequence[SelectionCriterion],
    cost: Callable[[SelectionCriterion, np.ndarray], FloatArray],
) -> int | None:
    """Select the lowest lexicographic cost among eligible candidates."""
    if candidate_count == 0:
        return None
    unavailable = (
        np.zeros(candidate_count, dtype=bool)
        if ineligible is None
        else np.asarray(ineligible, dtype=bool).reshape(-1)
    )
    if unavailable.shape != (candidate_count,):
        raise ValueError("ineligible_candidate must have one value per candidate")
    tied = np.ones(candidate_count, dtype=bool) if np.all(unavailable) else ~unavailable
    for criterion in criteria:
        active = np.flatnonzero(tied)
        if active.size <= 1:
            break
        values = np.asarray(cost(criterion, active), dtype=float).reshape(-1)
        if values.shape != (active.size,) or np.any(~np.isfinite(values)):
            raise ValueError("selection criteria must return one finite cost per candidate")
        keep = values == np.min(values)
        tied[active] = keep
    selected = np.flatnonzero(tied)
    return None if selected.size == 0 else int(selected[0])


def _sample_region_measure(points: FloatArray, selected: BoolArray) -> float:
    """Estimate selected-region bounding volume times selected row fraction."""
    if not np.any(selected):
        return 0.0
    lower = np.min(points[selected], axis=0)
    upper = np.max(points[selected], axis=0)
    in_box = np.all((points >= lower) & (points <= upper), axis=1)
    density = float(int(np.count_nonzero(selected)) / max(1, int(np.count_nonzero(in_box))))
    return density * float(np.prod(upper - lower))


def component_trimming_cost(
    samples: object,
    is_viable: object,
    is_exclude: object,
    is_inside_component: object,
    is_inside_all: object,
    removal_candidates: object,
    ineligible_candidate: object | None = None,
    *,
    selection_criteria: Sequence[SelectionCriterion] = (
        "NumberInsideViable",
        "NumberInsideExclude",
        "NumberExclude",
        "NumberViable",
        "NumberInsideNotExclude",
    ),
) -> int | None:
    """Choose one component-local removal using prioritized named criteria.

    Parameters
    ----------
    samples : object
        Sample-major values; the leading dimension indexes samples.
    is_viable : object
        Boolean mask identifying viable sample rows.
    is_exclude : object
        Boolean mask identifying sample rows eligible for exclusion.
    is_inside_component : object
        One-dimensional Boolean membership mask with shape ``(n_samples,)``
        for the component being trimmed.
    is_inside_all : object
        Boolean mask identifying rows inside every component region.
    removal_candidates : object
        Ordered removal candidates retained for downstream processing.
    ineligible_candidate : object | None
        Boolean mask with one entry per removal candidate; ``None`` creates an
        all-false mask so every candidate is eligible.
    selection_criteria : Sequence[SelectionCriterion]
        Prioritized named criteria or custom scalar cost callables.

    Returns
    -------
    int | None
        Zero-based index of the selected removal candidate, or ``None`` when
        no candidates exist.
    """

    points = np.asarray(samples, dtype=float)
    viable = np.asarray(is_viable, dtype=bool).reshape(-1)
    exclude = np.asarray(is_exclude, dtype=bool).reshape(-1)
    inside_component = np.asarray(is_inside_component, dtype=bool).reshape(-1)
    inside_all = np.asarray(is_inside_all, dtype=bool).reshape(-1)
    removal = np.asarray(removal_candidates, dtype=bool)
    rows = points.shape[0] if points.ndim == 2 else -1
    if rows < 0 or any(
        value.shape != (rows,) for value in (viable, exclude, inside_component, inside_all)
    ):
        raise ValueError("sample masks must match the sample matrix")
    if removal.ndim == 1:
        removal = removal[:, None]
    if removal.ndim != 2 or removal.shape[0] != rows:
        raise ValueError("removal_candidates must contain one row per sample")

    def cost(criterion: SelectionCriterion, active: np.ndarray) -> FloatArray:
        """Return candidate costs for the active selection criterion.

        Parameters
        ----------
        criterion : SelectionCriterion
            Strategy identifier selecting the criterion behavior.
        active : np.ndarray
            One-dimensional zero-based indices of candidates still tied under
            preceding criteria.

        Returns
        -------
        FloatArray
            One cost per active candidate under the requested criterion.
        """
        current = removal[:, active]
        if callable(criterion):
            return np.asarray(
                criterion(
                    points,
                    viable,
                    exclude,
                    inside_component,
                    inside_all,
                    current,
                ),
                dtype=float,
            )
        name = criterion.casefold().replace("_", "")
        if name == "numberinsideviable":
            return -np.sum((viable & inside_all)[:, None] & ~current, axis=0)
        if name == "numberviable":
            return -np.sum((viable & inside_component)[:, None] & ~current, axis=0)
        if name == "numberinsideexclude":
            return -np.sum((exclude & inside_all)[:, None] & current, axis=0)
        if name == "numberexclude":
            return -np.sum((exclude & inside_component)[:, None] & current, axis=0)
        if name == "numberinsidenotexclude":
            return -np.sum((inside_component & ~exclude)[:, None] & ~current, axis=0)
        if name == "volumeinsideviable":
            return np.asarray(
                [
                    -_sample_region_measure(points, viable & inside_all & ~current[:, index])
                    for index in range(current.shape[1])
                ]
            )
        raise ValueError(f"unknown selection criterion: {criterion}")

    return _candidate_selection(
        removal.shape[1],
        ineligible_candidate,
        selection_criteria,
        cost,
    )


def component_trimming_component_choice(
    samples: object,
    component_indices: Sequence[object],
    is_viable: object,
    is_exclude: object,
    is_inside_component: object,
    component_removal: object,
    ineligible_candidate: object | None = None,
    *,
    selection_criteria: Sequence[SelectionCriterion] = (
        "NumberInsideViable",
        "NumberInsideExclude",
        "NumberExclude",
        "NumberViable",
        "NumberInsideNotExclude",
    ),
) -> int | None:
    """Choose which component should perform a proposed removal.

    Parameters
    ----------
    samples : object
        Sample-major values; the leading dimension indexes samples.
    component_indices : Sequence[object]
        Zero-based selector into the corresponding array or component sequence.
    is_viable : object
        Boolean mask identifying viable sample rows.
    is_exclude : object
        Boolean mask identifying sample rows eligible for exclusion.
    is_inside_component : object
        Boolean matrix with shape ``(n_samples, n_components)``.
    component_removal : object
        Component data in layout order.
    ineligible_candidate : object | None
        Boolean mask with one entry per component candidate; ``None`` creates
        an all-false mask so every component is eligible.
    selection_criteria : Sequence[SelectionCriterion]
        Prioritized named criteria or custom scalar cost callables.

    Returns
    -------
    int | None
        Component index selected for the next trimming action.
    """

    points = np.asarray(samples, dtype=float)
    viable = np.asarray(is_viable, dtype=bool).reshape(-1)
    exclude = np.asarray(is_exclude, dtype=bool).reshape(-1)
    inside_component = np.asarray(is_inside_component, dtype=bool)
    removal = np.asarray(component_removal, dtype=bool)
    rows = points.shape[0] if points.ndim == 2 else -1
    if (
        rows < 0
        or viable.shape != (rows,)
        or exclude.shape != (rows,)
        or inside_component.ndim != 2
        or inside_component.shape[0] != rows
        or removal.shape != inside_component.shape
        or len(component_indices) != inside_component.shape[1]
    ):
        raise ValueError("component arrays must have compatible sample and component shapes")
    inside_all = np.all(inside_component, axis=1)

    def cost(criterion: SelectionCriterion, active: np.ndarray) -> FloatArray:
        """Return candidate costs for the active selection criterion.

        Parameters
        ----------
        criterion : SelectionCriterion
            Strategy identifier selecting the criterion behavior.
        active : np.ndarray
            One-dimensional zero-based indices of candidates still tied under
            preceding criteria.

        Returns
        -------
        FloatArray
            One cost per active candidate under the requested criterion.
        """
        current_inside = inside_component[:, active]
        current_removal = removal[:, active]
        if callable(criterion):
            selected_indices = tuple(component_indices[index] for index in active)
            return np.asarray(
                criterion(
                    points,
                    selected_indices,
                    viable,
                    exclude,
                    current_inside,
                    current_removal,
                ),
                dtype=float,
            )
        name = criterion.casefold().replace("_", "")
        if name == "numberinsideviable":
            return -np.sum((viable & inside_all)[:, None] & ~current_removal, axis=0)
        if name == "numberviable":
            return -np.sum(viable[:, None] & current_inside & ~current_removal, axis=0)
        if name == "numberinsideexclude":
            return -np.sum((exclude & inside_all)[:, None] & current_removal, axis=0)
        if name == "numberexclude":
            return -np.sum(exclude[:, None] & current_inside & current_removal, axis=0)
        if name == "numberinsidenotexclude":
            return -np.sum(current_inside & (~exclude)[:, None] & ~current_removal, axis=0)
        if name == "volumeinsideviable":
            return np.asarray(
                [
                    -_sample_region_measure(
                        points,
                        viable & inside_all & ~current_removal[:, index],
                    )
                    for index in range(current_removal.shape[1])
                ]
            )
        raise ValueError(f"unknown selection criterion: {criterion}")

    return _candidate_selection(
        removal.shape[1],
        ineligible_candidate,
        selection_criteria,
        cost,
    )


def component_trimming_optimal_choice(
    samples: object,
    component_indices: Sequence[object],
    is_viable: object,
    is_exclude: object,
    is_inside_component: Sequence[object],
    *,
    selection_criteria: Sequence[SelectionCriterion] = (
        "NumberInsideViable",
        "NumberInsideNotExclude",
    ),
) -> int | None:
    """Select the best complete component-trimming pass by prioritized criteria.

    Parameters
    ----------
    samples : object
        Sample-major values; the leading dimension indexes samples.
    component_indices : Sequence[object]
        Zero-based selector into the corresponding array or component sequence.
    is_viable : object
        Boolean mask identifying viable sample rows.
    is_exclude : object
        Boolean mask identifying sample rows eligible for exclusion.
    is_inside_component : Sequence[object]
        One Boolean ``(n_samples, n_components)`` matrix per trimming-pass candidate.
    selection_criteria : Sequence[SelectionCriterion]
        Prioritized named criteria or custom scalar cost callables.

    Returns
    -------
    int | None
        Index of the best eligible trimming candidate.
    """

    points = np.asarray(samples, dtype=float)
    viable = np.asarray(is_viable, dtype=bool).reshape(-1)
    exclude = np.asarray(is_exclude, dtype=bool).reshape(-1)
    rows = points.shape[0] if points.ndim == 2 else -1
    candidates = tuple(np.asarray(value, dtype=bool) for value in is_inside_component)
    if rows < 0 or viable.shape != (rows,) or exclude.shape != (rows,):
        raise ValueError("sample masks must match the sample matrix")
    if any(
        value.ndim != 2 or value.shape[0] != rows or value.shape[1] != len(component_indices)
        for value in candidates
    ):
        raise ValueError("each candidate must contain one membership column per component")
    inside_all = (
        np.column_stack([np.all(candidate, axis=1) for candidate in candidates])
        if candidates
        else np.empty((rows, 0), dtype=bool)
    )
    ineligible = ~np.any(inside_all, axis=0)

    def cost(criterion: SelectionCriterion, active: np.ndarray) -> FloatArray:
        """Return candidate costs for the active selection criterion.

        Parameters
        ----------
        criterion : SelectionCriterion
            Strategy identifier selecting the criterion behavior.
        active : np.ndarray
            One-dimensional zero-based indices of candidates still tied under
            preceding criteria.

        Returns
        -------
        FloatArray
            One cost per active candidate under the requested criterion.
        """
        current = inside_all[:, active]
        if callable(criterion):
            selected = tuple(candidates[index] for index in active)
            return np.asarray(
                criterion(points, component_indices, viable, exclude, selected),
                dtype=float,
            )
        name = criterion.casefold().replace("_", "")
        if name == "numberinsideviable":
            return -np.sum(viable[:, None] & current, axis=0)
        if name == "numberinsidenotexclude":
            return -np.sum((~exclude)[:, None] & current, axis=0)
        if name == "volumeinsideviable":
            return np.asarray(
                [
                    -_sample_region_measure(points, viable & current[:, index])
                    for index in range(current.shape[1])
                ]
            )
        raise ValueError(f"unknown selection criterion: {criterion}")

    return _candidate_selection(len(candidates), ineligible, selection_criteria, cost)


def _component_trim_pass(
    points: FloatArray,
    viable: BoolArray,
    column: np.ndarray,
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    anchor: int | None,
    *,
    slack: float,
    cut_cost: CutCostStrategy,
    component_choice: ComponentChoiceStrategy,
    trimming_method: TrimmingMethodStrategy,
    prune_redundant: bool,
    detailed_redundancy: bool,
) -> tuple[ComponentTrimResult, tuple[int, int, float], BoolArray]:
    """Run one greedy order/anchor pass and return its ranking and mask."""
    current = list(regions)
    selected_cuts: list[PlanarCut | CornerCut | None] = [None] * len(regions)
    selected_diagnostics: list[CutDiagnostics] = []
    for remove_index in column:
        combined_inside = np.ones(points.shape[0], dtype=bool)
        for region, indices in zip(current, layout.indices, strict=True):
            combined_inside &= region.classify(points[:, indices]).is_inside
        if not combined_inside[remove_index]:
            continue
        component_proposals: list[
            tuple[CandidateRegion, int, PlanarCut | CornerCut, CutDiagnostics]
        ] = []
        for component, (region, indices) in enumerate(zip(current, layout.indices, strict=True)):
            local = points[:, indices]
            keep = local[combined_inside & viable]
            cuts = trimming_method(region, local[remove_index], keep, slack)
            definition = RegionDefinition(local, viable)
            proposal_best: tuple[float, ...] | None = None
            proposal_region: CandidateRegion | None = None
            proposal_cut: PlanarCut | CornerCut | None = None
            proposal_diagnostic: CutDiagnostics | None = None
            for cut in cuts:
                proposal = _append_cut(
                    region,
                    cut,
                    definition,
                    prune_redundant=prune_redundant,
                    detailed_redundancy=detailed_redundancy,
                )
                if proposal is None:
                    continue
                component_inside = proposal.classify(local).is_inside
                if anchor is not None and not component_inside[anchor]:
                    continue
                inside = combined_inside & component_inside
                viable_kept = int(np.count_nonzero(component_inside & viable))
                excluded_inside = int(np.count_nonzero(inside & ~viable))
                excluded_removed = int(np.count_nonzero(~inside & ~viable))
                nonexcluded_inside = int(np.count_nonzero(inside)) - excluded_inside
                proposal_measure = _numeric_region_measure(proposal)
                total_measure = float(
                    np.prod(
                        [
                            proposal_measure
                            if index == component
                            else _numeric_region_measure(item)
                            for index, item in enumerate(current)
                        ]
                    )
                )
                diagnostic = CutDiagnostics(
                    component,
                    cut,
                    viable_kept,
                    excluded_inside,
                    excluded_removed,
                    nonexcluded_inside,
                    proposal_measure,
                    total_measure,
                )
                ranking = _strategy_ranking(cut_cost, diagnostic, "cut_cost")
                if proposal_best is None or ranking > proposal_best:
                    proposal_best = ranking
                    proposal_region = proposal
                    proposal_cut = cut
                    proposal_diagnostic = diagnostic
            if (
                proposal_region is not None
                and proposal_cut is not None
                and proposal_diagnostic is not None
            ):
                component_proposals.append(
                    (proposal_region, component, proposal_cut, proposal_diagnostic)
                )
        if component_proposals:
            chosen = max(
                component_proposals,
                key=lambda item: _strategy_ranking(
                    component_choice,
                    item[3],
                    "component_choice",
                ),
            )
            proposal_region, proposal_component, proposal_cut, diagnostic = chosen
            current[proposal_component] = proposal_region
            selected_cuts[proposal_component] = proposal_cut
            selected_diagnostics.append(diagnostic)
    combined_inside = np.ones(points.shape[0], dtype=bool)
    for region, indices in zip(current, layout.indices, strict=True):
        combined_inside &= region.classify(points[:, indices]).is_inside
    ranking = (
        int(np.count_nonzero(combined_inside & viable)),
        int(np.count_nonzero(~combined_inside & ~viable)),
        float(np.prod([_numeric_region_measure(region) for region in current])),
    )
    candidate = ComponentTrimResult(
        tuple(current),
        np.asarray([_numeric_region_measure(region) for region in current], dtype=float),
        tuple(selected_cuts),
        tuple(selected_diagnostics),
    )
    return candidate, ranking, combined_inside


def trim_components(
    samples: object,
    is_viable: object,
    order: object,
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    *,
    slack: float = 0.5,
    cut_cost: CutCostStrategy = preserve_viable_cut_cost,
    component_choice: ComponentChoiceStrategy = balanced_component_choice,
    trimming_method: TrimmingMethodStrategy = candidate_cut_method,
    optimal_choice: OptimalComponentChoiceStrategy | None = None,
    passes: TrimmingPasses = TrimmingPasses.REDUCED,
    prune_redundant: bool = True,
    detailed_redundancy: bool = True,
) -> ComponentTrimResult:
    """Greedily trim a Cartesian product of component regions.

    Parameters
    ----------
    samples : array-like, shape (n_samples, layout.dimension)
        Evaluated full designs.
    is_viable : array-like of bool, shape (n_samples,)
        Designs to preserve when selecting cuts.
    order : array-like of int, shape (n_remove,) or (n_remove, n_orders)
        Zero-based rejected-sample orders.
    regions : sequence of CandidateRegion
        Current regions ordered like ``layout.indices``.
    layout : ComponentLayout
        Disjoint full-design variable mapping.
    slack : float, default=0.5
        Cut displacement between rejected and retained evidence.
    cut_cost, component_choice, trimming_method, optimal_choice : callable
        Injectable policies for cut generation and lexicographic selection.
    passes : TrimmingPasses, default=TrimmingPasses.REDUCED
        Single, reduced-anchor, or full-anchor pass policy.
    prune_redundant : bool, default=True
        Whether region updates remove cuts made redundant by other cuts.
    detailed_redundancy : bool, default=True
        Whether cadence-triggered pruning may run the detailed redundancy
        check for planar cuts.

    Returns
    -------
    ComponentTrimResult
        Best immutable region tuple, measures, cuts, and cut diagnostics.
    """

    points = np.asarray(samples, dtype=float)
    viable = np.asarray(is_viable, dtype=bool)
    removal = np.asarray(order, dtype=int)
    if points.ndim != 2 or points.shape[1] != layout.dimension:
        raise ValueError("samples have the wrong dimension")
    if viable.shape != (points.shape[0],):
        raise ValueError("is_viable must have one value per sample")
    if removal.ndim == 1:
        removal = removal[:, None]
    if isinstance(passes, str):
        passes = TrimmingPasses(passes.casefold().replace("-", "_"))
    if len(regions) != len(layout.indices):
        raise ValueError("regions and layout must have equal component counts")
    best_regions = tuple(regions)
    best_score = (-1, -1, -np.inf)
    best_cuts: tuple[PlanarCut | CornerCut | None, ...] = tuple(None for _ in regions)
    best_diagnostics: tuple[CutDiagnostics, ...] = ()
    best_result: ComponentTrimResult | None = None
    if removal.shape[1] == 0:
        measures = np.asarray([region.measure for region in best_regions], dtype=float)
        return ComponentTrimResult(best_regions, measures, best_cuts, best_diagnostics)
    initial_inside = np.ones(points.shape[0], dtype=bool)
    for region, indices in zip(regions, layout.indices, strict=True):
        initial_inside &= region.classify(points[:, indices]).is_inside
    anchors = np.flatnonzero(viable & initial_inside)
    processed_anchors = np.zeros(anchors.size, dtype=bool)
    anchor: int | None = None
    while True:
        anchor_best_inside: BoolArray | None = None
        anchor_best_score = (-1, -1, -np.inf)
        for column in removal.T:
            candidate_result, ranking, combined_inside = _component_trim_pass(
                points,
                viable,
                column,
                regions,
                layout,
                anchor,
                slack=slack,
                cut_cost=cut_cost,
                component_choice=component_choice,
                trimming_method=trimming_method,
                prune_redundant=prune_redundant,
                detailed_redundancy=detailed_redundancy,
            )
            if ranking > anchor_best_score:
                anchor_best_score = ranking
                anchor_best_inside = combined_inside
            replace_best = (
                ranking > best_score
                if optimal_choice is None
                else optimal_choice(best_result, candidate_result)
            )
            if not isinstance(replace_best, (bool, np.bool_)):
                raise TypeError("optimal_choice must return bool")
            if replace_best:
                best_regions = candidate_result.regions
                best_score = ranking
                best_cuts = candidate_result.cuts
                best_diagnostics = candidate_result.diagnostics
                best_result = candidate_result
        if passes is TrimmingPasses.SINGLE or anchors.size == 0:
            break
        if passes is TrimmingPasses.REDUCED and anchor_best_inside is not None:
            processed_anchors |= anchor_best_inside[anchors]
        if anchor is not None:
            processed_anchors[np.flatnonzero(anchors == anchor)] = True
        next_anchor = np.flatnonzero(~processed_anchors)
        if next_anchor.size == 0:
            break
        anchor = int(anchors[next_anchor[0]])
    measures = np.asarray([region.measure for region in best_regions], dtype=float)
    return ComponentTrimResult(best_regions, measures, best_cuts, best_diagnostics)


def _select_leanness_removal(
    removal_candidate: BoolArray,
    inside_all_keep: BoolArray,
) -> tuple[BoolArray, BoolArray]:
    """Select the candidate removals that are useful and preserve kept samples.

    A candidate removal is
    performed only when it removes at least one sample outside
    ``inside_all_keep`` and removes no sample inside it.

    Parameters
    ----------
    removal_candidate : numpy.ndarray of bool, shape (n_samples, n_candidates)
        Column ``j`` marks the samples that candidate ``j`` would remove.
    inside_all_keep : numpy.ndarray of bool, shape (n_samples,)
        Samples currently inside every component that must be kept.

    Returns
    -------
    tuple of numpy.ndarray of bool
        ``(perform_removal, trim_removal)``: the candidates that may be applied
        (shape ``(n_candidates,)``) and the union of the samples they remove
        (shape ``(n_samples,)``).
    """

    wanted = np.any(removal_candidate & ~inside_all_keep[:, None], axis=0)
    can_be_removed = ~np.any(removal_candidate & inside_all_keep[:, None], axis=0)
    perform_removal = can_be_removed & wanted
    trim_removal = np.any(removal_candidate[:, perform_removal], axis=1)
    return perform_removal, trim_removal


def component_trimming_leanness(
    samples: object,
    is_keep: object,
    order: object,
    component_indices: ComponentLayout | Sequence[object],
    regions: Sequence[CandidateRegion],
    *,
    trimming_method: TrimmingMethodStrategy = candidate_cut_method,
    slack: float = 0.5,
    prune_redundant: bool = True,
    detailed_redundancy: bool = True,
) -> tuple[CandidateRegion, ...]:
    """Remove unsupported component geometry while preserving kept samples.

    Returns a region tuple in component order.  ``component_indices`` may be a
    validated layout or a sequence of zero-based index arrays.

    Each rejected sample that is still inside every component is offered to
    every component in turn.  For a component, every proposed cut that would
    remove at least one non-kept sample and no kept sample is applied, and the
    union of what those cuts remove leaves the component.  Cuts that would
    remove a kept sample are never applied, so when no safe cut exists for a
    rejected sample nothing is trimmed for it.  This is the hard leanness guarantee.

    Parameters
    ----------
    samples : object
        Sample-major values; the leading dimension indexes samples.
    is_keep : object
        Boolean mask with one entry per sample; true rows must be retained.
    order : object
        Zero-based sample-priority order used when computing leanness.  A
        two-dimensional order uses its first column only; leanness takes a
        single removal order.
    component_indices : ComponentLayout | Sequence[object]
        Zero-based selector into the corresponding array or component sequence.
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    trimming_method : TrimmingMethodStrategy
        Strategy identifier selecting the trimming method behavior.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.
    prune_redundant : bool
        Whether region updates remove cuts made redundant by other cuts.
    detailed_redundancy : bool
        Whether cadence-triggered pruning may run the detailed redundancy check
        for planar cuts.

    Returns
    -------
    tuple[CandidateRegion, ...]
        Leaner candidate region for each component, in component order.

    Raises
    ------
    ValueError
        If the samples, mask, order, or region count are inconsistent.
    """

    return _component_leanness_pass(
        samples,
        is_keep,
        order,
        component_indices,
        regions,
        trimming_method=trimming_method,
        slack=slack,
        prune_redundant=prune_redundant,
        detailed_redundancy=detailed_redundancy,
        collect_diagnostics=False,
    )[0]


def _component_leanness_pass(
    samples: object,
    is_keep: object,
    order: object,
    component_indices: ComponentLayout | Sequence[object],
    regions: Sequence[CandidateRegion],
    *,
    trimming_method: TrimmingMethodStrategy = candidate_cut_method,
    slack: float = 0.5,
    prune_redundant: bool = True,
    detailed_redundancy: bool = True,
    collect_diagnostics: bool = True,
) -> tuple[tuple[CandidateRegion, ...], tuple[CutDiagnostics, ...]]:
    """Run leanness trimming and report the regions plus per-cut diagnostics.

    Implements :func:`component_trimming_leanness`; the public wrapper drops the
    diagnostics and
    skips the region-measure work needed to build them.
    """

    points = np.asarray(samples, dtype=float)
    if points.ndim != 2:
        raise ValueError("samples must be a matrix")
    layout = (
        component_indices
        if isinstance(component_indices, ComponentLayout)
        else ComponentLayout(
            tuple(np.asarray(index, dtype=int) for index in component_indices),
            points.shape[1],
        )
    )
    keep = np.asarray(is_keep, dtype=bool)
    if keep.shape != (points.shape[0],):
        raise ValueError("is_keep must have one value per sample")
    removal = np.asarray(order, dtype=int)
    if removal.ndim == 2:
        removal = removal[:, 0] if removal.shape[1] else removal.reshape(0)
    if removal.ndim != 1:
        raise ValueError("order must be one- or two-dimensional")
    current = list(regions)
    if len(current) != len(layout.indices):
        raise ValueError("regions and layout must have equal component counts")
    if removal.size == 0:
        return tuple(current), ()
    diagnostics: list[CutDiagnostics] = []
    locals_ = [points[:, indices] for indices in layout.indices]
    inside_component = np.column_stack(
        [region.classify(local).is_inside for region, local in zip(current, locals_, strict=True)]
    )
    inside_all = np.all(inside_component, axis=1)
    inside_all_keep = inside_all & keep
    definitions = [RegionDefinition(local, keep) for local in locals_]
    keep_points = [local[inside_all_keep] for local in locals_]
    for remove_index in removal:
        if not inside_all[remove_index]:
            continue
        for component, local in enumerate(locals_):
            if not inside_component[remove_index, component]:
                continue
            region = current[component]
            cuts = trimming_method(region, local[remove_index], keep_points[component], slack)
            proposals: list[tuple[PlanarCut | CornerCut, CandidateRegion, BoolArray]] = []
            for cut in cuts:
                proposal = _append_cut(
                    region,
                    cut,
                    definitions[component],
                    prune_redundant=prune_redundant,
                    detailed_redundancy=detailed_redundancy,
                )
                if proposal is None:
                    continue
                removed = inside_component[:, component] & ~proposal.classify(local).is_inside
                proposals.append((cut, proposal, removed))
            if not proposals:
                continue
            candidate_matrix = np.column_stack([removed for _, _, removed in proposals])
            perform_removal, trim_removal = _select_leanness_removal(
                candidate_matrix,
                inside_all_keep,
            )
            if not np.any(trim_removal):
                continue
            performed = [
                proposal for proposal, flag in zip(proposals, perform_removal, strict=True) if flag
            ]
            updated = _append_cuts(
                region,
                [cut for cut, _, _ in performed],
                definitions[component],
                prune_redundant=prune_redundant,
                detailed_redundancy=detailed_redundancy,
            )
            if updated is None:
                continue
            component_inside = inside_component[:, component]
            if collect_diagnostics:
                diagnostics.extend(
                    _leanness_diagnostics(
                        component,
                        performed_cut,
                        performed_region,
                        inside_all & ~performed_removed,
                        keep,
                        component_inside & ~performed_removed,
                        current,
                    )
                    for performed_cut, performed_region, performed_removed in performed
                )
            current[component] = updated
            inside_component[trim_removal, component] = False
            inside_all[trim_removal] = False
    return tuple(current), tuple(diagnostics)


def _leanness_diagnostics(
    component: int,
    cut: PlanarCut | CornerCut,
    proposal: CandidateRegion,
    inside: BoolArray,
    keep: BoolArray,
    component_inside: BoolArray,
    regions: Sequence[CandidateRegion],
) -> CutDiagnostics:
    """Describe one applied leanness cut with the shared cut-diagnostics fields."""
    proposal_measure = _numeric_region_measure(proposal)
    total_measure = float(
        np.prod(
            [
                proposal_measure if index == component else _numeric_region_measure(item)
                for index, item in enumerate(regions)
            ]
        )
    )
    excluded_inside = int(np.count_nonzero(inside & ~keep))
    return CutDiagnostics(
        component,
        cut,
        int(np.count_nonzero(component_inside & keep)),
        excluded_inside,
        int(np.count_nonzero(~inside & ~keep)),
        int(np.count_nonzero(inside)) - excluded_inside,
        proposal_measure,
        total_measure,
    )


def _combined_sampling_box(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
) -> Box:
    """Assemble component sampling boxes into one full-design box."""
    lower = np.empty(layout.dimension, dtype=float)
    upper = np.empty(layout.dimension, dtype=float)
    for region, indices in zip(regions, layout.indices, strict=True):
        lower[indices] = region.sampling_box.lower
        upper[indices] = region.sampling_box.upper
    return Box(lower, upper)


def _numeric_region_measure(region: CandidateRegion) -> float:
    """Return a numeric optimization measure for generated or unconstrained regions."""

    measure = region.measure
    return region.sampling_box.measure if measure is None else measure


def _component_measures(regions: Sequence[CandidateRegion]) -> FloatArray:
    """Return numeric component measures, mapping unknown values to zero."""
    return np.asarray([_numeric_region_measure(region) for region in regions], dtype=float)


def _region_shape_points(region: CandidateRegion) -> FloatArray:
    """Return retained boundary-definition points for one region."""
    if isinstance(region, PlanarRegion):
        points = [cut.anchor for cut in region.cuts]
        return (
            np.asarray(points, dtype=float)
            if points
            else np.empty((0, region.bounds.dimension), dtype=float)
        )
    if isinstance(region, CornerRemovalRegion):
        points = [cut.anchor for cut in region.cuts]
        return (
            np.asarray(points, dtype=float)
            if points
            else np.empty((0, region.bounds.dimension), dtype=float)
        )
    if isinstance(region, ConvexHullRegion):
        return (
            region.vertices.copy()
            if region.vertices is not None
            else np.empty((0, region.bounds.dimension), dtype=float)
        )
    if isinstance(region, CombinedRegion):
        return np.vstack((region.sampling_box.lower, region.sampling_box.upper))
    active = np.asarray(region.active_design, dtype=float)
    if active.size:
        return np.unique(active, axis=0)
    return np.vstack((region.sampling_box.lower, region.sampling_box.upper))


def sample_component_shapes(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    sampling_box: Box,
    shape_type: ShapeType,
    rng: np.random.Generator,
) -> FloatArray:
    """Assemble full-design points from component boundary definitions.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    layout : ComponentLayout
        Zero-based mapping from component to full-design coordinates.
    sampling_box : Box
        Axis-aligned lower and upper limits in design-variable order.
    shape_type : ShapeType
        Strategy identifier selecting the shape type behavior.
    rng : np.random.Generator
        Random generator whose state is advanced by stochastic operations.

    Returns
    -------
    FloatArray
        Full-design shape samples with shape ``(n_shape_samples, layout.dimension)``.
    """

    definitions = tuple(_region_shape_points(region) for region in regions)
    if not definitions or not any(points.shape[0] for points in definitions):
        return np.empty((0, layout.dimension), dtype=float)
    if shape_type is ShapeType.SIMPLE:
        count = max(points.shape[0] for points in definitions)
        result = np.empty((count, layout.dimension), dtype=float)
        for points, indices in zip(definitions, layout.indices, strict=True):
            available = points.shape[0]
            result[:available, indices] = points
            if available < count:
                result[available:, indices] = rng.uniform(
                    sampling_box.lower[indices],
                    sampling_box.upper[indices],
                    (count - available, indices.size),
                )
        return result
    rows: list[FloatArray] = []
    for points, indices in zip(definitions, layout.indices, strict=True):
        if points.shape[0] == 0:
            continue
        complements = sample_individual_feasible(
            regions,
            layout,
            points.shape[0],
            rng,
            maximum_padding=None,
        ).samples
        complements[:, indices] = points
        rows.append(complements)
    return np.vstack(rows) if rows else np.empty((0, layout.dimension), dtype=float)


def _adjust_padding(
    padding: FloatArray,
    sampling_box: Box,
    minimum: int,
    maximum: int | None,
    sampler: Callable[[Box, int, np.random.Generator], FloatArray],
    rng: np.random.Generator,
) -> FloatArray:
    """Trim or extend padding rows to configured iteration limits."""
    adjusted = padding if maximum is None else padding[:maximum]
    missing = max(0, minimum - adjusted.shape[0])
    if missing:
        supplement = np.asarray(sampler(sampling_box, missing, rng), dtype=float)
        if supplement.shape != (missing, sampling_box.dimension) or np.any(
            ~np.isfinite(supplement)
        ):
            raise ValueError("padding_sampler returned invalid samples")
        adjusted = np.vstack((adjusted, supplement))
    return adjusted


def _concatenate_labels(first: DesignLabels, second: DesignLabels) -> DesignLabels:
    """Concatenate two aligned label batches along their sample axis."""
    return DesignLabels(
        *(
            np.concatenate((getattr(first, name), getattr(second, name)))
            for name in (
                "score",
                "is_good_performance",
                "is_physically_feasible",
                "is_acceptable",
                "is_useful",
            )
        )
    )


def _trim_with_options(
    samples: FloatArray,
    viable: BoolArray,
    score: FloatArray,
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    options: ComponentSsoOptions,
    rng: np.random.Generator,
) -> tuple[ComponentTrimResult, float]:
    """Invoke configured/default component trimming strategies consistently.

    Returns
    -------
    result : ComponentTrimResult
        Trimmed regions, component measures, and cut diagnostics.
    order_seconds : float
        Wall-clock seconds spent computing the removal order, reported
        separately so callers can record the trimming-order stage.
    """
    orderer = trimming_order if options.trimming_orderer is None else options.trimming_orderer
    trimmer = trim_components if options.trimmer is None else options.trimmer
    start = perf_counter()
    order = orderer(
        ~viable,
        score,
        mode=options.trimming_order,
        rng=rng,
    )
    order_seconds = perf_counter() - start
    result = trimmer(
        samples,
        viable,
        order,
        regions,
        layout,
        slack=options.trimming_slack,
        cut_cost=options.cut_cost or preserve_viable_cut_cost,
        component_choice=options.component_choice or balanced_component_choice,
        trimming_method=options.trimming_method or candidate_cut_method,
        optimal_choice=options.optimal_choice,
        passes=options.trimming_passes,
        prune_redundant=options.prune_redundant_cuts,
        detailed_redundancy=options.detailed_planar_redundancy,
    )
    return result, order_seconds


def _component_iteration_record(
    *,
    phase: OptimizationPhase,
    rate: float,
    requested: int,
    samples: FloatArray,
    evaluation_data: DesignEvaluation,
    labels: DesignLabels,
    acceptable_count: int,
    useful_count: int,
    joint_count: int,
    purity: float,
    before_measure: FloatArray,
    after_measure: FloatArray,
    padding: FloatArray,
    padding_used: FloatArray,
    shape_samples: FloatArray,
    before_box: Box,
    after_box: Box,
    before_regions: tuple[CandidateRegion, ...],
    after_regions: tuple[CandidateRegion, ...],
    trimming_diagnostics: tuple[CutDiagnostics, ...],
    timings: IterationTimings,
    options: ComponentSsoOptions,
) -> ComponentIterationRecord:
    """Build one retained component trace record from an executed iteration."""

    return ComponentIterationRecord(
        phase=phase,
        growth_rate=rate,
        number_evaluated_samples=requested,
        number_good_designs=int(np.count_nonzero(labels.is_good_performance)),
        number_physically_feasible_designs=int(np.count_nonzero(labels.is_physically_feasible)),
        number_acceptable_and_useful_designs=joint_count,
        number_acceptable_designs=acceptable_count,
        number_useful_designs=useful_count,
        measure_before_trim=float(np.prod(before_measure)),
        measure_after_trim=float(np.prod(after_measure)),
        purity=purity,
        evaluated_samples=(
            samples.copy() if options.save_evaluated_samples or options.save_samples else None
        ),
        evaluation=evaluation_data if options.save_evaluation else None,
        labels=labels if options.save_labels else None,
        evaluation_output=(
            evaluation_data.metadata
            if options.save_evaluation_output or options.save_evaluation
            else None
        ),
        design_score=(
            labels.score.copy() if options.save_design_score or options.save_labels else None
        ),
        is_good_performance=(
            labels.is_good_performance.copy()
            if options.save_is_good_performance or options.save_labels
            else None
        ),
        is_physically_feasible=(
            labels.is_physically_feasible.copy()
            if options.save_is_physically_feasible or options.save_labels
            else None
        ),
        is_acceptable=(
            labels.is_acceptable.copy()
            if options.save_is_acceptable or options.save_labels
            else None
        ),
        is_useful=(
            labels.is_useful.copy() if options.save_is_useful or options.save_labels else None
        ),
        timings=timings,
        component_measure_before_trim=before_measure,
        component_measure_after_trim=after_measure,
        padding_samples=(padding_used.copy() if options.save_padding_samples else None),
        sampling_box_before_trim=(
            before_box if options.save_sampling_box_before_trim or options.save_spaces else None
        ),
        sampling_box_after_trim=(
            after_box if options.save_sampling_box_after_trim or options.save_spaces else None
        ),
        candidate_regions_before_trim=(
            before_regions
            if options.save_candidate_regions_before_trim or options.save_spaces
            else None
        ),
        candidate_regions_after_trim=(
            after_regions
            if options.save_candidate_regions_after_trim or options.save_spaces
            else None
        ),
        trimming_diagnostics=trimming_diagnostics,
        number_padding_samples_generated=padding.shape[0],
        number_padding_samples_used=padding_used.shape[0],
        number_shape_samples_used=shape_samples.shape[0],
    )


def _initial_component_regions(
    initial_design: Box | object | Sequence[CandidateRegion],
    design_space: Box,
    layout: ComponentLayout,
    options: ComponentSsoOptions,
) -> tuple[tuple[CandidateRegion, ...], object]:
    """Validate initial component input and construct any missing regions."""

    if isinstance(initial_design, Sequence) and not isinstance(
        initial_design,
        (Box, np.ndarray, list),
    ):
        regions: tuple[CandidateRegion, ...] = tuple(initial_design)
        initial: object = regions
    elif (
        isinstance(initial_design, (tuple, list))
        and initial_design
        and hasattr(initial_design[0], "classify")
    ):
        regions = tuple(initial_design)
        initial = regions
    else:
        initial_box = coerce_box(initial_design)
        if initial_box.dimension != design_space.dimension:
            raise ValueError("initial design and design space dimensions differ")
        if np.any(initial_box.lower < design_space.lower) or np.any(
            initial_box.upper > design_space.upper
        ):
            raise ValueError("initial design must lie within the design space")
        regions_list: list[CandidateRegion] = []
        for index in layout.indices:
            bounds = Box(design_space.lower[index], design_space.upper[index])
            initial_bounds = Box(initial_box.lower[index], initial_box.upper[index])
            region = (
                PlanarRegion(bounds, sampling_bounds=initial_bounds)
                if options.candidate_constructor is None
                else options.candidate_constructor(bounds, initial_bounds)
            )
            regions_list.append(region)
        regions = tuple(regions_list)
        initial = initial_box
    if len(regions) != len(layout.indices):
        raise ValueError("initial regions and component count differ")
    for region, indices in zip(regions, layout.indices, strict=True):
        if region.bounds.dimension != indices.size:
            raise ValueError("candidate-region and component dimensions differ")
    return regions, initial


@dataclass(frozen=True, slots=True)
class _PreparedComponentTrim:
    """Aligned sample groups and timings prepared for component trimming."""

    samples: FloatArray
    acceptable: BoolArray
    useful: BoolArray
    score: FloatArray
    is_padding: BoolArray
    is_shape: BoolArray
    padding_used: FloatArray
    shape_samples: FloatArray
    considered_samples: FloatArray
    considered_labels: DesignLabels
    shape_seconds: float
    prepare_seconds: float


def _prepare_component_trim(
    phase: OptimizationPhase,
    samples: FloatArray,
    labels: DesignLabels,
    padding: FloatArray,
    before_regions: tuple[CandidateRegion, ...],
    layout: ComponentLayout,
    sampling_box: Box,
    options: ComponentSsoOptions,
    rng: np.random.Generator,
    previous_samples: FloatArray,
    previous_labels: DesignLabels | None,
    shape_sampler: Callable[..., object],
) -> _PreparedComponentTrim:
    """Combine current, reused, shape, and padding samples for one trim pass."""

    considered_samples = samples
    considered_labels = labels
    if (
        phase is OptimizationPhase.CONSOLIDATION
        and options.reuse_previous_samples
        and previous_labels is not None
    ):
        considered_samples = np.vstack((previous_samples, samples))
        considered_labels = _concatenate_labels(previous_labels, labels)
    shape_samples = np.empty((0, samples.shape[1]), dtype=float)
    shape_seconds = 0.0
    use_shapes = (
        options.use_shape_samples_exploration
        if phase is OptimizationPhase.EXPLORATION
        else options.use_shape_samples_consolidation
    )
    if use_shapes:
        start = perf_counter()
        shape_type = (
            options.shape_type_exploration
            if phase is OptimizationPhase.EXPLORATION
            else options.shape_type_consolidation
        )
        shape_samples = np.asarray(
            shape_sampler(before_regions, layout, sampling_box, shape_type, rng),
            dtype=float,
        )
        if (
            shape_samples.ndim != 2
            or shape_samples.shape[1] != samples.shape[1]
            or np.any(~np.isfinite(shape_samples))
        ):
            raise ValueError("shape_sampler returned invalid samples")
        shape_seconds = perf_counter() - start
    start = perf_counter()
    trimming_samples = considered_samples
    trimming_acceptable = considered_labels.is_acceptable.copy()
    trimming_useful = considered_labels.is_useful.copy()
    trimming_score = considered_labels.score.copy()
    trimming_padding = np.zeros(considered_samples.shape[0], dtype=bool)
    trimming_shape = np.zeros(considered_samples.shape[0], dtype=bool)
    if shape_samples.shape[0]:
        shape_useful = (
            options.shape_samples_useful_exploration
            if phase is OptimizationPhase.EXPLORATION
            else options.shape_samples_useful_consolidation
        )
        trimming_samples = np.vstack((trimming_samples, shape_samples))
        trimming_acceptable = np.concatenate(
            (trimming_acceptable, np.ones(shape_samples.shape[0], dtype=bool))
        )
        trimming_useful = np.concatenate(
            (trimming_useful, np.full(shape_samples.shape[0], shape_useful, dtype=bool))
        )
        trimming_score = np.concatenate(
            (trimming_score, np.zeros(shape_samples.shape[0], dtype=float))
        )
        trimming_padding = np.concatenate(
            (trimming_padding, np.ones(shape_samples.shape[0], dtype=bool))
        )
        trimming_shape = np.concatenate(
            (trimming_shape, np.ones(shape_samples.shape[0], dtype=bool))
        )
    padding_used = np.empty((0, samples.shape[1]), dtype=float)
    if options.use_padding and padding.shape[0]:
        padding_used = padding
        trimming_samples = np.vstack((trimming_samples, padding))
        trimming_acceptable = np.concatenate(
            (trimming_acceptable, np.ones(padding.shape[0], dtype=bool))
        )
        trimming_useful = np.concatenate((trimming_useful, np.zeros(padding.shape[0], dtype=bool)))
        trimming_score = np.concatenate((trimming_score, -np.ones(padding.shape[0], dtype=float)))
        trimming_padding = np.concatenate((trimming_padding, np.ones(padding.shape[0], dtype=bool)))
        trimming_shape = np.concatenate((trimming_shape, np.zeros(padding.shape[0], dtype=bool)))
    return _PreparedComponentTrim(
        trimming_samples,
        trimming_acceptable,
        trimming_useful,
        trimming_score,
        trimming_padding,
        trimming_shape,
        padding_used,
        shape_samples,
        considered_samples,
        considered_labels,
        shape_seconds,
        perf_counter() - start,
    )


def optimize_components(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    initial_design: Box | object | Sequence[CandidateRegion],
    design_space: Box,
    component_layout: ComponentLayout,
    *,
    options: ComponentSsoOptions | None = None,
    rng: np.random.Generator | None = None,
) -> ComponentOptimizationResult:
    """Approximate a Cartesian component solution space with stochastic SSO.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Evaluates full sample-major designs and returns coercible deficits.
    initial_design : Box, array-like, or sequence of CandidateRegion
        Initial full-design point/box or one initialized/uninitialized region
        per component.  A bound array uses shape ``(2, n_variables)``.
    design_space : Box
        Immutable full-design exploration bounds.
    component_layout : ComponentLayout
        Complete zero-based partition mapping local component coordinates into
        full designs.
    options : ComponentSsoOptions, optional
        Sampling, padding, shape, trimming, convergence, and retention policy.
    rng : numpy.random.Generator, optional
        Explicit generator, taking precedence over ``options.random_state``.

    Returns
    -------
    ComponentOptimizationResult
        Final candidate-region tuple, component indices, initial RNG state,
        effective options, and chronological iteration records.

    Notes
    -----
    Exploration expands regions; consolidation samples without growth.  Shape
    points and optionally reused prior samples supplement candidate samples.
    Unsuitable samples roll the candidate back.  Retained optional arrays are
    ``None`` when disabled rather than empty sentinels.
    """

    config = ComponentSsoOptions() if options is None else options
    generator = config.random_generator(rng)
    initial_state = copy.deepcopy(generator.bit_generator.state)
    if component_layout.dimension != design_space.dimension:
        raise ValueError("component layout and design space dimensions differ")
    regions, initial = _initial_component_regions(
        initial_design,
        design_space,
        component_layout,
        config,
    )
    records: list[ComponentIterationRecord] = []
    total_evaluations = 0
    rate = config.growth_rate
    exploration_iterations, consolidation_iterations = config.phase_iterations()
    previous_samples = np.empty((0, design_space.dimension), dtype=float)
    previous_labels: DesignLabels | None = None
    previous_purity = 1.0
    current_measure = float(np.prod(_component_measures(regions)))
    previous_grown_measure = current_measure
    last_trimming_data: (
        tuple[
            FloatArray,
            BoolArray,
            BoolArray,
            BoolArray,
            BoolArray,
            FloatArray,
        ]
        | None
    ) = None
    invalid_consolidation_sample = False
    candidate_sampler = (
        sample_individual_feasible if config.candidate_sampler is None else config.candidate_sampler
    )
    padding_sampler = sample_box if config.padding_sampler is None else config.padding_sampler
    shape_sampler = (
        sample_component_shapes if config.shape_sampler is None else config.shape_sampler
    )

    for phase, maximum in (
        (OptimizationPhase.EXPLORATION, exploration_iterations),
        (OptimizationPhase.CONSOLIDATION, consolidation_iterations),
    ):
        for iteration in range(maximum):
            start_total = perf_counter()
            prior_sampling_box = _combined_sampling_box(regions, component_layout)
            adapt_time = 0.0
            grow_time = 0.0
            if phase is OptimizationPhase.EXPLORATION:
                if iteration > 0 and config.adaptive_growth:
                    start = perf_counter()
                    rate = _adapt_growth(
                        rate,
                        previous_purity,
                        previous_grown_measure,
                        current_measure,
                        design_space.dimension,
                        config,
                    )
                    adapt_time = perf_counter() - start
                start = perf_counter()
                before_regions = tuple(region.expanded(rate) for region in regions)
                grow_time = perf_counter() - start
            else:
                before_regions = regions
            requested = config.sample_count(phase, iteration)
            if config.maximum_function_evaluations is not None:
                remaining = config.maximum_function_evaluations - total_evaluations
                if requested > remaining:
                    break
            start = perf_counter()
            sampled: SamplingResult = candidate_sampler(
                before_regions,
                component_layout,
                requested,
                generator,
            )
            samples = np.asarray(sampled.samples, dtype=float)
            raw_padding = np.asarray(sampled.padding_samples, dtype=float)
            if samples.shape != (requested, design_space.dimension) or np.any(
                ~np.isfinite(samples)
            ):
                raise ValueError("candidate_sampler returned invalid evaluated samples")
            if (
                raw_padding.ndim != 2
                or raw_padding.shape[1] != design_space.dimension
                or np.any(~np.isfinite(raw_padding))
            ):
                raise ValueError("candidate_sampler returned invalid padding samples")
            sampling_box_before = _combined_sampling_box(before_regions, component_layout)
            minimum_padding, maximum_padding = config.padding_limits(iteration)
            padding = _adjust_padding(
                raw_padding,
                sampling_box_before,
                minimum_padding,
                maximum_padding,
                padding_sampler,
                generator,
            )
            generate_time = perf_counter() - start
            start = perf_counter()
            evaluation_data = evaluate(evaluator, samples)
            evaluate_time = perf_counter() - start
            total_evaluations += requested
            start = perf_counter()
            labels = label_evaluation(evaluation_data, config.requirement_space)
            label_time = perf_counter() - start
            before_measure = _component_measures(before_regions)
            start = perf_counter()
            purity = float(np.count_nonzero(labels.is_acceptable) / requested)
            acceptable_count = int(np.count_nonzero(labels.is_acceptable))
            useful_count = int(np.count_nonzero(labels.is_useful))
            joint_count = int(np.count_nonzero(labels.is_acceptable_and_useful))
            count_time = perf_counter() - start
            if config.allows_logging("debug"):
                _LOGGER.debug(
                    "component SSO %s iteration %d counts: samples=%d padding=%d "
                    "good=%d physically_feasible=%d acceptable=%d useful=%d joint=%d",
                    phase.value,
                    iteration + 1,
                    requested,
                    padding.shape[0],
                    int(np.count_nonzero(labels.is_good_performance)),
                    int(np.count_nonzero(labels.is_physically_feasible)),
                    acceptable_count,
                    useful_count,
                    joint_count,
                )
            rollback = phase is OptimizationPhase.EXPLORATION and (
                acceptable_count == 0
                or useful_count == 0
                or joint_count == 0
                or (config.adaptive_growth and purity < config.minimum_purity_reset)
            )
            invalid_sample = phase is OptimizationPhase.CONSOLIDATION and joint_count == 0
            if (rollback or invalid_sample) and config.allows_logging("warn"):
                _LOGGER.warning(
                    "component SSO %s iteration %d kept the prior regions because "
                    "the sample was unsuitable for trimming",
                    phase.value,
                    iteration + 1,
                )
            purity_satisfied = (
                phase is OptimizationPhase.CONSOLIDATION and purity >= config.consolidation_purity
            )
            shape_time = 0.0
            prepare_time = 0.0
            order_time = 0.0
            trim_time = 0.0
            leanness_time = 0.0
            start = perf_counter()
            after_regions = regions
            after_measure = _component_measures(regions)
            measure_time = perf_counter() - start
            trimming_diagnostics: tuple[CutDiagnostics, ...] = ()
            padding_used = np.empty((0, design_space.dimension), dtype=float)
            shape_samples = np.empty((0, design_space.dimension), dtype=float)
            performed_trim = not rollback and not invalid_sample and not purity_satisfied
            if performed_trim:
                prepared = _prepare_component_trim(
                    phase,
                    samples,
                    labels,
                    padding,
                    before_regions,
                    component_layout,
                    sampling_box_before,
                    config,
                    generator,
                    previous_samples,
                    previous_labels,
                    shape_sampler,
                )
                trimming_samples = prepared.samples
                trimming_acceptable = prepared.acceptable
                trimming_useful = prepared.useful
                trimming_score = prepared.score
                trimming_padding = prepared.is_padding
                trimming_shape = prepared.is_shape
                padding_used = prepared.padding_used
                shape_samples = prepared.shape_samples
                shape_time = prepared.shape_seconds
                prepare_time = prepared.prepare_seconds
                start = perf_counter()
                trim, order_time = _trim_with_options(
                    trimming_samples,
                    trimming_acceptable,
                    trimming_score,
                    before_regions,
                    component_layout,
                    config,
                    generator,
                )
                trim_time = max(perf_counter() - start - order_time, 0.0)
                after_regions, after_measure = trim.regions, trim.component_measure
                trimming_diagnostics = trim.diagnostics
                if config.apply_leanness is LeannessPolicy.ALWAYS:
                    start = perf_counter()
                    is_remove = ~trimming_useful & ~trimming_padding
                    is_keep = (
                        trimming_acceptable & trimming_useful & (~trimming_padding | trimming_shape)
                    )
                    orderer = (
                        trimming_order
                        if config.trimming_orderer is None
                        else config.trimming_orderer
                    )
                    lean_order = orderer(
                        is_remove,
                        trimming_score,
                        mode=TrimmingOrderMode.LOW_TO_HIGH,
                        rng=generator,
                    )
                    after_regions, lean_diagnostics = _component_leanness_pass(
                        trimming_samples,
                        is_keep,
                        lean_order,
                        component_layout,
                        after_regions,
                        trimming_method=config.trimming_method or candidate_cut_method,
                        slack=config.trimming_slack,
                        prune_redundant=config.prune_redundant_cuts,
                        detailed_redundancy=config.detailed_planar_redundancy,
                    )
                    leanness_time = perf_counter() - start
                    start = perf_counter()
                    after_measure = _component_measures(after_regions)
                    measure_time = perf_counter() - start
                    trimming_diagnostics += lean_diagnostics
                last_trimming_data = (
                    trimming_samples,
                    trimming_acceptable,
                    trimming_useful,
                    trimming_padding,
                    trimming_shape,
                    trimming_score,
                )
                if phase is OptimizationPhase.CONSOLIDATION and config.reuse_previous_samples:
                    previous_samples = prepared.considered_samples
                    previous_labels = prepared.considered_labels
            before_box = sampling_box_before
            after_box = _combined_sampling_box(after_regions, component_layout)
            start = perf_counter()
            converged = False
            if phase is OptimizationPhase.EXPLORATION and not config.fixed_exploration_iterations:
                denominator = np.maximum(np.abs(prior_sampling_box.as_array()), np.finfo(float).eps)
                relative = (
                    np.abs(after_box.as_array() - prior_sampling_box.as_array()) / denominator
                )
                converged = performed_trim and bool(
                    np.all(relative <= config.exploration_measure_tolerance)
                )
            if (
                phase is OptimizationPhase.CONSOLIDATION
                and not config.fixed_consolidation_iterations
            ):
                converged = purity_satisfied
            convergence_time = perf_counter() - start
            records.append(
                _component_iteration_record(
                    phase=phase,
                    rate=rate,
                    requested=requested,
                    samples=samples,
                    evaluation_data=evaluation_data,
                    labels=labels,
                    acceptable_count=acceptable_count,
                    useful_count=useful_count,
                    joint_count=joint_count,
                    purity=purity,
                    before_measure=before_measure,
                    after_measure=after_measure,
                    padding=padding,
                    padding_used=padding_used,
                    shape_samples=shape_samples,
                    before_box=before_box,
                    after_box=after_box,
                    before_regions=before_regions,
                    after_regions=after_regions,
                    trimming_diagnostics=trimming_diagnostics,
                    timings=IterationTimings(
                        adapt_growth_rate=adapt_time,
                        grow=grow_time,
                        generate=generate_time,
                        evaluate=evaluate_time,
                        label=label_time,
                        count=count_time,
                        shape=shape_time,
                        prepare=prepare_time,
                        trimming_order=order_time,
                        trim=trim_time,
                        leanness=leanness_time,
                        measure=measure_time,
                        convergence=convergence_time,
                        total=perf_counter() - start_total,
                    ),
                    options=config,
                )
            )
            if config.allows_logging("info"):
                _LOGGER.info(
                    "component SSO %s iteration %d: purity=%.6g measure=%.6g",
                    phase.value,
                    iteration + 1,
                    purity,
                    current_measure,
                )
            previous_purity = purity
            previous_grown_measure = float(np.prod(before_measure))
            if performed_trim:
                regions = after_regions
                current_measure = float(np.prod(after_measure))
                if phase is OptimizationPhase.EXPLORATION:
                    previous_samples = samples
                    previous_labels = labels
            if invalid_sample:
                invalid_consolidation_sample = True
                break
            if converged:
                break
    if (
        config.apply_leanness in (LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY)
        and not invalid_consolidation_sample
        and last_trimming_data is not None
    ):
        samples, acceptable, useful, is_padding, is_shape, score = last_trimming_data
        is_remove = ~useful & ~is_padding
        is_keep = acceptable & useful & (~is_padding | is_shape)
        orderer = trimming_order if config.trimming_orderer is None else config.trimming_orderer
        lean_order = orderer(
            is_remove,
            score,
            mode=TrimmingOrderMode.LOW_TO_HIGH,
            rng=generator,
        )
        regions = component_trimming_leanness(
            samples,
            is_keep,
            lean_order,
            component_layout,
            regions,
            trimming_method=config.trimming_method or candidate_cut_method,
            slack=config.trimming_slack,
            prune_redundant=config.prune_redundant_cuts,
            detailed_redundancy=config.detailed_planar_redundancy,
        )
    return ComponentOptimizationResult(
        initial_design=initial,
        design_space=design_space,
        options=config,
        initial_rng_state=initial_state,
        iterations=tuple(records),
        candidate_regions=tuple(regions),
        component_indices=component_layout.indices,
    )


def postprocess_components(result: ComponentOptimizationResult) -> ComponentRunMetrics:
    """Convert a component optimization trace into aligned cumulative metrics.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Completed optimization trace.

    Returns
    -------
    ComponentRunMetrics
        Per-iteration one-dimensional series plus component-measure matrices of
        shape ``(n_iterations, n_components)``.  Total measures are normalized
        by the design-space volume and component measures by the design-space
        volume of their own component.  ``cumulative_time`` and
        every ``time_elapsed_*`` series are in seconds; ``padding_ratio``,
        normalized measures, and change ratios are dimensionless.

    Notes
    -----
    Change ratios divide each iteration by its predecessor with a zero
    predecessor for the first iteration, so the leading entry is ``inf`` (or
    ``nan`` for a zero measure).
    """

    records = result.iterations
    phases = tuple(item.phase for item in records)
    evaluations = np.asarray([item.number_evaluated_samples for item in records], dtype=int)
    useful = np.asarray([item.number_useful_designs for item in records], dtype=int)
    before = np.asarray([item.measure_before_trim for item in records], dtype=float)
    after = np.asarray([item.measure_after_trim for item in records], dtype=float)
    lengths = result.design_space.lengths
    full = float(np.prod(lengths))
    component_full = np.asarray(
        [
            float(np.prod(lengths[np.asarray(indices, dtype=int)]))
            for indices in result.component_indices
        ],
        dtype=float,
    )
    component_before = (
        np.stack([item.component_measure_before_trim for item in records], axis=0)
        if records
        else np.empty((0, len(result.component_indices)))
    )
    component_after = (
        np.stack([item.component_measure_after_trim for item in records], axis=0)
        if records
        else np.empty((0, len(result.component_indices)))
    )
    component_scale = np.where(component_full != 0.0, component_full, 1.0)
    generated_padding = np.asarray(
        [item.number_padding_samples_generated for item in records],
        dtype=int,
    )
    used_padding = np.asarray(
        [item.number_padding_samples_used for item in records],
        dtype=int,
    )
    padding_denominator = evaluations + used_padding
    exploration_start, exploration_end, consolidation_start, consolidation_end = _phase_indices(
        phases
    )
    times = _stage_times(records, "total")
    return ComponentRunMetrics(
        phase=phases,
        evaluations=evaluations,
        cumulative_evaluations=np.cumsum(evaluations),
        purity=np.asarray([item.purity for item in records]),
        measure_before_trim=before,
        measure_after_trim=after,
        normalized_measure=np.divide(after, full, out=np.zeros_like(after), where=full != 0),
        growth_rate=np.asarray([item.growth_rate for item in records]),
        cumulative_time=np.cumsum(times),
        index_exploration_start=exploration_start,
        index_exploration_end=exploration_end,
        index_consolidation_start=consolidation_start,
        index_consolidation_end=consolidation_end,
        is_using_requirement_spaces=bool(np.any(useful != evaluations)),
        phase_iteration_number=_phase_iteration_number(phases),
        number_good_designs=np.asarray([item.number_good_designs for item in records], dtype=int),
        number_physically_feasible_designs=np.asarray(
            [item.number_physically_feasible_designs for item in records], dtype=int
        ),
        number_acceptable_designs=np.asarray(
            [item.number_acceptable_designs for item in records], dtype=int
        ),
        number_useful_designs=useful,
        number_acceptable_and_useful_designs=np.asarray(
            [item.number_acceptable_and_useful_designs for item in records], dtype=int
        ),
        normalized_measure_before_trim=np.divide(
            before, full, out=np.zeros_like(before), where=full != 0
        ),
        ratio_measure_change_before_trim=_change_ratio(before),
        ratio_measure_change_after_trim=_change_ratio(after),
        time_elapsed_adapt_growth_rate=_stage_times(records, "adapt_growth_rate"),
        time_elapsed_grow=_stage_times(records, "grow"),
        time_elapsed_generate=_stage_times(records, "generate"),
        time_elapsed_evaluate=_stage_times(records, "evaluate"),
        time_elapsed_label=_stage_times(records, "label"),
        time_elapsed_count=_stage_times(records, "count"),
        time_elapsed_measure=_stage_times(records, "measure"),
        time_elapsed_trim=_stage_times(records, "trim"),
        time_elapsed_convergence=_stage_times(records, "convergence"),
        time_elapsed_iteration=times,
        generated_padding=generated_padding,
        used_padding=used_padding,
        padding_ratio=np.divide(
            used_padding,
            padding_denominator,
            out=np.zeros_like(used_padding, dtype=float),
            where=padding_denominator != 0,
        ),
        shape_samples=np.asarray(
            [item.number_shape_samples_used for item in records],
            dtype=int,
        ),
        component_measure_before_trim=component_before,
        component_measure_after_trim=component_after,
        normalized_component_measure_before_trim=component_before / component_scale,
        normalized_component_measure_after_trim=component_after / component_scale,
        ratio_component_measure_change_before_trim=_change_ratio(component_before),
        ratio_component_measure_change_after_trim=_change_ratio(component_after),
        time_elapsed_shape=_stage_times(records, "shape"),
        time_elapsed_prepare=_stage_times(records, "prepare"),
        time_elapsed_trimming_order=_stage_times(records, "trimming_order"),
        time_elapsed_leanness=_stage_times(records, "leanness"),
    )
