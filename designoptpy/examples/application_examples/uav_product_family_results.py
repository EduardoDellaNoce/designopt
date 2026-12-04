# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Save and read the results of a quadrotor product-family study, and its figure data.

A run of :func:`uav_product_family.run` with a run folder writes these files:

- ``Results.json`` (the run-results envelope of :mod:`designoptpy.core.io`): the preview writes it
  at its end; a complete run writes it before the figures and, when it draws figures, again
  after them, so a figure failure cannot lose the data that a redraw needs.
- ``checkpoint-product-<p>.json`` (``<p>`` one-based): one file per product, written when the
  box and the component searches of that product finished. Each file holds its own product, so
  the files together hold every finished product, and a failed later product leaves the written
  files in place.

The live objects of a run (regions, evaluators, solver records, random streams, figures) have no
file form, so the files keep their numerical outcomes. :class:`UavFigureData` is the plain record
of every value that a figure draws: polytopes as vertices and faces, family assignments with
their costs, designs, and group bounds, metaheuristic summaries, and the run histories of the SSO
searches as plain series. A live run builds it from its result (:func:`uav_figure_data`), saves
it in ``Results.json``, and draws from it; a redraw reads it from the file
(:func:`read_uav_figure_data`) and draws the same figures. A file written by DesignOptRs uses the
same keys, so it redraws too.

The run histories dominate the file size. A tiny run with step 4 (one iteration per phase) wrote
0.8 MB, of which the run histories were about 72 kB; scaled to the 600 iterations of a default
search, this gives about 21 MiB, below the 50 MiB limit of the reader. :func:`read_uav_figure_data`
and ``redraw_figures`` take ``input_limits`` for a larger file. Tradeoff: building and writing
these records made a saved fast first run about 10 percent longer in one measurement;
``results_folder=None`` writes no file and skips this work.

This module imports no Matplotlib. It imports the study types of ``uav_product_family.py`` only
for annotations, because that module imports this one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.input_limits import InputLimits
from designoptpy.core.io import RunResultsValue, read_run_results, write_run_results
from designoptpy.sso import (
    BoxRunMetrics,
    ComponentRunMetrics,
    OptimizationPhase,
    PlanarRegion,
    postprocess_box,
    postprocess_components,
)

if TYPE_CHECKING or __package__:
    from .quadrotor_uav import QUADROTOR_COMPONENTS, ComponentName, component_hull_facets
else:
    from quadrotor_uav import QUADROTOR_COMPONENTS, ComponentName, component_hull_facets

if TYPE_CHECKING:
    from designoptpy.sso import BoxOptimizationResult, CommonSsoOptions, ComponentOptimizationResult

    from .uav_product_family import (
        ComponentFamily,
        ComponentMetaheuristic,
        ProductSolutionSpaces,
        UavFamilyOptions,
        UavFamilyResult,
    )

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]
type FamilyKind = Literal["box", "component", "compensation"]
type RunKind = Literal["box", "component"]

#: Run name of the results files of the study.
RUN_NAME: Final = "uav_product_family"

#: Message of a results file without figure data.
NO_FIGURE_DATA: Final = (
    "the results file holds no figure data; it describes a preview or an unfinished run"
)

#: Largest number of products in the figure data. The figures give each product, and each group
#: of an assignment, its own color from the five ``PRODUCT_COLORS`` of the figure module. The
#: study itself always has five products.
MAXIMUM_PRODUCTS: Final = 5

#: Run-history fields of both kinds of search, written field by field (P20 run-history contract).
_COMMON_METRIC_FIELDS: Final[tuple[str, ...]] = (
    "phase",
    "evaluations",
    "cumulative_evaluations",
    "purity",
    "measure_before_trim",
    "measure_after_trim",
    "normalized_measure",
    "normalized_measure_before_trim",
    "growth_rate",
    "cumulative_time",
    "final_measure",
    "is_using_requirement_spaces",
    "number_good_designs",
    "number_acceptable_designs",
    "number_useful_designs",
    "number_acceptable_and_useful_designs",
)
#: Stage times of the box search, in the order of its stage table, then the iteration time.
_BOX_STAGES: Final[tuple[str, ...]] = (
    "adapt_growth_rate",
    "grow",
    "generate",
    "evaluate",
    "label",
    "count",
    "measure",
    "trimming_order",
    "trim",
    "leanness",
    "convergence",
    "iteration",
)
#: Stage times of the component search, in the order of its stage table, then the iteration time.
_COMPONENT_STAGES: Final[tuple[str, ...]] = (
    "adapt_growth_rate",
    "grow",
    "generate",
    "evaluate",
    "label",
    "count",
    "shape",
    "prepare",
    "trimming_order",
    "trim",
    "leanness",
    "measure",
    "convergence",
    "iteration",
)
#: Run-history fields of each kind of search; every field that the metric views read.
METRIC_FIELDS: Final[dict[RunKind, tuple[str, ...]]] = {
    "box": (
        *_COMMON_METRIC_FIELDS,
        "normalized_interval_size_before_trim",
        "normalized_interval_size_after_trim",
        *(f"time_elapsed_{stage}" for stage in _BOX_STAGES),
    ),
    "component": (
        *_COMMON_METRIC_FIELDS,
        "component_measure_before_trim",
        "component_measure_after_trim",
        "normalized_component_measure_before_trim",
        "normalized_component_measure_after_trim",
        "padding_ratio",
        *(f"time_elapsed_{stage}" for stage in _COMPONENT_STAGES),
    ),
}
#: Integer series of the run histories: counts are JSON integers.
_COUNT_FIELDS: Final = frozenset(
    {
        "evaluations",
        "cumulative_evaluations",
        "number_good_designs",
        "number_acceptable_designs",
        "number_useful_designs",
        "number_acceptable_and_useful_designs",
    }
)
#: Run-history fields that accept ``None`` (unavailable); the others read an empty series.
_OPTIONAL_FIELDS: Final = frozenset(
    {
        "normalized_measure",
        "normalized_measure_before_trim",
        "normalized_component_measure_before_trim",
        "normalized_component_measure_after_trim",
    }
)
#: Per-iteration, per-variable matrices of the run histories.
_MATRIX_FIELDS: Final = frozenset(
    {
        "normalized_interval_size_before_trim",
        "normalized_interval_size_after_trim",
        "component_measure_before_trim",
        "component_measure_after_trim",
        "normalized_component_measure_before_trim",
        "normalized_component_measure_after_trim",
    }
)


# ---------- records


@dataclass(frozen=True, slots=True, eq=False)
class Polytope(ImmutableArrayRecord):
    """Store the drawn geometry of a convex polytope: its vertices and its faces.

    Attributes
    ----------
    vertices : ndarray of shape (n, width)
        Extreme points in design units; they set the limits of 3-D axes.
    faces : tuple of tuple of int
        Zero-based vertex indices of each face, in drawing order. In two coordinates, one face
        holds the boundary vertices in boundary order (the outline closes implicitly). In three
        coordinates, one face per facet holds its vertices in angular order.
    """

    vertices: FloatArray
    faces: tuple[tuple[int, ...], ...]

    def outlines(self) -> tuple[FloatArray, ...]:
        """Return the drawn polygons: a closed 2-D outline, or one polygon per 3-D facet.

        No call-time inputs.

        Returns
        -------
        tuple of ndarray
            In two coordinates, one polygon of shape ``(n + 1, 2)`` whose first vertex repeats.
            In three coordinates, one polygon of shape ``(k, 3)`` per face.
        """
        if self.vertices.shape[1] == 2:
            face = list(self.faces[0])
            return (self.vertices[[*face, face[0]]],)
        return tuple(self.vertices[list(face)] for face in self.faces)


@dataclass(frozen=True, slots=True, eq=False)
class GroupBounds(ImmutableArrayRecord):
    """Store the bounds and the start of one group of a family assignment.

    Attributes
    ----------
    lower, upper : ndarray of shape (width,)
        Group bounds in component coordinates.
    start : ndarray of shape (width,) or None
        Start of the group (the bound midpoint of a box group, the common design of a component
        group); ``None`` when unavailable.
    """

    lower: FloatArray
    upper: FloatArray
    start: FloatArray | None


@dataclass(frozen=True, slots=True, eq=False)
class AssignmentGeometry(ImmutableArrayRecord):
    """Store one assignment of a family search as the figures draw it.

    Attributes
    ----------
    groups : tuple of int
        Zero-based group label of each product.
    cost : float
        Verified family cost; ``+inf`` without a verified design.
    searched : bool
        Whether the assignment had a cost search. An empty group intersection or a failed
        commonality pattern leaves it unsearched.
    design : ndarray of shape (groups * width,) or None
        Packed optimized design, one block per group in label order; ``None`` without one.
    group_bounds : tuple of GroupBounds or None
        One entry per group label; ``None`` for a group without bounds.
    """

    groups: tuple[int, ...]
    cost: float
    searched: bool
    design: FloatArray | None
    group_bounds: tuple[GroupBounds | None, ...]


@dataclass(frozen=True, slots=True, eq=False)
class FamilyGeometry(ImmutableArrayRecord):
    """Store the assignments of one component in one family search.

    Attributes
    ----------
    kind : {"box", "component", "compensation"}
        Family search.
    assignments : tuple of AssignmentGeometry
        Assignments in the order of the candidate list of the search.
    """

    kind: FamilyKind
    assignments: tuple[AssignmentGeometry, ...]


@dataclass(frozen=True, slots=True, eq=False)
class MetaheuristicSummary(ImmutableArrayRecord):
    """Store the drawn outcome of the metaheuristic runs of one component.

    Attributes
    ----------
    name : str
        Component name.
    costs : ndarray of shape (n_runs,)
        Final cost of each run; ``+inf`` for a run without a finite cost.
    finite_cost_assignments : ndarray of int64, shape (n_runs,)
        Number of finite-cost assignments of each run.
    runtimes : ndarray of shape (n_runs,)
        Run time of each run in seconds.
    best_cost : float
        Best final cost; ``+inf`` without a finite run.
    runtime_median : float or None
        Median run time; ``None`` when unavailable.
    finite_runs : int
        Number of runs with a finite cost.
    """

    name: str
    costs: FloatArray
    finite_cost_assignments: IntArray
    runtimes: FloatArray
    best_cost: float
    runtime_median: float | None
    finite_runs: int


@dataclass(frozen=True, slots=True, eq=False)
class ProductSpaceGeometry(ImmutableArrayRecord):
    """Store the solution spaces of one product in the coordinates of one component.

    Attributes
    ----------
    box_lower, box_upper : ndarray of shape (width,)
        Box solution space on the component columns (JSON ``box.lower`` and ``box.upper``).
    component : Polytope or None
        Component solution space; ``None`` when it has no drawable area or volume.
    compensation : Polytope or None
        Compensation space; ``None`` without step 4 or without a drawable region.
    """

    box_lower: FloatArray
    box_upper: FloatArray
    component: Polytope | None
    compensation: Polytope | None


@dataclass(frozen=True, slots=True, eq=False)
class ComponentFigureData(ImmutableArrayRecord):
    """Store every drawn value of one component.

    Attributes
    ----------
    name : ComponentName
        Component name.
    columns : tuple of int
        Zero-based design columns of the component.
    complexity_cost : float
        Complexity cost of one component design.
    catalogue_hull : Polytope or None
        Catalogue hull (physical feasibility); ``None`` when its reconstruction fails.
    spaces : tuple of ProductSpaceGeometry
        Solution spaces of each product, in product order.
    families : tuple of FamilyGeometry
        Family searches that ran, in the order box, component, compensation.
    independent_total_cost : float
        Cost of the independent designs for this component; nonfinite when unavailable.
    metaheuristic : MetaheuristicSummary or None
        Metaheuristic runs; ``None`` without step 6.
    """

    name: ComponentName
    columns: tuple[int, ...]
    complexity_cost: float
    catalogue_hull: Polytope | None
    spaces: tuple[ProductSpaceGeometry, ...]
    families: tuple[FamilyGeometry, ...]
    independent_total_cost: float
    metaheuristic: MetaheuristicSummary | None


@dataclass(frozen=True, slots=True, eq=False)
class SearchRunMetrics(ImmutableArrayRecord):
    """Store the run history of one SSO search as plain series.

    Attributes
    ----------
    kind : {"box", "component"}
        Kind of the search; it selects the metric views.
    target_accepted_fraction : float or None
        Target purity of the growth-rate adaptation when the growth rate adapted; ``None``
        otherwise. The views draw it as the target line.
    metrics : BoxRunMetrics or ComponentRunMetrics
        Run history with the fields of :data:`METRIC_FIELDS`; the other fields keep their
        defaults.
    """

    kind: RunKind
    target_accepted_fraction: float | None
    metrics: BoxRunMetrics | ComponentRunMetrics


@dataclass(frozen=True, slots=True, eq=False)
class EvaluationSeries(ImmutableArrayRecord):
    """Store the B-space evaluation counts of the A-space search of one product.

    Attributes
    ----------
    iteration_evaluations : ndarray of shape (n_iterations,)
        B-space model evaluations of each A-space iteration; NaN for a missing count.
    observed_subtotal : int or None
        Sum of the available counts; ``None`` when no count is available.
    exploration_end : int or None
        Zero-based index of the last exploration iteration; ``None`` when unknown.
    """

    iteration_evaluations: FloatArray
    observed_subtotal: int | None
    exploration_end: int | None


@dataclass(frozen=True, slots=True, eq=False)
class ProductSearchMetrics(ImmutableArrayRecord):
    """Store the run histories of the searches of one product.

    Attributes
    ----------
    box, component : SearchRunMetrics
        Box and component search of step 2.
    compensation : SearchRunMetrics or None
        A-space component search of step 4; ``None`` without it.
    compensation_evaluations : EvaluationSeries or None
        Evaluation counts of the A-space search; ``None`` without step 4.
    """

    box: SearchRunMetrics
    component: SearchRunMetrics
    compensation: SearchRunMetrics | None
    compensation_evaluations: EvaluationSeries | None


@dataclass(frozen=True, slots=True, eq=False)
class UavFigureData(ImmutableArrayRecord):
    """Store every value that a figure of the study draws, as plain data.

    Attributes
    ----------
    products : tuple of str
        Product names, in product order.
    economies_of_scale_factor : float
        Economies-of-scale exponent of the family cost.
    components : tuple of ComponentFigureData
        One record per component, in design-column order.
    search_metrics : tuple of ProductSearchMetrics or None
        Run histories of each product; ``None`` when not kept.
    """

    products: tuple[str, ...]
    economies_of_scale_factor: float
    components: tuple[ComponentFigureData, ...]
    search_metrics: tuple[ProductSearchMetrics, ...] | None = field(default=None)


# ---------- geometry


def _polytope(points: FloatArray) -> Polytope | None:
    """Return the drawn polytope of the convex hull of 2-D or 3-D points.

    Parameters
    ----------
    points : ndarray of shape (n, width)
        Points whose convex hull is drawn; ``width`` is 2 or 3.

    Returns
    -------
    Polytope or None
        Hull vertices and faces; ``None`` for a degenerate hull without area or volume.

    Notes
    -----
    One Qhull run gives both forms. In two dimensions, the hull lists its vertices in boundary
    order, so the one face is ``[0, ..., n - 1]``. In three dimensions, the hull triangulates
    every facet: triangles with the same plane equation form one facet, so the faces hold the
    facet edges without the inner triangulation edges, each in angular order.
    """
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    vertices = np.array(points[hull.vertices], dtype=np.float64)
    if points.shape[1] == 2:
        return Polytope(vertices, (tuple(range(vertices.shape[0])),))
    position = {int(point): index for index, point in enumerate(hull.vertices)}
    groups: dict[tuple[float, ...], set[int]] = {}
    scale = float(np.max(np.abs(hull.equations[:, -1]))) or 1.0
    for simplex, equation in zip(hull.simplices, hull.equations, strict=True):
        key = tuple(np.round(np.append(equation[:-1], equation[-1] / scale), 6))
        groups.setdefault(key, set()).update(int(index) for index in simplex)
    faces: list[tuple[int, ...]] = []
    for key, members in groups.items():
        ordered = sorted(members)
        facet = points[ordered]
        center = np.mean(facet, axis=0)
        normal = np.asarray(key[:3])
        axis = facet[0] - center
        axis = axis / (np.linalg.norm(axis) or 1.0)
        other = np.cross(normal, axis)
        angles = np.arctan2((facet - center) @ other, (facet - center) @ axis)
        faces.append(tuple(position[ordered[int(index)]] for index in np.argsort(angles)))
    return Polytope(vertices, tuple(faces))


def catalogue_polytope(name: ComponentName, data_folder: Path | None) -> Polytope | None:
    """Reconstruct the drawn hull of a component catalogue from its facets.

    Parameters
    ----------
    name : ComponentName
        Component type.
    data_folder : pathlib.Path or None
        Catalogue folder; ``None`` uses the bundled catalogue.

    Returns
    -------
    Polytope or None
        Catalogue hull; ``None`` when the reconstruction fails.

    Notes
    -----
    The facet half-spaces ``-n @ x + n @ p <= 0`` intersect in the hull. A linear program finds
    its Chebyshev center, a strictly interior point, which the half-space intersection needs.
    """
    points, normals = component_hull_facets(name, data_folder=data_folder)
    offsets = np.sum(normals * points, axis=1)
    halfspaces = np.column_stack((-normals, offsets))
    norms = np.linalg.norm(normals, axis=1)
    width = points.shape[1]
    center = linprog(
        np.append(np.zeros(width), -1.0),
        A_ub=np.column_stack((-normals, norms)),
        b_ub=-offsets,
        bounds=[(None, None)] * width + [(0.0, None)],
    )
    if not center.success:
        return None
    try:
        vertices = HalfspaceIntersection(halfspaces, center.x[:width]).intersections
    except QhullError:
        return None
    return _polytope(np.asarray(vertices, dtype=np.float64))


def _region_polytope(region: object, cache: dict[int, Polytope | None]) -> Polytope | None:
    """Return the drawn polytope of one planar region, reconstructed once per call.

    Parameters
    ----------
    region : object
        Candidate region; only a :class:`~designoptpy.sso.PlanarRegion` is reconstructed.
    cache : dict of int to Polytope or None
        Polytopes of the call, keyed by region identity; the result holds the regions during
        the call, so no identity is reused.

    Returns
    -------
    Polytope or None
        Region polytope from the vertices that its planes enumerate; ``None`` for another
        region type or a degenerate region.
    """
    key = id(region)
    if key not in cache:
        polytope = None
        if isinstance(region, PlanarRegion):
            vertices, _, _ = region.convex_hull(1e-9, maximum_candidates=None)
            if vertices.shape[0] > vertices.shape[1]:
                polytope = _polytope(np.asarray(vertices, dtype=np.float64))
        cache[key] = polytope
    return cache[key]


# ---------- figure data of a result


def _group_bounds(
    component: ComponentFamily, groups: Sequence[int]
) -> tuple[GroupBounds | None, ...]:
    """Return the bounds and the start of each group of one assignment.

    Parameters
    ----------
    component : ComponentFamily
        Family search of one component.
    groups : sequence of int
        Zero-based group label of each product.

    Returns
    -------
    tuple of GroupBounds or None
        One entry per group label, in label order. Box groups use the exact box intersection and
        its midpoint; component groups use the pattern row of the commonality check whose
        members are the group members. An entry is ``None`` when no pattern row matches, so a
        later group keeps its index.
    """
    labels = np.asarray(groups)
    bounds: list[GroupBounds | None] = []
    for group in range(int(labels.max()) + 1):
        members = labels == group
        if component.validation is None:
            boxes = np.asarray(component.regions)[:, :, members]
            lower, upper = np.max(boxes[0], axis=1), np.min(boxes[1], axis=1)
            bounds.append(GroupBounds(lower, upper, (lower + upper) / 2.0))
            continue
        validation = component.validation
        rows = np.flatnonzero(np.all(validation.patterns == members, axis=1))
        if rows.size:
            row = int(rows[0])
            bounds.append(
                GroupBounds(
                    validation.lower_bounds[row],
                    validation.upper_bounds[row],
                    validation.designs[row],
                )
            )
        else:
            bounds.append(None)
    return tuple(bounds)


def _family_geometry(kind: FamilyKind, component: ComponentFamily) -> FamilyGeometry:
    """Return the drawn assignments of one component of one family search.

    Parameters
    ----------
    kind : {"box", "component", "compensation"}
        Family search.
    component : ComponentFamily
        Family search of one component.

    Returns
    -------
    FamilyGeometry
        One record per candidate assignment, in candidate-list order.
    """
    assignments: list[AssignmentGeometry] = []
    for candidate in component.result.candidates:
        evidence = candidate.optimization.evidence
        labels = tuple(int(label) for label in candidate.assignment.groups)
        assignments.append(
            AssignmentGeometry(
                labels,
                float(candidate.optimization.cost),
                not (evidence is not None and evidence.reason is not None),
                candidate.optimization.design,
                _group_bounds(component, labels),
            )
        )
    return FamilyGeometry(kind, tuple(assignments))


def _target(options: CommonSsoOptions) -> float | None:
    """Return the target purity of a search whose growth rate adapted, else ``None``.

    Parameters
    ----------
    options : CommonSsoOptions
        Options of the search with ``adaptive_growth`` and ``target_accepted_fraction``.

    Returns
    -------
    float or None
        The target, or ``None`` without adaptation.
    """
    if not options.adaptive_growth:
        return None
    return float(options.target_accepted_fraction)


def _box_run(result: BoxOptimizationResult) -> SearchRunMetrics:
    """Return the plain run history of a box search.

    Parameters
    ----------
    result : BoxOptimizationResult
        Box search of step 2.

    Returns
    -------
    SearchRunMetrics
        Kind ``"box"``, its target, and its run history.
    """
    return SearchRunMetrics("box", _target(result.options), postprocess_box(result))


def _component_run(result: ComponentOptimizationResult) -> SearchRunMetrics:
    """Return the plain run history of a component search.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Component search of step 2 or the A-space search of step 4.

    Returns
    -------
    SearchRunMetrics
        Kind ``"component"``, its target, and its run history.
    """
    return SearchRunMetrics("component", _target(result.options), postprocess_components(result))


def uav_figure_data(result: UavFamilyResult) -> UavFigureData:
    """Build the figure data of a complete study result.

    Parameters
    ----------
    result : UavFamilyResult
        Complete result of :func:`uav_product_family.run`.

    Returns
    -------
    UavFigureData
        Every value that the figures draw. The geometry of each region and of each catalogue is
        reconstructed once (planar regions from the vertices that their planes enumerate, the
        catalogue by half-space intersection); a region without area or volume is ``None``.

    Raises
    ------
    ValueError
        If the result is a preview or lacks a step of a complete run.
    """
    if (
        result.status != "complete"
        or result.solution_spaces is None
        or result.component_family is None
        or result.independent is None
    ):
        raise ValueError("figure data needs a complete study result")
    problem = result.problem
    cache: dict[int, Polytope | None] = {}
    compensation = result.compensation
    components: list[ComponentFigureData] = []
    for index, name in enumerate(QUADROTOR_COMPONENTS):
        columns = tuple(int(column) for column in QUADROTOR_COMPONENTS[name].indices)
        spaces: list[ProductSpaceGeometry] = []
        for product, space in enumerate(result.solution_spaces):
            box = space.box.candidate_box.as_array()[:, list(columns)]
            spaces.append(
                ProductSpaceGeometry(
                    box[0],
                    box[1],
                    _region_polytope(space.component.candidate_regions[index], cache),
                    None
                    if compensation is None
                    else _region_polytope(
                        compensation.family.components[index].regions[product], cache
                    ),
                )
            )
        families = tuple(
            _family_geometry(family.kind, family.components[index]) for family in result.families
        )
        metaheuristic = None
        if result.metaheuristic is not None:
            study: ComponentMetaheuristic = result.metaheuristic[index]
            median = float(study.statistics.runtime_summary.median)
            metaheuristic = MetaheuristicSummary(
                study.name,
                np.array([run.candidate.optimization.cost for run in study.runs], dtype=float),
                np.asarray(study.finite_cost_assignments, dtype=np.int64),
                np.asarray(study.elapsed_seconds, dtype=np.float64),
                float(study.statistics.best_cost),
                median if np.isfinite(median) else None,
                int(study.statistics.number_finite_runs),
            )
        components.append(
            ComponentFigureData(
                name,
                columns,
                float(problem.complexity_cost[index]),
                catalogue_polytope(name, result.options.feasibility_data_folder),
                tuple(spaces),
                families,
                float(result.independent.component_total_costs[index]),
                metaheuristic,
            )
        )
    search_metrics = tuple(
        ProductSearchMetrics(
            _box_run(space.box),
            _component_run(space.component),
            None if compensation is None else _component_run(compensation.a_space[product]),
            None if compensation is None else compensation.evaluation_series[product],
        )
        for product, space in enumerate(result.solution_spaces)
    )
    return UavFigureData(
        tuple(problem.variant_names),
        float(problem.economies_of_scale_factor),
        tuple(components),
        search_metrics,
    )


# ---------- JSON form


def _polytope_value(polytope: Polytope | None) -> RunResultsValue:
    """Return the JSON form of a polytope, or ``None`` (unavailable).

    Parameters
    ----------
    polytope : Polytope or None
        Drawn polytope.

    Returns
    -------
    RunResultsValue
        ``{"vertices": [...], "faces": [...]}`` or ``None``.
    """
    if polytope is None:
        return None
    return {
        "vertices": polytope.vertices.tolist(),
        "faces": [list(face) for face in polytope.faces],
    }


def _metric_value(name: str, value: object) -> RunResultsValue:
    """Return the JSON form of one run-history field; an unrecorded series is unavailable.

    Parameters
    ----------
    name : str
        Field name of :data:`METRIC_FIELDS`.
    value : object
        Field value of a run-history record.

    Returns
    -------
    RunResultsValue
        Texts for ``phase``, integers for counts, numbers otherwise; ``None`` for an empty
        series or ``None``.
    """
    if name == "phase":
        return [str(item) for item in cast(Sequence[object], value)]
    if name in ("final_measure", "is_using_requirement_spaces"):
        return cast(RunResultsValue, value)
    if value is None or np.size(cast(NDArray[np.generic], value)) == 0:
        return None
    array = np.asarray(value)
    listed: RunResultsValue = (
        array.astype(np.int64).tolist() if name in _COUNT_FIELDS else array.tolist()
    )
    return listed


def _run_value(run: SearchRunMetrics | None) -> RunResultsValue:
    """Return the JSON form of the run history of one search, or ``None``.

    Parameters
    ----------
    run : SearchRunMetrics or None
        Run history.

    Returns
    -------
    RunResultsValue
        ``{"kind", "target_accepted_fraction", "metrics"}`` or ``None``.
    """
    if run is None:
        return None
    return {
        "kind": run.kind,
        "target_accepted_fraction": run.target_accepted_fraction,
        "metrics": {
            name: _metric_value(name, getattr(run.metrics, name))
            for name in METRIC_FIELDS[run.kind]
        },
    }


def _metaheuristic_value(study: MetaheuristicSummary | None) -> RunResultsValue:
    """Return the JSON form of a metaheuristic summary, or ``None``.

    Parameters
    ----------
    study : MetaheuristicSummary or None
        Metaheuristic runs of one component.

    Returns
    -------
    RunResultsValue
        The summary keys of the shared contract, or ``None``.
    """
    if study is None:
        return None
    return {
        "name": study.name,
        "costs": study.costs.tolist(),
        "finite_cost_assignments": study.finite_cost_assignments.tolist(),
        "runtimes": study.runtimes.tolist(),
        "best_cost": study.best_cost,
        "runtime_median": study.runtime_median,
        "finite_runs": study.finite_runs,
    }


def _series_value(series: EvaluationSeries | None) -> RunResultsValue:
    """Return the JSON form of the evaluation counts of an A-space search, or ``None``.

    Parameters
    ----------
    series : EvaluationSeries or None
        Evaluation counts.

    Returns
    -------
    RunResultsValue
        ``{"iteration_evaluations", "observed_subtotal", "exploration_end"}`` or ``None``.
    """
    if series is None:
        return None
    return {
        "iteration_evaluations": series.iteration_evaluations.tolist(),
        "observed_subtotal": series.observed_subtotal,
        "exploration_end": series.exploration_end,
    }


def figure_data_mapping(data: UavFigureData) -> dict[str, RunResultsValue]:
    """Return the JSON form of figure data, with the keys of the shared contract.

    Parameters
    ----------
    data : UavFigureData
        Figure data.

    Returns
    -------
    dict of str to RunResultsValue
        ``products``, ``economies_of_scale_factor``, ``components``, and ``search_metrics``.
        ``None`` marks an unavailable value; :func:`~designoptpy.core.io.write_run_results`
        writes it and every nonfinite number as a tag.
    """
    components: list[RunResultsValue] = []
    for component in data.components:
        components.append(
            {
                "name": component.name,
                "columns": list(component.columns),
                "complexity_cost": component.complexity_cost,
                "catalogue_hull": _polytope_value(component.catalogue_hull),
                "spaces": [
                    {
                        "box": {
                            "lower": space.box_lower.tolist(),
                            "upper": space.box_upper.tolist(),
                        },
                        "component": _polytope_value(space.component),
                        "compensation": _polytope_value(space.compensation),
                    }
                    for space in component.spaces
                ],
                "families": [
                    {
                        "kind": family.kind,
                        "assignments": [
                            {
                                "groups": list(assignment.groups),
                                "cost": assignment.cost,
                                "searched": assignment.searched,
                                "design": None
                                if assignment.design is None
                                else assignment.design.tolist(),
                                "group_bounds": [
                                    None
                                    if bounds is None
                                    else {
                                        "lower": bounds.lower.tolist(),
                                        "upper": bounds.upper.tolist(),
                                        "start": None
                                        if bounds.start is None
                                        else bounds.start.tolist(),
                                    }
                                    for bounds in assignment.group_bounds
                                ],
                            }
                            for assignment in family.assignments
                        ],
                    }
                    for family in component.families
                ],
                "independent_total_cost": component.independent_total_cost,
                "metaheuristic": _metaheuristic_value(component.metaheuristic),
            }
        )
    search_metrics: RunResultsValue = None
    if data.search_metrics is not None:
        search_metrics = [
            {
                "box": _run_value(product.box),
                "component": _run_value(product.component),
                "compensation": _run_value(product.compensation),
                "compensation_evaluations": _series_value(product.compensation_evaluations),
            }
            for product in data.search_metrics
        ]
    return {
        "products": list(data.products),
        "economies_of_scale_factor": data.economies_of_scale_factor,
        "components": components,
        "search_metrics": search_metrics,
    }


class _Reader:
    """Read one decoded JSON value of the figure data and name the key path of an error."""

    def __init__(self, value: object, path: str) -> None:
        """Keep the value and its key path.

        Parameters
        ----------
        value : object
            Decoded JSON value: a mapping, a list, a number, text, a Boolean, or ``None``.
        path : str
            Key path of the value, for example ``figure_data.components[0].name``.

        Returns
        -------
        None
            No return value.
        """
        self.value = value
        self.path = path

    def error(self) -> ValueError:
        """Return the error of a malformed value at this key path.

        No call-time inputs.

        Returns
        -------
        ValueError
            ``the figure data of the results file is malformed at <key path>``.
        """
        return ValueError(f"the figure data of the results file is malformed at {self.path}")

    def key(self, name: str) -> _Reader:
        """Return the reader of one key of a mapping value.

        Parameters
        ----------
        name : str
            Required key.

        Returns
        -------
        _Reader
            Reader of the value at ``<path>.<name>``.

        Raises
        ------
        ValueError
            If the value is not a mapping or lacks the key.
        """
        if not isinstance(self.value, Mapping) or name not in self.value:
            raise _Reader(None, f"{self.path}.{name}").error()
        return _Reader(self.value[name], f"{self.path}.{name}")

    def items(self, length: int | None = None) -> list[_Reader]:
        """Return the readers of the entries of a list value.

        Parameters
        ----------
        length : int or None, default=None
            Required number of entries, such as one entry per product; ``None`` accepts any
            number.

        Returns
        -------
        list of _Reader
            Readers at ``<path>[i]``.

        Raises
        ------
        ValueError
            If the value is not a list, or if it has another number of entries than ``length``.
        """
        if not isinstance(self.value, list) or (length is not None and len(self.value) != length):
            raise self.error()
        return [_Reader(item, f"{self.path}[{index}]") for index, item in enumerate(self.value)]

    def optional(self) -> _Reader | None:
        """Return ``None`` for an unavailable value, else this reader.

        No call-time inputs.

        Returns
        -------
        _Reader or None
            This reader, or ``None``.
        """
        return None if self.value is None else self

    def text(self) -> str:
        """Return a text value.

        No call-time inputs.

        Returns
        -------
        str
            The text.

        Raises
        ------
        ValueError
            If the value is not text.
        """
        if not isinstance(self.value, str):
            raise self.error()
        return self.value

    def number(self) -> float:
        """Return a real number, also a decoded nonfinite tag.

        No call-time inputs.

        Returns
        -------
        float
            The number.

        Raises
        ------
        ValueError
            If the value is not a real number.
        """
        if isinstance(self.value, bool) or not isinstance(self.value, int | float):
            raise self.error()
        return float(self.value)

    def integer(self) -> int:
        """Return an integer value.

        No call-time inputs.

        Returns
        -------
        int
            The integer.

        Raises
        ------
        ValueError
            If the value is not an integer.
        """
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise self.error()
        return self.value

    def boolean(self) -> bool:
        """Return a Boolean value.

        No call-time inputs.

        Returns
        -------
        bool
            The Boolean.

        Raises
        ------
        ValueError
            If the value is not a Boolean.
        """
        if not isinstance(self.value, bool):
            raise self.error()
        return self.value

    def _numbers(self, ndim: int, kinds: str) -> NDArray[np.generic]:
        """Return a numeric array of the given axis count and NumPy kinds.

        Parameters
        ----------
        ndim : int
            Required number of axes.
        kinds : str
            Accepted NumPy kind letters, ``"iu"`` for integers or ``"iuf"`` for numbers.

        Returns
        -------
        numpy.ndarray
            The array; an empty list has the shape ``(0,) * ndim``.

        Raises
        ------
        ValueError
            If the value is not a regular numeric array of ``ndim`` axes and an accepted kind.
        """
        try:
            array = np.asarray(self.value)
        except ValueError:
            raise self.error() from None
        if array.size == 0 and isinstance(self.value, list):
            array = array.reshape((0,) * ndim)
        if array.ndim != ndim or array.dtype.kind not in kinds:
            raise self.error()
        return array

    def floats(self, ndim: int) -> FloatArray:
        """Return a float64 array of the given axis count.

        Parameters
        ----------
        ndim : int
            Required number of axes.

        Returns
        -------
        FloatArray
            The numbers, also decoded nonfinite tags.

        Raises
        ------
        ValueError
            If the value is not a regular numeric array of ``ndim`` axes.
        """
        return self._numbers(ndim, "iuf").astype(np.float64)

    def vector(self, length: int) -> FloatArray:
        """Return a float64 vector with a required number of entries.

        Parameters
        ----------
        length : int
            Required number of entries, such as the component width.

        Returns
        -------
        FloatArray
            The numbers, also decoded nonfinite tags, of shape ``(length,)``.

        Raises
        ------
        ValueError
            If the value is not a numeric vector of ``length`` entries.
        """
        values = self.floats(1)
        if values.size != length:
            raise self.error()
        return values

    def integers(self, ndim: int) -> IntArray:
        """Return an int64 array of the given axis count.

        Parameters
        ----------
        ndim : int
            Required number of axes.

        Returns
        -------
        IntArray
            The integers.

        Raises
        ------
        ValueError
            If the value is not a regular integer array of ``ndim`` axes.
        """
        return self._numbers(ndim, "iu").astype(np.int64)


def _read_polytope(reader: _Reader, width: int) -> Polytope | None:
    """Read a polytope in component coordinates, or ``None`` for an unavailable value.

    Parameters
    ----------
    reader : _Reader
        Reader of the value.
    width : int
        Component width, 2 or 3: the number of coordinates of each vertex.

    Returns
    -------
    Polytope or None
        The polytope.

    Raises
    ------
    ValueError
        If a vertex has another number of coordinates than ``width``, a face index names no
        vertex, a 2-D polytope has another number of faces than one, or a 3-D polytope has no
        face. The drawing reads the one 2-D face as the outline.
    """
    if reader.optional() is None:
        return None
    vertices = reader.key("vertices").floats(2)
    if vertices.shape[1] != width:
        raise reader.key("vertices").error()
    face_readers = reader.key("faces").items(1 if width == 2 else None)
    if not face_readers:
        raise reader.key("faces").error()
    faces = tuple(tuple(int(index) for index in face.integers(1)) for face in face_readers)
    if any(index < 0 or index >= vertices.shape[0] for face in faces for index in face):
        raise reader.key("faces").error()
    return Polytope(vertices, faces)


def _read_run(reader: _Reader, kind: RunKind) -> SearchRunMetrics | None:
    """Read the run history of one search, or ``None`` for an unavailable value.

    Parameters
    ----------
    reader : _Reader
        Reader of the value.
    kind : {"box", "component"}
        Kind that the search must have: the box search of a product is ``"box"``, its
        component search and its A-space search are ``"component"``.

    Returns
    -------
    SearchRunMetrics or None
        The run history; fields outside :data:`METRIC_FIELDS` keep their defaults.

    Raises
    ------
    ValueError
        If the kind differs from ``kind``, or if a recorded series has another number of
        rows than ``phase``, which holds one entry per iteration. An unrecorded (empty) series
        is accepted.
    """
    if reader.optional() is None:
        return None
    if reader.key("kind").text() != kind:
        raise reader.key("kind").error()
    target = reader.key("target_accepted_fraction").optional()
    metrics = reader.key("metrics")
    record_type = BoxRunMetrics if kind == "box" else ComponentRunMetrics
    phase = metrics.key("phase")
    try:
        phases = tuple(OptimizationPhase(item.text()) for item in phase.items())
    except ValueError:
        raise phase.error() from None
    values: dict[str, object] = {"phase": phases}
    for name in METRIC_FIELDS[kind]:
        if name == "phase":
            continue
        entry = metrics.key(name)
        if name == "final_measure":
            values[name] = None if entry.optional() is None else entry.number()
        elif name == "is_using_requirement_spaces":
            values[name] = entry.boolean()
        elif entry.optional() is None:
            if name in _OPTIONAL_FIELDS:
                values[name] = None
            elif name in _MATRIX_FIELDS:
                values[name] = np.empty((0, 0), dtype=np.float64)
            else:
                values[name] = np.empty(0, dtype=np.int64 if name in _COUNT_FIELDS else float)
        else:
            series: NDArray[np.generic] = (
                entry.integers(1)
                if name in _COUNT_FIELDS
                else entry.floats(2 if name in _MATRIX_FIELDS else 1)
            )
            # The metric views draw each recorded series against the iterations of phase.
            if series.size and series.shape[0] != len(phases):
                raise entry.error()
            values[name] = series
    return SearchRunMetrics(
        kind,
        None if target is None else target.number(),
        record_type(**values),  # type: ignore[arg-type]
    )


def figure_data_from_mapping(mapping: Mapping[str, object]) -> UavFigureData:
    """Decode the figure data of a read results file.

    Parameters
    ----------
    mapping : Mapping[str, object]
        Decoded ``figure_data`` value (unavailable tags as ``None``, nonfinite tags as floats).

    Returns
    -------
    UavFigureData
        The figure data.

    Raises
    ------
    ValueError
        ``the figure data of the results file is malformed at <key path>`` for a missing key, a
        value of the wrong kind or shape, or a length or width that disagrees with the products
        or the component (see the Notes).

    Notes
    -----
    The decoder checks every length and width that a figure relies on, so a malformed file
    raises here, before a redraw creates its run folder. With ``n`` products and the width
    ``w`` of a component (the number of its design columns):

    - ``products`` holds one to :data:`MAXIMUM_PRODUCTS` (five) names, one per product color.
      ``columns`` are the design columns of the named component in the quadrotor model, so
      ``w`` is 2 or 3 and matches the axis labels.
    - ``spaces`` holds ``n`` entries. Each box bound and each group bound or start has ``w``
      entries, and each polytope vertex has ``w`` coordinates. A 2-D polytope has one face (its
      outline), and a 3-D polytope at least one.
    - ``groups`` holds ``n`` labels from ``0`` to ``n - 1``. ``group_bounds`` holds one entry
      per group label, ``max(groups) + 1``, and ``design`` holds ``(max(groups) + 1) * w``
      numbers.
    - The three metaheuristic series have one entry per run.
    - ``search_metrics`` holds ``n`` entries. The box search has the kind ``"box"``, the
      component and the A-space search the kind ``"component"``, and every recorded series has
      one row per entry of ``phase``.
    """
    root = _Reader(mapping, "figure_data")
    products = tuple(item.text() for item in root.key("products").items())
    # Each product needs its own figure color.
    if not 1 <= len(products) <= MAXIMUM_PRODUCTS:
        raise root.key("products").error()
    count = len(products)
    components: list[ComponentFigureData] = []
    for component in root.key("components").items():
        name_text = component.key("name").text()
        if name_text not in QUADROTOR_COMPONENTS:
            raise component.key("name").error()
        name = cast(ComponentName, name_text)
        columns = tuple(int(column) for column in component.key("columns").integers(1))
        if columns != QUADROTOR_COMPONENTS[name].indices:
            raise component.key("columns").error()
        width = len(columns)
        spaces = tuple(
            ProductSpaceGeometry(
                space.key("box").key("lower").vector(width),
                space.key("box").key("upper").vector(width),
                _read_polytope(space.key("component"), width),
                _read_polytope(space.key("compensation"), width),
            )
            for space in component.key("spaces").items(count)
        )
        families: list[FamilyGeometry] = []
        for family in component.key("families").items():
            kind = family.key("kind").text()
            if kind not in ("box", "component", "compensation"):
                raise family.key("kind").error()
            assignments: list[AssignmentGeometry] = []
            for assignment in family.key("assignments").items():
                labels = tuple(int(label) for label in assignment.key("groups").integers(1))
                if len(labels) != count or any(label < 0 or label >= count for label in labels):
                    raise assignment.key("groups").error()
                groups = max(labels) + 1
                design = assignment.key("design").optional()
                group_bounds: list[GroupBounds | None] = []
                for bounds in assignment.key("group_bounds").items(groups):
                    if bounds.optional() is None:
                        group_bounds.append(None)
                        continue
                    start = bounds.key("start").optional()
                    group_bounds.append(
                        GroupBounds(
                            bounds.key("lower").vector(width),
                            bounds.key("upper").vector(width),
                            None if start is None else start.vector(width),
                        )
                    )
                assignments.append(
                    AssignmentGeometry(
                        labels,
                        assignment.key("cost").number(),
                        assignment.key("searched").boolean(),
                        None if design is None else design.vector(groups * width),
                        tuple(group_bounds),
                    )
                )
            families.append(FamilyGeometry(cast(FamilyKind, kind), tuple(assignments)))
        study = component.key("metaheuristic").optional()
        metaheuristic = None
        if study is not None:
            median = study.key("runtime_median").optional()
            costs = study.key("costs").floats(1)
            finite_cost_assignments = study.key("finite_cost_assignments").integers(1)
            if finite_cost_assignments.size != costs.size:
                raise study.key("finite_cost_assignments").error()
            metaheuristic = MetaheuristicSummary(
                study.key("name").text(),
                costs,
                finite_cost_assignments,
                study.key("runtimes").vector(costs.size),
                study.key("best_cost").number(),
                None if median is None else median.number(),
                study.key("finite_runs").integer(),
            )
        components.append(
            ComponentFigureData(
                name,
                columns,
                component.key("complexity_cost").number(),
                _read_polytope(component.key("catalogue_hull"), width),
                spaces,
                tuple(families),
                component.key("independent_total_cost").number(),
                metaheuristic,
            )
        )
    search_metrics: tuple[ProductSearchMetrics, ...] | None = None
    metrics_reader = root.key("search_metrics").optional()
    if metrics_reader is not None:
        records: list[ProductSearchMetrics] = []
        for product in metrics_reader.items(count):
            box = _read_run(product.key("box"), "box")
            component_run = _read_run(product.key("component"), "component")
            if box is None or component_run is None:
                raise product.error()
            series_reader = product.key("compensation_evaluations").optional()
            series = None
            if series_reader is not None:
                subtotal = series_reader.key("observed_subtotal").optional()
                end = series_reader.key("exploration_end").optional()
                series = EvaluationSeries(
                    series_reader.key("iteration_evaluations").floats(1),
                    None if subtotal is None else subtotal.integer(),
                    None if end is None else end.integer(),
                )
            records.append(
                ProductSearchMetrics(
                    box,
                    component_run,
                    _read_run(product.key("compensation"), "component"),
                    series,
                )
            )
        search_metrics = tuple(records)
    return UavFigureData(
        products,
        root.key("economies_of_scale_factor").number(),
        tuple(components),
        search_metrics,
    )


# ---------- results files


def settings_mapping(options: UavFamilyOptions) -> dict[str, RunResultsValue]:
    """Return the effective study options as plain values.

    Parameters
    ----------
    options : UavFamilyOptions
        Settings of the run.

    Returns
    -------
    dict of str to RunResultsValue
        One entry per option field; the figure options are a nested object. The catalogue
        folder is never written as a path: the key ``catalogue`` holds ``"bundled"`` or
        ``"custom"``. Readers do not interpret the settings.
    """
    values: dict[str, RunResultsValue] = {}
    for item in fields(options):
        value = getattr(options, item.name)
        if item.name == "feasibility_data_folder":
            values["catalogue"] = "bundled" if value is None else "custom"
        elif item.name == "figures":
            values["figures"] = {
                nested.name: cast(RunResultsValue, getattr(value, nested.name))
                for nested in fields(value)
            }
        else:
            values[item.name] = cast(RunResultsValue, value)
    return values


def _run_metrics_value(space: ProductSolutionSpaces) -> RunResultsValue:
    """Return the run histories of the box and the component search of one product.

    Parameters
    ----------
    space : ProductSolutionSpaces
        Searches of one product.

    Returns
    -------
    RunResultsValue
        ``{"box": RUN_METRICS, "component": RUN_METRICS}``.
    """
    return {
        "box": _run_value(_box_run(space.box)),
        "component": _run_value(_component_run(space.component)),
    }


def results_mapping(
    result: UavFamilyResult, *, figure_data: UavFigureData | None = None
) -> dict[str, RunResultsValue]:
    """Return the ``results`` value of ``Results.json`` of a preview or a complete run.

    Parameters
    ----------
    result : UavFamilyResult
        Result of :func:`uav_product_family.run`.
    figure_data : UavFigureData or None, default=None, keyword-only
        Figure data of a complete result, built once by the caller; ``None`` builds it with
        :func:`uav_figure_data`. The geometry reconstruction is the slow part, so a run that
        writes and draws passes its one record.

    Returns
    -------
    dict of str to RunResultsValue
        ``status``, ``products``, and the stored-design responses; a complete run adds
        ``seeds``, ``step_seconds``, ``cost_summary``, and ``figure_data``.
    """
    values: dict[str, RunResultsValue] = {
        "status": result.status,
        "products": list(result.problem.variant_names),
        "stored_design_performance": result.stored_performance.tolist(),
        "stored_design_physical_feasibility": result.stored_physical_feasibility.tolist(),
    }
    if result.status != "complete" or result.seeds is None or result.cost_summary is None:
        return values
    summary = result.cost_summary
    values["seeds"] = np.vstack([search.seeds[0] for search in result.seeds]).tolist()
    values["step_seconds"] = {name: float(seconds) for name, seconds in result.step_seconds.items()}
    values["cost_summary"] = {
        "individual_total": summary.individual_total,
        "searches": [
            {
                "kind": search.kind,
                "total": search.total,
                "component_minimum": list(search.component_minimum),
                "unavailable_components": list(search.unavailable_components),
                "relative_difference": search.relative_difference,
            }
            for search in summary.searches
        ],
    }
    values["figure_data"] = figure_data_mapping(
        uav_figure_data(result) if figure_data is None else figure_data
    )
    return values


def write_uav_results(
    folder: str | Path,
    result: UavFamilyResult,
    *,
    elapsed_seconds: float,
    figure_data: UavFigureData | None = None,
) -> Path:
    """Write ``Results.json`` of a preview or a complete run into its run folder.

    Parameters
    ----------
    folder : str or pathlib.Path
        Existing run folder.
    result : UavFamilyResult
        Result of the run.
    elapsed_seconds : float
        Run time up to the write, in seconds.
    figure_data : UavFigureData or None, default=None, keyword-only
        Figure data of a complete result (see :func:`results_mapping`).

    Returns
    -------
    pathlib.Path
        Path of ``Results.json``; a second call replaces it atomically.
    """
    return write_run_results(
        folder,
        run_name=RUN_NAME,
        elapsed_seconds=elapsed_seconds,
        settings=settings_mapping(result.options),
        results=results_mapping(result, figure_data=figure_data),
    )


def write_product_checkpoint(
    folder: str | Path,
    product_number: int,
    product_name: str,
    seeds: NDArray[np.float64],
    space: ProductSolutionSpaces,
    *,
    options: UavFamilyOptions,
    elapsed_seconds: float,
) -> Path:
    """Write the checkpoint of one finished product, ``checkpoint-product-<p>.json``.

    Parameters
    ----------
    folder : str or pathlib.Path
        Existing run folder.
    product_number : int
        One-based product number ``p``.
    product_name : str
        Product name.
    seeds : ndarray of shape (n_products, 13)
        Qualified seeds of step 1.
    space : ProductSolutionSpaces
        Box and component search of the product.
    options : UavFamilyOptions
        Settings of the run.
    elapsed_seconds : float
        Run time up to the write, in seconds.

    Returns
    -------
    pathlib.Path
        Path of the checkpoint.

    Notes
    -----
    The checkpoint holds its own product only: status ``"checkpoint"``, the product number and
    name, the seeds, the box space, the five component regions as polytopes (``None`` for a
    region without area or volume), the two run times, and the two run histories.
    """
    box = space.box.candidate_box.as_array()
    cache: dict[int, Polytope | None] = {}
    return write_run_results(
        folder,
        run_name=RUN_NAME,
        elapsed_seconds=elapsed_seconds,
        settings=settings_mapping(options),
        results={
            "status": "checkpoint",
            "product_number": product_number,
            "product_name": product_name,
            "seeds": np.asarray(seeds).tolist(),
            "box": {"lower": box[0].tolist(), "upper": box[1].tolist()},
            "component_regions": [
                _polytope_value(_region_polytope(region, cache))
                for region in space.component.candidate_regions
            ],
            "box_seconds": space.box_seconds,
            "component_seconds": space.component_seconds,
            "search_metrics": _run_metrics_value(space),
        },
        file_name=f"checkpoint-product-{product_number}.json",
    )


def read_uav_figure_data(
    path: str | Path, *, input_limits: InputLimits | None = None
) -> UavFigureData:
    """Read the figure data of a ``Results.json`` file of the study.

    Parameters
    ----------
    path : str or pathlib.Path
        Results file.
    input_limits : InputLimits or None, default=None
        Limits of the reader; ``None`` uses ``InputLimits()`` (50 MiB). Pass a larger limit
        for the file of a very long run.

    Returns
    -------
    UavFigureData
        Figure data of a complete run.

    Raises
    ------
    ValueError
        If the file is not a valid results file, holds no figure data (a preview or an
        unfinished run), or holds malformed figure data: a missing key, a value of the wrong
        kind or shape, or a length or width that disagrees with the products or the component
        (:func:`figure_data_from_mapping`). The message names the key path.
    """
    document = read_run_results(path, input_limits=input_limits)
    results = document["results"]
    if (
        not isinstance(results, Mapping)
        or results.get("status") != "complete"
        or not isinstance(results.get("figure_data"), Mapping)
    ):
        raise ValueError(NO_FIGURE_DATA)
    return figure_data_from_mapping(cast(Mapping[str, object], results["figure_data"]))
