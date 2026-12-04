# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solution space optimization: box and component searches, regions, and batch studies.

Solution space optimization (SSO) searches for a set of acceptable designs, rather than one
optimum. It grows and trims a candidate region from sampled requirement deficits: a deficit at
or below zero satisfies a requirement, and a positive deficit violates it.
:mod:`designoptpy.sso.box` explains box SSO, the section below explains component SSO, and
:mod:`designoptpy.sso.models` defines the shared terms. The package also holds the evaluation
adapters, the candidate regions of component SSO, purity validation, and batch runs.

Importing this package imports every listed name. It does not import Matplotlib, and it loads no
SciPy module: a function that needs SciPy, such as a linear program, a hull, or a local solve,
imports it on its first call. Import plots from ``designoptpy.sso.plotting``,
``designoptpy.sso.box_plotting``, and ``designoptpy.sso.batch_plotting``, and the Box X-Ray
engine from ``designoptpy.sso.xray``. Import shared core objects, such as ``Box``,
``RequirementSpace``, ``DesignEvaluation``, and ``DesignEvaluator``, from ``designoptpy.core``
and its submodules.

Component SSO
-------------
A component is a group of design variables, such as the thickness and the modulus of one truss
element, or the coordinates of one movable node (:class:`~designoptpy.sso.regions.ComponentLayout`
assigns them). Component SSO
(:func:`optimize_components`) represents the solution space as the Cartesian product of one
candidate region per component: each component can take any value in its own region, whatever
values the other components take. The product combines one local design from every component
region into a full design. Its total measure is the product of the component measures. One
iteration does these steps:

1. In the exploration phase, grow every region and measure the grown regions.
2. Draw full designs inside the product and evaluate them.
3. Label each row. An exploration batch without a viable row (acceptable and useful) rolls back
   to the previous regions, as does a batch with purity below ``minimum_purity_reset`` under
   adaptive growth. A consolidation batch without a viable row stops the run.
4. In exploration, adapt the growth rate from the purity and the products of the component
   measures of the grown and the accepted regions.
5. Assemble the trimming rows: the batch, the reused earlier rows in consolidation, shape rows,
   and padding rows (:class:`ComponentSsoOptions` defines the last two). Shape and padding rows
   need no model evaluation, so they get fixed labels.
6. Trim the regions so that the rejected rows leave the product (:func:`trim_components`), then
   apply iteration leanness.
7. In exploration, compare the accepted regions with the previous ones for convergence.

Iteration leanness (section "Leanness" below) uses evaluated rows only, so padding and shape rows
cannot change a leanness cut.

The search uses finite samples only, so it cannot prove that every design in the product is
acceptable. After final leanness, the run checks that every returned region still contains an
acceptable and useful evaluated row of the latest accepted evidence: a witness.

Component trimming
------------------
Trimming removes rejected rows from the product while it keeps the viable rows, the rows that the
caller marks to keep, inside. A pass processes one removal order of rejected rows. At each rejected
row that is still inside the product, each component region proposes cuts that remove the row
(``propose_trimming``). Each proposal has a removal mask: True for each row that the cut would
remove from the component. The pass ranks the proposals of each component (``cut_cost``), then ranks
the best proposals of the components against each other (``component_choice``), and applies the
winner. This greedy selection does not search every combination of cuts.

The rankings are lexicographic: they compare criteria in order, and the first unequal criterion
decides. Larger ranks are preferred. An exact tie keeps the first proposal in the proposal order of
the region and the first component in layout order. Equal ranks mean equal observed sample
consequences, so this first-tie rule needs no geometry, and the proposal order is deterministic, so
the choice is repeatable.

The excluded rows are the rows listed in any removal order. Every pass counts exclusions against
this one set, so passes with different orders are comparable. A pass chooser ranks the complete
passes and selects the returned one.

An anchor is a viable row, initially inside the product, that a pass tries to keep. Anchors
diversify the passes. A cut violates the anchor when it removes the anchor from the membership of
its component. A pass prefers anchor-keeping cuts and uses a violating cut only when no component
offers an anchor-keeping one. This is anchor relaxation. The primary job of a pass is to exclude the
rejected rows; without the relaxation, a strict pass could keep a known rejected row inside and
still win the pass selection. The coverage of the anchor is then left to other passes.
:class:`~designoptpy.sso.TrimmingPasses` selects the anchors to try.

Unavailable and rank-deficient geometry
---------------------------------------
Geometry is unavailable when floating-point arithmetic cannot represent it. An unavailable proposal
or trial keeps the affected component unchanged and is recorded as
:class:`~designoptpy.sso.geometry_policy.GeometryEvidence`. A trial whose measure alone is
unavailable leaves the ranking of a strategy that reads measures, and is recorded the same way.
Other proposals still compete, but the search can no longer certify completion. This differs from a
complete search that finds no useful cut.

A hull trial is rank-deficient when its inside evidence cannot span a full-dimensional hull: it has
at most ``d`` rows, or a numerical affine rank below ``d``, in ``d`` coordinates
(:class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError`). The trial region would be
lower-dimensional, with zero measure. That set is well defined, but a hull region cannot represent
it, so it can never be the best proposal. The search therefore rejects the trial, counts it, and
records no unavailable geometry. A search with rejected trials can still be complete. Only trials
that rank or test one proposal are rejected this way; the evidence refresh and the update of a
selected cut keep the unavailable path.

Viable-volume estimate
----------------------
The criterion ``"VolumeInsideViable"`` ranks the viable volume that the product keeps, estimated
from the samples. The estimate is the volume of the bounding box of the retained viable rows, times
the fraction of all rows inside that box that are retained viable rows. For uniform samples, the
fraction estimates the viable fraction of the box. The estimate ranks viable evidence, not the
region measure: it penalizes a region that keeps few viable rows, and a large region with a single
viable row has a zero estimate.

Leanness
--------
Leanness removes geometry that no kept row supports, while it keeps every protected row: a kept row
inside the product. A leanness pass offers each rejected row that is still inside the product to
every component. A cut is safe when it removes at least one unprotected row and no protected row.
The pass applies all safe cuts of a component together and checks the combined region. Individually
safe cuts need not stay safe together, because a combined or refitted region can differ from each
single cut. When the combined region is unavailable, loses a protected row, or keeps the rejected
row, the pass applies the first safe cut alone. The accepted region can then remove fewer rows than
the union of the safe masks. Without a safe cut, the component stays unchanged for that row. The
guarantee covers evaluated protected rows only; it does not certify unsampled designs.
"""

from designoptpy.sso._component_orchestration import optimize_components, postprocess_components
from designoptpy.sso._component_regions import ShapeSamplingControls, sample_component_shapes
from designoptpy.sso._component_trimming import (
    ComponentChoiceStrategy,
    ComponentTrimmingControls,
    ComponentTrimResult,
    CutCostStrategy,
    CutDiagnostics,
    OptimalComponentChoiceStrategy,
    SelectionCriterion,
    balanced_component_choice,
    choose_component_trim_result,
    component_trimming_leanness,
    preserve_viable_cut_cost,
    trim_components,
)
from designoptpy.sso.batch import (
    BatchCase,
    BatchCaseLimits,
    BatchMetricSeries,
    BatchMetricSeriesResult,
    BatchPlotFamily,
    BatchResult,
    BatchRun,
    BatchSeriesStatus,
    BatchSsoResult,
    BatchSsoRun,
    CaseLimitsWarning,
    DescriptiveStatistics,
    MetricAvailability,
    OptionValueSource,
    SensitivitySelection,
    batch_box_metric_series,
    batch_component_metric_series,
    descriptive_statistics,
    iter_batch,
    iter_batch_sso_stochastic_analysis,
    paired_difference_statistics,
    read_batch_cases,
    run_batch,
    sensitivity_selections,
    sso_stochastic_options,
)
from designoptpy.sso.box import (
    BoxTrimmingControls,
    BoxTrimResult,
    box_measure_minimum_length,
    box_measure_volume,
    growth_rate_adaptation_linear,
    growth_rate_adaptation_volume,
    growth_rate_adaptation_volume_conservative,
    make_box_lean,
    optimize_box,
    postprocess_box,
    sample_box,
    trim_box,
    trimming_order,
)
from designoptpy.sso.evaluation import (
    CompensationBaseEvaluationRecord,
    CompensationEvaluationMetadata,
    CompensationEvaluator,
    CompensationOptimizationStep,
    CompensationSampleResult,
    CompensationScoring,
    FastForwardEvaluationMetadata,
    FastForwardEvaluator,
    MappingEvaluationMetadata,
    MappingEvaluator,
    MeasureDeficitOptions,
    MultiFidelityEvaluator,
    evaluate,
    label_evaluation,
    scipy_compensation_optimizer,
    score_threshold_decision,
)
from designoptpy.sso.geometry_policy import GeometryWorkPolicy
from designoptpy.sso.models import (
    BoxIterationRecord,
    BoxOptimizationResult,
    BoxRunMetrics,
    BoxSsoOptions,
    CommonSsoOptions,
    ComponentFinalLeanness,
    ComponentIterationRecord,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    DesignLabels,
    FinalizationTimings,
    GrowthRateUpdate,
    IterationTimings,
    LeannessPolicy,
    OptimizationPhase,
    ProjectionEvaluation,
    ProjectionPanel,
    ShapeType,
    SsoOperationSummary,
    SsoOptimizationResult,
    SsoTerminationReason,
    StoredProjectionEvaluation,
    StoredRowsEvaluation,
    TrimmingOrderMode,
    TrimmingPasses,
    TrimmingTimings,
)
from designoptpy.sso.purity import SolutionSpacePurityEstimate, estimate_solution_space_purity
from designoptpy.sso.regions import (
    AnalyticalRegion,
    BoundingBoxRegion,
    CandidateRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    CornerTrimmingOptions,
    GeometryComparable,
    MeasureEstimate,
    MeasureOptions,
    PlanarCut,
    PlanarRegion,
    PlanarTrimmingOptions,
    RegionClassification,
    RegionDefinition,
    RegionQuery,
    SamplingControls,
    SamplingResult,
    TrimmableCandidateRegion,
    prune_corner_cuts,
    prune_planar_cuts,
    prune_planar_cuts_by_witness,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
)
from designoptpy.sso.regions.corner import corner_removal_candidates
from designoptpy.sso.regions.planar import planar_cut_candidates, planar_trimming_candidates

__all__ = [
    "AnalyticalRegion",
    "BatchCase",
    "BatchCaseLimits",
    "BatchMetricSeries",
    "BatchMetricSeriesResult",
    "BatchPlotFamily",
    "BatchResult",
    "BatchRun",
    "BatchSeriesStatus",
    "BatchSsoResult",
    "BatchSsoRun",
    "BoundingBoxRegion",
    "BoxIterationRecord",
    "BoxOptimizationResult",
    "BoxRunMetrics",
    "BoxSsoOptions",
    "BoxTrimResult",
    "BoxTrimmingControls",
    "CandidateRegion",
    "CaseLimitsWarning",
    "CommonSsoOptions",
    "CompensationBaseEvaluationRecord",
    "CompensationEvaluationMetadata",
    "CompensationEvaluator",
    "CompensationOptimizationStep",
    "CompensationSampleResult",
    "CompensationScoring",
    "ComponentChoiceStrategy",
    "ComponentFinalLeanness",
    "ComponentIterationRecord",
    "ComponentLayout",
    "ComponentOptimizationResult",
    "ComponentRunMetrics",
    "ComponentSsoOptions",
    "ComponentTrimResult",
    "ComponentTrimmingControls",
    "ConvexHullRegion",
    "CornerCut",
    "CornerRemovalRegion",
    "CornerTrimmingOptions",
    "CutCostStrategy",
    "CutDiagnostics",
    "DescriptiveStatistics",
    "DesignLabels",
    "FastForwardEvaluationMetadata",
    "FastForwardEvaluator",
    "FinalizationTimings",
    "GeometryComparable",
    "GeometryWorkPolicy",
    "GrowthRateUpdate",
    "IterationTimings",
    "LeannessPolicy",
    "MappingEvaluationMetadata",
    "MappingEvaluator",
    "MeasureDeficitOptions",
    "MeasureEstimate",
    "MeasureOptions",
    "MetricAvailability",
    "MultiFidelityEvaluator",
    "OptimalComponentChoiceStrategy",
    "OptimizationPhase",
    "OptionValueSource",
    "PlanarCut",
    "PlanarRegion",
    "PlanarTrimmingOptions",
    "ProjectionEvaluation",
    "ProjectionPanel",
    "RegionClassification",
    "RegionDefinition",
    "RegionQuery",
    "SamplingControls",
    "SamplingResult",
    "SelectionCriterion",
    "SensitivitySelection",
    "ShapeSamplingControls",
    "ShapeType",
    "SolutionSpacePurityEstimate",
    "SsoOperationSummary",
    "SsoOptimizationResult",
    "SsoTerminationReason",
    "StoredProjectionEvaluation",
    "StoredRowsEvaluation",
    "TrimmableCandidateRegion",
    "TrimmingOrderMode",
    "TrimmingPasses",
    "TrimmingTimings",
    "balanced_component_choice",
    "batch_box_metric_series",
    "batch_component_metric_series",
    "box_measure_minimum_length",
    "box_measure_volume",
    "choose_component_trim_result",
    "component_trimming_leanness",
    "corner_removal_candidates",
    "descriptive_statistics",
    "estimate_solution_space_purity",
    "evaluate",
    "growth_rate_adaptation_linear",
    "growth_rate_adaptation_volume",
    "growth_rate_adaptation_volume_conservative",
    "iter_batch",
    "iter_batch_sso_stochastic_analysis",
    "label_evaluation",
    "make_box_lean",
    "optimize_box",
    "optimize_components",
    "paired_difference_statistics",
    "planar_cut_candidates",
    "planar_trimming_candidates",
    "postprocess_box",
    "postprocess_components",
    "preserve_viable_cut_cost",
    "prune_corner_cuts",
    "prune_planar_cuts",
    "prune_planar_cuts_by_witness",
    "read_batch_cases",
    "run_batch",
    "sample_all_feasible",
    "sample_box",
    "sample_component_shapes",
    "sample_individual_feasible",
    "sample_set_hit_and_run",
    "scipy_compensation_optimizer",
    "score_threshold_decision",
    "sensitivity_selections",
    "sso_stochastic_options",
    "trim_box",
    "trim_components",
    "trimming_order",
]
