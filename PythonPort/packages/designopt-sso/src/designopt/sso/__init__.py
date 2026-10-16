"""Expose solution space optimization, Box X-Ray, and product-family design.

The package provides box and component searches, evaluation adapters, and plotting functions.
Solution space searches use sampled requirement deficits to grow and trim acceptable design regions.
Solution Space Optimization (SSO) searches for sets of acceptable designs, rather than one optimum.
A deficit at or below zero satisfies a requirement; a positive deficit violates it.

Public names load their owning modules only when requested.
This is lazy loading. Importing a schema or protocol does not load unrelated plots.
Required dependencies remain required; their errors can occur at first export use.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from designopt.core import DesignEvaluation
    from designopt.sso._geometry_policy import GeometryWorkPolicy
    from designopt.sso._work import (
        ModelWorkLimitError,
        ModelWorkPolicy,
        ModelWorkSummary,
    )
    from designopt.sso.batch import (
        BatchCase,
        BatchResult,
        BatchRun,
        BatchSsoResult,
        BatchSsoRun,
        iter_batch,
        iter_batch_sso_stochastic_analysis,
        read_batch_cases,
        run_batch,
    )
    from designopt.sso.batch_plotting import (
        plot_batch_box_metrics,
        plot_batch_component_metrics,
        plot_sso_comparison_box_component_metrics,
    )
    from designopt.sso.box import (
        BoxTrimResult,
        box_measure_minimum_length,
        box_measure_volume,
        grow_box,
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
    from designopt.sso.component import (
        ComponentTrimResult,
        CutDiagnostics,
        balanced_component_choice,
        component_trimming_component_choice,
        component_trimming_cost,
        component_trimming_leanness,
        component_trimming_optimal_choice,
        corner_removal_candidates,
        optimize_components,
        planar_cut_candidates,
        planar_trimming_candidates,
        postprocess_components,
        preserve_viable_cut_cost,
        sample_component_shapes,
        trim_components,
    )
    from designopt.sso.evaluation import (
        CompensationEvaluationOutput,
        CompensationEvaluator,
        CompensationOptimizationStep,
        CompensationSampleResult,
        CompensationScoring,
        CompositeDesignEvaluator,
        DesignEvaluator,
        FastForwardEvaluationOutput,
        FastForwardEvaluator,
        MappingEvaluationOutput,
        MappingEvaluator,
        MeasureDeficitOptions,
        MultiFidelityEvaluator,
        deficit_to_label_score,
        evaluate,
        label_evaluation,
        measure_to_deficit,
        scipy_compensation_optimizer,
        score_threshold_decision,
    )
    from designopt.sso.evaluation_schema import EvaluationSchema
    from designopt.sso.models import (
        Box,
        BoxOptimizationResult,
        BoxRunMetrics,
        BoxSsoOptions,
        CommonSsoOptions,
        ComponentOptimizationResult,
        ComponentRunMetrics,
        ComponentSsoOptions,
        DesignLabels,
        LeannessPolicy,
        OptimizationPhase,
        ProjectionEvaluation,
        RequirementSpace,
        ShapeType,
        SsoOptimizationResult,
        TrimmingOrderMode,
        TrimmingPasses,
    )
    from designopt.sso.plotting import (
        SelectiveProjectionPlotResult,
        evaluate_selective_projection,
        plot_box,
        plot_box_metrics,
        plot_candidate_space_1d,
        plot_candidate_space_2d,
        plot_candidate_space_3d,
        plot_component_evolution,
        plot_component_metrics,
        plot_intervals,
        plot_projection,
        plot_region,
        plot_selective_projection,
    )
    from designopt.sso.regions import (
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
        PlanarCut,
        PlanarRegion,
        PlanarTrimmingOptions,
        RegionClassification,
        RegionDefinition,
        RegionQuery,
        SamplingResult,
        TrimmableCandidateRegion,
        prune_corner_cuts,
        prune_planar_cuts,
        sample_all_feasible,
        sample_individual_feasible,
        sample_set_hit_and_run,
    )
    from designopt.sso.xray import (
        DesignParameter,
        DesignVariable,
        QuantityOfInterest,
        XRayDomain,
        XRayEvaluationCancelledError,
        XRayOptimizationResult,
        XRayOptimizationWorkPlan,
        XRayProjectionResult,
        XRayResourceLimits,
        XRaySession,
        XRayWorkPlan,
        parse_xray_workbook,
    )

_EXPORT_MODULES: dict[str, str] = {
    "AnalyticalRegion": "designopt.sso.regions",
    "BatchCase": "designopt.sso.batch",
    "BatchResult": "designopt.sso.batch",
    "BatchRun": "designopt.sso.batch",
    "BatchSsoResult": "designopt.sso.batch",
    "BatchSsoRun": "designopt.sso.batch",
    "BoundingBoxRegion": "designopt.sso.regions",
    "Box": "designopt.sso.models",
    "BoxOptimizationResult": "designopt.sso.models",
    "BoxRunMetrics": "designopt.sso.models",
    "BoxSsoOptions": "designopt.sso.models",
    "BoxTrimResult": "designopt.sso.box",
    "CandidateRegion": "designopt.sso.regions",
    "CommonSsoOptions": "designopt.sso.models",
    "CompensationEvaluationOutput": "designopt.sso.evaluation",
    "CompensationEvaluator": "designopt.sso.evaluation",
    "CompensationOptimizationStep": "designopt.sso.evaluation",
    "CompensationSampleResult": "designopt.sso.evaluation",
    "CompensationScoring": "designopt.sso.evaluation",
    "ComponentLayout": "designopt.sso.regions",
    "ComponentOptimizationResult": "designopt.sso.models",
    "ComponentRunMetrics": "designopt.sso.models",
    "ComponentSsoOptions": "designopt.sso.models",
    "ComponentTrimResult": "designopt.sso.component",
    "CompositeDesignEvaluator": "designopt.sso.evaluation",
    "ConvexHullRegion": "designopt.sso.regions",
    "CornerCut": "designopt.sso.regions",
    "CornerRemovalRegion": "designopt.sso.regions",
    "CornerTrimmingOptions": "designopt.sso.regions",
    "CutDiagnostics": "designopt.sso.component",
    "DesignEvaluation": "designopt.core",
    "DesignEvaluator": "designopt.sso.evaluation",
    "DesignLabels": "designopt.sso.models",
    "DesignParameter": "designopt.sso.xray",
    "DesignVariable": "designopt.sso.xray",
    "EvaluationSchema": "designopt.sso.evaluation_schema",
    "FastForwardEvaluationOutput": "designopt.sso.evaluation",
    "FastForwardEvaluator": "designopt.sso.evaluation",
    "GeometryComparable": "designopt.sso.regions",
    "GeometryWorkPolicy": "designopt.sso._geometry_policy",
    "LeannessPolicy": "designopt.sso.models",
    "MappingEvaluationOutput": "designopt.sso.evaluation",
    "MappingEvaluator": "designopt.sso.evaluation",
    "MeasureDeficitOptions": "designopt.sso.evaluation",
    "MeasureEstimate": "designopt.sso.regions",
    "ModelWorkLimitError": "designopt.sso._work",
    "ModelWorkPolicy": "designopt.sso._work",
    "ModelWorkSummary": "designopt.sso._work",
    "MultiFidelityEvaluator": "designopt.sso.evaluation",
    "OptimizationPhase": "designopt.sso.models",
    "PlanarCut": "designopt.sso.regions",
    "PlanarRegion": "designopt.sso.regions",
    "PlanarTrimmingOptions": "designopt.sso.regions",
    "ProjectionEvaluation": "designopt.sso.models",
    "QuantityOfInterest": "designopt.sso.xray",
    "RegionClassification": "designopt.sso.regions",
    "RegionDefinition": "designopt.sso.regions",
    "RegionQuery": "designopt.sso.regions",
    "RequirementSpace": "designopt.sso.models",
    "SamplingResult": "designopt.sso.regions",
    "SelectiveProjectionPlotResult": "designopt.sso.plotting",
    "ShapeType": "designopt.sso.models",
    "SsoOptimizationResult": "designopt.sso.models",
    "TrimmableCandidateRegion": "designopt.sso.regions",
    "TrimmingOrderMode": "designopt.sso.models",
    "TrimmingPasses": "designopt.sso.models",
    "XRayDomain": "designopt.sso.xray",
    "XRayEvaluationCancelledError": "designopt.sso.xray",
    "XRayOptimizationResult": "designopt.sso.xray",
    "XRayOptimizationWorkPlan": "designopt.sso.xray",
    "XRayProjectionResult": "designopt.sso.xray",
    "XRayResourceLimits": "designopt.sso.xray",
    "XRaySession": "designopt.sso.xray",
    "XRayWorkPlan": "designopt.sso.xray",
    "balanced_component_choice": "designopt.sso.component",
    "box_measure_minimum_length": "designopt.sso.box",
    "box_measure_volume": "designopt.sso.box",
    "component_trimming_component_choice": "designopt.sso.component",
    "component_trimming_cost": "designopt.sso.component",
    "component_trimming_leanness": "designopt.sso.component",
    "component_trimming_optimal_choice": "designopt.sso.component",
    "corner_removal_candidates": "designopt.sso.component",
    "deficit_to_label_score": "designopt.sso.evaluation",
    "evaluate": "designopt.sso.evaluation",
    "evaluate_selective_projection": "designopt.sso.plotting",
    "grow_box": "designopt.sso.box",
    "iter_batch": "designopt.sso.batch",
    "iter_batch_sso_stochastic_analysis": "designopt.sso.batch",
    "growth_rate_adaptation_linear": "designopt.sso.box",
    "growth_rate_adaptation_volume": "designopt.sso.box",
    "growth_rate_adaptation_volume_conservative": "designopt.sso.box",
    "label_evaluation": "designopt.sso.evaluation",
    "make_box_lean": "designopt.sso.box",
    "measure_to_deficit": "designopt.sso.evaluation",
    "optimize_box": "designopt.sso.box",
    "optimize_components": "designopt.sso.component",
    "parse_xray_workbook": "designopt.sso.xray",
    "planar_cut_candidates": "designopt.sso.component",
    "planar_trimming_candidates": "designopt.sso.component",
    "plot_batch_box_metrics": "designopt.sso.batch_plotting",
    "plot_batch_component_metrics": "designopt.sso.batch_plotting",
    "plot_box": "designopt.sso.plotting",
    "plot_box_metrics": "designopt.sso.plotting",
    "plot_candidate_space_1d": "designopt.sso.plotting",
    "plot_candidate_space_2d": "designopt.sso.plotting",
    "plot_candidate_space_3d": "designopt.sso.plotting",
    "plot_component_evolution": "designopt.sso.plotting",
    "plot_component_metrics": "designopt.sso.plotting",
    "plot_intervals": "designopt.sso.plotting",
    "plot_projection": "designopt.sso.plotting",
    "plot_region": "designopt.sso.plotting",
    "plot_selective_projection": "designopt.sso.plotting",
    "plot_sso_comparison_box_component_metrics": "designopt.sso.batch_plotting",
    "postprocess_box": "designopt.sso.box",
    "postprocess_components": "designopt.sso.component",
    "preserve_viable_cut_cost": "designopt.sso.component",
    "prune_corner_cuts": "designopt.sso.regions",
    "prune_planar_cuts": "designopt.sso.regions",
    "read_batch_cases": "designopt.sso.batch",
    "run_batch": "designopt.sso.batch",
    "sample_all_feasible": "designopt.sso.regions",
    "sample_box": "designopt.sso.box",
    "sample_component_shapes": "designopt.sso.component",
    "sample_individual_feasible": "designopt.sso.regions",
    "sample_set_hit_and_run": "designopt.sso.regions",
    "scipy_compensation_optimizer": "designopt.sso.evaluation",
    "score_threshold_decision": "designopt.sso.evaluation",
    "trim_box": "designopt.sso.box",
    "trim_components": "designopt.sso.component",
    "trimming_order": "designopt.sso.box",
}


def __getattr__(name: str) -> object:
    """Load the owner of a requested public export and retain its binding.

    Parameters
    ----------
    name : str
        Public function, class, or policy requested from this package.

    Returns
    -------
    object
        The owning module's exported value. Later requests reuse this binding.

    Raises
    ------
    AttributeError
        If the name is not a public export.

    Notes
    -----
    Import each owner only when its export is requested. This is lazy loading.
    It keeps unrelated solvers and plotting modules out of narrow imports.
    Dependency errors can therefore occur when an export is first requested.
    """
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List public exports before their owning modules are loaded.

    Returns
    -------
    list of str
        Available package bindings and deferred public exports.

    Notes
    -----
    Listing names does not request their values or import their owners.
    This preserves interactive discovery, such as completion and Python dir().
    """
    return sorted(set(globals()) | set(_EXPORT_MODULES))


__all__ = [
    "AnalyticalRegion",
    "BatchCase",
    "BatchResult",
    "BatchRun",
    "BatchSsoResult",
    "BatchSsoRun",
    "BoundingBoxRegion",
    "Box",
    "BoxOptimizationResult",
    "BoxRunMetrics",
    "BoxSsoOptions",
    "BoxTrimResult",
    "CandidateRegion",
    "CommonSsoOptions",
    "CompensationEvaluationOutput",
    "CompensationEvaluator",
    "CompensationOptimizationStep",
    "CompensationSampleResult",
    "CompensationScoring",
    "ComponentLayout",
    "ComponentOptimizationResult",
    "ComponentRunMetrics",
    "ComponentSsoOptions",
    "ComponentTrimResult",
    "CompositeDesignEvaluator",
    "ConvexHullRegion",
    "CornerCut",
    "CornerRemovalRegion",
    "CornerTrimmingOptions",
    "CutDiagnostics",
    "DesignEvaluation",
    "DesignEvaluator",
    "DesignLabels",
    "DesignParameter",
    "DesignVariable",
    "EvaluationSchema",
    "FastForwardEvaluationOutput",
    "FastForwardEvaluator",
    "GeometryComparable",
    "GeometryWorkPolicy",
    "LeannessPolicy",
    "MappingEvaluationOutput",
    "MappingEvaluator",
    "MeasureDeficitOptions",
    "MeasureEstimate",
    "ModelWorkLimitError",
    "ModelWorkPolicy",
    "ModelWorkSummary",
    "MultiFidelityEvaluator",
    "OptimizationPhase",
    "PlanarCut",
    "PlanarRegion",
    "PlanarTrimmingOptions",
    "ProjectionEvaluation",
    "QuantityOfInterest",
    "RegionClassification",
    "RegionDefinition",
    "RegionQuery",
    "RequirementSpace",
    "SamplingResult",
    "SelectiveProjectionPlotResult",
    "ShapeType",
    "SsoOptimizationResult",
    "TrimmableCandidateRegion",
    "TrimmingOrderMode",
    "TrimmingPasses",
    "XRayDomain",
    "XRayEvaluationCancelledError",
    "XRayOptimizationResult",
    "XRayOptimizationWorkPlan",
    "XRayProjectionResult",
    "XRayResourceLimits",
    "XRaySession",
    "XRayWorkPlan",
    "balanced_component_choice",
    "box_measure_minimum_length",
    "box_measure_volume",
    "component_trimming_component_choice",
    "component_trimming_cost",
    "component_trimming_leanness",
    "component_trimming_optimal_choice",
    "corner_removal_candidates",
    "deficit_to_label_score",
    "evaluate",
    "evaluate_selective_projection",
    "grow_box",
    "growth_rate_adaptation_linear",
    "growth_rate_adaptation_volume",
    "growth_rate_adaptation_volume_conservative",
    "iter_batch",
    "iter_batch_sso_stochastic_analysis",
    "label_evaluation",
    "make_box_lean",
    "measure_to_deficit",
    "optimize_box",
    "optimize_components",
    "parse_xray_workbook",
    "planar_cut_candidates",
    "planar_trimming_candidates",
    "plot_batch_box_metrics",
    "plot_batch_component_metrics",
    "plot_box",
    "plot_box_metrics",
    "plot_candidate_space_1d",
    "plot_candidate_space_2d",
    "plot_candidate_space_3d",
    "plot_component_evolution",
    "plot_component_metrics",
    "plot_intervals",
    "plot_projection",
    "plot_region",
    "plot_selective_projection",
    "plot_sso_comparison_box_component_metrics",
    "postprocess_box",
    "postprocess_components",
    "preserve_viable_cut_cost",
    "prune_corner_cuts",
    "prune_planar_cuts",
    "read_batch_cases",
    "run_batch",
    "sample_all_feasible",
    "sample_box",
    "sample_component_shapes",
    "sample_individual_feasible",
    "sample_set_hit_and_run",
    "scipy_compensation_optimizer",
    "score_threshold_decision",
    "trim_box",
    "trim_components",
    "trimming_order",
]
