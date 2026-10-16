"""Expose component solution space optimization through one public module.

The implementation uses separate modules for region operations, trimming, convergence, and
optimization.
This module re-exports their public names. Each object keeps the module name of its owning
implementation module, so ``inspect`` can read its source.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from ._component_orchestration import optimize_components, postprocess_components
from ._component_regions import ShapeSamplingControls, sample_component_shapes
from ._component_trimming import (
    ComponentChoiceStrategy,
    ComponentTrimmingControls,
    ComponentTrimResult,
    CutCostStrategy,
    CutDiagnostics,
    OptimalComponentChoiceStrategy,
    SelectionCriterion,
    balanced_component_choice,
    choose_component_trim_result,
    component_trimming_component_choice,
    component_trimming_cost,
    component_trimming_leanness,
    component_trimming_optimal_choice,
    preserve_viable_cut_cost,
    trim_components,
)
from .regions.corner import corner_cut_candidates, corner_removal_candidates
from .regions.planar import planar_cut_candidates, planar_trimming_candidates

__all__ = [
    "ComponentChoiceStrategy",
    "ComponentTrimResult",
    "ComponentTrimmingControls",
    "CutCostStrategy",
    "CutDiagnostics",
    "OptimalComponentChoiceStrategy",
    "SelectionCriterion",
    "ShapeSamplingControls",
    "balanced_component_choice",
    "choose_component_trim_result",
    "component_trimming_component_choice",
    "component_trimming_cost",
    "component_trimming_leanness",
    "component_trimming_optimal_choice",
    "corner_cut_candidates",
    "corner_removal_candidates",
    "optimize_components",
    "planar_cut_candidates",
    "planar_trimming_candidates",
    "postprocess_components",
    "preserve_viable_cut_cost",
    "sample_component_shapes",
    "trim_components",
]
