"""Public compatibility façade for component-wise solution-space optimization.

The implementation is partitioned into region operations, trimming and mask
state, convergence policy, and optimization orchestration. Existing imports
from :mod:`designopt.sso.component` remain stable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from ._component_convergence import _sampling_box_change as _sampling_box_change
from ._component_orchestration import optimize_components, postprocess_components
from ._component_regions import (
    candidate_cut_method,
    corner_cut_candidates,
    corner_removal_candidates,
    planar_cut_candidates,
    planar_trimming_candidates,
    sample_component_shapes,
)
from ._component_trimming import (
    ComponentChoiceStrategy,
    ComponentTrimResult,
    CutCostStrategy,
    CutDiagnostics,
    OptimalComponentChoiceStrategy,
    SelectionCriterion,
    TrimmingMethodStrategy,
    balanced_component_choice,
    choose_component_trim_result,
    component_trimming_component_choice,
    component_trimming_cost,
    component_trimming_leanness,
    component_trimming_optimal_choice,
    preserve_viable_cut_cost,
    trim_components,
)

__all__ = [
    "ComponentChoiceStrategy",
    "ComponentTrimResult",
    "CutCostStrategy",
    "CutDiagnostics",
    "OptimalComponentChoiceStrategy",
    "SelectionCriterion",
    "TrimmingMethodStrategy",
    "balanced_component_choice",
    "candidate_cut_method",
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

for _public_object in (
    ComponentChoiceStrategy,
    ComponentTrimResult,
    CutCostStrategy,
    CutDiagnostics,
    OptimalComponentChoiceStrategy,
    TrimmingMethodStrategy,
    balanced_component_choice,
    candidate_cut_method,
    choose_component_trim_result,
    component_trimming_component_choice,
    component_trimming_cost,
    component_trimming_leanness,
    component_trimming_optimal_choice,
    corner_cut_candidates,
    corner_removal_candidates,
    optimize_components,
    planar_cut_candidates,
    planar_trimming_candidates,
    postprocess_components,
    preserve_viable_cut_cost,
    sample_component_shapes,
    trim_components,
):
    _public_object.__module__ = __name__
del _public_object
