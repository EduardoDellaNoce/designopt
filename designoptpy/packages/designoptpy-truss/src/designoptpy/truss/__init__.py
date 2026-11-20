# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Export truss analysis, plotting, and parametric application models.

The analysis solver computes linear axial equilibrium. Application models convert design rows
into solver inputs and return performance and physical feasibility measures as a mapping result.
"""

from designoptpy.truss.analysis import (
    TrussDesignRejectedError,
    TrussGeometry,
    TrussModel,
    TrussResult,
    analyze_truss,
    prepare_truss_geometry,
    truss_strain,
    truss_stress,
)
from designoptpy.truss.models import (
    NONFINITE_MATERIAL_POLICIES,
    NonfiniteMaterialPolicy,
    TrussApplicationDefinition,
    TubeSectionProperties,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_fixed_material,
    truss_performance_names,
    tube_section_properties,
    two_bar_definition,
)

__all__: list[str] = [
    "NONFINITE_MATERIAL_POLICIES",
    "NonfiniteMaterialPolicy",
    "TrussApplicationDefinition",
    "TrussDesignRejectedError",
    "TrussGeometry",
    "TrussModel",
    "TrussResult",
    "TubeSectionProperties",
    "analyze_truss",
    "evaluate_movable_node_truss",
    "evaluate_truss_bar_properties",
    "evaluate_truss_bar_properties_fixed_material",
    "prepare_truss_geometry",
    "truss_performance_names",
    "truss_strain",
    "truss_stress",
    "tube_section_properties",
    "two_bar_definition",
]
