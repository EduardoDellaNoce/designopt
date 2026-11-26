# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Export truss analysis, plotting, parametric application models, and topology catalogues.

The analysis solver computes linear axial equilibrium. Application models convert design rows
into solver inputs and return performance and physical feasibility measures as a mapping result.
One tube model takes bar properties and movable node coordinates together, with materials as
functions of Young's modulus and an optional local (thin-shell) buckling ratio.
The topology catalogues of :mod:`designoptpy.truss.topologies` provide named truss geometries
with the start, design spaces, and settings of the truss teaching studies, and a research table
of SSO tuning values per topology (:func:`truss_topology_tuning`).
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
    ModulusFunction,
    NonfiniteMaterialPolicy,
    TrussApplicationDefinition,
    TubeSectionProperties,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_fixed_material,
    evaluate_truss_bar_properties_movable_nodes,
    movable_node_positions,
    truss_performance_names,
    tube_section_properties,
    two_bar_definition,
)
from designoptpy.truss.topologies import (
    BAR_PROPERTY_TRUSS_STUDY_NAMES,
    MOVABLE_NODE_TRUSS_STUDY_NAMES,
    TRUSS_TOPOLOGY_NAMES,
    TRUSS_TUNING_STUDIES,
    BarPropertyTrussStudy,
    BarPropertyTrussStudyName,
    MovableNodeTrussStudy,
    MovableNodeTrussStudyName,
    TrussTopology,
    TrussTopologyName,
    TrussTopologyTuning,
    TrussTuningStudy,
    TrussUnits,
    bar_property_truss_study,
    movable_node_truss_study,
    truss_topology,
    truss_topology_tuning,
)

__all__: list[str] = [
    "BAR_PROPERTY_TRUSS_STUDY_NAMES",
    "MOVABLE_NODE_TRUSS_STUDY_NAMES",
    "NONFINITE_MATERIAL_POLICIES",
    "TRUSS_TOPOLOGY_NAMES",
    "TRUSS_TUNING_STUDIES",
    "BarPropertyTrussStudy",
    "BarPropertyTrussStudyName",
    "ModulusFunction",
    "MovableNodeTrussStudy",
    "MovableNodeTrussStudyName",
    "NonfiniteMaterialPolicy",
    "TrussApplicationDefinition",
    "TrussDesignRejectedError",
    "TrussGeometry",
    "TrussModel",
    "TrussResult",
    "TrussTopology",
    "TrussTopologyName",
    "TrussTopologyTuning",
    "TrussTuningStudy",
    "TrussUnits",
    "TubeSectionProperties",
    "analyze_truss",
    "bar_property_truss_study",
    "evaluate_movable_node_truss",
    "evaluate_truss_bar_properties",
    "evaluate_truss_bar_properties_fixed_material",
    "evaluate_truss_bar_properties_movable_nodes",
    "movable_node_positions",
    "movable_node_truss_study",
    "prepare_truss_geometry",
    "truss_performance_names",
    "truss_strain",
    "truss_stress",
    "truss_topology",
    "truss_topology_tuning",
    "tube_section_properties",
    "two_bar_definition",
]
