# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Truss analysis, application models, and topology catalogues.

- :mod:`designoptpy.truss.analysis` solves the linear equilibrium of pin-jointed trusses.
- :mod:`designoptpy.truss.models` evaluates design rows and returns performance and physical
  feasibility measures as a mapping result.
- :mod:`designoptpy.truss.topologies` provides named truss geometries, the settings of the
  truss teaching studies, and a research table of solution space optimization (SSO) settings.
- :mod:`designoptpy.truss.plotting` draws trusses with Matplotlib. This package does not
  re-export it; import it from its module.

The package namespace re-exports the main names of the first three modules.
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
