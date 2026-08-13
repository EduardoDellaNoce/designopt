"""Foundational evaluation and mapping contracts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.core.evaluation import (
    DesignEvaluation,
    DesignEvaluator,
    RequirementSpace,
    deficit_to_label_score,
    measure_normalization_factor,
    measure_to_deficit,
    requirement_space_labels,
)
from designopt.core.mappings import (
    BottomUpMapping,
    CallableMapping,
    ContinuousVariableMapping,
    FixedVariableMapping,
    MappingResult,
    SurrogateMapping,
)

__all__: list[str] = [
    "BottomUpMapping",
    "CallableMapping",
    "ContinuousVariableMapping",
    "DesignEvaluation",
    "DesignEvaluator",
    "FixedVariableMapping",
    "MappingResult",
    "RequirementSpace",
    "SurrogateMapping",
    "deficit_to_label_score",
    "measure_normalization_factor",
    "measure_to_deficit",
    "requirement_space_labels",
]
