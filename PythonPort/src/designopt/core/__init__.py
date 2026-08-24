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
from designopt.core.functions import evaluate_samples
from designopt.core.mapping import (
    BottomUpMapping,
    CallableMapping,
    CallableMappingOutput,
    ContinuousMappingSetup,
    ContinuousVariableMapping,
    FixedVariableDesignData,
    FixedVariableMapping,
    MappingResult,
    SurrogateMapping,
    SurrogateMappingOutput,
)
from designopt.core.resources import ResourceBudgetPolicy

__all__: list[str] = [
    "BottomUpMapping",
    "CallableMapping",
    "CallableMappingOutput",
    "ContinuousMappingSetup",
    "ContinuousVariableMapping",
    "DesignEvaluation",
    "DesignEvaluator",
    "FixedVariableDesignData",
    "FixedVariableMapping",
    "MappingResult",
    "RequirementSpace",
    "ResourceBudgetPolicy",
    "SurrogateMapping",
    "SurrogateMappingOutput",
    "deficit_to_label_score",
    "evaluate_samples",
    "measure_normalization_factor",
    "measure_to_deficit",
    "requirement_space_labels",
]
