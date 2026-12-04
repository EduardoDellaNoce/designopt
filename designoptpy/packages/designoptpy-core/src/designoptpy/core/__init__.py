# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate design requirements and compose design mappings.

The public interfaces use sample-major arrays: each row is one design. Mapping objects
(:mod:`designoptpy.core.mapping`) convert designs into measures. Deficits
(:mod:`designoptpy.core.evaluation`) describe requirement satisfaction.
"""

from designoptpy.core.arrays import snapshot_value
from designoptpy.core.evaluation import (
    DeficitConversionPolicy,
    DeficitScoringPolicy,
    DesignEvaluation,
    DesignEvaluator,
    EvaluationResponse,
    RequirementSpace,
    coerce_evaluation,
    deficit_labels,
    deficit_to_label_score,
    finite_solver_residuals,
    measure_normalization_factor,
    measure_to_deficit,
    requirement_space_labels,
)
from designoptpy.core.functions import evaluate_samples
from designoptpy.core.input_limits import InputLimits
from designoptpy.core.mapping import (
    BottomUpMapping,
    CallableMapping,
    CallableMappingMetadata,
    ContinuousMappingSetup,
    ContinuousVariableMapping,
    FixedVariableDesignData,
    FixedVariableMapping,
    FunctionalDesignBatch,
    FunctionalDesignMapping,
    MappingResponse,
    MappingResult,
    SurrogateMapping,
    SurrogateMappingMetadata,
    coerce_mapping_result,
)

__all__: list[str] = [
    "BottomUpMapping",
    "CallableMapping",
    "CallableMappingMetadata",
    "ContinuousMappingSetup",
    "ContinuousVariableMapping",
    "DeficitConversionPolicy",
    "DeficitScoringPolicy",
    "DesignEvaluation",
    "DesignEvaluator",
    "EvaluationResponse",
    "FixedVariableDesignData",
    "FixedVariableMapping",
    "FunctionalDesignBatch",
    "FunctionalDesignMapping",
    "InputLimits",
    "MappingResponse",
    "MappingResult",
    "RequirementSpace",
    "SurrogateMapping",
    "SurrogateMappingMetadata",
    "coerce_evaluation",
    "coerce_mapping_result",
    "deficit_labels",
    "deficit_to_label_score",
    "evaluate_samples",
    "finite_solver_residuals",
    "measure_normalization_factor",
    "measure_to_deficit",
    "requirement_space_labels",
    "snapshot_value",
]
