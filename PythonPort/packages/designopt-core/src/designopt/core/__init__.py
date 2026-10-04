"""Evaluate design requirements and compose design mappings.

The public interfaces use sample-major arrays: each row represents one design. Deficits describe
requirement satisfaction. Mapping objects convert designs into measures before evaluation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.core.arrays import snapshot_value
from designopt.core.evaluation import (
    DeficitConversionPolicy,
    DeficitScoringPolicy,
    DesignEvaluation,
    DesignEvaluator,
    RequirementSpace,
    deficit_to_label_score,
    finite_solver_residuals,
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
    FunctionalDesignBatch,
    FunctionalDesignMapping,
    MappingResult,
    SurrogateMapping,
    SurrogateMappingOutput,
)
from designopt.core.numdiff import DerivativePolicy
from designopt.core.resources import ResourceBudgetPolicy

__all__: list[str] = [
    "BottomUpMapping",
    "CallableMapping",
    "CallableMappingOutput",
    "ContinuousMappingSetup",
    "ContinuousVariableMapping",
    "DeficitConversionPolicy",
    "DeficitScoringPolicy",
    "DerivativePolicy",
    "DesignEvaluation",
    "DesignEvaluator",
    "FixedVariableDesignData",
    "FixedVariableMapping",
    "FunctionalDesignBatch",
    "FunctionalDesignMapping",
    "MappingResult",
    "RequirementSpace",
    "ResourceBudgetPolicy",
    "SurrogateMapping",
    "SurrogateMappingOutput",
    "deficit_to_label_score",
    "evaluate_samples",
    "finite_solver_residuals",
    "measure_normalization_factor",
    "measure_to_deficit",
    "requirement_space_labels",
    "snapshot_value",
]
