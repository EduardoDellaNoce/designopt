"""Solution-space optimization and engineering-design tools.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.core import (
    BottomUpMapping,
    CallableMapping,
    CallableMappingOutput,
    ContinuousMappingSetup,
    ContinuousVariableMapping,
    DesignEvaluation,
    DesignEvaluator,
    FixedVariableDesignData,
    FixedVariableMapping,
    MappingResult,
    SurrogateMapping,
    SurrogateMappingOutput,
)
from designopt.solution_spaces import (
    sso_stochastic_options,
)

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
    "SurrogateMapping",
    "SurrogateMappingOutput",
    "sso_stochastic_options",
]

__version__: str = "0.1.0.dev0"
