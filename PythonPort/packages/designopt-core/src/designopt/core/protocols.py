"""Define required methods and results for evaluators, mappings, and predictive models.

A supplied object satisfies an interface by providing the documented method and return type. An
interface specifies how callers use that object. Structural typing checks those capabilities
without requiring inheritance from a common parent class.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.core.evaluation import DesignEvaluator, ScoreFunction
from designopt.core.mapping import BottomUpMapping, FunctionalDesignMapping, Predictor

__all__ = [
    "BottomUpMapping",
    "DesignEvaluator",
    "FunctionalDesignMapping",
    "Predictor",
    "ScoreFunction",
]
