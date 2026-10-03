"""Shared structural protocols for evaluators, mappings, and predictors.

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
