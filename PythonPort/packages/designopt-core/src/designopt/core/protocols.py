"""Define shared structural interfaces for evaluators, mappings, and predictive models.

A collaborator satisfies an interface by providing the documented method and return
type. Structural typing allows independent implementations without a shared base class.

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
