"""QOI activation for evaluators that already return normalized deficits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord

from .evaluation import DesignEvaluator, evaluate
from .models import DesignEvaluation


@dataclass(frozen=True, slots=True)
class QoiMaskEvaluator(ImmutableArrayRecord):
    """Apply positional QOI activation without inferring new measure limits.

    An empty mask permits unnamed deficit columns. A nonempty QOI schema must
    match the evaluator width. The underlying evaluator remains caller-owned.
    """

    evaluator: DesignEvaluator
    active: np.ndarray

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return aligned deficits with inactive performance columns disabled."""
        result = evaluate(self.evaluator, samples)
        if self.active.size == 0:
            return result
        if result.performance_deficit.shape[1] != self.active.size:
            raise ValueError("QOI schema must match evaluator performance deficit columns")
        performance = result.performance_deficit.copy()
        performance[:, ~self.active] = -np.inf
        return DesignEvaluation(performance, result.physical_feasibility_deficit, result.metadata)
