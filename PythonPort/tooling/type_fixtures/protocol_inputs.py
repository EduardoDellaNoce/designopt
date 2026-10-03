"""Static positional-only qualification of public evaluator and mapping adapters.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import numpy as np

from designopt.core import (
    BottomUpMapping as DesignMappingProtocol,
)
from designopt.core import (
    DesignEvaluation,
    FunctionalDesignBatch,
    FunctionalDesignMapping,
    MappingResult,
)
from designopt.core import (
    DesignEvaluator as EvaluatorProtocol,
)
from designopt.core.arrays import FloatArray


class EvaluatorAdapter:
    """Adapters can name their positional input independently of the protocol."""

    def evaluate(self, samples: FloatArray, /) -> DesignEvaluation:
        """Return performance and no physical constraints for every input row."""
        return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))


class MappingAdapter:
    """A numeric adapter accepts the public positional design batch."""

    def response(self, samples: FloatArray, /) -> MappingResult:
        """Use the first column as a scalar measure."""
        return MappingResult(samples[:, :1])


class FunctionalAdapter:
    """A functional adapter accepts the separate callable batch type."""

    def response(self, samples: FunctionalDesignBatch, /) -> MappingResult:
        """Return a measure for every functional design."""
        return MappingResult(np.ones((len(samples), 1)))


evaluator: EvaluatorProtocol = EvaluatorAdapter()
mapping: DesignMappingProtocol = MappingAdapter()
functional_mapping: FunctionalDesignMapping = FunctionalAdapter()
batch: FloatArray = np.array([[1.0]])
evaluator.evaluate(batch)
mapping.response(batch)
functional_mapping.response(())
# Strict warn_unused_ignores fails qualification if either keyword is admitted.
evaluator.evaluate(design_sample=batch)  # type: ignore[call-arg]
mapping.response(design_sample=batch)  # type: ignore[call-arg]
