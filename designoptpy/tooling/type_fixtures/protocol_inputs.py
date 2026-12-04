# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Type-check fixture: adapters that satisfy the public evaluator and mapping protocols.

mypy checks this file as part of the static checks, without running it. Importing it raises
TypeError from the keyword calls at the end. A protocol specifies the methods that
an object must have. An object satisfies it by structural typing: its methods match the
protocol signatures, without inheritance from the protocol.

The fixture checks two contracts:

- The protocol methods take the design sample as a positional-only parameter. Such a
  parameter accepts a value by position and rejects it by name. Thus an adapter can give
  the parameter another name. The keyword calls at the end of the file must stay type
  errors.
- The protocols accept every return form that ``coerce_evaluation`` and
  ``coerce_mapping_result`` convert, such as a deficit tuple or a bare performance array.
"""

import numpy as np

from designoptpy.core import (
    BottomUpMapping as DesignMappingProtocol,
)
from designoptpy.core import (
    DesignEvaluation,
    FunctionalDesignBatch,
    FunctionalDesignMapping,
    MappingResult,
)
from designoptpy.core import (
    DesignEvaluator as EvaluatorProtocol,
)
from designoptpy.core.arrays import FloatArray


class EvaluatorAdapter:
    """Evaluator whose positional parameter name differs from the protocol's ``design_sample``."""

    def evaluate(self, samples: FloatArray, /) -> DesignEvaluation:
        """Return the first column as performance deficit and no physical feasibility columns."""
        return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))


class MappingAdapter:
    """Mapping whose positional parameter name differs from the protocol's ``design_sample``."""

    def response(self, samples: FloatArray, /) -> MappingResult:
        """Return the first column as one performance measure per design."""
        return MappingResult(samples[:, :1])


class TupleEvaluatorAdapter:
    """Evaluator that returns the tuple form ``(performance_deficit, None)``."""

    def evaluate(self, samples: FloatArray, /) -> tuple[FloatArray, None]:
        """Return the first column as the performance deficit and None for physical feasibility."""
        return samples[:, :1], None


class ArrayMappingAdapter:
    """Mapping that returns a bare performance array, which is the performance group alone."""

    def response(self, samples: FloatArray, /) -> FloatArray:
        """Return a view of the first column as the performance array, without a copy."""
        return samples[:, :1]


class FunctionalAdapter:
    """Functional mapping that takes a batch of callable designs by position."""

    def response(self, samples: FunctionalDesignBatch, /) -> MappingResult:
        """Return a performance measure of one for each callable design, without calling it."""
        return MappingResult(np.ones((len(samples), 1)))


evaluator: EvaluatorProtocol = EvaluatorAdapter()
mapping: DesignMappingProtocol = MappingAdapter()
functional_mapping: FunctionalDesignMapping = FunctionalAdapter()
tuple_evaluator: EvaluatorProtocol = TupleEvaluatorAdapter()
array_mapping: DesignMappingProtocol = ArrayMappingAdapter()
batch: FloatArray = np.array([[1.0]])
evaluator.evaluate(batch)
mapping.response(batch)
functional_mapping.response(())
# If either keyword becomes valid, strict warn_unused_ignores rejects its now-unnecessary
# suppression. A suppression asks mypy to ignore a reported type error on that line.
evaluator.evaluate(design_sample=batch)  # type: ignore[call-arg]
mapping.response(design_sample=batch)  # type: ignore[call-arg]
