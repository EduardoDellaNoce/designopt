# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check positional-only inputs and accepted return forms for public evaluator and mapping
adapters with the type checker.

Adapters can use different parameter names because the public protocols require
positional
calls.

Positional-only parameters accept values by argument order and reject those values
passed by parameter name.
A protocol specifies required methods and attributes. Type-check fixtures are controlled
examples checked without executing them.
The adapters match the protocols' method signatures without inheriting from those protocols.
This is structural typing: an object's declared interface determines compatibility.
An adapter supplies the required interface around a concrete implementation.
The protocols accept every return form that ``coerce_evaluation`` and ``coerce_mapping_result``
convert, such as a deficit tuple or a bare performance array.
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
    """Provide an evaluator whose positional parameter name differs from the protocol (a
    required method and attribute interface) name."""

    def evaluate(self, samples: FloatArray, /) -> DesignEvaluation:
        """Return one performance value and no physical constraints for each input row.

        Parameters
        ----------
        samples : FloatArray
            Real floating design matrix of shape (n_samples, n_variables), with at least one
            column.

        Returns
        -------
        DesignEvaluation
            Evaluation with samples[:, :1] as one deficit column and an (n_samples, 0)
            physical-constraint matrix.
        """
        return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))


class MappingAdapter:
    """Accept a numeric design batch through the public positional-only interface."""

    def response(self, samples: FloatArray, /) -> MappingResult:
        """Return the first input column as one scalar performance measure per row.

        Parameters
        ----------
        samples : FloatArray
            Real floating design matrix of shape (n_samples, n_variables), with at least one
            column.

        Returns
        -------
        MappingResult
            Mapping result containing the first input column as an (n_samples, 1) raw-measure
            matrix.
        """
        return MappingResult(samples[:, :1])


class TupleEvaluatorAdapter:
    """Return the tuple form ``(performance_deficit, physical_feasibility_deficit)``."""

    def evaluate(self, samples: FloatArray, /) -> tuple[FloatArray, None]:
        """Return one performance deficit per row and no physical-feasibility group.

        Parameters
        ----------
        samples : FloatArray
            Real floating design matrix of shape (n_samples, n_variables), with at least one
            column.

        Returns
        -------
        tuple[FloatArray, None]
            First input column as an (n_samples, 1) deficit matrix, and None for unavailable
            physical constraints.
        """
        return samples[:, :1], None


class ArrayMappingAdapter:
    """Return a bare performance array, which is the performance group alone."""

    def response(self, samples: FloatArray, /) -> FloatArray:
        """Return the first input column as one scalar performance measure per row.

        Parameters
        ----------
        samples : FloatArray
            Real floating design matrix of shape (n_samples, n_variables), with at least one
            column.

        Returns
        -------
        FloatArray
            First-column array view of shape (n_samples, 1). The type fixture does not copy or
            validate it.
        """
        return samples[:, :1]


class FunctionalAdapter:
    """Accept a batch of callable designs through the public positional-only interface."""

    def response(self, samples: FunctionalDesignBatch, /) -> MappingResult:
        """Return one performance measure for each callable design.

        Parameters
        ----------
        samples : FunctionalDesignBatch
            Batch of callable designs. This fixture reads only its length, without evaluating
            the callables.

        Returns
        -------
        MappingResult
            Mapping result with an (n_samples, 1) raw-measure matrix of ones.
        """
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
