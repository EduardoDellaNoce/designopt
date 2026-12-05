# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluator adapters for solution space optimization (SSO).

SSO labels sampled designs with requirement deficits. Every evaluator returns a
:class:`~designoptpy.core.DesignEvaluation`: one performance deficit matrix and one physical
feasibility deficit matrix, with one row per design. :mod:`designoptpy.core.evaluation` defines
deficits, their sign rule, and the infinite signals: ``-inf`` marks an inactive requirement and
``+inf`` marks a design that the model rejected. A matrix with zero columns means that the group has
no requirements.

An adapter translates one model interface into this evaluator interface:

- :class:`MappingEvaluator` compares the measures of a bottom-up mapping with limits. A bottom-up
  mapping computes model quantities (measures) from design coordinates.
- :class:`FastForwardEvaluator` does the same with surrogates. A surrogate is a fitted approximation
  of an expensive model. A trusted range restricts a surrogate to a design box. A design outside the
  box never reaches the model and gets ``+inf`` in its group: it has no prediction, so the evaluator
  rejects it. The box is a range heuristic. It does not certify the accuracy of a prediction inside,
  and a rejection does not prove that a prediction outside would be inaccurate.
- :class:`MultiFidelityEvaluator` evaluates every row with a low-fidelity (approximate) model and
  sends selected rows to a high-fidelity (detailed) model, to reduce the detailed model work. A row
  with a ``+inf`` low-fidelity deficit always goes to high fidelity, because it has no usable
  low-fidelity estimate.
- :class:`CompensationEvaluator` evaluates designs in solution-compensation spaces.

Compensation
------------
In solution-compensation spaces, the design variables split into the A-space and the B-space. The
A-space holds the early-decision variables, which the caller fixes. The B-space holds the
late-decision (compensation) variables. For each A-space design, :class:`CompensationEvaluator`
searches the B-space for a valid design (good and physically feasible) and returns the deficits of
the best evaluated start or verified refinement result. Intermediate optimizer evaluations do not
compete. The ranking puts valid designs first, then physically feasible
designs without a model rejection, then lower performance scores.

The search for one A-space design has two phases. First, it evaluates start designs in the B-space,
in priority order. A specific start carries problem knowledge, so the generic B-space center comes
last. The start phase can stop at the first valid start. Second, a bounded local optimizer, such as
:func:`scipy_compensation_optimizer`, runs from the best-ranked starts. A refinement is one
optimizer run from one start. The optimizer phase stops at the first valid refinement.

Warm starts reuse earlier results. A witness is a stored full design whose B-space coordinates start
the search at a nearby A-space design. Compensation often varies smoothly with the A-space design,
so a nearby witness is a good start. Proximity does not prove validity, so each start is evaluated
again at the current A-space design. The evaluator visits the A-space designs along a greedy
nearest-neighbor path, so that consecutive designs are close and each new witness can help the next
design.

Memoization stores the evaluation of each B-space design for one A-space design and reuses it for an
identical B-space design. It assumes a deterministic model. ``noisy_repeats=True`` turns it off for
a model whose repeated evaluations can differ.

Limits: the search is local and bounded. A selected design does not certify a local or global
minimum, and a returned violation does not prove that no valid B-space design exists.

Examples
--------
>>> import numpy as np
>>> from designoptpy.sso.evaluation import MappingEvaluator
>>> evaluator = MappingEvaluator(lambda x: x[:, :1] ** 2, performance_upper=1.0)
>>> evaluation = evaluator.evaluate(np.array([[0.5], [2.0]]))
>>> evaluation.performance_deficit
array([[-0.75],
       [ 3.  ]])
>>> evaluation.physical_feasibility_deficit.shape
(2, 0)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import (
    BottomUpMapping,
    CallableMapping,
    DeficitConversionPolicy,
    DeficitScoringPolicy,
    DesignEvaluation,
    DesignEvaluator,
    MappingResult,
    RequirementSpace,
    SurrogateMapping,
    SurrogateMappingMetadata,
    coerce_evaluation,
    coerce_mapping_result,
    deficit_labels,
    requirement_space_labels,
)
from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_samples,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.configuration import clone_configuration
from designoptpy.core.evaluation import ScoreFunction, ScoreOptions, finite_solver_residuals
from designoptpy.core.geometry import Box
from designoptpy.core.mapping import Predictor
from designoptpy.core.regions import prepare_distance_metric

from .models import DesignLabels


def evaluate(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    samples: FloatArray,
) -> DesignEvaluation:
    """Evaluate design rows with an evaluator object or a callable.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Object with ``evaluate(samples)``, or a callable that takes the same sample matrix.
    samples : FloatArray, shape (n_samples, n_variables)
        Finite designs, one per row.

    Returns
    -------
    DesignEvaluation
        Deficits with exactly ``n_samples`` rows, and the metadata of the evaluator.

    Raises
    ------
    TypeError
        The result has none of the forms that :func:`designoptpy.core.coerce_evaluation` accepts.
    ValueError
        The samples or the returned deficits break the row-count or numerical rules.
    """
    samples = as_samples(samples)
    raw = evaluator.evaluate(samples) if hasattr(evaluator, "evaluate") else evaluator(samples)
    return coerce_evaluation(raw, samples.shape[0])


def label_evaluation(
    evaluation: DesignEvaluation,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    *,
    performance_scoring: DeficitScoringPolicy | None = None,
) -> DesignLabels:
    """Return the labels and performance scores of evaluated rows.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Performance and physical feasibility deficits.
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule that combines the good and physically feasible labels into the acceptable and useful
        labels.
    performance_scoring : DeficitScoringPolicy or None, default=None
        Weights, scoring functions, and their options for the performance score. None selects
        ``DeficitScoringPolicy()``.

    Returns
    -------
    DesignLabels
        One-dimensional arrays aligned with the evaluation rows. The score ranks performance only. A
        custom score sign does not change the good label.

    Raises
    ------
    TypeError
        If ``performance_scoring`` is neither a ``DeficitScoringPolicy`` nor None.

    Notes
    -----
    A row is physically feasible when every physical feasibility deficit is at most zero
    (:func:`designoptpy.core.deficit_labels`). The labels need no physical score, so no physical
    weight or scoring function takes part.
    """

    if performance_scoring is not None and not isinstance(
        performance_scoring, DeficitScoringPolicy
    ):
        raise TypeError("performance_scoring must be DeficitScoringPolicy or None")
    good, score = (performance_scoring or DeficitScoringPolicy()).score(
        evaluation.performance_deficit
    )
    feasible = deficit_labels(evaluation.physical_feasibility_deficit)
    acceptable, useful = requirement_space_labels(requirement_space, good, feasible)
    return DesignLabels(score, good, feasible, acceptable, useful)


@dataclass(frozen=True, slots=True, eq=False)
class MeasureDeficitOptions(ImmutableArrayRecord):
    """Normalization and weighting of the measures of one requirement group.

    :mod:`designoptpy.core.evaluation` defines normalization and the weight rule. A scalar applies
    to every measure column. An array has one value per column of the mapping response.

    Attributes
    ----------
    normalization_factor : float or array_like, default=NaN
        Positive divisor of each measure column. NaN selects the automatic factor of
        :func:`designoptpy.core.measure_normalization_factor`, computed from the limits only.
    weight : float or array_like, default=1.0
        Positive weight of both limits.
    weight_lower_limit : float, array_like, or None, default=None
        Weight of the lower limit. None uses ``weight``.
    weight_upper_limit : float, array_like, or None, default=None
        Weight of the upper limit. None uses ``weight``.

    Notes
    -----
    The automatic factors depend on the limits only, never on the measures of the batch. A factor
    from the batch, such as its range or absolute mean, would make the deficit of a design depend on
    the other rows. The same design would then get other deficits, labels, and rankings when the
    batch or a chunk size changes, and a one-row batch would keep only the sign of each margin. When
    the limits give no useful scale, supply ``normalization_factor``, for example factors that
    :func:`designoptpy.core.measure_normalization_factor` computes once on a reference batch.
    """

    normalization_factor: ArrayLike = np.nan
    weight: ArrayLike = 1.0
    weight_lower_limit: ArrayLike | None = None
    weight_upper_limit: ArrayLike | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MappingEvaluationMetadata(ImmutableArrayRecord):
    """Measures and normalization factors of one :class:`MappingEvaluator` evaluation.

    A requirement group without measures has a zero-column measure matrix and a zero-length factor
    vector.

    Attributes
    ----------
    performance_measure : FloatArray, shape (n_samples, n_performance)
        Performance measures that the mapping returned.
    physical_feasibility_measure : FloatArray, shape (n_samples, n_physical)
        Physical feasibility measures that the mapping returned.
    response_metadata : object or None
        Metadata that the mapping returned.
    performance_normalization_factor : FloatArray, shape (n_performance,)
        Factors that this evaluation used.
    physical_feasibility_normalization_factor : FloatArray, shape (n_physical,)
        Factors that this evaluation used.
    """

    performance_measure: FloatArray
    physical_feasibility_measure: FloatArray
    response_metadata: object | None = field(metadata={"immutable": "opaque"})
    performance_normalization_factor: FloatArray
    physical_feasibility_normalization_factor: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class MappingEvaluator(ImmutableArrayRecord):
    """Evaluator that compares the measures of a bottom-up mapping with limits.

    The mapping is an object with a ``response(samples)`` method, or a function. Either returns a
    form that :func:`designoptpy.core.coerce_mapping_result` accepts: a ``MappingResult``, a
    ``(performance[, physical[, metadata]])`` tuple, or a performance array. Wrap a function in
    :class:`~designoptpy.core.CallableMapping` when it needs parameters, a separate feasibility
    function, or a default feasibility measure. A measure of ``+inf`` rejects its row in its group,
    also in a column without active limits; the other rows stay usable. A measure of ``-inf`` is
    neutral for an upper-only requirement. NaN is malformed model data.

    Attributes
    ----------
    mapping : BottomUpMapping or callable
        Mapping from designs to performance measures and optional physical feasibility measures.
    performance_lower : float or FloatArray, default=-inf
        Inclusive lower limit of each performance measure. A scalar applies to every column.
    performance_upper : float or FloatArray, default=0.0
        Inclusive upper limit of each performance measure.
    physical_lower : float or FloatArray, default=-inf
        Inclusive lower limit of each physical feasibility measure.
    physical_upper : float or FloatArray, default=0.0
        Inclusive upper limit of each physical feasibility measure.
    performance_deficit_options : MeasureDeficitOptions, default=MeasureDeficitOptions()
        Normalization and weighting of the performance measures.
    physical_deficit_options : MeasureDeficitOptions, default=MeasureDeficitOptions()
        Normalization and weighting of the physical feasibility measures.

    Raises
    ------
    ValueError
        At construction, before any mapping call, if a limit, normalization factor, or weight is
        invalid. Examples are a lower limit of ``+inf``, an upper limit of ``-inf``, reversed finite
        limits, a zero normalization factor, a nonpositive weight, or vector settings of different
        lengths.

    Notes
    -----
    A mapping call can be an expensive simulation, so construction checks the settings once, before
    any call. The evaluator is frozen. A changed configuration is a new evaluator, for example from
    :func:`dataclasses.replace`, and its construction checks the settings again.
    """

    mapping: BottomUpMapping | Callable[[FloatArray], object] = field(
        metadata={"immutable": "opaque"}
    )
    performance_lower: float | FloatArray = -np.inf
    performance_upper: float | FloatArray = 0.0
    physical_lower: float | FloatArray = -np.inf
    physical_upper: float | FloatArray = 0.0
    performance_deficit_options: MeasureDeficitOptions = field(
        default_factory=MeasureDeficitOptions
    )
    physical_deficit_options: MeasureDeficitOptions = field(default_factory=MeasureDeficitOptions)
    _performance_conversion: DeficitConversionPolicy = field(
        init=False, repr=False, compare=False, metadata={"immutable": "opaque"}
    )
    _physical_conversion: DeficitConversionPolicy = field(
        init=False, repr=False, compare=False, metadata={"immutable": "opaque"}
    )

    def __post_init__(self) -> None:
        """Check the settings of both requirement groups; the class docstring states the errors."""
        object.__setattr__(
            self,
            "_performance_conversion",
            _deficit_conversion(
                self.performance_lower, self.performance_upper, self.performance_deficit_options
            ),
        )
        object.__setattr__(
            self,
            "_physical_conversion",
            _deficit_conversion(
                self.physical_lower, self.physical_upper, self.physical_deficit_options
            ),
        )
        ImmutableArrayRecord.__post_init__(self)

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Return the configuration that defines the requirements, without runtime evidence.

        Returns
        -------
        tuple[Mapping[str, object], bool]
            The mapping, limits, and deficit options, and True when this declaration is complete. It
            is complete only for the exact class :class:`MappingEvaluator`; a subclass must declare
            its additional inputs itself.

        Notes
        -----
        A nested mapping declares its own inputs. Unknown state of a callback stays unverifiable,
        also when this declaration is complete.
        """
        return {
            "mapping": self.mapping,
            "performance_lower": self.performance_lower,
            "performance_upper": self.performance_upper,
            "physical_lower": self.physical_lower,
            "physical_upper": self.physical_upper,
            "performance_deficit_options": self.performance_deficit_options,
            "physical_deficit_options": self.physical_deficit_options,
        }, type(self) is MappingEvaluator

    def clone_configuration(self) -> MappingEvaluator:
        """Return an independent copy of the configuration.

        Returns
        -------
        MappingEvaluator
            For the exact class, a copy with a cloned mapping; collaborators that declare no clone
            stay shared. A subclass instance is returned unchanged.

        Notes
        -----
        A copy built as this base class would lose the evaluation override of a subclass, so a
        subclass must provide its own clone to become independent.
        """
        if type(self) is not MappingEvaluator:
            return self
        return replace(self, mapping=clone_configuration(self.mapping))

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Evaluate designs and convert the mapping measures to deficits.

        Parameters
        ----------
        samples : FloatArray, shape (n_samples, n_variables)
            Finite designs, one per row.

        Returns
        -------
        DesignEvaluation
            Deficits, with :class:`MappingEvaluationMetadata` as metadata.

        Raises
        ------
        TypeError
            If a ``response`` method returns a type that
            :func:`designoptpy.core.coerce_mapping_result` does not accept.
        ValueError
            If ``samples`` is not a finite matrix, a measure matrix has another row count, or a
            measure width does not match the vector settings.
        """
        design_sample = as_samples(samples)
        result = self._mapping_response(design_sample)
        absent = np.empty((design_sample.shape[0], 0))
        performance_measure = absent if result.performance is None else result.performance
        physical_measure = (
            absent if result.physical_feasibility is None else result.physical_feasibility
        )
        performance, performance_factor = self._performance_conversion.convert(performance_measure)
        physical, physical_factor = self._physical_conversion.convert(physical_measure)
        return DesignEvaluation(
            performance,
            physical,
            MappingEvaluationMetadata(
                performance_measure,
                physical_measure,
                result.metadata,
                performance_factor,
                physical_factor,
            ),
        )

    def _mapping_response(self, samples: FloatArray) -> MappingResult:
        """Call the mapping and convert its result to a ``MappingResult``.

        The conversion is :func:`designoptpy.core.coerce_mapping_result`. A plain function goes
        through :class:`~designoptpy.core.CallableMapping`, which applies the same conversion, so
        both mapping forms accept the same result forms.
        """
        if hasattr(self.mapping, "response"):
            return coerce_mapping_result(self.mapping.response(samples), samples.shape[0])
        return CallableMapping(self.mapping).response(samples)


def _deficit_conversion(
    lower: ArrayLike, upper: ArrayLike, options: MeasureDeficitOptions
) -> DeficitConversionPolicy:
    """Return the checked deficit conversion of one requirement group.

    ``reject_positive_infinity=True`` keeps ``+inf`` as the rejection signal in every column.
    ``normalize_with_measure=False`` makes the automatic factors depend on the limits only (see
    :class:`MeasureDeficitOptions`).

    Raises
    ------
    ValueError
        A setting is invalid, or two vector settings have different lengths.
    """
    return DeficitConversionPolicy(
        lower,
        upper,
        options.normalization_factor,
        options.weight,
        options.weight_lower_limit,
        options.weight_upper_limit,
        normalize_with_measure=False,
        reject_positive_infinity=True,
    )


@dataclass(frozen=True, slots=True, eq=False)
class FastForwardEvaluationMetadata(MappingEvaluationMetadata):
    """Mapping metadata and the trusted-range result of a :class:`FastForwardEvaluator` call.

    Attributes
    ----------
    performance_prediction_range_valid, physical_prediction_range_valid : BoolArray or None
        One entry per row: True inside the trusted range, where the model predicted the row. A row
        outside has ``+inf`` in every measure and deficit column of its group. This is the negation
        of the skipped-prediction mask of :class:`designoptpy.core.SurrogateMappingMetadata`. None
        when the group has no model or no trusted range, so no range was checked.
    """

    performance_prediction_range_valid: BoolArray | None
    physical_prediction_range_valid: BoolArray | None


@dataclass(frozen=True, slots=True, eq=False)
class FastForwardEvaluator(ImmutableArrayRecord):
    """Evaluator that predicts measures with surrogates and converts them to deficits.

    It composes :class:`designoptpy.core.SurrogateMapping` with :class:`MappingEvaluator`. Unlike
    :class:`MappingEvaluator`, it accepts a default deficit row for a group without a model. A
    trusted range screens each design before prediction, so a model that fails outside its range
    cannot stop the evaluation of the other rows (see the module docstring).
    :class:`designoptpy.core.SurrogateMapping` shows how to build a range from the training designs.

    Attributes
    ----------
    performance_model : Predictor, callable, or None, default=None
        Fitted performance predictor. None uses ``performance_default_deficit``.
    performance_lower : float or FloatArray, default=-inf
        Inclusive lower limit of each predicted performance measure. A scalar applies to every
        column.
    performance_upper : float or FloatArray, default=0.0
        Inclusive upper limit of each predicted performance measure.
    physical_model : Predictor, callable, or None, default=None
        Fitted physical feasibility predictor. None uses ``physical_default_deficit``.
    physical_lower : float or FloatArray, default=-inf
        Inclusive lower limit of each predicted physical feasibility measure.
    physical_upper : float or FloatArray, default=0.0
        Inclusive upper limit of each predicted physical feasibility measure.
    performance_deficit_options : MeasureDeficitOptions, default=MeasureDeficitOptions()
        Normalization and weighting of the performance measures.
    physical_deficit_options : MeasureDeficitOptions, default=MeasureDeficitOptions()
        Normalization and weighting of the physical feasibility measures.
    performance_default_deficit : array_like or None, default=None
        Deficit row repeated for every design when there is no performance model. NaN and ``+inf``
        are not allowed: a default is a known deficit, not a model rejection. None or an empty array
        gives the group zero columns.
    physical_default_deficit : array_like or None, default=None
        Same for the physical feasibility group.
    performance_trusted_range : FloatArray or None, default=None
        Design box ``[lower; upper]`` of shape ``(2, n_variables)`` where the performance model
        applies. Infinite bounds are allowed; NaN is not. A lower bound above its upper bound, such
        as ``[inf; -inf]``, gives a box that rejects every design. None predicts every design. A
        range requires ``performance_model``.
    physical_trusted_range : FloatArray or None, default=None
        Design box of the physical feasibility model, with the same rules. It requires
        ``physical_model``.

    Raises
    ------
    ValueError
        At construction, if a trusted range is not a ``(2, n_variables)`` box without NaN, a trusted
        range has no model of its group, or a limit, normalization factor, or weight is invalid.
    """

    performance_model: Predictor | Callable[[FloatArray], object] | None = field(
        default=None, metadata={"immutable": "opaque"}
    )
    performance_lower: float | FloatArray = -np.inf
    performance_upper: float | FloatArray = 0.0
    physical_model: Predictor | Callable[[FloatArray], object] | None = field(
        default=None, metadata={"immutable": "opaque"}
    )
    physical_lower: float | FloatArray = -np.inf
    physical_upper: float | FloatArray = 0.0
    performance_deficit_options: MeasureDeficitOptions = field(
        default_factory=MeasureDeficitOptions
    )
    physical_deficit_options: MeasureDeficitOptions = field(default_factory=MeasureDeficitOptions)
    performance_default_deficit: ArrayLike | None = None
    physical_default_deficit: ArrayLike | None = None
    performance_trusted_range: FloatArray | None = None
    physical_trusted_range: FloatArray | None = None
    _base: MappingEvaluator = field(
        init=False, repr=False, compare=False, metadata={"immutable": "opaque"}
    )

    def __post_init__(self) -> None:
        """Check the fields, store read-only copies, and build the base evaluator once.

        The class docstring states the errors. The record is frozen, so every evaluation uses the
        same base evaluator.
        """
        for name in ("performance_trusted_range", "physical_trusted_range"):
            value = getattr(self, name)
            if value is not None:
                box = as_float_array(value, name=name, ndim=2)
                if box.shape[0] != 2 or np.any(np.isnan(box)):
                    raise ValueError(
                        f"{name} must be a (2, n_variables) [lower; upper] box without NaN"
                    )
                object.__setattr__(self, name, box)
        # A range restricts the predictions of its model; a default deficit has none, so a
        # range without the model would be an unused input. The evaluator names its own fields.
        if self.performance_trusted_range is not None and self.performance_model is None:
            raise ValueError("performance_trusted_range requires a performance model")
        if self.physical_trusted_range is not None and self.physical_model is None:
            raise ValueError("physical_trusted_range requires a physical model")
        for name in (
            "performance_lower",
            "performance_upper",
            "physical_lower",
            "physical_upper",
            "performance_default_deficit",
            "physical_default_deficit",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, as_float_array(value, name=name))
        # Invalid limits, scales, or weights fail here, before any prediction.
        mapping = SurrogateMapping(
            performance_model=self.performance_model,
            feasibility_model=self.physical_model,
            performance_trusted_range=self.performance_trusted_range,
            feasibility_trusted_range=self.physical_trusted_range,
        )
        base = MappingEvaluator(
            mapping,
            self.performance_lower,
            self.performance_upper,
            self.physical_lower,
            self.physical_upper,
            self.performance_deficit_options,
            self.physical_deficit_options,
        )
        object.__setattr__(self, "_base", base)
        ImmutableArrayRecord.__post_init__(self)

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Predict the measures of designs and convert them to deficits.

        Parameters
        ----------
        samples : FloatArray, shape (n_samples, n_variables)
            Finite designs, one per row.

        Returns
        -------
        DesignEvaluation
            One deficit column per predicted measure. A row outside a trusted range has ``+inf`` in
            every column of its group. A group without a model has its default row, or zero columns
            without a default. The metadata is a :class:`FastForwardEvaluationMetadata`.

        Raises
        ------
        ValueError
            If the designs or the default deficits are invalid, a prediction is invalid, or a
            trusted range does not have one column per design variable.
        """

        design_sample = as_samples(samples)
        base = self._base.evaluate(design_sample)
        performance = (
            _repeat_deficit_default(
                self.performance_default_deficit,
                design_sample.shape[0],
                "performance_default_deficit",
            )
            if self.performance_model is None
            else base.performance_deficit
        )
        physical = (
            _repeat_deficit_default(
                self.physical_default_deficit,
                design_sample.shape[0],
                "physical_default_deficit",
            )
            if self.physical_model is None
            else base.physical_feasibility_deficit
        )
        metadata = cast(MappingEvaluationMetadata, base.metadata)
        surrogate_output = cast(SurrogateMappingMetadata, metadata.response_metadata)
        # A range was checked only for a group with a model and a trusted range.
        performance_valid = (
            None
            if self.performance_model is None or self.performance_trusted_range is None
            else ~cast(BoolArray, surrogate_output.performance_prediction_skipped)
        )
        physical_valid = (
            None
            if self.physical_model is None or self.physical_trusted_range is None
            else ~cast(BoolArray, surrogate_output.physical_feasibility_prediction_skipped)
        )
        return DesignEvaluation(
            performance,
            physical,
            FastForwardEvaluationMetadata(
                metadata.performance_measure,
                metadata.physical_feasibility_measure,
                metadata.response_metadata,
                metadata.performance_normalization_factor,
                metadata.physical_feasibility_normalization_factor,
                performance_valid,
                physical_valid,
            ),
        )


def _repeat_deficit_default(value: ArrayLike | None, n_sample: int, name: str) -> FloatArray:
    """Repeat the default deficit row of a group without a model once per sample.

    None or an empty value gives an ``(n_sample, 0)`` matrix.

    Raises
    ------
    ValueError
        If the row contains NaN or ``+inf``: a default is a known deficit, not a model rejection.
    """
    if value is None or np.asarray(value).size == 0:
        return np.empty((n_sample, 0), dtype=float)
    row = np.asarray(value, dtype=float).reshape(1, -1)
    if np.any(np.isnan(row)) or np.any(row == np.inf):
        raise ValueError(f"{name} must not contain NaN or positive infinity")
    return np.repeat(row, n_sample, axis=0)


@dataclass(frozen=True, slots=True, eq=False)
class MultiFidelityEvaluationMetadata(ImmutableArrayRecord):
    """High-fidelity selection and the metadata of both evaluators for one evaluation.

    Attributes
    ----------
    is_uncertain : BoolArray, shape (n_samples,)
        True for a row that high fidelity evaluated: a row that the decision selected, or a row with
        a ``+inf`` low-fidelity deficit.
    low_fidelity_evaluation_metadata : object or None
        Metadata of the low-fidelity evaluation of every row.
    high_fidelity_evaluation_metadata : object or None
        Metadata of the high-fidelity evaluation of the selected rows. None when no row was
        selected.
    """

    is_uncertain: BoolArray
    low_fidelity_evaluation_metadata: object | None
    high_fidelity_evaluation_metadata: object | None


@dataclass(frozen=True, slots=True)
class MultiFidelityEvaluator:
    """Evaluator that sends selected rows from a low-fidelity to a high-fidelity evaluator.

    The low-fidelity evaluator evaluates every row. The decision selects the rows that the
    high-fidelity evaluator evaluates again. Their high-fidelity deficits replace the low-fidelity
    rows, in input order. A row with a ``+inf`` low-fidelity deficit in either group also goes to
    high fidelity, whatever the decision returns (see the module docstring). This rule can add
    high-fidelity rows beyond the decision.

    Attributes
    ----------
    low_fidelity : DesignEvaluator
        Evaluator of every row.
    high_fidelity : DesignEvaluator
        Evaluator of the selected rows. It must return the same number of columns as
        ``low_fidelity`` in each group.
    decision : Callable[[FloatArray, DesignEvaluation], BoolArray]
        Called as ``decision(samples, low_evaluation)``. It returns a Boolean mask of shape
        ``(n_samples,)``, True for a row that high fidelity evaluates. The samples come first, so a
        decision can use the designs as well as their deficits. Bind options with
        :func:`functools.partial`, as for :func:`score_threshold_decision`. An empty batch does not
        call it.
    """

    low_fidelity: DesignEvaluator
    high_fidelity: DesignEvaluator
    decision: Callable[[FloatArray, DesignEvaluation], BoolArray]

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Evaluate every row with low fidelity and the selected rows with high fidelity.

        Parameters
        ----------
        samples : FloatArray, shape (n_samples, n_variables)
            Finite designs, one per row.

        Returns
        -------
        DesignEvaluation
            Combined deficits aligned with ``samples``. The metadata is a
            :class:`MultiFidelityEvaluationMetadata`.

        Raises
        ------
        TypeError
            If the decision does not return a Boolean mask.
        ValueError
            If the mask has the wrong shape, or the two evaluators return different numbers of
            columns in a group.
        """
        samples = as_samples(samples)
        low = evaluate(self.low_fidelity, samples)
        performance = low.performance_deficit.copy()
        physical = low.physical_feasibility_deficit.copy()
        if samples.shape[0] == 0:
            uncertain = np.zeros(0, dtype=bool)
        else:
            uncertain = np.asarray(self.decision(samples, low))
            if uncertain.dtype != np.bool_:
                raise TypeError("multi-fidelity decision must return a Boolean mask")
            if uncertain.shape != (samples.shape[0],):
                raise ValueError("multi-fidelity decision must return shape (n_samples,)")
        # A low-fidelity rejection is not an estimate, so high fidelity decides the row.
        uncertain = (
            uncertain | np.any(performance == np.inf, axis=1) | np.any(physical == np.inf, axis=1)
        )
        high_fidelity_evaluation_metadata: object | None = None
        if np.any(uncertain):
            high = evaluate(self.high_fidelity, samples[uncertain])
            for name, low_values, high_values in (
                ("performance", performance, high.performance_deficit),
                ("physical feasibility", physical, high.physical_feasibility_deficit),
            ):
                if high_values.shape[1] != low_values.shape[1]:
                    raise ValueError(
                        f"high- and low-fidelity {name} deficits must have equal widths"
                    )
            performance[uncertain] = high.performance_deficit
            physical[uncertain] = high.physical_feasibility_deficit
            high_fidelity_evaluation_metadata = high.metadata
        return DesignEvaluation(
            performance,
            physical,
            MultiFidelityEvaluationMetadata(
                uncertain, low.metadata, high_fidelity_evaluation_metadata
            ),
        )


def score_threshold_decision(
    samples: FloatArray,
    evaluation: DesignEvaluation,
    *,
    performance_threshold: float | tuple[float, float] | None = None,
    physical_threshold: float | tuple[float, float] | None = None,
    performance_lower_threshold: float | None = None,
    performance_upper_threshold: float | None = None,
    physical_lower_threshold: float | None = None,
    physical_upper_threshold: float | None = None,
    performance_deficit_weight: ArrayLike | None = None,
    physical_deficit_weight: ArrayLike | None = None,
    performance_scoring: DeficitScoringPolicy | None = None,
    physical_scoring: DeficitScoringPolicy | None = None,
    performance_calibration_status: (
        Literal["ObservedErrors", "NoErrorsObserved", "InsufficientEvidence"] | None
    ) = None,
    physical_calibration_status: (
        Literal["ObservedErrors", "NoErrorsObserved", "InsufficientEvidence"] | None
    ) = None,
    no_errors_observed_policy: Literal["conservative", "empirical"] = "conservative",
) -> BoolArray:
    """Select the rows whose scores lie in an uncertainty band, for high-fidelity evaluation.

    The function is a decision of :class:`MultiFidelityEvaluator`. Each requirement group has its
    own score (see :class:`~designoptpy.core.DeficitScoringPolicy`) and its own inclusive band. A
    group is enabled when it has a threshold or a side override. A row is selected when an enabled
    group score lies inside its band. A calibration status can select every row instead.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Designs aligned with ``evaluation``. The rule ignores them; the argument gives the function
        the decision signature of :class:`MultiFidelityEvaluator`.
    evaluation : DesignEvaluation
        Deficits of the rows to classify.
    performance_threshold, physical_threshold : float, (float, float), or None, default=None
        Band of the group score. A scalar ``t >= 0`` gives ``[-t, t]``; a pair gives ``[lower,
        upper]``. None sets no band.
    performance_lower_threshold, performance_upper_threshold : float or None, default=None
        Replaces one side of the performance band. Infinities are allowed; NaN is not. Without a
        threshold, the other side stays infinite.
    physical_lower_threshold, physical_upper_threshold : float or None, default=None
        Same for the physical feasibility band.
    performance_deficit_weight, physical_deficit_weight : array_like or None, default=None
        Positive finite scalar or per-column weights of the group score. None uses 1. A weight
        cannot be combined with the scoring policy of the same group.
    performance_scoring, physical_scoring : DeficitScoringPolicy or None, default=None
        Scoring functions and options of the group score. None uses ``DeficitScoringPolicy`` with
        the group weight.
    performance_calibration_status, physical_calibration_status : str or None, default=None
        Evidence status from a calibration of the low-fidelity model. ``"ObservedErrors"`` requires
        a band. ``"InsufficientEvidence"`` selects every row. ``"NoErrorsObserved"`` follows
        ``no_errors_observed_policy``. None applies the band alone.
    no_errors_observed_policy : {"conservative", "empirical"}, default="conservative"
        Rule for ``"NoErrorsObserved"``: ``"conservative"`` selects every row, and ``"empirical"``
        applies the band, which must then be given. A missing band never implies trust. Neither
        status proves prediction accuracy for untested designs.

    Returns
    -------
    BoolArray, shape (n_samples,)
        True for a selected row.

    Raises
    ------
    TypeError
        If a scoring policy is neither a ``DeficitScoringPolicy`` nor None.
    ValueError
        If a calibration status is unknown, a threshold is malformed or reversed, a weight is
        invalid, a weight and a scoring policy are both given for a group, a status requires a band
        that is missing, or a group that is enabled or that selects every row has no deficit column.
    """

    no_errors_observed_policy = parse_choice(
        no_errors_observed_policy, ("conservative", "empirical"), name="no_errors_observed_policy"
    )
    uncertain = np.zeros(evaluation.performance_deficit.shape[0], dtype=bool)
    for name, deficit, threshold, lower_override, upper_override, weight, policy, status in (
        (
            "performance",
            evaluation.performance_deficit,
            performance_threshold,
            performance_lower_threshold,
            performance_upper_threshold,
            performance_deficit_weight,
            performance_scoring,
            performance_calibration_status,
        ),
        (
            "physical feasibility",
            evaluation.physical_feasibility_deficit,
            physical_threshold,
            physical_lower_threshold,
            physical_upper_threshold,
            physical_deficit_weight,
            physical_scoring,
            physical_calibration_status,
        ),
    ):
        if status not in (None, "ObservedErrors", "NoErrorsObserved", "InsufficientEvidence"):
            raise ValueError(f"{name} calibration status is invalid")
        if policy is not None and not isinstance(policy, DeficitScoringPolicy):
            raise TypeError(f"{name} scoring policy must be DeficitScoringPolicy")
        if policy is not None and weight is not None:
            raise ValueError(f"{name} scoring policy and deficit weight cannot both be supplied")
        score_weight = 1.0 if weight is None else weight
        _validate_deficit_weight(score_weight, deficit.shape[1], name)
        enabled = threshold is not None or lower_override is not None or upper_override is not None
        conservative = status == "InsufficientEvidence" or (
            status == "NoErrorsObserved" and no_errors_observed_policy == "conservative"
        )
        if (
            status == "NoErrorsObserved"
            and no_errors_observed_policy == "empirical"
            and not enabled
        ):
            raise ValueError(f"{name} empirical no-error policy requires an explicit interval")
        if status == "ObservedErrors" and not enabled:
            raise ValueError(f"{name} observed-error calibration requires an explicit interval")
        if not enabled and not conservative:
            continue
        if deficit.shape[1] == 0:
            raise ValueError(f"{name} thresholds require at least one deficit column")
        lower, upper = _score_threshold_bounds(threshold, lower_override, upper_override, name)
        if conservative:
            uncertain[:] = True
            continue
        _, score = (policy or DeficitScoringPolicy(deficit_weight=score_weight)).score(deficit)
        uncertain |= (score >= lower) & (score <= upper)
    return uncertain


def _score_threshold_bounds(
    threshold: float | tuple[float, float] | None,
    lower_override: float | None,
    upper_override: float | None,
    name: str,
) -> tuple[float, float]:
    """Return the inclusive score band ``(lower, upper)`` of one group.

    A scalar ``t`` gives ``[-t, t]``, a pair gives itself, and None gives ``[-inf, inf]``. A side
    override then replaces its side.

    Raises
    ------
    ValueError
        If a threshold is NaN, a scalar is negative, the threshold has more than two values, or the
        lower bound exceeds the upper bound.
    """
    lower = -np.inf
    upper = np.inf
    if threshold is not None:
        values = np.asarray(threshold, dtype=np.float64).reshape(-1)
        if values.size == 1:
            if np.isnan(values[0]) or values[0] < 0.0:
                raise ValueError(f"{name} scalar threshold must be nonnegative and not NaN")
            lower, upper = -float(values[0]), float(values[0])
        elif values.size == 2:
            if np.any(np.isnan(values)) or values[0] > values[1]:
                raise ValueError(f"{name} threshold lower bound must not exceed its upper bound")
            lower, upper = float(values[0]), float(values[1])
        else:
            raise ValueError(f"{name} threshold must be a scalar or lower/upper pair")
    if lower_override is not None:
        lower = _finite_or_infinite_scalar(lower_override, f"{name} lower threshold")
    if upper_override is not None:
        upper = _finite_or_infinite_scalar(upper_override, f"{name} upper threshold")
    if lower > upper:
        raise ValueError(f"{name} threshold lower bound must not exceed its upper bound")
    return lower, upper


def _finite_or_infinite_scalar(value: object, name: str) -> float:
    """Return a real scalar in ``[-inf, inf]``; raise ``ValueError`` for a non-scalar or NaN."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 0 or np.isnan(array):
        raise ValueError(f"{name} must be a real scalar without NaN")
    return float(array)


def _validate_deficit_weight(weight: object, width: int, name: str) -> None:
    """Raise ``ValueError`` unless ``weight`` has 1 or ``width`` positive finite values."""
    values = np.asarray(weight, dtype=np.float64).reshape(-1)
    if values.size not in {1, width} or np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(
            f"{name} deficit weights must be positive, finite, and scalar or match its columns"
        )


@dataclass(frozen=True, slots=True, eq=False)
class CompensationScoring(ImmutableArrayRecord):
    """Scoring policy of the compensation search.

    One policy ranks the starts, forms the objective of the built-in optimizer, selects the returned
    design, and gives the retained score. Satisfaction always comes from the deficits, never from
    the sign of a custom score.

    Attributes
    ----------
    performance_deficit_weight : float or array_like, default=1.0
        Positive finite weights of the performance deficits in the score. A scalar applies to every
        column.
    physical_feasibility_deficit_weight : float or array_like, default=1.0
        Positive finite weights of the physical feasibility constraints of the optimizer. They do
        not enter the score.
    score_good, score_bad : callable, str, or None, default=None
        Scoring functions of the rows that meet or violate the performance requirements. Names and
        None follow :class:`~designoptpy.core.DeficitScoringPolicy`: ``"geometric-mean"`` or
        ``"worst-case"`` for good rows, and ``"euclidean-norm"`` or ``"worst-case"`` for bad rows.
    score_good_options, score_bad_options : sequence, mapping, or None, default=None
        Positional or keyword arguments of the matching custom scoring function. A built-in
        rule takes no options.

    Notes
    -----
    A model-rejected row scores ``+inf`` without a call of a custom scoring function. Other custom
    scores must be finite, so a scoring function cannot create a rejection signal.
    """

    performance_deficit_weight: ArrayLike = 1.0
    physical_feasibility_deficit_weight: ArrayLike = 1.0
    score_good: ScoreFunction | str | None = None
    score_bad: ScoreFunction | str | None = None
    score_good_options: ScoreOptions = None
    score_bad_options: ScoreOptions = None
    _performance_policy: DeficitScoringPolicy | None = field(
        default=None, init=False, repr=False, compare=False, metadata={"immutable": "opaque"}
    )

    def score(self, evaluation: DesignEvaluation) -> float:
        """Return the performance score of a one-row evaluation, or ``+inf`` for a model rejection.

        Parameters
        ----------
        evaluation : DesignEvaluation
            Evaluation of one design.

        Returns
        -------
        float
            Score of the row with the performance weights and scoring functions; ``+inf`` when any
            deficit of either group is ``+inf``.

        Raises
        ------
        ValueError, TypeError
            If the performance weights or scoring functions are invalid, as
            :class:`~designoptpy.core.DeficitScoringPolicy` reports them. The check runs at the
            first call, also for a rejected row.

        Notes
        -----
        The record is frozen, so its policy cannot change. The first call builds and checks the
        policy and keeps it for later calls.
        """
        policy = self._performance_policy
        if policy is None:
            policy = DeficitScoringPolicy(
                self.performance_deficit_weight,
                score_good=self.score_good,
                score_bad=self.score_bad,
                score_good_options=self.score_good_options,
                score_bad_options=self.score_bad_options,
            )
            object.__setattr__(self, "_performance_policy", policy)
        if np.any(evaluation.model_rejected):
            return np.inf
        _, scores = policy.score(evaluation.performance_deficit)
        return float(scores[0])


@dataclass(frozen=True, slots=True, eq=False)
class CompensationOptimizationStep(ImmutableArrayRecord):
    """Result of one B-space optimizer call.

    Attributes
    ----------
    design : FloatArray, shape (n_b,)
        Candidate or optimized B-space design.
    evaluation : DesignEvaluation
        One-row deficits of ``design``. :class:`CompensationEvaluator` does not decide on the values
        of an optimizer: it evaluates ``design`` again through ``evaluate_b_space`` and stores a
        step with that evaluation.
    score : float
        Score of ``design`` under the :class:`CompensationScoring` of the evaluator; ``+inf`` for a
        model-rejected design.
    optimizer_output : object or None, default=None
        Raw result of the optimizer.
    """

    design: FloatArray
    evaluation: DesignEvaluation
    score: float
    optimizer_output: object | None = None


class CompensationOptimizer(Protocol):
    """Interface of a bounded B-space optimizer for :class:`CompensationEvaluator`.

    Any callable with this call signature qualifies; this is structural typing with
    :class:`typing.Protocol`.
    """

    def __call__(
        self,
        evaluate_b_space: Callable[[FloatArray], DesignEvaluation],
        initial_design: FloatArray,
        lower_bound: FloatArray,
        upper_bound: FloatArray,
        *,
        scoring: CompensationScoring,
        noisy_repeats: bool,
        **options: object,
    ) -> CompensationOptimizationStep:
        """Optimize the B-space design for one fixed A-space design.

        Parameters
        ----------
        evaluate_b_space : Callable[[FloatArray], DesignEvaluation]
            Evaluates one B-space vector and returns a one-row evaluation.
        initial_design : FloatArray, shape (n_b,)
            Start inside the bounds.
        lower_bound, upper_bound : FloatArray, shape (n_b,)
            Finite bounds with ``lower_bound <= upper_bound``.
        scoring : CompensationScoring
            Policy that ranks the candidates.
        noisy_repeats : bool
            True when repeated evaluations of one point can differ, so the optimizer must not reuse
            them.
        **options : object
            The ``optimizer_options`` of the evaluator.

        Returns
        -------
        CompensationOptimizationStep
            Step with a design inside the bounds. The evaluator uses only ``design`` and
            ``optimizer_output``. It evaluates the design again through ``evaluate_b_space``, which
            reuses a stored repeatable evaluation, so its decisions rest only on base-evaluator
            results.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class CompensationBaseEvaluationRecord(ImmutableArrayRecord):
    """Base-evaluator result at the design of one refinement.

    Attributes
    ----------
    design : FloatArray, shape (n_variables,)
        Full design: the fixed A-space and the optimized B-space coordinates.
    performance_deficit, physical_feasibility_deficit : FloatArray, shape (1, n_columns)
        Deficits from the base evaluator, never from the optimizer.
    evaluation_metadata : object or None
        Metadata of the base evaluator at this design.
    """

    design: FloatArray
    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    evaluation_metadata: object | None = field(metadata={"immutable": "opaque"})


@dataclass(frozen=True, slots=True, eq=False)
class CompensationSampleResult(ImmutableArrayRecord):
    """Retained compensation results of one A-space design.

    A field is None when its ``save_*`` option of :class:`CompensationEvaluator` is off. The suffix
    ``optimal`` marks the selected design; it does not certify a minimum.

    Attributes
    ----------
    b_space_optimal : FloatArray or None
        Selected B-space design, shape ``(n_b,)``.
    performance_score_optimal : float or None
        Score of the selected design.
    number_initial_evaluations : int or None
        Number of evaluated starts.
    optimizer_outputs : tuple[object | None, ...] or None
        Raw output of each refinement.
    base_evaluation_records_optimization : tuple[CompensationBaseEvaluationRecord, ...] or None
        Base-evaluator record of each refinement.
    base_evaluation_metadata_optimal : object or None
        Base-evaluator metadata at the selected design.
    """

    b_space_optimal: FloatArray | None
    performance_score_optimal: float | None
    number_initial_evaluations: int | None
    optimizer_outputs: tuple[object | None, ...] | None
    base_evaluation_records_optimization: tuple[CompensationBaseEvaluationRecord, ...] | None
    base_evaluation_metadata_optimal: object | None


@dataclass(frozen=True, slots=True, eq=False)
class CompensationEvaluationMetadata(ImmutableArrayRecord):
    """Metadata of one :class:`CompensationEvaluator` evaluation.

    Each array and tuple has one entry per input row, in input order, unless stated otherwise. An
    optional field is None when its ``save_*`` option is off. When it is on, an empty batch gives an
    empty array or tuple of the correct shape. The suffix ``optimal`` marks the selected design, the
    best start or refinement result in the ranking of the module docstring; it does not certify a
    local or global minimum.

    Attributes
    ----------
    a_space_path_order : IntArray or None, default=None
        Zero-based input rows in visit order.
    a_space_path_distance : FloatArray or None, default=None
        Distance from the previous design of the path, in visit order; the first entry is zero.
    b_space_optimal : FloatArray or None, default=None
        Selected B-space designs, shape ``(n_samples, n_b)``.
    performance_score_optimal : FloatArray or None, default=None
        Scores of the selected designs.
    optimization_method_output : tuple[tuple[object | None, ...], ...] or None, default=None
        Raw optimizer outputs of the refinements of each row.
    base_evaluation_records_optimization : nested tuple or None, default=None
        Base-evaluator records (:class:`CompensationBaseEvaluationRecord`) of the refinements of
        each row.
    base_evaluation_metadata_optimal : tuple[object | None, ...] or None, default=None
        Base-evaluator metadata at the selected designs.
    number_initial_evaluations : IntArray or None, default=None
        Number of evaluated starts.
    number_of_evaluations : IntArray
        Base-evaluator rows of each input row, always retained. A reused (memoized) evaluation adds
        nothing. A composite base evaluator receives one row per call; its own metadata describes
        its internal evaluations.
    final_evaluation_source : tuple[str, ...]
        Source of the selected design: ``"initial"`` for an evaluated start, or ``"verified"`` for a
        refinement result that the evaluator evaluated again with the base evaluator. Both are
        base-evaluator results.
    termination : tuple[str, ...]
        Why the search of the row ended:

        - ``"valid_start"``: the start phase stopped at a valid start.
        - ``"valid_refinement"``: a valid design exists after the optimizer phase. It can be a start
          when the start phase does not stop early.
        - ``"refinement_limit"``: no valid design, with fewer refinements than available starts.
        - ``"starts_exhausted"``: no valid design after one refinement per available start.

        A bounded miss does not prove that no valid B-space design exists.
    attempted_starts, attempted_refinements : IntArray
        Evaluated starts and executed refinements, always retained.
    skipped_starts, skipped_refinements : IntArray
        Available starts without an evaluation, and without a refinement, always retained. The
        available starts follow the enabled start sources and the removal of equal starts.
    """

    a_space_path_order: IntArray | None = None
    a_space_path_distance: FloatArray | None = None
    b_space_optimal: FloatArray | None = None
    performance_score_optimal: FloatArray | None = None
    optimization_method_output: tuple[tuple[object | None, ...], ...] | None = None
    base_evaluation_records_optimization: (
        tuple[tuple[CompensationBaseEvaluationRecord, ...], ...] | None
    ) = None
    base_evaluation_metadata_optimal: tuple[object | None, ...] | None = None
    number_initial_evaluations: IntArray | None = None
    number_of_evaluations: IntArray = field(default_factory=lambda: np.empty(0, dtype=int))
    final_evaluation_source: tuple[str, ...] = ()
    termination: tuple[str, ...] = ()
    attempted_starts: IntArray = field(default_factory=lambda: np.empty(0, dtype=int))
    attempted_refinements: IntArray = field(default_factory=lambda: np.empty(0, dtype=int))
    skipped_starts: IntArray = field(default_factory=lambda: np.empty(0, dtype=int))
    skipped_refinements: IntArray = field(default_factory=lambda: np.empty(0, dtype=int))

    @property
    def samples(self) -> tuple[CompensationSampleResult, ...]:
        """Retained fields grouped by input row, in input order.

        Returns
        -------
        tuple[CompensationSampleResult, ...]
            One record per row; empty when no per-row field is retained.

        Raises
        ------
        RuntimeError
            If the retained fields have different row counts.
        """

        sizes = (
            None if self.b_space_optimal is None else self.b_space_optimal.shape[0],
            None
            if self.performance_score_optimal is None
            else self.performance_score_optimal.shape[0],
            None
            if self.optimization_method_output is None
            else len(self.optimization_method_output),
            None
            if self.base_evaluation_records_optimization is None
            else len(self.base_evaluation_records_optimization),
            None
            if self.base_evaluation_metadata_optimal is None
            else len(self.base_evaluation_metadata_optimal),
            None
            if self.number_initial_evaluations is None
            else self.number_initial_evaluations.shape[0],
        )
        retained_sizes = {size for size in sizes if size is not None}
        if not retained_sizes:
            return ()
        if len(retained_sizes) != 1:
            raise RuntimeError("retained compensation fields have inconsistent row counts")
        number_samples = retained_sizes.pop()
        return tuple(
            CompensationSampleResult(
                None if self.b_space_optimal is None else self.b_space_optimal[index].copy(),
                None
                if self.performance_score_optimal is None
                else float(self.performance_score_optimal[index]),
                None
                if self.number_initial_evaluations is None
                else int(self.number_initial_evaluations[index]),
                None
                if self.optimization_method_output is None
                else self.optimization_method_output[index],
                None
                if self.base_evaluation_records_optimization is None
                else self.base_evaluation_records_optimization[index],
                None
                if self.base_evaluation_metadata_optimal is None
                else self.base_evaluation_metadata_optimal[index],
            )
            for index in range(number_samples)
        )


class _EvaluationAllowanceError(Exception):
    """Stop a limited B-space search before a call of ``evaluate_b_space`` beyond its limit.

    :func:`scipy_compensation_optimizer` raises it in its evaluation function and catches it around
    :func:`scipy.optimize.minimize`, so SciPy stops without the extra call.
    """


def scipy_compensation_optimizer(
    evaluate_b_space: Callable[[FloatArray], DesignEvaluation],
    initial_design: FloatArray,
    lower_bound: FloatArray,
    upper_bound: FloatArray,
    *,
    method: str = "SLSQP",
    minimize_options: Mapping[str, object] | None = None,
    scoring: CompensationScoring | None = None,
    noisy_repeats: bool = False,
    maximum_evaluations: int | None = None,
) -> CompensationOptimizationStep:
    """Minimize the performance score over a bounded B-space with :func:`scipy.optimize.minimize`.

    The physical feasibility deficits become inequality constraints, and a separate constraint
    excludes model-rejected designs. Sequential Least Squares Programming (SLSQP) solves local
    quadratic approximations with linearized constraints. The function has the
    :class:`CompensationOptimizer` interface.

    Parameters
    ----------
    evaluate_b_space : Callable[[FloatArray], DesignEvaluation]
        Evaluates one B-space vector and returns a one-row evaluation.
    initial_design : FloatArray, shape (n_b,)
        Start inside the bounds.
    lower_bound, upper_bound : FloatArray, shape (n_b,)
        Finite bounds with ``lower_bound <= upper_bound``. Equal entries fix a coordinate.
    method : str, default="SLSQP"
        Method of :func:`scipy.optimize.minimize`. SLSQP supports the inequality constraints. SciPy
        ignores them, with a ``RuntimeWarning``, for a method without constraint support.
    minimize_options : Mapping[str, object] or None, default=None
        ``options`` of :func:`scipy.optimize.minimize`. None passes no options.
    scoring : CompensationScoring or None, default=None
        Score and constraint weights. None uses ``CompensationScoring()``.
    noisy_repeats : bool, default=False
        True turns off the reuse of evaluations at identical points, for a model whose repeated
        evaluations can differ.
    maximum_evaluations : int or None, default=None
        Largest number of calls of ``evaluate_b_space`` in this solve, at least 1, including the
        call at ``initial_design``. With reuse, each distinct point costs one call; with
        ``noisy_repeats``, every query costs one call. None sets no limit. A solve that ends within
        the limit returns the same result as without it.

    Returns
    -------
    CompensationOptimizationStep
        The design that SciPy returned, its evaluation and score, and the raw SciPy result as
        ``optimizer_output``. The design alone does not certify feasibility or convergence: inspect
        ``optimizer_output`` and the deficits together. If every coordinate is fixed, SciPy does not
        run and ``optimizer_output`` is None. After an exhausted ``maximum_evaluations``, the step
        holds the incumbent (see Notes).

    Raises
    ------
    ValueError
        If ``maximum_evaluations`` is not None or an integer of at least 1 (a Boolean is not an
        integer). The check runs before any evaluation.

    Notes
    -----
    **Reuse.** Unless ``noisy_repeats`` is True, a point with the same bytes as an earlier point of
    the same solve reuses its evaluation and score (memoization). SciPy forms the objective gradient
    and each constraint Jacobian in separate finite-difference loops over the same points, so reuse
    lets them share model work. The cache lives for one call.

    **Constraints.** SciPy expects ``g(x) >= 0`` for a satisfied inequality, so each physical
    feasibility deficit enters as its negated weighted residual from
    :func:`designoptpy.core.evaluation.finite_solver_residuals`, which is finite also for infinite
    deficits. The rejection constraint is ``-1`` for a model-rejected design and ``+1`` otherwise,
    without a weight. SciPy needs a finite objective, so a model-rejected design gets the
    placeholder objective 1.0, and the rejection constraint excludes it.

    **Evaluation limit.** Before a call that would exceed ``maximum_evaluations``, the function
    stops SciPy and makes no further call. It returns the incumbent: among the evaluated designs
    without a model rejection and with every physical feasibility deficit at most zero, the one with
    the smallest score; else the design without a model rejection with the smallest score; else the
    initial design. Equal scores keep the earlier design. ``optimizer_output`` is then a
    :class:`scipy.optimize.OptimizeResult` with ``x`` (the incumbent), ``fun`` (its score),
    ``success=False``, ``status=-1``, ``message="maximum_evaluations reached"``, and ``nfev`` (the
    calls made); the step stores it, like any SciPy result, as a read-only mapping. The evaluation
    of the design that SciPy returns also counts, and so does the evaluation of ``lower_bound`` when
    every coordinate is fixed. If that fixed-coordinate call would exceed the limit, the function
    returns the initial design with ``optimizer_output=None``, because SciPy did not run. A stop
    proves neither that no valid B-space design exists for the A-space design nor that the incumbent
    is optimal.
    """

    if maximum_evaluations is not None and (
        isinstance(maximum_evaluations, (bool, np.bool_))
        or not isinstance(maximum_evaluations, (int, np.integer))
        or maximum_evaluations < 1
    ):
        raise ValueError("maximum_evaluations must be a positive integer or None")
    scoring = CompensationScoring() if scoring is None else scoring
    cache: dict[bytes, tuple[DesignEvaluation, float]] = {}
    # Calls of evaluate_b_space so far. With an allowance, also the two incumbents of a stop,
    # each as (design, evaluation, score): the best evaluated design that the model did not
    # reject and that meets every physical requirement, and the best design that the model
    # did not reject.
    calls = 0
    best_feasible: tuple[FloatArray, DesignEvaluation, float] | None = None
    best_accepted: tuple[FloatArray, DesignEvaluation, float] | None = None

    def call(point: FloatArray) -> tuple[DesignEvaluation, float]:
        """Evaluate one point within the limit and update the incumbents.

        Raises ``_EvaluationAllowanceError``, without an evaluation, when the call would exceed
        ``maximum_evaluations``.
        """
        nonlocal calls, best_feasible, best_accepted
        if maximum_evaluations is not None and calls >= maximum_evaluations:
            raise _EvaluationAllowanceError
        result = evaluate_b_space(point)
        calls += 1
        score = scoring.score(result)
        if maximum_evaluations is not None and not np.any(result.model_rejected):
            # A strict comparison keeps the earlier design among equal scores.
            record = (point.copy(), result, score)
            if best_accepted is None or score < best_accepted[2]:
                best_accepted = record
            if np.all(result.physical_feasibility_deficit <= 0.0) and (
                best_feasible is None or score < best_feasible[2]
            ):
                best_feasible = record
        return result, score

    def evaluated(value: FloatArray) -> tuple[DesignEvaluation, float]:
        """Return the evaluation and score of a point, with reuse unless ``noisy_repeats``."""
        point = np.asarray(value, dtype=float)
        if noisy_repeats:
            return call(point)
        # Keep every point of this solve: the finite-difference loops of the objective and of
        # each constraint query the same points one loop after the other.
        key = point.tobytes()
        if key not in cache:
            cache[key] = call(point)
        return cache[key]

    def objective(value: FloatArray) -> float:
        """Return the score for SciPy, or the finite placeholder 1.0 for a model-rejected point."""
        result, score = evaluated(value)
        return 1.0 if np.any(result.model_rejected) else score

    # The allowance is at least 1, so the initial evaluation always runs.
    initial_point = np.array(initial_design, dtype=float)
    initial_evaluation, initial_score = evaluated(initial_point)
    constraints: list[dict[str, object]] = []
    if initial_evaluation.physical_feasibility_deficit.shape[1]:
        width = initial_evaluation.physical_feasibility_deficit.shape[1]
        _validate_deficit_weight(scoring.physical_feasibility_deficit_weight, width, "physical")
        physical_weight = np.broadcast_to(
            np.asarray(scoring.physical_feasibility_deficit_weight, dtype=float).reshape(-1),
            (width,),
        )

        def physical_constraint(value: FloatArray) -> FloatArray:
            """Return the SciPy inequalities of the physical deficits; zero or more is satisfied.

            For a weight ``w``, a finite deficit ``d`` gives ``-w * d``, ``-inf`` (an inactive
            requirement) gives ``w``, and ``+inf`` gives ``-w``.
            """
            deficit = evaluated(np.asarray(value, dtype=float))[0].physical_feasibility_deficit
            return np.asarray(
                -finite_solver_residuals(deficit, physical_weight)[0], dtype=np.float64
            )

        constraints.append(
            {
                "type": "ineq",
                "fun": physical_constraint,
            }
        )

    def rejection_constraint(value: FloatArray) -> float:
        """Return the unweighted rejection inequality: -1.0 for a model-rejected point, else 1.0."""
        result, _ = evaluated(value)
        return -1.0 if np.any(result.model_rejected) else 1.0

    constraints.append({"type": "ineq", "fun": rejection_constraint})
    if np.all(lower_bound == upper_bound):
        try:
            final, score = evaluated(lower_bound)
        except _EvaluationAllowanceError:
            # No SciPy run took place, so no optimizer output exists.
            return CompensationOptimizationStep(initial_point, initial_evaluation, initial_score)
        return CompensationOptimizationStep(lower_bound, final, score)
    # SciPy loads at the first optimization, so importing designoptpy.sso stays light.
    from scipy.optimize import Bounds, OptimizeResult, minimize

    try:
        optimized = minimize(
            objective,
            initial_design,
            method=method,
            bounds=Bounds(lower_bound, upper_bound),
            constraints=constraints,
            options=dict(minimize_options or {}),
        )
        design = np.asarray(optimized.x, dtype=float)
        final_evaluation, score = evaluated(design)
    except _EvaluationAllowanceError:
        # The incumbent: the best feasible design, else the best design that the model did not
        # reject, else the initial design. Its stored evaluation needs no further call.
        best_design, best_evaluation, best_score = (
            best_feasible or best_accepted or (initial_point, initial_evaluation, initial_score)
        )
        stop = OptimizeResult(
            x=best_design.copy(),
            fun=best_score,
            success=False,
            status=-1,
            message="maximum_evaluations reached",
            nfev=calls,
        )
        return CompensationOptimizationStep(best_design, best_evaluation, best_score, stop)
    return CompensationOptimizationStep(design, final_evaluation, score, optimized)


# Largest batch for which the A-space path keeps the full distance matrix: 2,048 rows hold
# 2,048**2 * 8 bytes = 32 MiB. A larger batch computes one distance row per path step.
_PATH_DISTANCE_MATRIX_ROWS = 2_048


def _minimum_distance_path(
    samples: FloatArray,
    *,
    number_initial_points: int | None = 1,
    normalize_dimensions: bool = True,
    metric: str | Callable[[np.ndarray, np.ndarray], float] = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    maximum_initial_points: int = 256,
) -> tuple[np.ndarray, FloatArray]:
    """Return a greedy nearest-neighbor visit order of the rows, with a small largest step.

    From each tried start row, the path visits the nearest unvisited row next. The function keeps
    the path whose largest step is smallest; equal values keep the earlier start. The work per tried
    start grows with the square of the row count. A named metric with at most 2,048 rows computes
    the distance matrix once (at most 32 MiB). A callable metric, a caller ``out`` buffer, or a
    larger batch computes one distance row per step.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_dimensions)
        Points to order.
    number_initial_points : int or None, default=1
        Number of leading rows tried as starts; None tries every row.
    normalize_dimensions : bool, default=True
        True scales each dimension to the unit interval of its observed range before the distances;
        a constant dimension maps to zero.
    metric : str or callable, default="euclidean"
        Metric of :func:`scipy.spatial.distance.cdist`.
    distance_options : Mapping[str, object] or None, default=None
        Keyword arguments of ``cdist``. A missing V or VI of a scaled metric is estimated once from
        all rows.
    maximum_initial_points : int, default=256
        Cap on the number of tried starts.

    Returns
    -------
    order : IntArray, shape (n_samples,)
        Zero-based rows in visit order.
    distance : FloatArray, shape (n_samples,)
        Step length into each row of ``order``; the first entry is zero.

    Raises
    ------
    ValueError
        For nonempty ``samples``: if ``maximum_initial_points`` is not a positive integer,
        ``number_initial_points`` is neither a positive integer nor None, the number of starts
        exceeds ``maximum_initial_points``,
        :func:`designoptpy.core.regions.prepare_distance_metric` rejects the metric options,
        including singular or ill-conditioned estimated statistics, or the metric returns a
        distance that is NaN, infinite, or negative.
    """

    number_samples = samples.shape[0]
    if number_samples == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    if number_initial_points is None:
        number_initial_points = number_samples
    if (
        isinstance(maximum_initial_points, bool)
        or not isinstance(maximum_initial_points, int)
        or maximum_initial_points <= 0
    ):
        raise ValueError("maximum_initial_points must be a positive integer")
    if (
        isinstance(number_initial_points, bool)
        or not isinstance(number_initial_points, int)
        or number_initial_points <= 0
    ):
        raise ValueError("number_initial_points must be a positive integer or None")
    number_initial_points = min(number_initial_points, number_samples)
    if number_initial_points > maximum_initial_points:
        raise ValueError(
            f"A-space path requests {number_initial_points:,} starting points; the configured "
            f"limit is {maximum_initial_points:,}"
        )
    points = np.asarray(samples, dtype=np.float64)
    if normalize_dimensions and points.shape[1]:
        # Divide by the observed interval widths. Constant coordinates stay zero.
        points = Box(np.min(points, axis=0), np.max(points, axis=0)).unit_coordinates(points)
    # SciPy loads at the first path search, so importing designoptpy.sso stays light.
    from scipy.spatial.distance import cdist

    metric_options = dict(distance_options or {})
    # A named SciPy metric computes each pair by itself, so one matrix holds the same values
    # as the row queries. Every tested start then reads its rows. A callable metric keeps the
    # row queries, because it can depend on its call sequence. A caller ``out`` buffer has the
    # shape of one distance row, so it also keeps the row queries.
    distance_matrix: FloatArray | None = None
    if isinstance(metric, str) and number_samples > 1:
        metric, metric_options = prepare_distance_metric(points, metric, metric_options)
        if number_samples <= _PATH_DISTANCE_MATRIX_ROWS and "out" not in metric_options:
            distance_matrix = cdist(points, points, metric=metric, **metric_options)
    best_order: list[int] | None = None
    best_distances: list[float] | None = None
    shortest_maximum = np.inf
    for initial in range(number_initial_points):
        remaining = np.ones(number_samples, dtype=bool)
        remaining[initial] = False
        order = [initial]
        distances = [0.0]
        while np.any(remaining):
            current = order[-1]
            current_distances = (
                cdist(points[current : current + 1], points, metric=metric, **metric_options)[0]
                if distance_matrix is None
                else distance_matrix[current].copy()
            )
            # Select only from unvisited rows. A NaN, infinite, or negative distance has no
            # order, so it cannot decide the nearest row.
            unvisited = np.flatnonzero(remaining)
            steps = current_distances[unvisited]
            if not np.all(np.isfinite(steps)) or np.any(steps < 0.0):
                raise ValueError(
                    f"distance metric {getattr(metric, '__name__', metric)!r} returned a "
                    "distance that is not finite and nonnegative"
                )
            candidate = int(unvisited[np.argmin(steps)])
            distances.append(float(current_distances[candidate]))
            order.append(candidate)
            remaining[candidate] = False
        maximum = max(distances)
        if maximum < shortest_maximum:
            best_order = order
            best_distances = distances
            shortest_maximum = maximum
    assert best_order is not None and best_distances is not None
    return np.asarray(best_order, dtype=int), np.asarray(best_distances, dtype=float)


class _WitnessStore:
    """Witnesses of one :meth:`CompensationEvaluator.evaluate` call, with a nearest-witness query.

    The store starts with the cached rows and gains at most one witness per A-space design of the
    call, so one preallocated buffer holds every witness. The store maps a witness to its distance
    coordinates on the first query that needs it and keeps the result. The map works on each element
    alone, so the kept values equal a recomputation.

    Parameters
    ----------
    initial : FloatArray, shape (n_initial, n_variables)
        Finite full designs that seed the store.
    added_capacity : int
        Largest number of appended witnesses, at least 0.
    a_indices : IntArray, shape (n_a,)
        Zero-based full-design columns of the A-space.
    normalization_box : Box or None
        Box whose unit coordinates measure the distance, or None for physical coordinates.

    Notes
    -----
    Unit coordinates keep a variable with large units from dominating the distance. A box dimension
    with equal bounds has no width to divide by, so every row gets zero there. The dimension then
    adds no distance, also for a witness with another value in it.
    """

    __slots__ = ("_coordinates", "_designs", "_measured", "a_indices", "count", "normalization_box")

    def __init__(
        self,
        initial: FloatArray,
        added_capacity: int,
        a_indices: IntArray,
        normalization_box: Box | None,
    ) -> None:
        """Copy the initial witnesses into a buffer with room for the appended witnesses."""
        self.count = initial.shape[0]
        self.a_indices = a_indices
        self.normalization_box = normalization_box
        self._designs = np.empty((self.count + added_capacity, initial.shape[1]), dtype=float)
        self._designs[: self.count] = initial
        self._coordinates = np.empty((self._designs.shape[0], a_indices.size), dtype=float)
        self._measured = 0

    @property
    def designs(self) -> FloatArray:
        """Stored full designs, shape ``(count, n_variables)``, initial witnesses first; a view."""
        return self._designs[: self.count]

    def append(self, design: FloatArray) -> None:
        """Store one finite full design after the existing rows."""
        self._designs[self.count] = design
        self.count += 1

    def _distance_coordinates(self, points: FloatArray) -> FloatArray:
        """Return the distance coordinates of A-space points.

        These are the unit coordinates of the box, with zero in each fixed dimension, or a copy of
        ``points`` without a box. :meth:`designoptpy.core.geometry.Box.unit_coordinates` can raise
        ``ValueError``.
        """
        if self.normalization_box is None:
            return np.array(points, dtype=float, copy=True)
        coordinates = self.normalization_box.unit_coordinates(points)
        # A fixed dimension carries no distance: give every row the same coordinate.
        coordinates[:, self.normalization_box.lower == self.normalization_box.upper] = 0.0
        return coordinates

    def closest(
        self,
        query: FloatArray,
        *,
        maximum_count: int | None,
        metric: str | Callable[[np.ndarray, np.ndarray], float],
        distance_options: Mapping[str, object],
    ) -> IntArray:
        """Return the store rows nearest to one A-space design, nearest first.

        The function returns at most ``maximum_count`` rows, and equal distances keep the earlier
        row. A count of zero, or a store with one witness, needs no distance.

        Parameters
        ----------
        query : FloatArray, shape (n_a,)
            Finite A-space design.
        maximum_count : int or None
            Largest number of rows, at least 0; None selects every witness.
        metric : str or callable
            Metric of :func:`scipy.spatial.distance.cdist`.
        distance_options : Mapping[str, object]
            Keyword arguments of ``cdist``. A missing V or VI is estimated from the witnesses.

        Returns
        -------
        IntArray, shape (n_selected,)
            Zero-based store rows.

        Raises
        ------
        ValueError
            If :func:`designoptpy.core.regions.prepare_distance_metric` rejects the metric options,
            including singular or ill-conditioned statistics of the witnesses, or if
            :meth:`designoptpy.core.geometry.Box.unit_coordinates` rejects a coordinate.

        Notes
        -----
        The witnesses are the searched set, so ``"seuclidean"`` and ``"mahalanobis"`` estimate their
        statistics from them; one query row has no spread. For a count below the store size,
        :func:`numpy.partition` finds the distance of the last selected row, and a stable sort of
        the rows at or below that distance gives the same result as a full stable sort. A NaN
        distance, which a callable metric can return, keeps the full stable sort, because the
        partition places NaN differently.
        """
        number_witnesses = self.count
        count = number_witnesses if maximum_count is None else min(maximum_count, number_witnesses)
        if count == 0:
            return np.empty(0, dtype=int)
        if number_witnesses == 1:
            return np.zeros(1, dtype=int)
        # Map only the witnesses stored since the last measured query.
        self._coordinates[self._measured : self.count] = self._distance_coordinates(
            self._designs[self._measured : self.count][:, self.a_indices]
        )
        self._measured = self.count
        points = self._coordinates[: self.count]
        target = self._distance_coordinates(query[None, :])
        options = dict(distance_options)
        if isinstance(metric, str):
            metric, options = prepare_distance_metric(points, metric, options)
        # SciPy loads at the first distance query, so importing designoptpy.sso stays light.
        from scipy.spatial.distance import cdist

        distances = cdist(target, points, metric=metric, **options)[0]
        if count == number_witnesses or np.any(np.isnan(distances)):
            # A stable sort keeps the earlier witness row for equal distances.
            return np.asarray(np.argsort(distances, kind="stable")[:count], dtype=int)
        last = np.partition(distances, count - 1)[count - 1]
        nearest = np.flatnonzero(distances <= last)
        return np.asarray(nearest[np.argsort(distances[nearest], kind="stable")][:count], dtype=int)


@dataclass(slots=True, eq=False)
class CompensationEvaluator:
    """Evaluator of solution-compensation spaces: select a B-space design for each A-space design.

    The module docstring describes the search, the warm starts, and the memoization. For each
    A-space design, the start sources are, in priority order: nearby witnesses, the B-space part of
    a full-design sample, the given start, the additional starts, and the B-space center. Equal
    starts are removed, keeping the first, unless ``noisy_repeats``. Every refinement result is
    evaluated again with the base evaluator before it is ranked, so each returned deficit comes from
    a base-evaluator call. The evaluator is mutable: with ``append_new_closest``, a call replaces
    ``precomputed_optimal_sample``.

    Attributes
    ----------
    base_evaluator : DesignEvaluator
        Evaluator of full designs.
    a_space_mask : BoolArray, shape (n_variables,)
        True for an A-space column and False for a B-space column. Binary 0/1 entries are accepted.
        Each space needs at least one column.
    design_space_lower, design_space_upper : FloatArray
        Finite bounds with ``lower <= upper``: shape ``(n_variables,)`` in full-design order, or
        ``(n_b,)`` in increasing B-space column order. B-space bounds alone leave the A-space bounds
        unavailable. A scalar does not broadcast; it fits only a one-variable B-space. Equal
        B-space bounds fix that coordinate.
    b_space_initial_design : FloatArray or None, default=None
        Given start: a B-space vector, or a full design whose A-space part becomes
        :attr:`a_space_initial_design`. It must be finite and inside the B-space bounds.
    optimizer : Callable[..., CompensationOptimizationStep], default=scipy_compensation_optimizer
        Bounded B-space optimizer with the :class:`CompensationOptimizer` interface.
    optimizer_options : Mapping[str, object], default={}
        Keyword arguments of the optimizer, copied at construction. They cannot contain ``scoring``
        or ``noisy_repeats``, because the evaluator passes these fields.
    a_space_order_starts : int or None, default=1
        Positive number of leading A-space rows tried as starts of the visit path; None tries every
        row. More starts cost path work and can change the visit order.
    maximum_a_space_path_starts : int, default=256
        Positive cap on the tried path starts, also when ``a_space_order_starts`` is None. A call
        that requests more starts raises ``ValueError``.
    a_space_normalize_dimensions : bool, default=True
        True measures A-space distances in unit coordinates. The visit path uses the observed range
        of the batch rows. The witness ranking uses one box per call: the A-space bounds when
        full-design bounds exist, else the range of the batch rows and the initial cached rows. A
        box dimension with equal bounds adds no distance. False uses physical coordinates.
    a_space_distance_metric : str or callable, default="euclidean"
        Metric of :func:`scipy.spatial.distance.cdist`. A NaN, infinite, or negative distance in
        the visit path raises ``ValueError``.
    a_space_distance_options : Mapping[str, object], default={}
        Keyword arguments of the metric, copied at construction. A supplied V or VI applies to the
        coordinates that the distance uses, so to unit coordinates with normalization. A missing V
        or VI is estimated: once from the normalized batch rows for the visit path, and for each
        A-space design from the stored witnesses for the witness ranking. A singular, nonfinite, or
        ill-conditioned estimate raises ``ValueError``; then supply V or VI, or choose a metric such
        as ``"euclidean"``. A store with one witness needs no distance.
    accept_full_space_sample : bool, default=False
        True also accepts full-design samples in :meth:`evaluate`.
    use_closest_evaluated : bool, default=True
        Use nearby witnesses as starts.
    use_sample_current : bool, default=True
        Use the B-space part of a full-design sample as a start.
    use_given_initial : bool, default=True
        Use ``b_space_initial_design`` as a start.
    use_additional_initial : bool, default=True
        Use ``additional_initial_designs`` as starts.
    use_b_space_center : bool, default=True
        Use the B-space center ``lower / 2 + upper / 2`` as the last start. This formula cannot
        overflow.
    do_not_optimize_if_initial_is_valid : bool, default=True
        Stop the start phase at the first valid start and skip the optimizer, so the start order can
        decide the returned design. False evaluates every start first; the optimizer phase still
        stops at its first valid result.
    maximum_optimizations : int or None, default=None
        Largest number of refinements per A-space design, at least 0; 0 uses the starts only. None
        allows one refinement per start. One refinement can evaluate many base-evaluator rows.
        Tradeoff: fewer refinements save work but can change the selected design and its score.
    maximum_closest_evaluated : int or None, default=None
        Largest number of witnesses used as starts per A-space design, at least 0; 0 turns this
        source off. None uses every witness. Tradeoff: fewer witness starts save work but can change
        the selected design.
    include_invalid_in_closest : bool, default=False
        True also stores the selected design of an A-space design without a valid design as a
        witness. False stores valid selected designs only.
    append_new_closest : bool, default=False
        True replaces ``precomputed_optimal_sample`` after each call with the witness store of the
        call. Without ``noisy_repeats``, equal rows are removed, keeping the first, also among the
        supplied rows. ``maximum_cached_designs`` then caps the rows.
    save_a_space_path_order : bool, default=False
        Retain ``a_space_path_order`` in :class:`CompensationEvaluationMetadata`.
    save_a_space_path_distance : bool, default=False
        Retain ``a_space_path_distance`` in :class:`CompensationEvaluationMetadata`.
    save_b_space_optimal : bool, default=False
        Retain ``b_space_optimal`` in :class:`CompensationEvaluationMetadata`.
    save_performance_score_optimal : bool, default=False
        Retain ``performance_score_optimal`` in :class:`CompensationEvaluationMetadata`.
    save_optimization_method_output : bool, default=False
        Retain ``optimization_method_output`` in :class:`CompensationEvaluationMetadata`.
    save_base_evaluation_records_optimization : bool, default=False
        Retain ``base_evaluation_records_optimization`` in :class:`CompensationEvaluationMetadata`.
    save_base_evaluation_metadata_optimal : bool, default=False
        Retain ``base_evaluation_metadata_optimal`` in :class:`CompensationEvaluationMetadata`.
    save_number_initial_evaluations : bool, default=False
        Retain ``number_initial_evaluations`` in :class:`CompensationEvaluationMetadata`.
    precomputed_optimal_sample : FloatArray or None, default=None
        Finite full designs, shape ``(n_cached, n_variables)``, that seed the witness store. Their
        B-space parts must lie inside the B-space bounds. A witness start that is valid at the
        current A-space design can stop the start phase.
    additional_initial_designs : FloatArray or None, default=None
        Finite B-space starts, shape ``(n_additional, n_b)`` or ``(n_b,)``, tried for every A-space
        design after the given start and before the center. They must lie inside the B-space bounds.
    component_index : Sequence[Sequence[int]] or None, default=None
        Component partition of the full design: unique, nonempty groups of zero-based variable
        indices. :attr:`a_space_component_index` maps it to A-space columns for component SSO.
    scoring : CompensationScoring, default=CompensationScoring()
        Policy of the start ranking, the optimizer objective, the selection, and the retained score.
        The evaluator passes it to every optimizer as ``scoring``, which replaces a ``scoring``
        value bound with :func:`functools.partial`.
    noisy_repeats : bool, default=False
        True keeps equal starts and turns off memoization, for a model whose repeated evaluations
        can differ. The evaluator passes it to every optimizer as ``noisy_repeats``.
    maximum_cached_designs : int or None, default=None
        Largest number of rows that ``append_new_closest`` keeps after a call, at least 0. The most
        recent rows stay, and 0 empties the store. It does not trim a supplied
        ``precomputed_optimal_sample`` or the witnesses during a call. None keeps every row.
        Tradeoff: a cap reduces memory and distance work but can lower the quality of later
        searches.
    requirement_widths : tuple[int, int] or None, default=None
        Numbers of performance and physical feasibility deficit columns, checked against every
        result. An empty batch returns these widths, or the widths of an earlier call, without
        base-evaluator work. None checks every result against the first widths observed, also across
        calls.
    start_batch_row_metadata : Callable[[object, int], object] or None, default=None
        Function that returns the metadata of one row from the metadata of one base-evaluator batch
        and a zero-based row index. With it and ``do_not_optimize_if_initial_is_valid=False``, the
        evaluator evaluates all starts of one A-space design in one base-evaluator call instead of
        one call per start. It requires a base evaluator whose rows do not depend on the other rows
        of the batch; then only the number of calls drops, and the designs, scores, and
        ``number_of_evaluations`` stay the same. A batch that raises fails all its starts. With the
        start-phase stop on, each start keeps its own call, because the stop skips the starts after
        the first valid one. None keeps one call per start.

    Raises
    ------
    TypeError
        At construction, if ``scoring`` is not a ``CompensationScoring``, a flag is not a bool, or
        ``start_batch_row_metadata`` is neither callable nor None.
    ValueError
        At construction, if the mask, bounds, starts, cached rows, component indices, widths, or
        caps are outside the domains above, a start lies outside the B-space bounds, or
        ``optimizer_options`` contains ``scoring`` or ``noisy_repeats``.
    """

    base_evaluator: DesignEvaluator
    a_space_mask: BoolArray
    design_space_lower: FloatArray
    design_space_upper: FloatArray
    b_space_initial_design: FloatArray | None = None
    optimizer: Callable[..., CompensationOptimizationStep] = scipy_compensation_optimizer
    optimizer_options: Mapping[str, object] = field(default_factory=dict)
    a_space_order_starts: int | None = 1
    maximum_a_space_path_starts: int = 256
    a_space_normalize_dimensions: bool = True
    a_space_distance_metric: str | Callable[[np.ndarray, np.ndarray], float] = "euclidean"
    a_space_distance_options: Mapping[str, object] = field(default_factory=dict)
    accept_full_space_sample: bool = False
    use_closest_evaluated: bool = True
    use_sample_current: bool = True
    use_given_initial: bool = True
    use_b_space_center: bool = True
    do_not_optimize_if_initial_is_valid: bool = True
    maximum_optimizations: int | None = None
    maximum_closest_evaluated: int | None = None
    include_invalid_in_closest: bool = False
    append_new_closest: bool = False
    save_a_space_path_order: bool = False
    save_a_space_path_distance: bool = False
    save_b_space_optimal: bool = False
    save_performance_score_optimal: bool = False
    save_optimization_method_output: bool = False
    save_base_evaluation_records_optimization: bool = False
    save_base_evaluation_metadata_optimal: bool = False
    save_number_initial_evaluations: bool = False
    precomputed_optimal_sample: FloatArray | None = None
    additional_initial_designs: FloatArray | None = None
    component_index: Sequence[Sequence[int]] | None = None
    scoring: CompensationScoring = field(default_factory=CompensationScoring)
    use_additional_initial: bool = True
    noisy_repeats: bool = False
    maximum_cached_designs: int | None = None
    requirement_widths: tuple[int, int] | None = None
    start_batch_row_metadata: Callable[[object, int], object] | None = None
    _a_indices: np.ndarray = field(init=False, repr=False)
    _b_indices: np.ndarray = field(init=False, repr=False)
    _a_space_initial_design: FloatArray | None = field(init=False, repr=False, default=None)
    _full_space_bounds: bool = field(init=False, repr=False, default=True)
    _observed_requirement_widths: tuple[int, int] | None = field(
        init=False, repr=False, default=None
    )

    def __post_init__(self) -> None:
        """Check and copy the fields; the class docstring states the domains and errors."""
        if self.requirement_widths is not None and (
            len(self.requirement_widths) != 2
            or any(
                isinstance(width, bool) or not isinstance(width, int) or width < 0
                for width in self.requirement_widths
            )
        ):
            raise ValueError("requirement_widths must contain two nonnegative integers")
        if not np.all(np.isin(np.asarray(self.a_space_mask), [False, True])):
            raise ValueError("a_space_mask must contain Boolean or binary entries")
        mask = np.array(self.a_space_mask, dtype=bool, copy=True).reshape(-1)
        lower = np.array(self.design_space_lower, dtype=float, copy=True).reshape(-1)
        upper = np.array(self.design_space_upper, dtype=float, copy=True).reshape(-1)
        if mask.size == 0 or lower.shape != upper.shape:
            raise ValueError("mask and bounds must be non-empty vectors with paired bounds")
        if not np.any(mask) or np.all(mask):
            raise ValueError("compensation requires at least one A- and one B-space variable")
        if lower.size not in (mask.size, np.count_nonzero(~mask)):
            raise ValueError("bounds must cover either full space or B-space")
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)) or np.any(lower > upper):
            raise ValueError("bounds must be finite and ordered")
        self._full_space_bounds = lower.size == mask.size
        self.a_space_mask = mask
        self.design_space_lower = lower
        self.design_space_upper = upper
        self._a_indices = np.flatnonzero(mask)
        self._b_indices = np.flatnonzero(~mask)
        if not isinstance(self.scoring, CompensationScoring):
            raise TypeError("scoring must be CompensationScoring")
        if self.maximum_cached_designs is not None and (
            isinstance(self.maximum_cached_designs, bool)
            or not isinstance(self.maximum_cached_designs, int)
            or self.maximum_cached_designs < 0
        ):
            raise ValueError("maximum_cached_designs must be a nonnegative integer or None")
        if self.b_space_initial_design is not None:
            initial = np.array(self.b_space_initial_design, dtype=float, copy=True).reshape(-1)
            if not np.all(np.isfinite(initial)):
                raise ValueError("b_space_initial_design must be finite")
            if initial.shape == (mask.size,):
                self._a_space_initial_design = np.asarray(initial[self._a_indices], dtype=float)
                initial = np.asarray(initial[self._b_indices], dtype=float)
            elif initial.shape != (self._b_indices.size,):
                raise ValueError("b_space_initial_design has the wrong dimension")
            self.b_space_initial_design = initial
        if self.component_index is not None:
            if any(
                isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                for group in self.component_index
                for index in group
            ):
                raise ValueError("component_index must contain integer indices")
            components = tuple(
                tuple(int(index) for index in group) for group in self.component_index
            )
            for group in components:
                if (
                    not group
                    or len(set(group)) != len(group)
                    or any(index < 0 or index >= mask.size for index in group)
                ):
                    raise ValueError("component indices must be unique, nonempty, and in range")
            self.component_index = components
        if self.precomputed_optimal_sample is not None:
            cached = np.asarray(self.precomputed_optimal_sample, dtype=float)
            if cached.ndim != 2 or cached.shape[1] != mask.size:
                raise ValueError("precomputed_optimal_sample must contain full-space rows")
            if not np.all(np.isfinite(cached)):
                raise ValueError("precomputed_optimal_sample must be finite")
            self.precomputed_optimal_sample = cached.copy()
        if self.additional_initial_designs is not None:
            additional = np.asarray(self.additional_initial_designs, dtype=float)
            if additional.ndim == 1:
                additional = additional[None, :]
            if additional.ndim != 2 or additional.shape[1] != self._b_indices.size:
                raise ValueError("additional_initial_designs must contain B-space rows")
            if not np.all(np.isfinite(additional)):
                raise ValueError("additional_initial_designs must be finite")
            self.additional_initial_designs = additional.copy()
        if self.maximum_optimizations is not None and (
            isinstance(self.maximum_optimizations, bool)
            or not isinstance(self.maximum_optimizations, int)
            or self.maximum_optimizations < 0
        ):
            raise ValueError("maximum_optimizations must be nonnegative")
        if self.maximum_closest_evaluated is not None and (
            isinstance(self.maximum_closest_evaluated, bool)
            or not isinstance(self.maximum_closest_evaluated, int)
            or self.maximum_closest_evaluated < 0
        ):
            raise ValueError("maximum_closest_evaluated must be nonnegative")
        if self.a_space_order_starts is not None and (
            isinstance(self.a_space_order_starts, bool)
            or not isinstance(self.a_space_order_starts, int)
            or self.a_space_order_starts <= 0
        ):
            raise ValueError("a_space_order_starts must be a positive integer or None")
        if (
            isinstance(self.maximum_a_space_path_starts, bool)
            or not isinstance(self.maximum_a_space_path_starts, int)
            or self.maximum_a_space_path_starts <= 0
        ):
            raise ValueError("maximum_a_space_path_starts must be a positive integer")
        for name in (
            "accept_full_space_sample",
            "use_closest_evaluated",
            "use_sample_current",
            "use_given_initial",
            "use_b_space_center",
            "use_additional_initial",
            "noisy_repeats",
            "do_not_optimize_if_initial_is_valid",
            "include_invalid_in_closest",
            "append_new_closest",
            "save_a_space_path_order",
            "save_a_space_path_distance",
            "save_b_space_optimal",
            "save_performance_score_optimal",
            "save_optimization_method_output",
            "save_base_evaluation_records_optimization",
            "save_base_evaluation_metadata_optimal",
            "save_number_initial_evaluations",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        if self.start_batch_row_metadata is not None and not callable(
            self.start_batch_row_metadata
        ):
            raise TypeError("start_batch_row_metadata must be callable or None")
        self.optimizer_options = dict(self.optimizer_options)
        for name in ("scoring", "noisy_repeats"):
            if name in self.optimizer_options:
                raise ValueError(
                    f"optimizer_options cannot contain {name!r}; the evaluator passes it, "
                    f"so set the CompensationEvaluator field {name!r}"
                )
        self.a_space_distance_options = dict(self.a_space_distance_options)
        b_lower, b_upper = self.b_space_lower_bound, self.b_space_upper_bound
        for starts in (self.b_space_initial_design, self.additional_initial_designs):
            if starts is not None:
                self._validate_b_design(starts, b_lower, b_upper)
        if self.precomputed_optimal_sample is not None:
            self._validate_b_design(
                self.precomputed_optimal_sample[:, self._b_indices], b_lower, b_upper
            )

    @property
    def a_space_lower_bound(self) -> FloatArray | None:
        """A-space lower bounds, or None when only B-space bounds were given."""
        return (
            np.asarray(self.design_space_lower[self._a_indices], dtype=float)
            if self._full_space_bounds
            else None
        )

    @property
    def a_space_upper_bound(self) -> FloatArray | None:
        """A-space upper bounds, or None when only B-space bounds were given."""
        return (
            np.asarray(self.design_space_upper[self._a_indices], dtype=float)
            if self._full_space_bounds
            else None
        )

    @property
    def a_space_initial_design(self) -> FloatArray | None:
        """A-space part of a full-design ``b_space_initial_design``, or None for a B-space start."""
        return self._a_space_initial_design

    @property
    def a_space_component_index(self) -> tuple[tuple[int, ...], ...]:
        """``component_index`` in zero-based A-space columns.

        B-space indices are dropped, and so are components without an A-space variable. The
        components keep their declared order. The tuple is empty when ``component_index`` is None.
        """
        if self.component_index is None:
            return ()
        position = np.full(self.a_space_mask.size, -1, dtype=int)
        position[self._a_indices] = np.arange(self._a_indices.size)
        remapped = (
            tuple(int(position[index]) for index in group if position[index] >= 0)
            for group in self.component_index
        )
        return tuple(group for group in remapped if group)

    @property
    def b_space_lower_bound(self) -> FloatArray:
        """B-space lower bounds, one per B-space column."""
        return np.asarray(
            self.design_space_lower[self._b_indices]
            if self._full_space_bounds
            else self.design_space_lower,
            dtype=float,
        )

    @property
    def b_space_upper_bound(self) -> FloatArray:
        """B-space upper bounds, one per B-space column."""
        return np.asarray(
            self.design_space_upper[self._b_indices]
            if self._full_space_bounds
            else self.design_space_upper,
            dtype=float,
        )

    def _full_design(self, a_space: FloatArray, b_space: FloatArray) -> FloatArray:
        """Return the full design with ``a_space`` and ``b_space`` in their mask columns."""
        design = np.empty(self.a_space_mask.size, dtype=float)
        design[self._a_indices] = a_space
        design[self._b_indices] = b_space
        return design

    def _evaluate_pairs(self, a_space: FloatArray, b_designs: FloatArray) -> DesignEvaluation:
        """Evaluate one A-space design with each B-space row in one base-evaluator call.

        Raises
        ------
        ValueError
            If the deficit widths differ from ``requirement_widths``, or else from the first
            observed widths, so that every candidate ranks the same requirements.
        """
        full = np.empty((b_designs.shape[0], self.a_space_mask.size), dtype=float)
        full[:, self._a_indices] = a_space
        full[:, self._b_indices] = b_designs
        result = evaluate(self.base_evaluator, full)
        widths = (result.performance_deficit.shape[1], result.physical_feasibility_deficit.shape[1])
        expected = self.requirement_widths or self._observed_requirement_widths
        if expected is not None and widths != expected:
            raise ValueError("base evaluator deficits differ from requirement_widths")
        self._observed_requirement_widths = widths
        return result

    @staticmethod
    def _validate_b_design(design: FloatArray, lower: FloatArray, upper: FloatArray) -> None:
        """Raise ``ValueError`` unless each coordinate is finite and inside ``[lower, upper]``.

        ``design`` is one B-space design or one design per row.
        """
        if not np.all(np.isfinite(design)) or np.any(design < lower) or np.any(design > upper):
            raise ValueError("B-space design must lie within B-space bounds")

    @staticmethod
    def _satisfying(evaluation: DesignEvaluation) -> bool:
        """Return True when every performance deficit of a one-row evaluation is at most zero.

        The test reads the deficits, so a custom score sign cannot change it.
        """
        return bool(np.all(evaluation.performance_deficit <= 0))

    @staticmethod
    def _feasible(evaluation: DesignEvaluation) -> bool:
        """Return True when a one-row evaluation is physically feasible and not model-rejected."""
        return bool(
            not np.any(evaluation.model_rejected)
            and np.all(evaluation.physical_feasibility_deficit <= 0)
        )

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Select a B-space design for each A-space design and return its deficits.

        Parameters
        ----------
        samples : FloatArray, shape (n_samples, n_a) or (n_samples, n_variables)
            A-space designs, or full designs with ``accept_full_space_sample``. With full-design
            bounds, the A-space coordinates must lie inside them.

        Returns
        -------
        DesignEvaluation
            Deficits of the selected designs, in input order, with
            :class:`CompensationEvaluationMetadata` as metadata. A returned violation does not prove
            that no valid B-space design exists.

        Raises
        ------
        ValueError
            If the sample width matches neither space, full-design samples are not accepted, an
            A-space coordinate lies outside the bounds, an empty batch has no known requirement
            widths, no start is available, the deficit widths change, an optimizer returns a design
            of the wrong shape or outside the bounds, or the distance metric options are rejected.
        """
        design_sample = as_samples(samples)
        full_input = design_sample.shape[1] == self.a_space_mask.size
        if full_input:
            if not self.accept_full_space_sample:
                raise ValueError("full-space samples are disabled for this compensation evaluator")
            a_samples = design_sample[:, self._a_indices]
            current_b = design_sample[:, self._b_indices]
        elif design_sample.shape[1] == self._a_indices.size:
            a_samples = design_sample
            current_b = None
        else:
            raise ValueError("samples have neither A-space nor full-space dimensionality")
        if self._full_space_bounds and (
            np.any(a_samples < self.design_space_lower[self._a_indices])
            or np.any(a_samples > self.design_space_upper[self._a_indices])
        ):
            raise ValueError("A-space samples must lie within full-design bounds")
        if a_samples.shape[0] == 0:
            widths = self.requirement_widths or self._observed_requirement_widths
            if widths is None:
                raise ValueError("empty compensation evaluation requires requirement_widths")
            return DesignEvaluation(
                np.empty((0, widths[0])),
                np.empty((0, widths[1])),
                CompensationEvaluationMetadata(
                    a_space_path_order=(
                        np.empty(0, dtype=int) if self.save_a_space_path_order else None
                    ),
                    a_space_path_distance=(
                        np.empty(0, dtype=float) if self.save_a_space_path_distance else None
                    ),
                    b_space_optimal=(
                        np.empty((0, self._b_indices.size), dtype=float)
                        if self.save_b_space_optimal
                        else None
                    ),
                    performance_score_optimal=(
                        np.empty(0, dtype=float) if self.save_performance_score_optimal else None
                    ),
                    optimization_method_output=(
                        () if self.save_optimization_method_output else None
                    ),
                    base_evaluation_records_optimization=(
                        () if self.save_base_evaluation_records_optimization else None
                    ),
                    base_evaluation_metadata_optimal=(
                        () if self.save_base_evaluation_metadata_optimal else None
                    ),
                    number_initial_evaluations=(
                        np.empty(0, dtype=int) if self.save_number_initial_evaluations else None
                    ),
                ),
            )

        path_order, path_distance = _minimum_distance_path(
            a_samples,
            number_initial_points=self.a_space_order_starts,
            normalize_dimensions=self.a_space_normalize_dimensions,
            metric=self.a_space_distance_metric,
            distance_options=self.a_space_distance_options,
            maximum_initial_points=self.maximum_a_space_path_starts,
        )
        performance_rows: list[FloatArray | None] = [None] * a_samples.shape[0]
        physical_rows: list[FloatArray | None] = [None] * a_samples.shape[0]
        sample_results: list[CompensationSampleResult | None] = [None] * a_samples.shape[0]
        evaluation_counts = np.zeros(a_samples.shape[0], dtype=int)
        final_sources = ["initial"] * a_samples.shape[0]
        terminations = [""] * a_samples.shape[0]
        attempted_starts = np.zeros(a_samples.shape[0], dtype=int)
        attempted_refinements = np.zeros(a_samples.shape[0], dtype=int)
        available_starts = np.zeros(a_samples.shape[0], dtype=int)
        initial_cached = (
            np.empty((0, self.a_space_mask.size), dtype=float)
            if self.precomputed_optimal_sample is None
            else self.precomputed_optimal_sample.copy()
        )
        # Measure witness distances in one normalized A-space for every query of this call.
        witness_box: Box | None = None
        if self.a_space_normalize_dimensions:
            lower_a, upper_a = self.a_space_lower_bound, self.a_space_upper_bound
            if lower_a is not None and upper_a is not None:
                witness_box = Box(lower_a, upper_a)
            else:
                pooled_a = np.vstack((a_samples, initial_cached[:, self._a_indices]))
                witness_box = Box(np.min(pooled_a, axis=0), np.max(pooled_a, axis=0))
        # Each A row adds at most one witness to the nearest-start store.
        store = _WitnessStore(initial_cached, a_samples.shape[0], self._a_indices, witness_box)
        # Read the B-space bounds once for this call.
        b_lower, b_upper = self.b_space_lower_bound, self.b_space_upper_bound
        # Halving each bound first cannot overflow, unlike (lower + upper) / 2.
        b_space_center = b_lower / 2.0 + b_upper / 2.0 if self.use_b_space_center else None

        for original_index in path_order:
            a_current = a_samples[original_index]
            witness_starts = np.empty((0, self._b_indices.size), dtype=float)
            other_starts: list[FloatArray] = []
            # Gather the enabled start sources in their defined priority order.
            if self.use_closest_evaluated and store.count:
                indices = store.closest(
                    a_current,
                    maximum_count=self.maximum_closest_evaluated,
                    metric=self.a_space_distance_metric,
                    distance_options=self.a_space_distance_options,
                )
                witness_starts = store.designs[indices][:, self._b_indices]
                # One array comparison checks every selected witness start.
                self._validate_b_design(witness_starts, b_lower, b_upper)
            if current_b is not None and self.use_sample_current:
                other_starts.append(current_b[original_index])
            if self.use_given_initial and self.b_space_initial_design is not None:
                other_starts.append(self.b_space_initial_design)
            if self.use_additional_initial and self.additional_initial_designs is not None:
                other_starts.extend(self.additional_initial_designs)
            # The generic bound center is the last fallback after every specific start.
            if b_space_center is not None:
                other_starts.append(b_space_center)
            for start in other_starts:
                self._validate_b_design(np.asarray(start, dtype=float), b_lower, b_upper)
            # Keep the first of equal starts, unless noisy repeats keep every start.
            # Starts are finite here, so equal value keys mean np.array_equal. Python floats
            # also compare -0.0 and 0.0 as equal. A set of keys replaces the pairwise test.
            unique_starts: list[FloatArray] = []
            seen_starts: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
            for start in [*witness_starts, *other_starts]:
                start = np.asarray(start, dtype=float)
                if not self.noisy_repeats:
                    key = (start.shape, tuple(start.ravel().tolist()))
                    if key in seen_starts:
                        continue
                    seen_starts.add(key)
                unique_starts.append(start.copy())
            if not unique_starts:
                raise ValueError("no B-space initial design is available")

            initial_candidates: list[CompensationOptimizationStep] = []
            fulfilling: CompensationOptimizationStep | None = None
            evaluation_cache: dict[tuple[float, ...], DesignEvaluation] = {}

            def evaluate_current(
                b_design: FloatArray,
                *,
                a_design: FloatArray = a_current,
                row_index: int = int(original_index),
                owned_cache: dict[tuple[float, ...], DesignEvaluation] = evaluation_cache,
            ) -> DesignEvaluation:
                """Evaluate one B-space design at the current A-space design, with row counting.

                Each base-evaluator call adds one row to the count of the current input row. An
                identical B-space design reuses its stored evaluation unless ``noisy_repeats``. The
                keyword defaults bind the values of the current A-space design. A design that is not
                one finite vector inside the B-space bounds raises ``ValueError``.
                """
                point = np.asarray(b_design, dtype=float)
                if point.shape != (self._b_indices.size,):
                    raise ValueError("compensation evaluation requires one B-space vector")
                self._validate_b_design(point, b_lower, b_upper)
                key = tuple(float(value) for value in point)
                if not self.noisy_repeats and key in owned_cache:
                    return owned_cache[key]
                result = self._evaluate_pairs(a_design, point[None, :])
                evaluation_counts[row_index] += 1
                if not self.noisy_repeats:
                    owned_cache[key] = result
                return result

            start_results: list[DesignEvaluation] | None = None
            if (
                self.start_batch_row_metadata is not None
                and not self.do_not_optimize_if_initial_is_valid
            ):
                # Every start is evaluated: evaluate them in one base-evaluator batch and
                # give each start its own row and its row metadata.
                if any(start.shape != (self._b_indices.size,) for start in unique_starts):
                    raise ValueError("compensation evaluation requires one B-space vector")
                batch = self._evaluate_pairs(a_current, np.vstack(unique_starts))
                evaluation_counts[original_index] += len(unique_starts)
                start_results = []
                for row, start in enumerate(unique_starts):
                    row_result = DesignEvaluation(
                        batch.performance_deficit[row : row + 1],
                        batch.physical_feasibility_deficit[row : row + 1],
                        self.start_batch_row_metadata(batch.metadata, row),
                    )
                    if not self.noisy_repeats:
                        evaluation_cache[tuple(float(value) for value in start)] = row_result
                    start_results.append(row_result)
            for start_index, start in enumerate(unique_starts):
                result = (
                    evaluate_current(start) if start_results is None else start_results[start_index]
                )
                candidate = CompensationOptimizationStep(
                    start.copy(), result, self.scoring.score(result)
                )
                initial_candidates.append(candidate)
                if (
                    self._satisfying(result)
                    and self._feasible(result)
                    and self.do_not_optimize_if_initial_is_valid
                ):
                    fulfilling = candidate
                    break
            valid_start = fulfilling is not None

            optimizer_outputs: list[object | None] = []
            optimization_base_records: list[CompensationBaseEvaluationRecord] = []
            optimized_candidates: list[CompensationOptimizationStep] = []
            if fulfilling is None:
                ranked_initial = sorted(
                    initial_candidates,
                    key=lambda item: (
                        not (self._satisfying(item.evaluation) and self._feasible(item.evaluation)),
                        not self._feasible(item.evaluation),
                        item.score,
                    ),
                )
                maximum = (
                    len(ranked_initial)
                    if self.maximum_optimizations is None
                    else min(self.maximum_optimizations, len(ranked_initial))
                )
                for initial_candidate in ranked_initial[:maximum]:
                    optimized = self.optimizer(
                        evaluate_current,
                        initial_candidate.design,
                        self.b_space_lower_bound,
                        self.b_space_upper_bound,
                        scoring=self.scoring,
                        noisy_repeats=self.noisy_repeats,
                        **self.optimizer_options,
                    )
                    if optimized.design.shape != (self._b_indices.size,):
                        raise ValueError(
                            "compensation optimizer returned a B-space design with wrong shape"
                        )
                    if (
                        np.any(~np.isfinite(optimized.design))
                        or np.any(optimized.design < b_lower)
                        or np.any(optimized.design > b_upper)
                    ):
                        raise ValueError(
                            "compensation optimizer design must lie within B-space bounds"
                        )
                    # Qualify the returned design with owned base-evaluator evidence. A
                    # repeatable design that the optimizer evaluated through evaluate_current
                    # reuses its stored evaluation; any other design is evaluated now.
                    normalized = evaluate_current(optimized.design)
                    optimized = CompensationOptimizationStep(
                        optimized.design,
                        normalized,
                        self.scoring.score(normalized),
                        optimized.optimizer_output,
                    )
                    optimized_candidates.append(optimized)
                    if self.save_optimization_method_output:
                        optimizer_outputs.append(optimized.optimizer_output)
                    if self.save_base_evaluation_records_optimization:
                        optimization_base_records.append(
                            CompensationBaseEvaluationRecord(
                                self._full_design(a_current, optimized.design),
                                optimized.evaluation.performance_deficit,
                                optimized.evaluation.physical_feasibility_deficit,
                                optimized.evaluation.metadata,
                            )
                        )
                    if self._satisfying(optimized.evaluation) and self._feasible(
                        optimized.evaluation
                    ):
                        fulfilling = optimized
                        break
            pool = initial_candidates + optimized_candidates
            best = min(
                pool,
                key=lambda item: (
                    not (self._satisfying(item.evaluation) and self._feasible(item.evaluation)),
                    not self._feasible(item.evaluation),
                    item.score,
                ),
            )
            performance_rows[original_index] = best.evaluation.performance_deficit[0].copy()
            physical_rows[original_index] = best.evaluation.physical_feasibility_deficit[0].copy()
            if any(best is candidate for candidate in optimized_candidates):
                final_sources[original_index] = "verified"
            sample_results[original_index] = CompensationSampleResult(
                best.design.copy() if self.save_b_space_optimal else None,
                best.score if self.save_performance_score_optimal else None,
                len(initial_candidates) if self.save_number_initial_evaluations else None,
                tuple(optimizer_outputs) if self.save_optimization_method_output else None,
                tuple(optimization_base_records)
                if self.save_base_evaluation_records_optimization
                else None,
                best.evaluation.metadata if self.save_base_evaluation_metadata_optimal else None,
            )
            successful = self._satisfying(best.evaluation) and self._feasible(best.evaluation)
            available_starts[original_index] = len(unique_starts)
            attempted_starts[original_index] = len(initial_candidates)
            attempted_refinements[original_index] = len(optimized_candidates)
            if valid_start:
                terminations[original_index] = "valid_start"
            elif successful:
                terminations[original_index] = "valid_refinement"
            elif len(optimized_candidates) < len(unique_starts):
                terminations[original_index] = "refinement_limit"
            else:
                terminations[original_index] = "starts_exhausted"
            if successful or self.include_invalid_in_closest:
                # The new witness stays available to the later A rows of this call.
                store.append(self._full_design(a_current, best.design))

        if self.append_new_closest:
            persisted = store.designs
            if not self.noisy_repeats and persisted.shape[0]:
                # Repeatable mode persists each full design once and keeps its first row.
                _, first_rows = np.unique(persisted, axis=0, return_index=True)
                persisted = persisted[np.sort(first_rows)]
            # Apply the persistent cap once, after the call: keep the most recent rows.
            if self.maximum_cached_designs is not None:
                kept = persisted.shape[0] - self.maximum_cached_designs
                persisted = persisted[max(kept, 0) :]
            self.precomputed_optimal_sample = persisted.copy() if persisted.shape[0] else None
        performance = np.vstack([row for row in performance_rows if row is not None])
        physical = np.vstack([row for row in physical_rows if row is not None])
        widths = (performance.shape[1], physical.shape[1])
        if self.requirement_widths is not None and widths != self.requirement_widths:
            raise ValueError("base evaluator deficits differ from requirement_widths")
        self._observed_requirement_widths = widths
        retained_results = tuple(item for item in sample_results if item is not None)
        return DesignEvaluation(
            performance,
            physical,
            CompensationEvaluationMetadata(
                a_space_path_order=(path_order.copy() if self.save_a_space_path_order else None),
                a_space_path_distance=(
                    path_distance.copy() if self.save_a_space_path_distance else None
                ),
                b_space_optimal=(
                    np.vstack([cast(FloatArray, item.b_space_optimal) for item in retained_results])
                    if self.save_b_space_optimal
                    else None
                ),
                performance_score_optimal=(
                    np.asarray(
                        [item.performance_score_optimal for item in retained_results],
                        dtype=float,
                    )
                    if self.save_performance_score_optimal
                    else None
                ),
                optimization_method_output=(
                    tuple(
                        cast(tuple[object | None, ...], item.optimizer_outputs)
                        for item in retained_results
                    )
                    if self.save_optimization_method_output
                    else None
                ),
                base_evaluation_records_optimization=(
                    tuple(
                        cast(
                            tuple[CompensationBaseEvaluationRecord, ...],
                            item.base_evaluation_records_optimization,
                        )
                        for item in retained_results
                    )
                    if self.save_base_evaluation_records_optimization
                    else None
                ),
                base_evaluation_metadata_optimal=(
                    tuple(item.base_evaluation_metadata_optimal for item in retained_results)
                    if self.save_base_evaluation_metadata_optimal
                    else None
                ),
                number_initial_evaluations=(
                    np.asarray(
                        [item.number_initial_evaluations for item in retained_results],
                        dtype=int,
                    )
                    if self.save_number_initial_evaluations
                    else None
                ),
                number_of_evaluations=evaluation_counts,
                final_evaluation_source=tuple(final_sources),
                termination=tuple(terminations),
                attempted_starts=attempted_starts,
                attempted_refinements=attempted_refinements,
                skipped_starts=available_starts - attempted_starts,
                skipped_refinements=available_starts - attempted_refinements,
            ),
        )
