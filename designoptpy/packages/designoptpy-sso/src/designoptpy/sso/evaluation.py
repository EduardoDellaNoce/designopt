# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Normalize evaluation results, score deficits, and adapt model interfaces.

Solution space optimization (SSO) consumes :class:`~designoptpy.core.DesignEvaluation` objects.
Performance and physical feasibility deficit matrices have one sample per row.
:func:`evaluate` converts evaluator outputs with :func:`designoptpy.core.coerce_evaluation`.
This module also provides mapping, surrogate, multi-fidelity, and compensation adapters.
A deficit at or below zero satisfies its requirement. A positive deficit indicates a violation.
An empty matrix with shape ``(n_samples, 0)`` confirms that no requirements of that type exist.
``None`` indicates optional metadata or data that was not retained.
An adapter translates one model interface into the evaluator interface.
A surrogate is a fitted approximation to an expensive model.
Multi-fidelity evaluation combines approximate and detailed models to reduce detailed model work.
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
    """Evaluate finite design rows through an evaluator object or callable.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Object with ``evaluate(samples)`` or callable accepting the same sample matrix.
    samples : FloatArray, shape (n_samples, n_variables)
        Finite design coordinates, with one design per row.

    Returns
    -------
    DesignEvaluation
        Performance and physical feasibility deficits with exactly ``n_samples`` rows.
        Optional evaluator metadata remains attached to the result.

    Raises
    ------
    TypeError
        The result has none of the forms accepted by ``coerce_evaluation``.
    ValueError
        The samples or returned deficits violate the row and numerical rules.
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
    """Derive aligned labels and scores from requirement deficits.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Performance and physical feasibility deficit matrices.
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule combining good performance and physical feasibility into acceptable and useful
        masks.
    performance_scoring : DeficitScoringPolicy, optional
        Performance-deficit weights, scoring functions, and configured function options of
        the score. Omission selects the default policy. Custom rank signs do not change
        Boolean satisfaction.

    Returns
    -------
    DesignLabels
        One-dimensional arrays aligned with evaluation rows. The score ranks performance
        only.

    Raises
    ------
    TypeError
        If ``performance_scoring`` is neither a ``DeficitScoringPolicy`` nor ``None``.

    Notes
    -----
    A row is physically feasible when every physical feasibility deficit is at or below
    zero (:func:`designoptpy.core.deficit_labels`). The labels need no physical score, so
    no physical weight or scorer takes part.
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
    """Normalization and weighting controls passed to ``measure_to_deficit``.

    Scalars broadcast across response columns. Array values must match the mapping's response width.
    An explicit positive normalization factor takes precedence. NaN requests automatic scaling
    from the requirement limits only.

    Attributes
    ----------
    normalization_factor : object
        Positive scalar or one divisor per response column. NaN entries select automatic factors.
    weight : object
        Positive scalar or per-response weight applied after normalization. See the sign-dependent
        rule below.
    weight_lower_limit : object | None
        Lower-limit weight, with the same sign-dependent rule as ``weight``.
        A scalar broadcasts; ``None`` uses ``weight``.
    weight_upper_limit : object | None
        Upper-limit weight, with the same sign-dependent rule as ``weight``.
        A scalar broadcasts; ``None`` uses ``weight``.

    Notes
    -----
    Automatic scaling uses the first positive finite candidate: limit span, absolute upper limit,
    then absolute lower limit. If every candidate fails, the factor is one. These factors
    depend on the requirement definition only, so a design gets the same deficit in every batch.

    This record has no observed-normalization switch. Observed fallbacks, the response range or
    absolute mean of the current batch, would make an evaluator deficit depend on the other rows
    of that batch. The same design would then get different deficits, labels, and rankings when
    the batch membership or a chunk size changes. A one-row batch would keep only the sign of each
    margin. An unknown ``normalize_with_measure`` keyword raises ``TypeError``. When limits do not
    define a useful scale, supply explicit ``normalization_factor`` values instead, for example
    factors computed once by :func:`designoptpy.core.measure_normalization_factor` on a reference
    batch. The standalone :func:`designoptpy.core.measure_to_deficit` keeps observed normalization
    for fixed data sets.

    Positive scales preserve satisfaction signs and make different response quantities comparable.
    For each directional normalized deficit ``d``, a weight ``w`` gives ``d / w`` when ``d <= 0``
    and ``w * d`` when ``d > 0``. The larger weighted lower/upper deficit defines the response
    deficit.
    Weights preserve satisfaction signs while changing margins, violation penalties, and score
    rankings.
    """

    normalization_factor: ArrayLike = np.nan
    weight: ArrayLike = 1.0
    weight_lower_limit: ArrayLike | None = None
    weight_upper_limit: ArrayLike | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MappingEvaluationMetadata(ImmutableArrayRecord):
    """Measures, normalization factors, and mapping-specific metadata.

    Response matrices have one sample per row. Normalization factors have one value per response
    column.
    A missing requirement family has a zero-column response matrix and a zero-length factor vector.
    Mapping metadata may be ``None``.

    Attributes
    ----------
    performance_measure : FloatArray
        Performance response matrix with shape ``(n_samples, n_performance)``.
    physical_feasibility_measure : FloatArray
        Physical response matrix with shape ``(n_samples, n_physical)``.
    response_metadata : object | None
        Response metadata returned by the configured bottom-up mapping.
    performance_normalization_factor : FloatArray
        Factors used in this evaluation, with shape ``(n_performance,)``.
    physical_feasibility_normalization_factor : FloatArray
        Factors used in this evaluation, with shape ``(n_physical,)``.
    """

    performance_measure: FloatArray
    physical_feasibility_measure: FloatArray
    response_metadata: object | None = field(metadata={"immutable": "opaque"})
    performance_normalization_factor: FloatArray
    physical_feasibility_normalization_factor: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class MappingEvaluator(ImmutableArrayRecord):
    """Evaluate a bottom-up mapping against performance and physical limits.

    A mapping object's ``response`` method and an ordinary function or callable object return
    the forms that :func:`designoptpy.core.coerce_mapping_result` accepts. These forms are a
    ``MappingResult``, a ``(performance[, physical[, metadata]])`` tuple, or a performance
    array. Wrap a function in :class:`CallableMapping` explicitly when it needs parameters, a
    separate feasibility function, or a default feasibility measure.
    A bottom-up mapping converts design coordinates into model quantities.
    The evaluator compares these raw quantities with limits to obtain signed requirement deficits.
    The evaluator preserves signed-infinity response signals. A raw positive-infinity measure
    rejects its affected requirement group even when both limits are inactive. Other rows
    remain usable.
    Negative infinity is neutral for an upper-only requirement. NaN is malformed model data.

    Translating mapping outputs into the standard evaluation interface makes this object an adapter.

    Parameters
    ----------
    mapping : BottomUpMapping or callable
        Mapping from designs to performance and optional physical measures.
    performance_lower, performance_upper : scalar or array-like
        Inclusive performance limits, broadcast by measure column.
    physical_lower, physical_upper : scalar or array-like
        Inclusive physical feasibility limits.
    performance_deficit_options, physical_deficit_options : MeasureDeficitOptions
        Independent normalization and weighting policies.

    Raises
    ------
    ValueError
        At construction, before any mapping work, when the limits, normalization factors, or
        weights of a response group are invalid. Examples are a lower limit of ``+inf``, an
        upper limit of ``-inf``, reversed finite limits, a zero normalization factor, a
        nonpositive weight, or vector settings of different lengths. The mapping is never
        called then.

    Notes
    -----
    The evaluator is frozen. A changed configuration is a new evaluator, for example from
    :func:`dataclasses.replace`, and its construction checks the settings again. Each response
    group keeps its checked settings as a :class:`designoptpy.core.DeficitConversionPolicy`, so
    an evaluation checks only the returned measures. The automatic normalization factors
    depend on the limits only, so they are computed once too.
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
        """Check and prepare the conversion settings of both response groups, then freeze.

        No call-time inputs.

        A configuration error must fail before model work: a mapping batch can be an expensive
        simulation. The method builds one checked conversion per response group (see
        :func:`_deficit_conversion`). The core conversion checks the settings, so the
        validation rules stay in one place. :meth:`evaluate` still checks the measure width
        that the mapping returns.

        Raises
        ------
        ValueError
            A limit, normalization factor, or weight of a response group is invalid.
        """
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
        """Declare mapped evaluator requirements separately from runtime evidence.

        No call-time inputs.

        Returns
        -------
        tuple[Mapping[str, object], bool]
            Mapping, limits, conversion options, and exact-base declaration completeness.
            Subclasses must declare their additional inputs explicitly.

        Notes
        -----
        Nested mapping declarations identify inputs. Unknown callback state remains
        unverifiable even when the evaluator's own declaration is complete.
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
        """Copy base requirements while preserving custom evaluator subclasses.

        No call-time inputs.

        Returns
        -------
        MappingEvaluator
            Independent configured base evaluator or original unhandled subclass.

        Notes
        -----
        The method clones declared nested mappings and keeps unknown collaborators borrowed.
        Reconstructing a custom subclass as this base class would discard its evaluation
        override, so subclasses must provide their own clone to become independent.
        """
        if type(self) is not MappingEvaluator:
            return self
        return replace(self, mapping=clone_configuration(self.mapping))

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Evaluate designs and convert mapping measures to deficits.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_variables)
            Design matrix with one sample per row.

        Returns
        -------
        DesignEvaluation
            Deficits plus :class:`MappingEvaluationMetadata` metadata.

        Raises
        ------
        TypeError
            If a ``response`` method returns a type that
            :func:`designoptpy.core.coerce_mapping_result` does not accept.
        ValueError
            If ``samples`` is not two-dimensional or a mapping measure has a
            different number of rows.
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
        """Call the mapping object, or adapt a plain function through ``CallableMapping``.

        The method converts a ``response`` result with
        :func:`designoptpy.core.coerce_mapping_result`, the same conversion that
        :class:`~designoptpy.core.CallableMapping` applies to a function result. Both mapping
        forms therefore accept the same result forms.

        Parameters
        ----------
        samples : FloatArray, shape (n_samples, n_variables)
            Validated finite designs, one sample per row.

        Returns
        -------
        MappingResult
            Performance and physical measures with ``n_samples`` rows, and the mapping
            metadata.
        """
        if hasattr(self.mapping, "response"):
            return coerce_mapping_result(self.mapping.response(samples), samples.shape[0])
        return CallableMapping(self.mapping).response(samples)


def _deficit_conversion(
    lower: ArrayLike, upper: ArrayLike, options: MeasureDeficitOptions
) -> DeficitConversionPolicy:
    """Check the conversion settings of one response group and return its conversion.

    A mapping returns ``+inf`` to reject a design, so ``reject_positive_infinity=True`` gives
    every ``+inf`` measure a ``+inf`` deficit, also in columns without an active upper limit.
    Automatic factors come from the limits only (``normalize_with_measure=False``), so the
    deficit of a design does not depend on the other rows of the batch.

    Parameters
    ----------
    lower, upper : object
        Scalar or per-measure limits of the group.
    options : MeasureDeficitOptions
        Normalization factor and weights of the group.

    Returns
    -------
    DeficitConversionPolicy
        Checked conversion whose :meth:`~designoptpy.core.DeficitConversionPolicy.convert`
        returns the deficits and the factors used for each measure column.

    Raises
    ------
    ValueError
        A setting is invalid, or two vector settings have different lengths. The width that
        the mapping actually returns is checked at evaluation.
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
    """Mapping metadata and the prediction-range evidence of a fast-forward evaluation.

    With a trusted range, an out-of-range row is not predicted. It has ``+inf`` in every
    measure and deficit column of its response group, so it has no predicted margin.
    Performance and physical feasibility form separate groups, each supplied by its own model.

    Attributes
    ----------
    performance_prediction_range_valid, physical_prediction_range_valid : BoolArray or None
        One entry per row: true inside the trusted range, where the model predicted the row.
        It is the negated skipped-prediction mask of
        :class:`designoptpy.core.SurrogateMappingMetadata`.
        ``None`` means that the group has no model or no trusted range, so no range was checked.
    """

    performance_prediction_range_valid: BoolArray | None
    physical_prediction_range_valid: BoolArray | None


@dataclass(frozen=True, slots=True, eq=False)
class FastForwardEvaluator(ImmutableArrayRecord):
    """Evaluate independent surrogate models with fast-forward semantics.

    Unlike :class:`MappingEvaluator`, this adapter accepts default *deficits*
    when a model is absent. It can also restrict each model to a trusted design range.
    A surrogate is a fitted approximation used to predict model quantities.
    The evaluator composes :class:`designoptpy.core.SurrogateMapping` with
    :class:`MappingEvaluator`.

    With a trusted range, the mapping screens each design before prediction. A design outside
    the range never reaches the model, so a model that refuses or overflows outside its range
    cannot stop the evaluation of the other rows. The row gets ``+inf`` in every measure
    column, and the mapping evaluator turns it into ``+inf`` in every deficit column of that
    response group. ``+inf`` is the evaluator rejection signal: the row has no usable estimate,
    so labels treat it as model rejected, and :class:`MultiFidelityEvaluator` sends it to high
    fidelity. The rejection records the screening policy; it does not prove that a prediction
    would be inaccurate. A skipped row has no predicted deficit.

    Performance and physical models have separate ranges. A common range is the bounding box
    of the training designs that satisfy the requirements; the
    :class:`designoptpy.core.SurrogateMapping` documentation gives that recipe. The box screens
    prediction range; it does not certify accuracy. An axis-aligned box can contain interiors
    unsupported by training evidence and exclude useful extrapolation.

    Attributes
    ----------
    performance_model : Predictor | Callable[[FloatArray], object] | None
        Optional fitted performance predictor; ``None`` selects configured defaults.
    performance_lower : float | FloatArray
        Scalar lower limit or one limit per predicted performance quantity.
    performance_upper : float | FloatArray
        Scalar upper limit or one limit per predicted performance quantity.
    physical_model : Predictor | Callable[[FloatArray], object] | None
        Optional fitted physical feasibility predictor.
    physical_lower : float | FloatArray
        Scalar lower limit or one limit per predicted physical quantity.
    physical_upper : float | FloatArray
        Scalar upper limit or one limit per predicted physical quantity.
    performance_deficit_options : MeasureDeficitOptions
        Normalization and weighting policy for performance measures.
    physical_deficit_options : MeasureDeficitOptions
        Normalization and weighting policy for physical measures.
    performance_default_deficit : object | None
        Deficit row repeated when no performance model is supplied.
    physical_default_deficit : object | None
        Deficit row repeated when no physical model is supplied.
    performance_trusted_range : FloatArray | None, default=None
        Design box ``[lower; upper]`` of shape ``(2, n_variables)`` where the performance
        model applies. Infinite bounds are allowed; NaN is not. A lower bound above its upper
        bound, such as ``[inf; -inf]``, gives a box that rejects every design. ``None``
        predicts every design. The range requires ``performance_model``: a default deficit has
        no prediction to restrict, so a range without the model raises ``ValueError``.
    physical_trusted_range : FloatArray | None, default=None
        Independent design box for the physical feasibility model, with the same rules. It
        requires ``physical_model``.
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
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method checks the trusted ranges, then requires the model of each supplied range,
        then builds the base :class:`MappingEvaluator` of the surrogate mapping once. Its
        construction checks the limits and deficit options of both response groups, so an
        invalid setting fails here, before any prediction. The record is frozen, so every
        evaluation uses the same base evaluator.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            A trusted range is not a ``(2, n_variables)`` box without NaN, a trusted range has
            no model of its group (``"performance_trusted_range requires a performance model"``
            or ``"physical_trusted_range requires a physical model"``), or a limit,
            normalization factor, or weight of a response group is invalid.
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
        """Predict and convert a design array with one sample per row to deficits.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_variables)
            Designs to predict.

        Returns
        -------
        DesignEvaluation
            Surrogate deficits with one column per predicted quantity. With a trusted range,
            each row outside the range has ``+inf`` in every column of that group.
            Configured defaults replace absent models; absent defaults produce zero-column
            deficit matrices. The metadata is a :class:`FastForwardEvaluationMetadata`.

        Raises
        ------
        ValueError
            If the design shape or default deficits are invalid, a prediction is invalid, or a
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
    """Repeat one configured deficit row for every requested sample.

    A fast-forward evaluator uses this row when the response group has no model. NaN and
    ``+inf`` are rejected: a configured default is a known deficit, not a model rejection.

    Parameters
    ----------
    value : array_like or None
        Default deficits, one per quantity. ``None`` or an empty array means the group has
        no quantities.
    n_sample : int
        Nonnegative number of sample rows.
    name : str
        Option name used in the error message.

    Returns
    -------
    FloatArray, shape (n_sample, n_quantities)
        The default row repeated once per sample, or an ``(n_sample, 0)`` matrix.

    Raises
    ------
    ValueError
        If the row contains NaN or positive infinity.
    """
    if value is None or np.asarray(value).size == 0:
        return np.empty((n_sample, 0), dtype=float)
    row = np.asarray(value, dtype=float).reshape(1, -1)
    if np.any(np.isnan(row)) or np.any(row == np.inf):
        raise ValueError(f"{name} must not contain NaN or positive infinity")
    return np.repeat(row, n_sample, axis=0)


@dataclass(frozen=True, slots=True, eq=False)
class MultiFidelityEvaluationMetadata(ImmutableArrayRecord):
    """Selection mask, retained low- and high-fidelity metadata, for one evaluation call.

    Attributes
    ----------
    is_uncertain : BoolArray
        One entry per sample row: true for rows that high fidelity evaluated. It combines the
        decision mask with the rows that have a ``+inf`` low-fidelity deficit.
    low_fidelity_evaluation_metadata : object | None
        Evaluation metadata returned by the low-fidelity evaluator for every row.
    high_fidelity_evaluation_metadata : object | None
        Evaluation metadata returned for high-fidelity rows. ``None`` when no row was selected.
    """

    is_uncertain: BoolArray
    low_fidelity_evaluation_metadata: object | None
    high_fidelity_evaluation_metadata: object | None


@dataclass(frozen=True, slots=True)
class MultiFidelityEvaluator:
    """Use high fidelity only for samples selected by a low-fidelity result.

    The evaluator always calls ``decision(samples, low_evaluation)`` with the evaluated
    design sample and the complete low-fidelity evaluation. The decision must return a
    Boolean mask of shape ``(n_samples,)``. The sample matrix precedes the low-fidelity
    evaluation in the call. A decision may therefore depend on the designs themselves and
    not only on their deficits. A decision that uses only the evaluation still accepts the
    sample as its first argument, as :func:`score_threshold_decision` does. Bind decision
    options with ``functools.partial``. High-fidelity rows replace the corresponding
    low-fidelity rows without changing input order.
    Low fidelity uses an approximate model; high fidelity uses a more detailed model.
    The selection mask contains true for rows that require high-fidelity replacement.
    A callable object provides a __call__ method so it accepts inputs like a function.

    Every row with a ``+inf`` low-fidelity deficit, in either response group, also goes to
    high fidelity, whatever the decision returns. ``+inf`` is the rejection signal of an
    evaluator: the row has no usable low-fidelity estimate, for example outside the trusted
    range of a :class:`FastForwardEvaluator`. Such a row gives no evidence about the system,
    so the high-fidelity model decides it. This rule can add high-fidelity model rows beyond
    the rows that the decision selects.

    Attributes
    ----------
    low_fidelity : DesignEvaluator
        Evaluator applied to every input row.
    high_fidelity : DesignEvaluator
        Evaluator applied only to the selected rows. It must return the same number of
        columns as ``low_fidelity`` in each response group.
    decision : Callable[[FloatArray, DesignEvaluation], BoolArray]
        Function or callable object called as ``decision(samples, low_evaluation)``. It returns
        the high-fidelity selection mask aligned with input rows. An empty batch does not call it.
    """

    low_fidelity: DesignEvaluator
    high_fidelity: DesignEvaluator
    decision: Callable[[FloatArray, DesignEvaluation], BoolArray]

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Evaluate all rows cheaply and selected uncertain rows accurately.

        Parameters
        ----------
        samples : FloatArray
            Finite design matrix with one sample per row.

        Returns
        -------
        DesignEvaluation
            Combined low- and high-fidelity deficits aligned with ``samples``. The metadata is
            a :class:`MultiFidelityEvaluationMetadata` with the high-fidelity selection mask.

        Raises
        ------
        TypeError
            If the decision does not return a Boolean mask.
        ValueError
            If the mask has the wrong shape, or the two evaluators return different numbers of
            columns in a response group.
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
    """Mark rows whose weighted aggregate scores lie in uncertainty bands.

    A scalar threshold denotes the symmetric interval ``[-value, value]``.
    Explicit lower or upper bounds override the corresponding side of that
    interval.
    An unavailable threshold alone disables its group. With explicit
    ``NoErrorsObserved`` calibration status, the default conservative policy
    selects every row. An empirical policy requires a separately chosen explicit
    interval. ``InsufficientEvidence`` always selects every row. Neither status
    proves prediction accuracy for untested designs.

    Parameters
    ----------
    samples : FloatArray
        Design rows aligned with ``evaluation``. This rule uses only the scores, so it
        ignores the sample values. The argument gives the function the decision signature
        of :class:`MultiFidelityEvaluator`.
    evaluation : DesignEvaluation
        Deficit matrices whose rows are classified.
    performance_threshold, physical_threshold : float or (float, float), optional
        Symmetric half-width or explicit inclusive lower/upper score band.
    performance_lower_threshold, performance_upper_threshold : float, optional
        Per-side performance overrides; infinities are allowed, NaN is not.
    physical_lower_threshold, physical_upper_threshold : float, optional
        Per-side physical-score overrides.
    performance_deficit_weight, physical_deficit_weight : array-like, optional
        Positive finite scalar or per-column weights.
    performance_scoring, physical_scoring : DeficitScoringPolicy, optional
        Separate performance and physical-deficit scoring functions and options. Cannot be
        combined with the standalone weight for the same deficit array. Threshold precedence
        stays unchanged.
    performance_calibration_status, physical_calibration_status : str or None
        Explicit evidence status from calibration. ``ObservedErrors`` requires
        its supplied score interval. ``None`` preserves ordinary threshold behavior.
    no_errors_observed_policy : {"conservative", "empirical"}, default="conservative"
        Selects all rows when calibration found no errors, or applies a separately
        supplied empirical interval. An unavailable interval never implies trust.

    Returns
    -------
    numpy.ndarray
        Boolean uncertainty mask of shape ``(n_samples,)``.  A row is selected
        if either enabled score lies inside its inclusive band.

    Raises
    ------
    TypeError
        If a scoring policy is neither a ``DeficitScoringPolicy`` nor ``None``.
    ValueError
        If thresholds are malformed, bounds are reversed, weights are invalid,
        or a threshold is enabled for a zero-column deficit family.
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
    """Resolve symmetric/pair thresholds and explicit bound overrides.

    A scalar ``t`` gives the band ``[-t, t]``; a pair gives ``[pair[0], pair[1]]``. An
    explicit side override then replaces that side.
    Without a threshold, the band starts as ``[-inf, inf]``.

    Parameters
    ----------
    threshold : float | tuple[float, float] | None
        Nonnegative half-width, ordered lower/upper pair, or ``None``.
    lower_override, upper_override : float | None
        Real side bounds without NaN; either infinity is allowed. ``None`` keeps the side
        from ``threshold``.
    name : str
        Response group name used in error messages.

    Returns
    -------
    tuple[float, float]
        Inclusive score band ``(lower, upper)`` with ``lower <= upper``.

    Raises
    ------
    ValueError
        If a threshold is NaN, a scalar is negative, the threshold has more than two values,
        or the resolved lower bound exceeds the upper bound.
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
    """Coerce a real scalar while allowing either signed infinity.

    Parameters
    ----------
    value : object
        Real scalar candidate.
    name : str
        Option name used in the error message.

    Returns
    -------
    float
        The value in ``[-inf, inf]``.

    Raises
    ------
    ValueError
        If ``value`` is not a scalar or is NaN.
    """
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 0 or np.isnan(array):
        raise ValueError(f"{name} must be a real scalar without NaN")
    return float(array)


def _validate_deficit_weight(weight: object, width: int, name: str) -> None:
    """Validate positive finite scalar or per-deficit weights.

    Parameters
    ----------
    weight : object
        One weight for every deficit column, or one weight per column.
    width : int
        Number of deficit columns.
    name : str
        Response group name used in the error message.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If a weight is not finite or not positive, or the count is neither one nor ``width``.
    """
    values = np.asarray(weight, dtype=np.float64).reshape(-1)
    if values.size not in {1, width} or np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(
            f"{name} deficit weights must be positive, finite, and scalar or match its columns"
        )


@dataclass(frozen=True, slots=True, eq=False)
class CompensationScoring(ImmutableArrayRecord):
    """One scoring policy for compensation objectives and candidate rankings.

    Good/bad configured functions follow the core scorer interface. Positive physical weights
    scale solver constraints. Satisfaction always uses the deficits themselves, independently
    of an arbitrary custom score sign.

    Attributes
    ----------
    performance_deficit_weight : scalar or array-like, default=1.0
        Positive finite weights for performance deficits. A scalar applies to every column.
    physical_feasibility_deficit_weight : scalar or array-like, default=1.0
        Positive finite weights that scale physical feasibility constraints in the solver.
    score_good, score_bad : callable, str or None, optional
        Scoring functions for rows that meet or violate performance requirements.
        The core ``DeficitScoringPolicy`` defines accepted functions and rule names:
        ``"geometric-mean"`` or ``"worst-case"`` for good rows, and ``"euclidean-norm"`` or
        ``"worst-case"`` for bad rows, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.
    score_good_options, score_bad_options : sequence, mapping or None, optional
        Positional or keyword arguments passed to the matching scoring function.

    Notes
    -----
    The typed policy also configures caller-supplied Python compensation optimizers.
    A model rejection returns positive infinity without calling a custom scoring function.
    Other custom scores must be finite, so a callback cannot create a rejection signal.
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
        """Return a candidate score, or positive infinity for rejection in either group.

        The score aggregates the performance deficits with the configured weights and
        good/bad functions. Physical weights do not enter the score; they scale the solver
        constraints.

        Parameters
        ----------
        evaluation : DesignEvaluation
            Evaluation of one candidate design (one row).

        Returns
        -------
        float
            Aggregate performance score of the row, or positive infinity when any deficit of
            either group is positive infinity (model rejection).

        Raises
        ------
        ValueError, TypeError
            If the performance weights or scorers are invalid, as
            :class:`designoptpy.core.DeficitScoringPolicy` reports them. The check runs at
            the first score, also for a rejected row.

        Notes
        -----
        The record is frozen, so its scoring policy cannot change. The first call builds
        and checks the policy and keeps it; later calls reuse it instead of building and
        checking a new policy for every scored design.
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
    """Result returned by a caller-supplied B-space optimizer.

    Attributes
    ----------
    design : FloatArray
        Candidate or optimized design vector.
    evaluation : DesignEvaluation
        Aligned performance and physical feasibility deficits. :class:`CompensationEvaluator`
        does not decide on these values: it evaluates ``design`` again through
        ``evaluate_b_space`` and stores a step with that owned evaluation.
    score : float
        Ranking score of ``design`` under the evaluator's :class:`CompensationScoring`.
        Positive infinity marks a model-rejected design.
    optimizer_output : object | None
        Optional solver-specific optimization result data.
    """

    design: FloatArray
    evaluation: DesignEvaluation
    score: float
    optimizer_output: object | None = None


class CompensationOptimizer(Protocol):
    """Required interface for bounded B-space optimizers used by compensation evaluation.

    A-space contains caller-fixed variables. B-space contains variables adjusted to compensate for
    each A design.

    An object qualifies by supplying the required call method. This is structural typing, expressed
    by Python Protocol.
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
        """Optimize bounded B-space variables for a fixed A-space design.

        The compensation evaluator always passes its ``scoring`` policy and ``noisy_repeats``
        setting, followed by ``optimizer_options``.

        Parameters
        ----------
        evaluate_b_space : callable
            Function that evaluates one B-space vector and returns a one-row evaluation.
        initial_design : FloatArray, shape (n_b,)
            Start vector inside the bounds.
        lower_bound, upper_bound : FloatArray, shape (n_b,)
            Finite componentwise bounds with ``lower_bound <= upper_bound``.
        scoring : CompensationScoring
            Scoring policy that ranks candidates.
        noisy_repeats : bool
            True when repeated evaluations of one point can differ, so results must not be
            reused.
        **options : object
            The evaluator's ``optimizer_options``.

        Returns
        -------
        CompensationOptimizationStep
            Returned design inside the bounds, its evaluation, and its score. The compensation
            evaluator uses only the design and ``optimizer_output``. It evaluates the design
            again through ``evaluate_b_space``, which reuses a stored repeatable evaluation, so
            its decisions never rest on deficits that the base evaluator did not produce.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class CompensationBaseEvaluationRecord(ImmutableArrayRecord):
    """Retain independently checked base-evaluator evidence for one refinement.

    Attributes
    ----------
    design : FloatArray, shape (n_variables,)
        Full design containing the fixed A-space and optimized B-space coordinates.
    performance_deficit, physical_feasibility_deficit : FloatArray
        Checked deficit matrices with one row. Nonpositive values satisfy requirements.
    evaluation_metadata : object or None
        Metadata returned by the base evaluator at this design.

    Notes
    -----
    The retained deficits come from the base evaluator. Solver-supplied deficits cannot
    replace this evidence. Only an executed refinement has a record, and its final design
    is checked before retention. A completed refinement does not certify a global minimum.
    """

    design: FloatArray
    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    evaluation_metadata: object | None = field(metadata={"immutable": "opaque"})


@dataclass(frozen=True, slots=True, eq=False)
class CompensationSampleResult(ImmutableArrayRecord):
    """Independently retained compensation data for one A-space row.

    A-space contains fixed inputs. B-space contains variables adjusted to compensate for those
    inputs.
    The ``optimal`` suffix identifies selected evidence; it does not certify a local or global
    minimum.
    The evaluator can stop when it finds satisfying, physically feasible compensation.

    Attributes
    ----------
    b_space_optimal : FloatArray | None
        Selected B-space vector with shape ``(n_b,)``, or ``None`` when not retained.
    performance_score_optimal : float | None
        Aggregate performance score at the selected B-space design.
    number_initial_evaluations : int | None
        Initial evaluation count, or ``None`` when it was not retained.
    optimizer_outputs : tuple[object | None, ...] | None
        Per-sample raw outputs returned by the compensation optimizers.
    base_evaluation_records_optimization : tuple[CompensationBaseEvaluationRecord, ...] | None
        Checked full designs, deficits, and evaluation metadata of executed refinements.
    base_evaluation_metadata_optimal : object | None
        Base-evaluator metadata at the selected compensated design.
    """

    b_space_optimal: FloatArray | None
    performance_score_optimal: float | None
    number_initial_evaluations: int | None
    optimizer_outputs: tuple[object | None, ...] | None
    base_evaluation_records_optimization: tuple[CompensationBaseEvaluationRecord, ...] | None
    base_evaluation_metadata_optimal: object | None


@dataclass(frozen=True, slots=True, eq=False)
class CompensationEvaluationMetadata(ImmutableArrayRecord):
    """Independently retained compensation evaluation metadata.

    A-space contains fixed inputs. B-space contains variables adjusted to compensate for those
    inputs.
    Fields with the ``optimal`` suffix retain the best examined candidate under the evaluator's
    ranking.
    Early satisfactory completion and local solver starts do not certify a local or global minimum.

    ``None`` means that a field was not requested.  Requested fields keep a
    correctly shaped empty array or tuple for an empty input batch. This separates
    disabled retention from retained empty data.

    Attributes
    ----------
    a_space_path_order : IntArray | None
        Zero-based order used to traverse A-space samples.
    a_space_path_distance : FloatArray | None
        Distance entering each A-space path point; the first is zero.
    b_space_optimal : FloatArray | None
        Selected B-space matrix with shape ``(n_samples, n_b)``, in original input order.
    performance_score_optimal : FloatArray | None
        Aggregate selected-candidate performance scores with shape ``(n_samples,)``.
    optimization_method_output : tuple[tuple[object | None, ...], ...] | None
        Nested optimizer outputs aligned with compensation samples.
    base_evaluation_records_optimization : nested tuple or None
        Checked full designs, deficits, and metadata, grouped by input sample and refinement.
    base_evaluation_metadata_optimal : tuple[object | None, ...] | None
        Base-evaluator metadata at selected compensated designs.
    number_initial_evaluations : IntArray | None
        Initial evaluation count, or ``None`` when it was not retained.
    number_of_evaluations : IntArray
        Actual base-evaluator rows per A-space row, always retained. A composite base evaluator
        receives one row per call. Its own metadata describes any internal evaluations.
        Reusing a cached evaluation does not increase this count.
    final_evaluation_source : tuple[str, ...]
        Selected evidence source per A-space row. ``"initial"`` marks an evaluated start.
        ``"verified"`` marks a solver result that the evaluator qualified with its own
        base-evaluator evidence. Every source is an actual base-evaluator result.
    termination : tuple[str, ...]
        Why the search of each A-space row ended. ``"valid_start"``: early termination accepted a
        valid start. ``"valid_refinement"``: a valid design remains after the refinement phase,
        which can be a start when early termination is disabled. ``"refinement_limit"``: no valid
        design, with fewer refinements than available starts. ``"starts_exhausted"``: no valid
        design after one refinement per available start. A bounded miss does not prove that
        compensation is impossible.
    attempted_starts, attempted_refinements : IntArray
        Starts evaluated and solver refinements executed per A-space row, always retained.
    skipped_starts, skipped_refinements : IntArray
        Available starts without an evaluation and without a refinement per A-space row, always
        retained. Available starts follow the enabled sources and the duplicate policy.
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
        """Return the retained data grouped by sample for Python callers.

        No call-time inputs.

        Returns
        -------
        tuple[CompensationSampleResult, ...]
            Per-sample compensation records reconstructed in original sample order.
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
    """Stop a capped B-space search before a call of ``evaluate_b_space`` beyond its allowance.

    :func:`scipy_compensation_optimizer` raises it inside its evaluation function and catches it
    around :func:`scipy.optimize.minimize`, so SciPy stops without the extra call.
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
    """Minimize performance deficit score over bounded B-space variables.

    A-space contains fixed inputs; B-space contains the variables optimized for each fixed input.
    Sequential Least Squares Programming (SLSQP) solves local quadratic approximations with
    linearized constraints.

    DesignOptRs uses a native algorithm in this role: sequential quadratic programming,
    ``SequentialCompensationOptimizer`` of ``designopt-sso``, the default of its
    ``CompensationEvaluator``.

    Parameters
    ----------
    evaluate_b_space : callable
        Evaluates one B-space vector and returns a single-row evaluation.
    initial_design : numpy.ndarray, shape (n_b,)
        Initial B-space design inside the bounds.
    lower_bound, upper_bound : numpy.ndarray, shape (n_b,)
        Finite componentwise bounds with ``lower_bound <= upper_bound``. Equal entries fix a
        coordinate.
    method : str, default="SLSQP"
        SciPy minimization method.  ``SLSQP`` supports the generated physical
        feasibility constraints.
    minimize_options : mapping, optional
        Options forwarded to :func:`scipy.optimize.minimize`.
    scoring : CompensationScoring, optional
        Scoped performance and physical scoring policy used throughout the solve.
    noisy_repeats : bool, default=False
        If True, the function does not reuse exact-point cache entries. This suits explicitly
        noisy model evaluation.
    maximum_evaluations : int or None, default=None
        Most calls of ``evaluate_b_space`` in this solve, including the evaluation of
        ``initial_design``, an integer of at least 1. With exact-point reuse, each distinct
        point costs one call; with ``noisy_repeats``, every query costs one call. ``None``
        sets no allowance and keeps the solve unchanged. When SciPy ends before the
        allowance is used up, the result is the same as without it. See the Notes for the
        result after an exhausted allowance.

    Returns
    -------
    CompensationOptimizationStep
        Returned solver candidate, its evaluation and score, and the raw SciPy result as
        ``optimizer_output``.
        The raw result retains termination evidence.
        A returned design alone does not certify feasibility or convergence.
        If every B coordinate is fixed, the function returns its evaluation without calling
        SciPy, and ``optimizer_output`` is ``None``.
        After an exhausted ``maximum_evaluations``, the function returns the incumbent (see
        the Notes) with its stored evaluation and score.

    Raises
    ------
    ValueError
        If ``maximum_evaluations`` is not ``None`` or an integer of at least 1 (a Boolean is
        not an integer). The check runs before any evaluation.

    Notes
    -----
    The evaluation allowance ``maximum_evaluations`` bounds the model work of one solve.
    Before a call of ``evaluate_b_space`` that would exceed it, the function stops SciPy and
    makes no further call, also with ``noisy_repeats``. It then returns the incumbent, the
    best design that the solve evaluated: among the evaluated designs that are not
    model-rejected and whose physical feasibility deficits are all at most zero, the one with
    the smallest score; else the not-rejected design with the smallest score; else the
    initial design. Equal scores keep the earlier design. ``optimizer_output`` then holds a
    :class:`scipy.optimize.OptimizeResult` with ``x`` (the incumbent), ``fun`` (its score),
    ``success=False``, ``status=-1``, ``message="maximum_evaluations reached"``, and ``nfev``
    (the calls made); the result record stores it, as any SciPy result, as a read-only
    mapping with these keys. After a normal SciPy end, the evaluation of the returned design also
    counts toward the allowance; when it would exceed the allowance, the incumbent rule
    applies instead. With every B coordinate fixed, the evaluation of ``lower_bound`` counts
    as well: when it would exceed the allowance, the function returns the initial design with
    its stored evaluation and score, and ``optimizer_output`` stays ``None``, because no SciPy
    run took place. An exhausted allowance stops this local search. It proves neither that
    no compensating B-space design exists for the fixed A-space design nor that the incumbent
    is optimal.

    Physical deficits are supplied to SciPy with the ``-deficit >= 0`` sign convention.
    Signed-infinity deficits use finite solver residuals. A separate unweighted inequality rejects
    known model failures.
    Unless ``noisy_repeats`` is True, a point with the identical byte representation of an
    earlier point of the same solve reuses its evaluation and score. This reuse (memoization)
    assumes a deterministic ``evaluate_b_space``; pass ``noisy_repeats=True`` for a model that
    can change between calls. The cache lives for one call, so it holds at most one evaluation
    per distinct point of that solve. Objective and constraint queries therefore share model
    work: SciPy forms the objective gradient and each constraint Jacobian in separate
    finite-difference loops over the same points.
    :class:`CompensationEvaluator` separately retains exact-point evidence across multiple B designs
    for each fixed A design.
    Its owned evidence is also bypassed for noisy repeats.

    A model-rejected candidate gives the finite objective placeholder 1.0, because SciPy
    needs finite objective values; the rejection inequality excludes that candidate.
    The final solver candidate does not certify a global optimum.
    Inspect the raw solver outcome and actual deficits together.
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
        """Evaluate one B-space point within the allowance and update the incumbents.

        Parameters
        ----------
        point : FloatArray
            B-space candidate vector in the same component order as ``initial_design``.

        Returns
        -------
        tuple[DesignEvaluation, float]
            New single-row evaluation and its aggregate performance-deficit score.

        Raises
        ------
        _EvaluationAllowanceError
            If the call would exceed ``maximum_evaluations``. No evaluation runs then.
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
        """Evaluate and cache a B-space point and its aggregate score.

        Parameters
        ----------
        value : FloatArray
            B-space candidate vector in the same component order as
            ``initial_design``.

        Returns
        -------
        tuple[DesignEvaluation, float]
            Cached or newly computed single-row evaluation and its aggregate
            performance-deficit score.

        Raises
        ------
        _EvaluationAllowanceError
            If a new evaluation would exceed ``maximum_evaluations``.
        """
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
        """Return the cached aggregate performance score for SciPy.

        Parameters
        ----------
        value : FloatArray
            B-space candidate vector supplied by SciPy, in the same component
            order as ``initial_design``.

        Returns
        -------
        float
            Aggregate performance-deficit score cached for the candidate, or the finite
            placeholder 1.0 for a model-rejected candidate.
        """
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
            """Return SciPy inequality values (feasible at or above zero) for physical deficits.

            Negative infinity (an inactive requirement) becomes the satisfied value +1 times
            its weight, positive infinity becomes -1 times its weight, and finite deficits
            are negated after weighting.

            Parameters
            ----------
            value : FloatArray, shape (n_b,)
                B-space candidate vector supplied by SciPy.

            Returns
            -------
            FloatArray, shape (n_physical,)
                Finite weighted values ``-residual``; each is nonnegative when its
                requirement is satisfied.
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
        """Reject known model failures with a permanent, unweighted SciPy inequality.

        Parameters
        ----------
        value : FloatArray, shape (n_b,)
            B-space candidate vector supplied by SciPy.

        Returns
        -------
        float
            -1.0 (violated) for a model-rejected candidate, otherwise 1.0 (satisfied).
        """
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
    """Choose a nearest-neighbour path with the smallest maximum segment.

    The greedy path repeatedly visits the nearest remaining point.
    Its quadratic work grows with the square of the number of points per tested start.
    For a named metric and at most 2,048 rows, the function computes the distance matrix once
    and every tested start reads its rows. A callable metric, or a larger batch, computes one
    distance row per path step.

    Parameters
    ----------
    samples : numpy.ndarray, shape (n_samples, n_dimensions)
        Points to order.
    number_initial_points : int or None, default=1
        Number of leading rows tried as path starts; ``None`` tries every row.
    normalize_dimensions : bool, default=True
        If True, the function scales each nonconstant dimension to unit range before
        distance calls.
    metric : str or callable, default="euclidean"
        Metric accepted by :func:`scipy.spatial.distance.cdist`.
    distance_options : mapping, optional
        Additional keyword arguments passed to ``cdist``. Missing V/VI for
        scaled metrics are estimated once from all path coordinates.
    maximum_initial_points : int, default=256
        Hard cap on starting rows tried by the quadratic-time greedy path.

    Returns
    -------
    order : numpy.ndarray, shape (n_samples,)
        Zero-based visit order.
    distance : numpy.ndarray, shape (n_samples,)
        Segment length entering each row; the first entry is zero.

    Raises
    ------
    ValueError
        For nonempty ``samples``, if ``maximum_initial_points`` is not a positive integer,
        or ``number_initial_points`` is neither a positive integer nor ``None``. Also if
        the number of start rows exceeds ``maximum_initial_points``, or
        :func:`designoptpy.core.regions.prepare_distance_metric` rejects the metric options,
        including singular or ill-conditioned pooled statistics.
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
        raise ValueError("a_space_order_starts must be a positive integer or None")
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
            current_distances[~remaining] = np.inf
            candidate = int(np.argmin(current_distances))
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
    """Hold the witnesses of one compensation call and select the nearest ones to an A design.

    A witness is a stored full design whose B coordinates can start the compensation search
    at a nearby A design. The store starts with the supplied rows and gains at most one
    witness per A row of the call. One buffer of that size therefore holds every witness,
    and an append is one row assignment. The store is private mutable working state of one
    :meth:`CompensationEvaluator.evaluate` call.

    Parameters
    ----------
    initial : FloatArray, shape (n_initial, n_variables)
        Finite full designs that seed the store, in store order.
    added_capacity : int
        Nonnegative maximum number of witnesses that the call can append.
    a_indices : IntArray, shape (n_a,)
        Zero-based full-design columns of A-space.
    normalization_box : Box or None
        Box whose unit coordinates measure the distance, or ``None`` for physical
        coordinates. A fixed box dimension, with equal bounds, maps to zero for every row.

    Notes
    -----
    Normalization maps each coordinate to the fraction of its box interval. A variable with
    large physical units then cannot dominate the distance, so "nearby" has the same meaning as
    in the A-space visit order. A fixed dimension has no interval to divide by. Every row,
    also a stored witness with another value there, gets the same coordinate, so the dimension
    adds no distance.

    The store maps a witness to its distance coordinates when a query first needs them and
    keeps the result. The unit-coordinate map works on each element by itself, so the kept
    values equal a recomputation over the whole store.
    """

    __slots__ = ("_coordinates", "_designs", "_measured", "a_indices", "count", "normalization_box")

    def __init__(
        self,
        initial: FloatArray,
        added_capacity: int,
        a_indices: IntArray,
        normalization_box: Box | None,
    ) -> None:
        """Copy the initial witnesses into a buffer with room for the appended witnesses.

        Parameters
        ----------
        initial : FloatArray, shape (n_initial, n_variables)
            Finite full designs that seed the store.
        added_capacity : int
            Nonnegative maximum number of later appends.
        a_indices : IntArray, shape (n_a,)
            Zero-based full-design columns of A-space.
        normalization_box : Box or None
            Box of the distance coordinates, or ``None`` for physical coordinates.

        Returns
        -------
        None
            No return value.
        """
        self.count = initial.shape[0]
        self.a_indices = a_indices
        self.normalization_box = normalization_box
        self._designs = np.empty((self.count + added_capacity, initial.shape[1]), dtype=float)
        self._designs[: self.count] = initial
        self._coordinates = np.empty((self._designs.shape[0], a_indices.size), dtype=float)
        self._measured = 0

    @property
    def designs(self) -> FloatArray:
        """Return the stored full designs, in store order.

        No call-time inputs.

        Returns
        -------
        FloatArray, shape (count, n_variables)
            View of the stored witnesses; the first rows are the initial witnesses.
        """
        return self._designs[: self.count]

    def append(self, design: FloatArray) -> None:
        """Store one more witness after the existing rows.

        Parameters
        ----------
        design : FloatArray, shape (n_variables,)
            Finite full design.

        Returns
        -------
        None
            No return value.
        """
        self._designs[self.count] = design
        self.count += 1

    def _distance_coordinates(self, points: FloatArray) -> FloatArray:
        """Map A-space points to the coordinates of the witness distance.

        Parameters
        ----------
        points : FloatArray, shape (n_points, n_a)
            Finite A-space coordinates.

        Returns
        -------
        FloatArray, shape (n_points, n_a)
            Unit coordinates of ``normalization_box``, with zero in each fixed dimension, or a
            copy of ``points`` without a box.

        Raises
        ------
        ValueError
            If :meth:`designoptpy.core.geometry.Box.unit_coordinates` rejects a coordinate.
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
        """Select the stored witnesses nearest to one A-space query, in increasing distance order.

        The method returns at most ``maximum_count`` witness rows. Equal distances keep the
        earlier witness row. A count of zero selects no rows and computes no distance. One
        stored witness is the only candidate, so it is selected without a distance.

        Parameters
        ----------
        query : FloatArray, shape (n_a,)
            Finite A-space design of the current row.
        maximum_count : int or None
            Nonnegative maximum number of selected witnesses; ``None`` selects every witness.
        metric : str or callable
            Metric accepted by :func:`scipy.spatial.distance.cdist`.
        distance_options : mapping
            Keyword arguments for ``cdist``. A missing V or VI is estimated from the witnesses.

        Returns
        -------
        IntArray, shape (n_selected,)
            Zero-based store rows in increasing distance order.

        Raises
        ------
        ValueError
            If :func:`designoptpy.core.regions.prepare_distance_metric` rejects the metric
            options, including singular or ill-conditioned statistics of two or more
            witnesses, or if :meth:`designoptpy.core.geometry.Box.unit_coordinates` rejects a
            coordinate.

        Notes
        -----
        The witnesses are the searched set, also called the reference set. So the
        ``"seuclidean"`` and ``"mahalanobis"`` metrics estimate their variance or covariance
        from the witnesses. The single query row has no spread and cannot define these
        statistics.

        A count below the store size needs only the nearest rows. A partial selection
        (``numpy.partition``) finds the distance of the last selected row. The rows at or
        below that distance, in store order, then get a stable sort. These rows hold the
        first rows of the full stable sort, so the result is the same. A NaN distance, which
        a callable metric can return, keeps the full stable sort, because the partial
        selection places NaN differently.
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
    """Select compensating B-space variables for each fixed A-space design.

    The class intentionally exposes its persistent precomputed sample because
    enabling ``append_new_closest`` makes evaluation stateful, mirroring the
    original compensation workflow while keeping those changes explicit.

    The Boolean ``a_space_mask`` partitions the full design vector: true
    entries are supplied by callers (A-space), false entries are optimized (B
    space). Bounds may cover full design space or B-space only. In the latter
    case A-space bounds are unavailable. Fixed B coordinates are permitted.
    Evaluation accepts A-space rows by default, or full-space rows when
    ``accept_full_space_sample`` is enabled, and always returns one deficit row
    per input row in original order.

    For each A design, the evaluator constructs B starts from the enabled sources in this
    order: nearby witnesses, the current sample, the given start, the additional starts, then
    the B-space center. Specific starts carry problem knowledge, so they come before the
    generic bound center, which is the last fallback.

    By default, initial evaluation stops at the first satisfying, physically feasible start and
    skips solving, so the start order can decide the returned design.
    Otherwise, the evaluator ranks evaluated starts by satisfaction of both requirement
    groups, physical feasibility, then lower performance score.

    The evaluator tries at most ``maximum_optimizations`` solver starts for this A row.
    It stops after the first solver result that meets performance and physical requirements.
    It selects the best examined initial or solver candidate using the same ranking.
    The returned deficits and ``optimal`` fields describe this selected evidence, not a certified
    local or global minimum.
    A returned violation means the search did not find satisfying compensation.
    It does not prove infeasibility.

    Nearby cached full designs supply B coordinates as initial guesses, called warm starts.
    A cached design that supplies a start is a witness. Witnesses are ranked by their A-space
    distance from the current A design. With ``a_space_normalize_dimensions``, the distance uses
    unit coordinates of one box per call, so a variable in large units cannot dominate it.
    The evaluator re-evaluates each reused B design at the current fixed A design before
    deciding whether it satisfies requirements.
    Nearby solutions can be useful when compensation varies smoothly with A, but proximity does not
    prove satisfaction.
    Fewer nearby starts or solver starts can save work while changing the selected design and its
    score.
    Disabling the initial shortcut still permits early stopping after a solver result meets both
    requirement groups.

    For each fixed A design, the evaluator stores model evaluations under their B-design input
    key. Reusing an evaluation for an identical B design is memoization. This owned evidence
    covers multiple points within that A row.
    The nearest-start store is a separate cache of candidate designs, not reusable evaluations at a
    changed A design. Witnesses found earlier in a call stay available to the later A rows of
    that call.
    Noisy repeats bypass evaluation memoization. Enabling ``append_new_closest`` persists the
    updated nearest-start store; ``maximum_cached_designs`` then caps the persisted rows.
    Every solver result is evaluated again through the base evaluator before it is ranked, so
    each returned deficit comes from an actual base-evaluator call.

    Attributes
    ----------
    base_evaluator : DesignEvaluator
        Full-design evaluator used for A/B compensation trials.
    a_space_mask : BoolArray
        Boolean full-design mask; true columns belong to caller-supplied A-space.
    design_space_lower : FloatArray
        Finite vector with shape ``(n_variables,)`` or ``(n_b,)``. The order is full-design
        order or increasing B-column order.
        B-only bounds leave A-space bounds unavailable. Scalars do not broadcast across several B
        variables.
    design_space_upper : FloatArray
        Finite upper-bound vector with the same shape and coordinate scope as
        ``design_space_lower``.
        Lower bounds must be at or below upper bounds. Equal B endpoints fix that B
        coordinate.
    b_space_initial_design : FloatArray | None
        Optional initial vector for optimized B-space variables.  A full-design
        vector is accepted as well and is split by ``a_space_mask``, its A-space
        part being exposed through ``a_space_initial_design``.
    optimizer : Callable[..., CompensationOptimizationStep]
        Bounded optimization strategy for the compensating B variables. The evaluator always
        calls ``optimizer(evaluate_b_space, initial_design, lower_bound, upper_bound,
        scoring=scoring, noisy_repeats=noisy_repeats, **optimizer_options)``. See
        :class:`CompensationOptimizer`.
    optimizer_options : Mapping[str, object]
        Keyword arguments forwarded to the bounded optimizer. They cannot contain ``scoring``
        or ``noisy_repeats``, which the evaluator passes.
    a_space_order_starts : int | None, default=1
        Number of leading A-space rows tried as nearest-neighbor path starts; ``None`` tries all
        within the cap.
        The evaluator chooses the tried greedy path with the smallest maximum segment. More
        starts add path work and can change traversal.
    maximum_a_space_path_starts : int
        Hard cap on path starting rows, including explicit all-start mode.
    a_space_normalize_dimensions : bool, default=True
        Whether A-space distances use unit coordinates, for the visit order and for the
        nearby-witness ranking. The visit order uses the observed range of the batch rows.
        The witness ranking uses one box per call: the declared A-space bounds when
        full-design bounds exist, otherwise the range of the batch rows and the initial cached
        rows. A fixed dimension of that box, with equal bounds, maps to zero for every row.
        This holds also for a stored witness with another value there, so the dimension adds
        no distance. False uses physical coordinates.
    a_space_distance_metric : str | Callable[[np.ndarray, np.ndarray], float]
        Distance metric accepted by ``scipy.spatial.distance.cdist``.
    a_space_distance_options : Mapping[str, object]
        Keyword arguments forwarded to the A-space distance metric. A supplied V or VI applies
        to the coordinates that the distance uses, so to unit coordinates with normalization.
        A missing V or VI is estimated from the searched set. The visit order estimates it
        once from the normalized batch rows. The witness ranking estimates it for each A row
        from the stored witnesses. A singular, nonfinite, or ill-conditioned estimate raises
        ``ValueError``. Then supply V or VI, or choose an explicit metric such as
        ``"euclidean"``. One stored witness needs no distance, because it is the only
        candidate.
    accept_full_space_sample : bool
        Whether a sample spanning the full compensation space may be accepted.
    use_closest_evaluated : bool, default=True
        Whether to use B coordinates from nearby cached A/B designs as warm starts. Their
        deficits are evaluated at the current A design.
    use_sample_current : bool
        Whether the current sample is included among compensation candidates.
    use_given_initial : bool
        Whether the configured B-space initial design is tried.
    use_b_space_center : bool, default=True
        Whether the B-space bound center ``lower / 2 + upper / 2`` is tried as an initial
        design. It is the last start source, after the additional starts. Halving a normal
        float64 bound is exact, so the center is the correctly rounded midpoint of each bound
        interval.
    do_not_optimize_if_initial_is_valid : bool, default=True
        Stop initial evaluation and skip solving at the first performance-satisfying, physically
        feasible B start.
        False evaluates all starts first.
        The solver-start loop still stops when it finds compensation that meets performance and
        physical requirements.
    maximum_optimizations : int | None, default=None
        Solver-start cap for each input A row. Zero considers initial designs only.
        ``None`` allows every ranked start, subject to early stopping after satisfying both groups.
        One solver start can evaluate many base-model rows.
    maximum_closest_evaluated : int | None, default=None
        Nearby cached designs considered as starts for each A row. Zero disables this source;
        ``None`` uses all cached rows.
    include_invalid_in_closest : bool, default=False
        Whether selected bad or physically infeasible designs enter the nearest-design cache.
        A valid design meets both performance and physical feasibility requirements.
    append_new_closest : bool, default=False
        Whether to persist the updated nearest-start store in ``precomputed_optimal_sample``.
        Successful selected rows enter that store; ``include_invalid_in_closest`` also permits
        unsuccessful rows. After the call, repeatable mode removes repeated rows, and
        ``maximum_cached_designs`` then caps the persisted rows.
    save_a_space_path_order : bool
        Whether A-space traversal order is retained in evaluation metadata.
    save_a_space_path_distance : bool
        Whether distances along the A-space traversal are retained in evaluation metadata.
    save_b_space_optimal : bool
        Whether selected compensated designs are retained.
    save_performance_score_optimal : bool
        Whether performance scores at selected designs are retained.
    save_optimization_method_output : bool
        Whether raw compensation-optimizer outputs are retained.
    save_base_evaluation_records_optimization : bool
        Whether checked designs, deficits, and metadata are retained for each executed refinement.
    save_base_evaluation_metadata_optimal : bool
        Whether base-evaluator metadata at selected designs is retained.
    save_number_initial_evaluations : bool
        Whether per-sample initial evaluation counts are retained.
    precomputed_optimal_sample : FloatArray | None
        Full-design rows with shape ``(n_cached, n_variables)`` that seed the nearest-start store.
        With ``use_closest_evaluated``, nearby A rows supply B starts that are evaluated at the
        current A design.
        Cached rows supply starts. They can trigger the enabled initial shortcut if their current-A
        deficits satisfy both requirement groups.
    additional_initial_designs : FloatArray | None
        Additional B-space starting rows tried for every A-space point, after the given start
        and before the B-space center.
    component_index : Sequence[Sequence[int]] | None
        Optional full-design component partition, given as zero-based variable
        indices per component.  It is remapped into A-space coordinates by
        ``a_space_component_index`` for downstream component solution space optimization (SSO).
    scoring : CompensationScoring
        One policy for initial ranking, built-in objective, final ranking and
        retained score. Satisfaction checks use deficits independently of scores.
        The evaluator passes this policy to every optimizer as ``scoring``. It replaces a
        ``scoring`` value bound with ``functools.partial``.
    use_additional_initial : bool, default=True
        Whether to enable the additional-start source independently of the given start.
    noisy_repeats : bool, default=False
        If True, the evaluator retains repeated starts and disables built-in optimizer cache
        reuse.
        The evaluator passes this setting to every optimizer as ``noisy_repeats``.
    maximum_cached_designs : int or None, default=None
        Maximum number of rows kept in the persisted nearest-start store between calls. The
        cap applies once, when ``append_new_closest`` persists the store after a call: the
        most recent rows stay, and 0 empties the store. It does not trim a supplied
        ``precomputed_optimal_sample`` or the witnesses found during a call. ``None`` keeps
        every row. A finite cap reduces memory and nearest-witness distance work, at a
        possible cost in later search quality. Before the cap, repeatable mode removes repeated
        rows from the persisted store and keeps the first of equal rows, also among the
        supplied rows. During a call, the store keeps every accepted row.
    requirement_widths : tuple[int, int] or None
        Declared performance/physical column counts, validated against each
        result. Empty batches return the declared widths, or the widths of an earlier
        call, without base-model work.
    start_batch_row_metadata : Callable[[object, int], object] | None, default=None
        Per-row metadata adapter: a function that receives the metadata of one base-evaluator
        batch and a zero-based row index and returns the metadata of that row. With the
        adapter and ``do_not_optimize_if_initial_is_valid=False``, the evaluator evaluates all
        unique starts of one A row in one base-evaluator call instead of one call per start.
        Each start then keeps the metadata that the adapter returns for its row. ``None``
        keeps one call per start. The option requires a row-independent base evaluator: the
        deficits and metadata of a row must not depend on the other rows of the batch. Then
        the evaluated designs, the selected designs, the scores, and
        ``number_of_evaluations`` stay the same, and only the number of base-evaluator calls
        drops. A batch that raises fails all its starts. With the initial shortcut on, the
        starts stay one call each, because the shortcut skips the starts after the first
        valid one.
    _a_indices : np.ndarray
        Derived zero-based full-design columns belonging to A-space.
    _b_indices : np.ndarray
        Derived zero-based full-design columns belonging to B-space.
    _a_space_initial_design : FloatArray | None
        Derived A-space part of a full-design ``b_space_initial_design``.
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
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads compensation masks, bounds, starts, caching and optimization
        controls, scoring and retention flags. The binary full-space mask must
        select at least one fixed A variable and one optimized B variable. Finite
        ordered bounds cover either full space or B-space. Optional initial designs
        are finite full-space or B-space vectors; additional starts are B-space rows,
        and cached starts are full-space rows. The method checks every B start against
        its bounds.
        Component indices are unique nonempty groups of valid full-space indices.
        Optional requirement widths contain two nonnegative integers. Cache caps
        are nonnegative integers or None; A-path start count and supplied ordering
        start count are positive. Flags are Boolean. The method copies option dictionaries
        and rejects optimizer options that duplicate scoring or noisy-repeat controls.
        These checks keep start reuse and variable splitting consistent without
        evaluating or certifying a compensating design.

        Returns
        -------
        None
            No return value.
        """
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
        """Return lower bounds for variables selected into A-space.

        No call-time inputs.

        Returns
        -------
        FloatArray | None
            Lower A-space limits, unavailable when only B bounds were supplied.
        """
        return (
            np.asarray(self.design_space_lower[self._a_indices], dtype=float)
            if self._full_space_bounds
            else None
        )

    @property
    def a_space_upper_bound(self) -> FloatArray | None:
        """Return upper bounds for variables selected into A-space.

        No call-time inputs.

        Returns
        -------
        FloatArray | None
            Upper A-space limits, unavailable when only B bounds were supplied.
        """
        return (
            np.asarray(self.design_space_upper[self._a_indices], dtype=float)
            if self._full_space_bounds
            else None
        )

    @property
    def a_space_initial_design(self) -> FloatArray | None:
        """Return the A-space part of a full-design initial design.

        No call-time inputs.

        Returns
        -------
        FloatArray | None
            Initial values of the A-space variables, or ``None`` when the
            configured initial design covered the B-space only.
        """
        return self._a_space_initial_design

    @property
    def a_space_component_index(self) -> tuple[tuple[int, ...], ...]:
        """Return the configured component partition expressed in A-space columns.

        No call-time inputs.

        Full-design variable indices are converted to their position among the
        A-space variables. Indices that belong to the optimized B-space are
        dropped. So are components left without any A-space variable.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            Zero-based A-space indices per surviving component, in the order the
            components were declared.  Empty when no component partition is set.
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
        """Return lower bounds for variables optimized in B-space.

        No call-time inputs.

        Returns
        -------
        FloatArray
            Lower B-space limit for each design variable.
        """
        return np.asarray(
            self.design_space_lower[self._b_indices]
            if self._full_space_bounds
            else self.design_space_lower,
            dtype=float,
        )

    @property
    def b_space_upper_bound(self) -> FloatArray:
        """Return upper bounds for variables optimized in B-space.

        No call-time inputs.

        Returns
        -------
        FloatArray
            Upper B-space limit for each design variable.
        """
        return np.asarray(
            self.design_space_upper[self._b_indices]
            if self._full_space_bounds
            else self.design_space_upper,
            dtype=float,
        )

    def _full_design(self, a_space: FloatArray, b_space: FloatArray) -> FloatArray:
        """Interleave A- and B-space vectors into one full design vector.

        Parameters
        ----------
        a_space : FloatArray, shape (n_a,)
            Caller-fixed coordinates in increasing A-column order.
        b_space : FloatArray, shape (n_b,)
            Compensation coordinates in increasing B-column order.

        Returns
        -------
        FloatArray, shape (n_variables,)
            Full design vector in ``a_space_mask`` column order.
        """
        design = np.empty(self.a_space_mask.size, dtype=float)
        design[self._a_indices] = a_space
        design[self._b_indices] = b_space
        return design

    def _evaluate_pairs(self, a_space: FloatArray, b_designs: FloatArray) -> DesignEvaluation:
        """Evaluate one A design with one or more B designs in one base-evaluator batch.

        The method requires the declared ``requirement_widths``, or else the widths of the
        first evaluated pair, so every candidate ranks the same requirements.

        Parameters
        ----------
        a_space : FloatArray, shape (n_a,)
            Caller-fixed coordinates.
        b_designs : FloatArray, shape (n_designs, n_b)
            Compensation coordinates, one B design per row.

        Returns
        -------
        DesignEvaluation
            Evaluation of the assembled full designs, one row per B design.

        Raises
        ------
        ValueError
            If the deficit widths differ from the declared or first observed widths.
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
        """Reject a compensation design that is not finite or lies outside the B-space bounds.

        Parameters
        ----------
        design : FloatArray, shape (n_b,) or (n_designs, n_b)
            One compensation design, or one design per row, from an optimizer or a start
            source. A matrix is checked with one array comparison.
        lower, upper : FloatArray, shape (n_b,)
            B-space bounds, read once per evaluation call from ``b_space_lower_bound`` and
            ``b_space_upper_bound``.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If a coordinate is NaN, infinite, or outside ``[lower, upper]``.
        """
        if not np.all(np.isfinite(design)) or np.any(design < lower) or np.any(design > upper):
            raise ValueError("B-space design must lie within B-space bounds")

    @staticmethod
    def _satisfying(evaluation: DesignEvaluation) -> bool:
        """Return performance satisfaction independently of custom score sign.

        Parameters
        ----------
        evaluation : DesignEvaluation
            One-row evaluation.

        Returns
        -------
        bool
            True when every performance deficit is at or below zero.
        """
        return bool(np.all(evaluation.performance_deficit <= 0))

    @staticmethod
    def _feasible(evaluation: DesignEvaluation) -> bool:
        """Require a usable model result and satisfied physical constraints for one row.

        Parameters
        ----------
        evaluation : DesignEvaluation
            One-row evaluation.

        Returns
        -------
        bool
            True when no deficit is positive infinity (no model rejection) and every physical
            feasibility deficit is at or below zero.
        """
        return bool(
            not np.any(evaluation.model_rejected)
            and np.all(evaluation.physical_feasibility_deficit <= 0)
        )

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Select compensating B-space variables for each supplied A design.

        A-space contains caller-fixed inputs. B-space contains variables adjusted to compensate for
        them.
        The default shortcut stops at the first satisfying, physically feasible initial B design.
        Otherwise, the method ranks evaluated starts and tries the configured per-A-row number
        of solver starts.
        A solver result meeting both requirement groups stops the remaining starts, even when the
        initial shortcut is disabled.
        Nearby cached solutions provide initial guesses because compensation may vary smoothly with
        A.
        Each reused B design must still be evaluated at the current A design.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_a) or (n_samples, n_variables)
            A-space samples, or full designs when explicitly enabled.

        Returns
        -------
        DesignEvaluation
            Performance and physical deficits at the selected B designs, in original row order.
            Selection first prefers satisfaction of both groups, then physical feasibility.
            Lower performance score breaks ties among examined candidates.
            Metadata is :class:`CompensationEvaluationMetadata`; each optional field is ``None``
            unless its save flag is enabled.
            The ``optimal`` fields retain selected evidence, without a local or global minimum
            certificate.
            Returned violations do not prove that no satisfying B design exists.

        Raises
        ------
        ValueError
            If sample dimensionality is invalid, no initial B-space design can
            be constructed, or a caller-supplied optimizer returns a design of the wrong
            shape.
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
        # Halving a normal float64 bound is exact, so the sum rounds once: this is the
        # correctly rounded midpoint, and it cannot overflow.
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
                """Evaluate one B design at the current A design and count base-evaluator rows.

                An identical B design reuses its stored evaluation (memoization) unless
                ``noisy_repeats`` is True. Each actual base-evaluator call counts one row.

                Parameters
                ----------
                b_design : FloatArray, shape (n_b,)
                    Finite B-space design inside the B-space bounds.
                a_design : FloatArray, shape (n_a,)
                    Current fixed A design, bound when the function is created.
                row_index : int
                    Zero-based input row whose count receives this base-evaluator query.
                owned_cache : dict[tuple[float, ...], DesignEvaluation]
                    Evaluations of this A row keyed by B-design values.

                Returns
                -------
                DesignEvaluation
                    One-row evaluation of the assembled design.

                Raises
                ------
                ValueError
                    If ``b_design`` is not one finite vector inside the B-space bounds.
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
