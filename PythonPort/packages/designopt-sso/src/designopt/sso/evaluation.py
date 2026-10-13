"""Normalize evaluation results, score deficits, and adapt model interfaces.

Solution space optimization (SSO) consumes :class:`~designopt.core.DesignEvaluation` objects.
Performance and physical-feasibility deficit matrices have one sample per row.
This module converts evaluator outputs to those input and result rules and provides mapping,
surrogate,
multi-fidelity, and compensation adapters.
A deficit at or below zero satisfies its requirement. A positive deficit indicates a violation.
An empty matrix with shape ``(n_samples, 0)`` confirms that no requirements of that type exist.
``None`` indicates optional metadata or data that was not retained.
An adapter translates one model interface into the evaluator input and result rules.
A surrogate is a fitted approximation to an expensive model.
Multi-fidelity evaluation combines approximate and detailed models to reduce detailed model work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import ClassVar, Literal, Protocol, cast, runtime_checkable

import numpy as np
from scipy.optimize import Bounds, minimize
from scipy.spatial.distance import cdist

from designopt.core import (
    BottomUpMapping,
    CallableMapping,
    DeficitScoringPolicy,
    MappingResult,
    SurrogateMapping,
)
from designopt.core import deficit_to_label_score as deficit_to_label_score
from designopt.core import measure_to_deficit as measure_to_deficit
from designopt.core import requirement_space_labels as requirement_space_labels
from designopt.core.arrays import ImmutableArrayRecord, as_float_array, as_samples
from designopt.core.configuration import clone_configuration
from designopt.core.evaluation import ScoreFunction, ScoreOptions, finite_solver_residuals
from designopt.core.geometry import Box
from designopt.core.mapping import Predictor
from designopt.core.regions import prepare_distance_metric

from ._work import ModelWorkPolicy, ModelWorkSummary, _model_work_operation, _ModelWorkBudget
from .evaluation_schema import EvaluationSchema, combine_schemas, evaluator_schema, observed_schema
from .models import (
    BoolArray,
    DesignEvaluation,
    DesignLabels,
    FloatArray,
    IntArray,
    RequirementSpace,
)


@runtime_checkable
class DesignEvaluator(Protocol):
    """Input and result rules for evaluators that return portable data with one sample per row.

    Objects qualify by providing the specified evaluate method, without inheriting a common concrete
    class. This is structural typing; Protocol declares the required interface.
    """

    def evaluate(self, samples: FloatArray) -> object:
        """Evaluate candidate data using the enclosing workflow input and result rules.

        Parameters
        ----------
        samples : FloatArray
            Values with samples on the first axis.

        Returns
        -------
        object
            Evaluator-specific outputs whose leading dimension aligns with ``samples``.
        """
        ...


@runtime_checkable
class CompositeDesignEvaluator(DesignEvaluator, Protocol):
    """Advertise logical aggregation with separately counted rows evaluated by the underlying model.

    Implementations set ``model_work_is_composite=True`` and route every actual
    model call through :func:`evaluate`. An operation-wide ``ModelWorkPolicy``
    then rejects calls before underlying model evaluation, including nested composite adapters.
    """

    model_work_is_composite: ClassVar[bool]


def coerce_evaluation(value: object, number_samples: int) -> DesignEvaluation:
    """Convert a supported evaluator result to :class:`DesignEvaluation`.

    Converting supported tuples or objects to one standard result type is coercion. Required row
    counts still validate before the result is accepted.

    Parameters
    ----------
    value : object
        A ``DesignEvaluation``; a one-, two- or three-item tuple containing
        performance deficits, physical deficits, and optional metadata; or an
        object exposing recognized singular/plural deficit attributes.
    number_samples : int
        Required number of rows in the returned deficit matrices.

    Returns
    -------
    DesignEvaluation
        Normalized evaluation.  Deficit matrices have ``number_samples`` rows.

    Raises
    ------
    TypeError
        If an object result exposes no recognized deficit attributes.
    ValueError
        If a tuple has an unsupported number of entries or the result has the wrong row count.
        Absent output arrays normalize to aligned zero-column matrices; scalar
        deficits are supported only for a single sample.
    """

    if isinstance(value, DesignEvaluation):
        result = value
    elif isinstance(value, tuple):
        if len(value) not in (1, 2, 3):
            raise ValueError("evaluator tuples must contain one, two or three values")
        result = DesignEvaluation(
            _deficit_array(value[0], number_samples, "performance_deficit"),
            _deficit_array(
                value[1] if len(value) >= 2 else None,
                number_samples,
                "physical_feasibility_deficit",
            ),
            value[2] if len(value) == 3 else None,
        )
    else:
        performance = _attribute(value, "performance_deficit", "performance_deficits")
        physical = _attribute(
            value,
            "physical_feasibility_deficit",
            "physical_feasibility_deficits",
            "feasibility_deficit",
        )
        output = getattr(
            value,
            "metadata",
            getattr(value, "output", getattr(value, "evaluation_output", None)),
        )
        result = DesignEvaluation(
            _deficit_array(performance, number_samples, "performance_deficit"),
            _deficit_array(physical, number_samples, "physical_feasibility_deficit"),
            output,
        )
    if result.performance_deficit.shape[0] != number_samples:
        raise ValueError("evaluator returned the wrong number of sample rows")
    return result


def _deficit_array(value: object, number_samples: int, name: str) -> FloatArray:
    """Normalize scalar, vector, absent and empty output arrays with a declared shape."""
    if value is None:
        return np.empty((number_samples, 0), dtype=float)
    array = as_float_array(value, name=name)
    if array.ndim == 0 and number_samples == 1:
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        if array.size == 0:
            array = np.empty((number_samples, 0), dtype=float)
        elif number_samples == 1:
            array = array.reshape(1, -1)
        elif array.size == number_samples:
            array = array.reshape(number_samples, 1)
    if array.ndim != 2 or array.shape[0] != number_samples:
        raise ValueError(f"{name} must contain one row per sample")
    return array


def _attribute(value: object, *names: str) -> object:
    """Return the first available named attribute or reject the result form."""
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    raise TypeError(f"evaluator result lacks any of {names!r}")


def evaluate(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    samples: FloatArray,
    *,
    model_work: ModelWorkPolicy | None = None,
    _work_budget: _ModelWorkBudget | None = None,
    _channel: str = "base",
) -> DesignEvaluation:
    """Evaluate samples through an evaluator object or ordinary function or callable object.

    A callable object provides a __call__ method so it can accept inputs like a function.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Object with ``evaluate(samples)`` or function or callable object accepting the same
        matrix with one sample per row.
    samples : numpy.ndarray, shape (n_samples, n_variables)
        Designs to evaluate.
    model_work : ModelWorkPolicy, optional
        Actual underlying-model row cap for this operation, shared by nested
        composite calls. Ordinary evaluators charge their requested rows.

    Returns
    -------
    DesignEvaluation
        Coerced deficits with exactly ``n_samples`` rows.

    Raises
    ------
    ModelWorkLimitError
        If an underlying-model batch would exceed the actual-work cap. Its summary
        reports prior attempted model rows; rejected rows do not consume work.
    """

    samples = as_samples(samples)
    if model_work is not None and not isinstance(model_work, ModelWorkPolicy):
        raise TypeError("model_work must be ModelWorkPolicy or None")
    with _model_work_operation(model_work or ModelWorkPolicy(), _work_budget) as budget:
        if not getattr(evaluator, "model_work_is_composite", False):
            budget.charge(samples.shape[0], _channel)
        raw = evaluator.evaluate(samples) if hasattr(evaluator, "evaluate") else evaluator(samples)
    return coerce_evaluation(raw, samples.shape[0])


def label_evaluation(
    evaluation: DesignEvaluation,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    *,
    performance_scoring: DeficitScoringPolicy | None = None,
    physical_scoring: DeficitScoringPolicy | None = None,
) -> DesignLabels:
    """Derive aligned labels and scores from requirement deficits.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Performance and physical-feasibility deficit matrices.
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule combining good performance and physical feasibility into
        acceptable and useful masks.
    performance_scoring, physical_scoring : DeficitScoringPolicy, optional
        Performance and physical-deficit weights and scoring functions and configured function
        options. Omission selects current
        defaults; custom rank signs do not change Boolean satisfaction.

    Returns
    -------
    DesignLabels
        One-dimensional arrays aligned with evaluation rows.
    """

    for name, policy in (
        ("performance_scoring", performance_scoring),
        ("physical_scoring", physical_scoring),
    ):
        if policy is not None and not isinstance(policy, DeficitScoringPolicy):
            raise TypeError(f"{name} must be DeficitScoringPolicy or None")
    good, score = (performance_scoring or DeficitScoringPolicy()).score(
        evaluation.performance_deficit
    )
    feasible, _ = (physical_scoring or DeficitScoringPolicy()).score(
        evaluation.physical_feasibility_deficit
    )
    acceptable, useful = requirement_space_labels(requirement_space, good, feasible)
    return DesignLabels(score, good, feasible, acceptable, useful)


@dataclass(frozen=True, slots=True, eq=False)
class MeasureDeficitOptions(ImmutableArrayRecord):
    """Normalization and weighting controls passed to ``measure_to_deficit``.

    Scalars broadcast across response columns. Array values must match the mapping's response width.
    An explicit positive normalization factor takes precedence. NaN requests automatic scaling.
    ``normalize_with_measure`` enables observed response statistics only when limit scales are
    unusable.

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
    normalize_with_measure : bool
        Enable observed response range and absolute mean as fallback scales. The default is False.

    Notes
    -----
    Automatic scaling uses the first positive finite candidate: limit span, absolute upper limit,
    then absolute lower limit. If these fail and observation fallback is enabled, try the finite
    response range, then the absolute finite response mean. If every candidate fails, use one.
    Empty batches supply no observation statistics. Signed-infinity response signals do not define a
    scale.

    Positive scales preserve satisfaction signs and make different response quantities comparable.
    Reuse factors from a chosen reference batch when scores from different batches must share a
    scale.
    For each directional normalized deficit ``d``, a weight ``w`` gives ``d / w`` when ``d <= 0``
    and ``w * d`` when ``d > 0``. The larger weighted lower/upper deficit defines the response
    deficit.
    Weights preserve satisfaction signs while changing margins, violation penalties, and score
    rankings.
    """

    normalization_factor: object = np.nan
    weight: object = 1.0
    weight_lower_limit: object | None = None
    weight_upper_limit: object | None = None
    normalize_with_measure: bool = False

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        if not isinstance(self.normalize_with_measure, bool):
            raise TypeError("normalize_with_measure must be a boolean")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class MappingEvaluationOutput(ImmutableArrayRecord):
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
    bottom_up_mapping_output : object | None
        Raw auxiliary output returned by the bottom-up mapping configured function.
    performance_normalization_factor : FloatArray
        Factors used in this evaluation, with shape ``(n_performance,)``.
    physical_feasibility_normalization_factor : FloatArray
        Factors used in this evaluation, with shape ``(n_physical,)``.
    """

    performance_measure: FloatArray
    physical_feasibility_measure: FloatArray
    bottom_up_mapping_output: object | None = field(metadata={"immutable": "opaque"})
    performance_normalization_factor: FloatArray
    physical_feasibility_normalization_factor: FloatArray

    @property
    def measures(self) -> FloatArray:
        """Compatibility alias for the performance measures.

        Returns
        -------
        FloatArray
            Performance-measure matrix retained by the mapping evaluation.
        """

        return self.performance_measure

    @property
    def mapping_output(self) -> object | None:
        """Compatibility alias for additional bottom-up mapping output.

        Returns
        -------
        object | None
            Additional mapping metadata, or ``None`` when absent.
        """

        return self.bottom_up_mapping_output


@dataclass(frozen=True, slots=True, eq=False)
class MappingEvaluator(ImmutableArrayRecord):
    """Evaluate a bottom-up mapping against performance and physical limits.

    Ordinary functions or objects that can be called follow the same input and result rules as
    :class:`CallableMapping`:
    they may return a performance array, ``(performance, physical)`` or
    ``(performance, physical, metadata)``. Wrapping a function or object that can be called
    explicitly is
    useful when it needs parameters, a separate feasibility function, or a
    default feasibility measure.
    A bottom-up mapping converts design coordinates into model quantities.
    The evaluator compares these raw quantities with limits to obtain signed requirement deficits.
    Preserve signed-infinity response signals. A raw positive-infinity measure rejects its
    affected requirement group even when both limits are inactive. Other rows remain usable.
    Negative infinity is neutral for an upper-only requirement. NaN is malformed model data.

    Translating mapping outputs into the standard evaluation interface makes this object an adapter.

    Parameters
    ----------
    mapping : BottomUpMapping or callable
        Mapping from designs to performance and optional physical measures.
    performance_lower, performance_upper : scalar or array-like
        Inclusive performance limits, broadcast by measure column.
    physical_lower, physical_upper : scalar or array-like
        Inclusive physical-feasibility limits.
    performance_deficit_options, physical_deficit_options : MeasureDeficitOptions
        Independent normalization and weighting policies.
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

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare mapped evaluator requirements separately from runtime evidence.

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

        Returns
        -------
        MappingEvaluator
            Independent configured base evaluator or original unhandled subclass.

        Notes
        -----
        Clone declared nested mappings and keep unknown collaborators borrowed.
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
            Deficits plus :class:`MappingEvaluationOutput` metadata.

        Raises
        ------
        ValueError
            If ``samples`` is not two-dimensional or a mapping measure has a
            different number of rows.
        """
        design_sample = as_samples(samples)
        result = self._mapping_response(design_sample)
        performance_measure = _measure_or_empty(result.performance, design_sample.shape[0])
        physical_measure = _measure_or_empty(
            result.physical_feasibility,
            design_sample.shape[0],
        )
        performance, performance_factor = _measure_deficit(
            performance_measure,
            self.performance_lower,
            self.performance_upper,
            self.performance_deficit_options,
        )
        physical, physical_factor = _measure_deficit(
            physical_measure,
            self.physical_lower,
            self.physical_upper,
            self.physical_deficit_options,
        )
        return DesignEvaluation(
            performance,
            physical,
            MappingEvaluationOutput(
                performance_measure,
                physical_measure,
                result.metadata,
                performance_factor,
                physical_factor,
            ),
        )

    def _mapping_response(self, samples: FloatArray) -> MappingResult:
        """Invoke a mapping object or adapt an ordinary function or object that can be called."""
        if hasattr(self.mapping, "response"):
            return self.mapping.response(samples)
        return CallableMapping(self.mapping).response(samples)


def _measure_or_empty(measure: FloatArray | None, n_sample: int) -> FloatArray:
    """Normalize an absent measure to an aligned zero-column matrix."""
    if measure is None:
        return np.empty((n_sample, 0), dtype=float)
    if measure.shape[0] != n_sample:
        raise ValueError("mapping output must contain one row per design sample")
    return measure


def _measure_deficit(
    measure: FloatArray,
    lower: object,
    upper: object,
    options: MeasureDeficitOptions,
) -> tuple[FloatArray, FloatArray]:
    """Convert measures and preserve explicit model rejection independently of active limits."""
    deficit, factor = measure_to_deficit(
        measure,
        lower,
        upper,
        options.normalization_factor,
        options.weight,
        weight_lower_limit=options.weight_lower_limit,
        weight_upper_limit=options.weight_upper_limit,
        normalize_with_measure=options.normalize_with_measure,
    )
    deficit[measure == np.inf] = np.inf
    return deficit, factor


@dataclass(frozen=True, slots=True, eq=False)
class FastForwardEvaluationOutput(MappingEvaluationOutput):
    """Raw predictions and explicit range-validity evidence.

    Raw deficits retain the declared model requirement column layout. When range
    rejection is enabled, the returned effective deficits have one additional
    model-validity requirement in each modeled response group.
    Performance and physical feasibility form separate groups, each supplied by its own model.
    Each group receives one validity column, regardless of how many quantity columns its model
    returns. ``None`` masks mean range
    validity was not checked; a false mask identifies an untrusted prediction.
    """

    raw_performance_deficit: FloatArray
    raw_physical_feasibility_deficit: FloatArray
    performance_prediction_range_valid: BoolArray | None
    physical_prediction_range_valid: BoolArray | None

    @property
    def performance_validity_column(self) -> int | None:
        """Identify the explicit validity requirement in effective performance."""
        return (
            None
            if self.performance_prediction_range_valid is None
            else self.raw_performance_deficit.shape[1]
        )

    @property
    def physical_validity_column(self) -> int | None:
        """Identify the explicit validity requirement in effective physical deficits."""
        return (
            None
            if self.physical_prediction_range_valid is None
            else self.raw_physical_feasibility_deficit.shape[1]
        )


@dataclass(frozen=True, slots=True, eq=False)
class FastForwardEvaluator(ImmutableArrayRecord):
    """Evaluate independent fast-forward surrogate models.

    Unlike :class:`MappingEvaluator`, this adapter accepts default *deficits*
    when a model is absent.  It can also mark predictions outside the bounding
    box of requirement-satisfying training designs as bad.
    A surrogate is a fitted approximation used to predict model quantities.
    The trusted prediction box encloses training designs that satisfy the configured requirements.
    Performance and physical models have separate boxes. The box screens prediction range; it does
    not certify accuracy.
    An axis-aligned box can contain interiors unsupported by training evidence and exclude useful
    extrapolation.
    The validity requirement records that screening policy; it does not prove the predicted
    quantities are accurate.

    Attributes
    ----------
    performance_model : Predictor | Callable[[FloatArray], object] | None
        Optional fitted performance predictor; ``None`` selects configured defaults.
    performance_lower : float | FloatArray
        Scalar lower limit or one limit per predicted performance quantity.
    performance_upper : float | FloatArray
        Scalar upper limit or one limit per predicted performance quantity.
    physical_model : Predictor | Callable[[FloatArray], object] | None
        Optional fitted physical-feasibility predictor.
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
    treat_designs_outside_prediction_range_as_bad : bool
        Whether each response group with a supplied model appends one model-validity requirement.
        Performance and physical-feasibility groups each receive at most one such column.
    empty_prediction_range_policy : {"error", "reject_all"}, default="error"
        Fail when no training row satisfies the configured limits, or explicitly
        classify every prediction as outside the trusted range.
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
    performance_default_deficit: object | None = None
    physical_default_deficit: object | None = None
    treat_designs_outside_prediction_range_as_bad: bool = False
    empty_prediction_range_policy: Literal["error", "reject_all"] = "error"

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        if not isinstance(self.treat_designs_outside_prediction_range_as_bad, bool):
            raise TypeError("treat_designs_outside_prediction_range_as_bad must be a boolean")
        if self.empty_prediction_range_policy not in ("error", "reject_all"):
            raise ValueError("empty_prediction_range_policy must be error or reject_all")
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
        ImmutableArrayRecord.__post_init__(self)

    def get_channel_schema(self) -> EvaluationSchema:
        """Declare known surrogate widths and range roles without prediction work.

        Use stored training-measure columns for supplied models. Use configured
        default deficit widths for absent models. Unavailable model widths remain
        ``None``. Range rejection appends a final validity role to each known
        modeled group.

        Returns
        -------
        EvaluationSchema
            Known effective widths and zero-based appended validity roles.
        """
        widths: list[int | None] = []
        roles: list[int | None] = []
        for model, default in (
            (self.performance_model, self.performance_default_deficit),
            (self.physical_model, self.physical_default_deficit),
        ):
            width: int | None = None
            if model is None:
                width = 0 if default is None else int(np.asarray(default).size)
            else:
                measures = getattr(model, "measures", None)
                if measures is not None:
                    training = np.asarray(measures)
                    if training.ndim == 2:
                        width = training.shape[1]
            role = None
            if (
                width is not None
                and model is not None
                and self.treat_designs_outside_prediction_range_as_bad
            ):
                role = width
                width += 1
            widths.append(width)
            roles.append(role)
        return EvaluationSchema(widths[0], widths[1], roles[0], roles[1])

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Predict and convert a design array with one sample per row to deficits.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_variables)
            Designs to predict.

        Returns
        -------
        DesignEvaluation
            Surrogate deficits. Range checking adds one validity column per supplied model,
            separately for performance and physical feasibility. Configured defaults replace absent
            models;
            absent defaults produce zero-column deficit matrices.

        Raises
        ------
        ValueError
            If the design shape or default deficits are invalid, or range
            checking lacks a satisfying fitted training sample.
        """

        design_sample = as_samples(samples)
        mapping = SurrogateMapping(
            performance_model=self.performance_model,
            feasibility_model=self.physical_model,
        )
        base = MappingEvaluator(
            mapping,
            self.performance_lower,
            self.performance_upper,
            self.physical_lower,
            self.physical_upper,
            self.performance_deficit_options,
            self.physical_deficit_options,
        ).evaluate(design_sample)
        performance = (
            _repeat_deficit_default(
                self.performance_default_deficit,
                design_sample.shape[0],
                "performance_default_deficit",
            )
            if self.performance_model is None
            else base.performance_deficit.copy()
        )
        physical = (
            _repeat_deficit_default(
                self.physical_default_deficit,
                design_sample.shape[0],
                "physical_default_deficit",
            )
            if self.physical_model is None
            else base.physical_feasibility_deficit.copy()
        )
        raw_performance = performance.copy()
        raw_physical = physical.copy()
        performance_valid = None
        physical_valid = None
        if self.treat_designs_outside_prediction_range_as_bad:
            if self.performance_model is not None:
                outside = _outside_prediction_range(
                    self.performance_model,
                    design_sample,
                    raw_performance.shape[1],
                    self.performance_lower,
                    self.performance_upper,
                    self.empty_prediction_range_policy,
                )
                performance_valid = ~outside
                performance = np.column_stack((performance, np.where(outside, 1.0, -np.inf)))
            if self.physical_model is not None:
                outside = _outside_prediction_range(
                    self.physical_model,
                    design_sample,
                    raw_physical.shape[1],
                    self.physical_lower,
                    self.physical_upper,
                    self.empty_prediction_range_policy,
                )
                physical_valid = ~outside
                physical = np.column_stack((physical, np.where(outside, 1.0, -np.inf)))
        metadata = cast(MappingEvaluationOutput, base.metadata)
        result = DesignEvaluation(
            performance,
            physical,
            FastForwardEvaluationOutput(
                metadata.performance_measure,
                metadata.physical_feasibility_measure,
                metadata.bottom_up_mapping_output,
                metadata.performance_normalization_factor,
                metadata.physical_feasibility_normalization_factor,
                raw_performance,
                raw_physical,
                performance_valid,
                physical_valid,
            ),
        )
        observed_schema(result, self.get_channel_schema())
        return result


def _repeat_deficit_default(value: object | None, n_sample: int, name: str) -> FloatArray:
    """Repeat one configured deficit row for every requested sample."""
    if value is None or np.asarray(value).size == 0:
        return np.empty((n_sample, 0), dtype=float)
    row = np.asarray(value, dtype=float).reshape(1, -1)
    if np.any(np.isnan(row)) or np.any(row == np.inf):
        raise ValueError(f"{name} must not contain NaN or positive infinity")
    return np.repeat(row, n_sample, axis=0)


def _outside_prediction_range(
    model: object,
    samples: FloatArray,
    prediction_width: int,
    lower: object,
    upper: object,
    empty_policy: Literal["error", "reject_all"] = "error",
) -> BoolArray:
    """Mark predictions outside the satisfying-training-design bounding box."""
    train_samples = getattr(model, "design_samples", None)
    train_measures = getattr(model, "measures", None)
    if train_samples is None or train_measures is None:
        raise ValueError(
            "prediction-range checking requires a fitted model with design_samples and measures"
        )
    training = np.asarray(train_samples, dtype=float)
    measures = np.asarray(train_measures, dtype=float)
    if (
        training.ndim != 2
        or training.shape[1] != samples.shape[1]
        or measures.ndim != 2
        or measures.shape[0] != training.shape[0]
        or measures.shape[1] != prediction_width
        or not np.all(np.isfinite(training))
        or not np.all(np.isfinite(measures))
    ):
        raise ValueError("prediction-range training rows and dimensions must be aligned")
    deficits, _ = measure_to_deficit(measures, lower, upper)
    satisfying = np.all(deficits <= 0.0, axis=1)
    if not np.any(satisfying):
        if empty_policy == "reject_all":
            return np.ones(samples.shape[0], dtype=bool)
        raise ValueError("prediction-range checking requires a satisfying training design")
    box_lower = np.min(training[satisfying], axis=0)
    box_upper = np.max(training[satisfying], axis=0)
    return np.asarray(
        np.any((samples < box_lower) | (samples > box_upper), axis=1),
        dtype=bool,
    )


@dataclass(frozen=True, slots=True, eq=False)
class MultiFidelityOutput(ImmutableArrayRecord):
    """Decision mask and retained low- and high-fidelity metadata.

    ``high_output`` is ``None`` when no sample was selected for high fidelity.

    Attributes
    ----------
    is_uncertain : BoolArray
        One Boolean state or one Boolean classification per sample row.
    low_output : object | None
        Raw auxiliary output returned by the low-fidelity evaluator.
    high_output : object | None
        Raw auxiliary output returned for high-fidelity rows.
    raw_performance_deficit, raw_physical_feasibility_deficit : FloatArray or None
        Combined ordinary requirement deficits without appended validity columns.
        The evaluator preserves these rows through nested compositions.
    """

    is_uncertain: BoolArray
    low_output: object | None
    high_output: object | None
    performance_validity_column: int | None = None
    physical_validity_column: int | None = None
    model_work: ModelWorkSummary = field(default_factory=ModelWorkSummary)
    raw_performance_deficit: FloatArray | None = None
    raw_physical_feasibility_deficit: FloatArray | None = None


def _decision_accepts_samples(decision: Callable[..., BoolArray]) -> bool:
    """Return whether a decision function requires the sample and evaluation."""
    try:
        signature = inspect.signature(decision)
    except (TypeError, ValueError):
        return True
    required_positional = 0
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            return True
        if (
            parameter.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            and parameter.default is inspect.Parameter.empty
        ):
            required_positional += 1
    return required_positional >= 2


@dataclass(frozen=True, slots=True)
class MultiFidelityEvaluator:
    """Use high fidelity only for samples selected by a low-fidelity result.

    ``decision`` receives the evaluated design sample and the complete
    low-fidelity evaluation, and must return a Boolean mask of shape
    ``(n_samples,)``.  These are the decision-function input and result rules, in
    which the sample matrix precedes the low-fidelity deficits and evaluator
    output, so that a decision may depend on the designs themselves and not
    only on their deficits.  A single-argument decision function receiving just the
    evaluation is still accepted, and is detected from the decision function parameter list.
    Optional positional configuration parameters on a legacy decision function do not
    change that classification. Decision functions whose parameter list cannot be inspected
    are called with both arguments. High-fidelity rows replace the corresponding
    low-fidelity rows without changing input order.
    Low fidelity uses an approximate model; high fidelity uses a more detailed model.
    The selection mask contains true for rows that require high-fidelity replacement.
    A callable object provides a __call__ method so it accepts inputs like a function.
    Optional schema declarations establish requirement meanings before row selection.
    High-only declared validity columns appear as neutral ``-Inf`` in low-only rows.
    Known empty batches retain widths without model or decision work. Unknown child
    widths remain unavailable until actual responses establish them.

    Attributes
    ----------
    low_fidelity : DesignEvaluator
        Evaluator applied to every input row.
    high_fidelity : DesignEvaluator
        Evaluator applied only to rows selected by ``decision``.
    decision : Callable[[FloatArray, DesignEvaluation], BoolArray] or \
Callable[[DesignEvaluation], BoolArray]
        Function or callable object that returns the high-fidelity selection mask aligned with input
        rows. It takes
        either the design sample and the low-fidelity evaluation or only the
        latter.
    low_schema, high_schema : EvaluationSchema or None
        Optional declarations for opaque child evaluators. Otherwise, query an
        optional child ``get_channel_schema()`` method without model work.
    """

    low_fidelity: DesignEvaluator
    high_fidelity: DesignEvaluator
    decision: (
        Callable[[FloatArray, DesignEvaluation], BoolArray]
        | Callable[[DesignEvaluation], BoolArray]
    )
    model_work: ModelWorkPolicy = field(default_factory=ModelWorkPolicy)
    low_schema: EvaluationSchema | None = None
    high_schema: EvaluationSchema | None = None
    model_work_is_composite: ClassVar[bool] = True

    def __post_init__(self) -> None:
        """Validate operation settings separately from supplied functions and objects."""
        if not isinstance(self.model_work, ModelWorkPolicy):
            raise TypeError("model_work must be ModelWorkPolicy")
        for declaration in (self.low_schema, self.high_schema):
            if declaration is not None and not isinstance(declaration, EvaluationSchema):
                raise TypeError("child schemas must be EvaluationSchema or None")

    def get_channel_schema(self) -> EvaluationSchema:
        """Reconcile child declarations without invoking their models.

        Returns
        -------
        EvaluationSchema
            Common widths and validity roles. A group remains unknown if either
            child does not declare its width.

        Raises
        ------
        ValueError
            If known child raw requirement counts differ.
        """
        return combine_schemas(
            evaluator_schema(self.low_fidelity, self.low_schema),
            evaluator_schema(self.high_fidelity, self.high_schema),
        )

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Evaluate all rows cheaply and selected uncertain rows accurately.

        Parameters
        ----------
        samples : FloatArray
            Values with samples on the first axis.

        Returns
        -------
        DesignEvaluation
            Combined low- and high-fidelity deficits aligned with ``samples``.
        """
        with _model_work_operation(self.model_work) as budget:
            result = self._evaluate(samples)
            return replace(
                result,
                metadata=replace(
                    cast(MultiFidelityOutput, result.metadata), model_work=budget.summary()
                ),
            )

    def _evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Combine approximate-model and detailed-model outputs within the enclosing model-work
        operation.
        """
        samples = as_samples(samples)
        low_declaration = evaluator_schema(self.low_fidelity, self.low_schema)
        high_declaration = evaluator_schema(self.high_fidelity, self.high_schema)
        combine_schemas(low_declaration, high_declaration)
        if (
            samples.shape[0] == 0
            and low_declaration.performance_width is not None
            and low_declaration.physical_width is not None
        ):
            low = DesignEvaluation(
                np.empty((0, low_declaration.performance_width)),
                np.empty((0, low_declaration.physical_width)),
            )
        else:
            low = evaluate(self.low_fidelity, samples, _channel="low")
        low_layout = observed_schema(low, low_declaration)
        performance = low.performance_deficit.copy()
        physical = low.physical_feasibility_deficit.copy()
        performance_validity = low_layout.performance_validity_column
        physical_validity = low_layout.physical_validity_column
        if high_declaration.performance_width is not None:
            performance, _, performance_validity = _align_validity_requirement(
                performance,
                np.empty((0, high_declaration.performance_width)),
                performance_validity,
                high_declaration.performance_validity_column,
                "performance",
            )
        if high_declaration.physical_width is not None:
            physical, _, physical_validity = _align_validity_requirement(
                physical,
                np.empty((0, high_declaration.physical_width)),
                physical_validity,
                high_declaration.physical_validity_column,
                "physical",
            )
        decision_evaluation = DesignEvaluation(performance, physical, low.metadata)
        if samples.shape[0] == 0:
            selected = np.zeros(0, dtype=bool)
        elif _decision_accepts_samples(self.decision):
            selected = cast(
                Callable[[FloatArray, DesignEvaluation], BoolArray],
                self.decision,
            )(samples, decision_evaluation)
        else:
            selected = cast(Callable[[DesignEvaluation], BoolArray], self.decision)(
                decision_evaluation
            )
        uncertain = np.asarray(selected)
        if uncertain.dtype != np.bool_:
            raise TypeError("multi-fidelity decision must return a Boolean mask")
        if uncertain.shape != (samples.shape[0],):
            raise ValueError("multi-fidelity decision must return shape (n_samples,)")
        raw_performance = _multifidelity_raw_evidence(low, low_layout, "performance")
        raw_physical = _multifidelity_raw_evidence(low, low_layout, "physical")
        high_output: object | None = None
        if np.any(uncertain):
            high = evaluate(self.high_fidelity, samples[uncertain], _channel="high")
            high_layout = observed_schema(high, high_declaration)
            performance, high_performance, performance_validity = _align_validity_requirement(
                performance,
                high.performance_deficit,
                performance_validity,
                high_layout.performance_validity_column,
                "performance",
            )
            physical, high_physical, physical_validity = _align_validity_requirement(
                physical,
                high.physical_feasibility_deficit,
                physical_validity,
                high_layout.physical_validity_column,
                "physical",
            )
            performance[uncertain] = high_performance
            physical[uncertain] = high_physical
            raw_performance[uncertain] = _multifidelity_raw_evidence(
                high, high_layout, "performance"
            )
            raw_physical[uncertain] = _multifidelity_raw_evidence(high, high_layout, "physical")
            high_output = high.metadata
        return DesignEvaluation(
            performance,
            physical,
            MultiFidelityOutput(
                uncertain,
                low.metadata,
                high_output,
                performance_validity,
                physical_validity,
                raw_performance_deficit=raw_performance,
                raw_physical_feasibility_deficit=raw_physical,
            ),
        )


def _multifidelity_raw_evidence(
    evaluation: DesignEvaluation, schema: EvaluationSchema, name: str
) -> FloatArray:
    """Resolve row-aligned ordinary deficits without a final validity requirement.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Original child result and metadata.
    schema : EvaluationSchema
        Observed child widths and validated final validity roles.
    name : {"performance", "physical"}
        Response group whose raw evidence is needed.

    Returns
    -------
    FloatArray
        Independent ordinary deficit matrix with one row per child sample.

    Raises
    ------
    ValueError
        If declared raw evidence has contradictory rows or ordinary widths.
    """
    values = (
        evaluation.performance_deficit
        if name == "performance"
        else evaluation.physical_feasibility_deficit
    )
    role = getattr(schema, f"{name}_validity_column")
    columns = values.shape[1] - int(role is not None)
    field = (
        "raw_performance_deficit" if name == "performance" else "raw_physical_feasibility_deficit"
    )
    metadata = evaluation.metadata
    raw = metadata.get(field) if isinstance(metadata, Mapping) else getattr(metadata, field, None)
    result = (
        values[:, :columns].copy()
        if raw is None
        else as_samples(raw, name=field, finite=False).copy()
    )
    if result.shape != (values.shape[0], columns) or np.any(np.isnan(result)):
        raise ValueError(f"{name} raw evidence must match child rows and ordinary widths")
    return result


def _align_validity_requirement(
    low: FloatArray,
    high: FloatArray,
    low_validity: int | None,
    high_validity: int | None,
    name: str,
) -> tuple[FloatArray, FloatArray, int | None]:
    """Align the explicitly tagged final validity column for one response group.

    The caller applies this function separately to performance and physical-feasibility deficits.
    Require matching ordinary requirement widths. If one result lacks the tagged validity column,
    append a neutral negative-infinity column.
    This keeps requirements aligned when detailed results replace approximate model rows."""
    for values, column in ((low, low_validity), (high, high_validity)):
        if column is not None and column != values.shape[1] - 1:
            raise ValueError(f"{name} model-validity requirement must be the final column")
    low_width = low.shape[1] - int(low_validity is not None)
    high_width = high.shape[1] - int(high_validity is not None)
    if low_width != high_width:
        raise ValueError(f"high- and low-fidelity {name} schemas differ")
    if low_validity is not None or high_validity is not None:
        if low_validity is None:
            low = np.column_stack((low, np.full(low.shape[0], -np.inf)))
        if high_validity is None:
            high = np.column_stack((high, np.full(high.shape[0], -np.inf)))
        return low, high, low_width
    return low, high, None


def score_threshold_decision(
    evaluation: DesignEvaluation,
    *,
    performance_threshold: float | tuple[float, float] | None = None,
    physical_threshold: float | tuple[float, float] | None = None,
    performance_lower_threshold: float | None = None,
    performance_upper_threshold: float | None = None,
    physical_lower_threshold: float | None = None,
    physical_upper_threshold: float | None = None,
    performance_deficit_weight: object | None = None,
    physical_deficit_weight: object | None = None,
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
        Separate performance and physical-deficit scoring functions and options. Cannot be combined
        with the standalone
        weight for the same deficit array. Threshold precedence stays unchanged.
    performance_calibration_status, physical_calibration_status : str or None
        Explicit evidence status from calibration. ``ObservedErrors`` requires
        its supplied score interval. ``None`` preserves ordinary threshold behavior.
    no_errors_observed_policy : {"conservative", "empirical"}, default="conservative"
        Select all rows when calibration found no errors, or apply a separately
        supplied empirical interval. An unavailable interval never implies trust.

    Returns
    -------
    numpy.ndarray
        Boolean uncertainty mask of shape ``(n_samples,)``.  A row is selected
        if either enabled score lies inside its inclusive band.

    Raises
    ------
    ValueError
        If thresholds are malformed, bounds are reversed, weights are invalid,
        or a threshold is enabled for a zero-column deficit family.
    """

    if no_errors_observed_policy not in ("conservative", "empirical"):
        raise ValueError("no_errors_observed_policy must be conservative or empirical")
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
    """Resolve symmetric/pair thresholds and explicit bound overrides."""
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
    """Coerce a real scalar while allowing either signed infinity."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 0 or np.isnan(array):
        raise ValueError(f"{name} must be a real scalar without NaN")
    return float(array)


def _validate_deficit_weight(weight: object, width: int, name: str) -> None:
    """Validate positive finite scalar or per-deficit weights."""
    values = np.asarray(weight, dtype=np.float64).reshape(-1)
    if values.size not in {1, width} or np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(
            f"{name} deficit weights must be positive, finite, and scalar or match its columns"
        )


@dataclass(frozen=True, slots=True, eq=False)
class CompensationScoring(ImmutableArrayRecord):
    """One scoring policy for compensation objectives and candidate rankings.

    Good/bad configured functions follow the core scorer input and result rules. Positive physical
    weights scale solver constraints. Satisfaction always uses the deficits
    themselves, independently of an arbitrary custom score sign.
    """

    performance_weight: object = 1.0
    physical_feasibility_weight: object = 1.0
    score_good: ScoreFunction | str | None = None
    score_bad: ScoreFunction | str | None = None
    score_good_options: ScoreOptions = None
    score_bad_options: ScoreOptions = None

    def score(self, evaluation: DesignEvaluation) -> float:
        """Return a candidate score, or positive infinity for rejection in either group."""
        policy = DeficitScoringPolicy(
            self.performance_weight,
            score_good=self.score_good,
            score_bad=self.score_bad,
            score_good_options=self.score_good_options,
            score_bad_options=self.score_bad_options,
        )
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
        Aligned performance and physical-feasibility deficits.
    score : float
        One ranking score or one score per row.
    optimizer_output : object | None
        Optional solver-specific optimization result data.
    """

    design: FloatArray
    evaluation: DesignEvaluation
    score: float
    optimizer_output: object | None = None


class CompensationOptimizer(Protocol):
    """Required interface for bounded B-space optimizers used by compensation evaluation.
    A space contains caller-fixed variables. B space contains variables adjusted to compensate for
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
        **options: object,
    ) -> CompensationOptimizationStep:
        """Optimize bounded B-space variables for a fixed A-space design."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class CompensationSampleResult(ImmutableArrayRecord):
    """Independently retained compensation data for one A-space row.

    A space contains fixed inputs. B space contains variables adjusted to compensate for those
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
    base_outputs_optimization : tuple[object | None, ...] | None
        Base-evaluator outputs retained during compensation optimization.
    base_output_optimal : object | None
        Base-evaluator output at the selected compensated design.
    """

    b_space_optimal: FloatArray | None
    performance_score_optimal: float | None
    number_initial_evaluations: int | None
    optimizer_outputs: tuple[object | None, ...] | None
    base_outputs_optimization: tuple[object | None, ...] | None
    base_output_optimal: object | None


@dataclass(frozen=True, slots=True, eq=False)
class CompensationEvaluationOutput(ImmutableArrayRecord):
    """Independently retained compensation evaluation metadata.

    A space contains fixed inputs. B space contains variables adjusted to compensate for those
    inputs.
    Fields with the ``optimal`` suffix retain the best examined candidate under the evaluator's
    ranking.
    Early satisfactory completion and local solver starts do not certify a local or global minimum.

    ``None`` means that a field was not requested.  Requested fields keep a
    correctly shaped empty array or tuple for an empty input batch, so disabled
    retention stays distinct from retained empty data.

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
    base_evaluator_output_optimization : tuple[tuple[object | None, ...], ...] | None
        Nested base-evaluator outputs from compensation optimization.
    base_evaluator_output_optimal : tuple[object | None, ...] | None
        Base-evaluator outputs at selected compensated designs.
    number_initial_evaluations : IntArray | None
        Initial evaluation count, or ``None`` when it was not retained.
    number_of_evaluations : IntArray
        Actual leaf-model rows per A-space row, always retained. Composite base
        evaluators contribute all submitted leaf rows. Cached evidence adds no work.
    final_evaluation_source : tuple[str, ...]
        Selected evidence source: initial, independently verified, or supplied function or object.
    """

    a_space_path_order: IntArray | None = None
    a_space_path_distance: FloatArray | None = None
    b_space_optimal: FloatArray | None = None
    performance_score_optimal: FloatArray | None = None
    optimization_method_output: tuple[tuple[object | None, ...], ...] | None = None
    base_evaluator_output_optimization: tuple[tuple[object | None, ...], ...] | None = None
    base_evaluator_output_optimal: tuple[object | None, ...] | None = None
    number_initial_evaluations: IntArray | None = None
    number_of_evaluations: IntArray = field(default_factory=lambda: np.empty(0, dtype=int))
    final_evaluation_source: tuple[str, ...] = ()
    model_work: ModelWorkSummary = field(default_factory=ModelWorkSummary)

    @property
    def samples(self) -> tuple[CompensationSampleResult, ...]:
        """Return the retained data grouped by sample for Python callers.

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
            if self.base_evaluator_output_optimization is None
            else len(self.base_evaluator_output_optimization),
            None
            if self.base_evaluator_output_optimal is None
            else len(self.base_evaluator_output_optimal),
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
                if self.base_evaluator_output_optimization is None
                else self.base_evaluator_output_optimization[index],
                None
                if self.base_evaluator_output_optimal is None
                else self.base_evaluator_output_optimal[index],
            )
            for index in range(number_samples)
        )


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
) -> CompensationOptimizationStep:
    """Minimize performance deficit score over bounded B-space variables.
    A space contains fixed inputs; B space contains the variables optimized for each fixed input.
    Sequential Least Squares Programming (SLSQP) solves local quadratic approximations with
    linearized constraints.

    Parameters
    ----------
    evaluate_b_space : callable
        Evaluates one B-space vector and returns a single-row evaluation.
    initial_design : numpy.ndarray, shape (n_b,)
        Initial B-space design.
    lower_bound, upper_bound : numpy.ndarray, shape (n_b,)
        Componentwise bounds.
    method : str, default="Sequential Least Squares Programming (SLSQP)"
        SciPy minimization method.  ``SLSQP`` supports the generated physical
        feasibility constraints.
    minimize_options : mapping, optional
        Options forwarded to :func:`scipy.optimize.minimize`.
    scoring : CompensationScoring, optional
        Scoped performance and physical scoring policy used throughout the solve.
    noisy_repeats : bool, default=False
        Disable exact-point cache reuse for explicitly noisy model evaluation.

    Returns
    -------
    CompensationOptimizationStep
        Returned solver candidate, its evaluation and score, and the raw SciPy result as
        ``optimizer_output``.
        The raw result retains termination evidence.
        A returned design alone does not certify feasibility or convergence.
        If every B coordinate is fixed, return its evaluation without calling SciPy;
        ``optimizer_output`` is ``None``.

    Notes
    -----
    Physical deficits are supplied to SciPy with the ``-deficit >= 0`` sign convention.
    Signed-infinity deficits use finite solver residuals. A separate unweighted inequality rejects
    known model failures.
    Unless ``noisy_repeats`` is True, the latest point's identical byte representation reuses its
    evaluation.
    Evaluating another point replaces this one-point cache. Objective and constraint queries can
    therefore share model work.
    :class:`CompensationEvaluator` separately retains exact-point evidence across multiple B designs
    for each fixed A design.
    Its owned evidence is also bypassed for noisy repeats.

    Sequential Least Squares Programming solves local quadratic models with linearized constraints.
    Its final candidate does not certify a global optimum.
    Inspect the raw solver outcome and actual deficits together.
    """

    scoring = CompensationScoring() if scoring is None else scoring
    cache: dict[bytes, tuple[DesignEvaluation, float]] = {}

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
        """
        point = np.asarray(value, dtype=float)
        key = point.tobytes()
        if noisy_repeats or key not in cache:
            result = evaluate_b_space(point)
            cache.clear()
            cache[key] = result, scoring.score(result)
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
            Aggregate performance-deficit score cached for the candidate.
        """
        result, score = evaluated(value)
        return 1.0 if np.any(result.model_rejected) else score

    initial_evaluation, _ = evaluated(initial_design)
    constraints: list[dict[str, object]] = []
    if initial_evaluation.physical_feasibility_deficit.shape[1]:
        width = initial_evaluation.physical_feasibility_deficit.shape[1]
        _validate_deficit_weight(scoring.physical_feasibility_weight, width, "physical")
        physical_weight = np.broadcast_to(
            np.asarray(scoring.physical_feasibility_weight, dtype=float).reshape(-1), (width,)
        )

        def physical_constraint(value: FloatArray) -> FloatArray:
            """Supply finite neutral residuals for inactive physical requirements."""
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
        """Reject known model failures with a permanent, unweighted SciPy inequality."""
        result, _ = evaluated(value)
        return -1.0 if np.any(result.model_rejected) else 1.0

    constraints.append({"type": "ineq", "fun": rejection_constraint})
    if np.all(lower_bound == upper_bound):
        final, score = evaluated(lower_bound)
        return CompensationOptimizationStep(lower_bound, final, score)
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
    return CompensationOptimizationStep(design, final_evaluation, score, optimized)


def _minimum_distance_path(
    samples: FloatArray,
    *,
    number_initial_points: int | None = 1,
    normalize_dimensions: bool = True,
    metric: str | Callable[[np.ndarray, np.ndarray], float] = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    maximum_initial_points: int = 256,
    degenerate_distance_policy: str = "error",
) -> tuple[np.ndarray, FloatArray]:
    """Choose a nearest-neighbour path with the smallest maximum segment.
    The greedy path repeatedly visits the nearest remaining point.
    Its quadratic work grows with the square of the number of points per tested start.
    A pseudoinverse supplies an inverse-like matrix when ordinary covariance inversion is
    unavailable.

    Parameters
    ----------
    samples : numpy.ndarray, shape (n_samples, n_dimensions)
        Points to order.
    number_initial_points : int or None, default=1
        Number of leading rows tried as path starts; ``None`` tries every row.
    normalize_dimensions : bool, default=True
        Scale each nonconstant dimension to unit range before distance calls.
    metric : str or callable, default="euclidean"
        Metric accepted by :func:`scipy.spatial.distance.cdist`.
    distance_options : mapping, optional
        Additional keyword arguments passed to ``cdist``. Missing V/VI for
        scaled metrics are estimated once from all path coordinates.
    maximum_initial_points : int, default=256
        Hard cap on starting rows tried by the quadratic-time greedy path.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit policy for singular pooled scale or covariance estimates.

    Returns
    -------
    order : numpy.ndarray, shape (n_samples,)
        Zero-based visit order.
    distance : numpy.ndarray, shape (n_samples,)
        Segment length entering each row; the first entry is zero.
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
        raise ValueError("a_space_order_passes must be a positive integer or None")
    number_initial_points = min(number_initial_points, number_samples)
    if number_initial_points > maximum_initial_points:
        raise ValueError(
            f"A-space path requests {number_initial_points:,} starting points; the configured "
            f"limit is {maximum_initial_points:,}"
        )
    points = np.asarray(samples, dtype=np.float64)
    if normalize_dimensions and points.shape[1]:
        # Scale wide intervals before subtraction. Constant coordinates stay zero.
        points = Box(np.min(points, axis=0), np.max(points, axis=0)).unit_coordinates(points)
    metric_options = dict(distance_options or {})
    if isinstance(metric, str) and number_samples > 1:
        metric, metric_options = prepare_distance_metric(
            points,
            metric,
            metric_options,
            degenerate_distance_policy=degenerate_distance_policy,
        )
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
            current_distances = cdist(
                points[current : current + 1],
                points,
                metric=metric,
                **metric_options,
            )[0]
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


@dataclass(slots=True, eq=False)
class CompensationEvaluator:
    """Select compensating B-space variables for each fixed A-space design.

    The class intentionally exposes its persistent precomputed sample because
    enabling ``append_new_closest`` makes evaluation stateful, mirroring the
    original compensation workflow while keeping those changes explicit.

    The Boolean ``a_space_mask`` partitions the full design vector: true
    entries are supplied by callers (A space), false entries are optimized (B
    space). Bounds may cover full design space or B space only. In the latter
    case A-space bounds are unavailable. Fixed B coordinates are permitted.
    Evaluation
    accepts A-space rows by default, or full-space rows when
    ``accept_full_space_sample`` is enabled, and always returns one deficit row
    per input row in original order.

    For each A design, construct B starts from enabled nearby, current, given, center, and
    additional sources.
    By default, initial evaluation stops at the first satisfying, physically feasible start and
    skips solving.
    Otherwise, rank evaluated starts by satisfaction of both requirement groups, physical
    feasibility, then lower performance score.
    Try at most ``maximum_optimizations`` solver starts for this A row.
    Stop after the first solver result that meets performance and physical requirements.
    Select the best examined initial or solver candidate using the same ranking.
    The returned deficits and ``optimal`` fields describe this selected evidence, not a certified
    local or global minimum.
    A returned violation means the search did not find satisfying compensation.
    It does not prove infeasibility.

    Nearby cached full designs supply B coordinates as initial guesses, called warm starts.
    Re-evaluate each reused B design at the current fixed A design before deciding whether it
    satisfies requirements.
    Nearby solutions can be useful when compensation varies smoothly with A, but proximity does not
    prove satisfaction.
    Fewer nearby starts or solver starts can save work while changing the selected design and its
    score.
    Disabling the initial shortcut still permits early stopping after a solver result meets both
    requirement groups.

    For each fixed A design, store model evaluations under their B-design input key. Reusing an
    evaluation for an identical B design is memoization. This owned evidence covers multiple points
    within that A row.
    The nearest-start store is a separate cache of candidate designs, not reusable evaluations at a
    changed A design.
    Noisy repeats bypass evaluation memoization. Enabling ``append_new_closest`` persists the
    updated nearest-start store.

    Attributes
    ----------
    base_evaluator : DesignEvaluator
        Full-design evaluator used for A/B compensation trials.
    a_space_mask : BoolArray
        Boolean full-design mask; true columns belong to caller-supplied A space.
    design_space_lower : FloatArray
        Finite vector with shape ``(n_variables,)`` or ``(n_b,)``. Use full-design order or
        increasing B-column order.
        B-only bounds leave A-space bounds unavailable. Scalars do not broadcast across several B
        variables.
    design_space_upper : FloatArray
        Finite upper-bound vector with the same shape and coordinate scope as
        ``design_space_lower``.
        Require lower bounds at or below upper bounds. Equal B endpoints fix that B coordinate.
    b_space_initial_design : FloatArray | None
        Optional initial vector for optimized B-space variables.  A full-design
        vector is accepted as well and is split by ``a_space_mask``, its A-space
        part being exposed through ``a_space_initial_design``.
    optimizer : Callable[..., CompensationOptimizationStep]
        Bounded optimization strategy for the compensating B variables.
    optimizer_options : Mapping[str, object]
        Keyword arguments forwarded to the bounded optimizer.
    a_space_order_passes : int | None, default=1
        Number of leading A-space rows tried as nearest-neighbor path starts; ``None`` tries all
        within the cap.
        Choose the tried greedy path with the smallest maximum segment. More starts add path work
        and can change traversal.
    maximum_a_space_path_starts : int
        Hard cap on path starting rows, including explicit all-start mode.
    a_space_normalize_dimensions : bool
        Whether A-space path distances use unit-range coordinates.
    a_space_distance_metric : str | Callable[[np.ndarray, np.ndarray], float]
        Distance metric accepted by ``scipy.spatial.distance.cdist``.
    a_space_distance_options : Mapping[str, object]
        Keyword arguments forwarded to the A-space distance metric.
    a_space_degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}
        Explicit fallback for singular pooled A-space metrics. Path estimates
        use the normalized path population; closest-start estimates use all
        raw input A coordinates and initial cache coordinates once per call.
    accept_full_space_sample : bool
        Whether a sample spanning the full compensation space may be accepted.
    use_closest_evaluated : bool, default=True
        Use B coordinates from nearby cached A/B designs as warm starts. Their deficits are
        evaluated at the current A design.
    use_sample_current : bool
        Whether the current sample is included among compensation candidates.
    use_given_initial : bool
        Whether the configured B-space initial design is tried.
    use_b_space_center : bool
        Whether the B-space bound center is tried as an initial design.
    skip_optimization_if_feasible : bool, default=True
        Stop initial evaluation and skip solving at the first performance-satisfying, physically
        feasible B start.
        False evaluates all starts first.
        The solver-start loop still stops when it finds compensation that meets performance and
        physical requirements.
    maximum_optimizations : int | None, default=None
        Solver-start cap for each input A row. Zero considers initial designs only.
        ``None`` allows every ranked start, subject to early stopping after satisfying both groups
        and ``model_work``.
        This is not a model-row cap; one solver start can evaluate many model rows.
    maximum_closest_evaluated : int | None, default=None
        Nearby cached designs considered as starts for each A row. Zero disables this source;
        ``None`` uses all cached rows.
    include_bad_in_closest : bool
        Whether unsuccessful optimized designs enter the nearest-design cache.
    append_new_closest : bool, default=False
        Persist the updated nearest-start store in ``precomputed_optimal_sample``.
        Successful selected rows enter that store; ``include_bad_in_closest`` also permits
        unsuccessful rows.
    save_a_space_path_order : bool
        Whether A-space traversal order is retained in evaluator output.
    save_a_space_path_distance : bool
        Whether distances along the A-space traversal are retained in evaluator output.
    save_b_space_optimal : bool
        Whether selected compensated designs are retained.
    save_performance_score_optimal : bool
        Whether performance scores at selected designs are retained.
    save_optimization_method_output : bool
        Whether raw compensation-optimizer outputs are retained.
    save_base_evaluator_output_optimization : bool
        Whether base-evaluator outputs during optimization are retained.
    save_base_evaluator_output_optimal : bool
        Whether base-evaluator outputs at selected designs are retained.
    save_number_initial_evaluations : bool
        Whether per-sample initial evaluation counts are retained.
    precomputed_optimal_sample : FloatArray | None
        Full-design rows with shape ``(n_cached, n_variables)`` that seed the nearest-start store.
        With ``use_closest_evaluated``, nearby A rows supply B starts that are evaluated at the
        current A design.
        Cached rows supply starts. They can trigger the enabled initial shortcut if their current-A
        deficits satisfy both requirement groups.
    additional_initial_designs : FloatArray | None
        Additional B-space starting rows tried for every A-space point.
    component_index : Sequence[Sequence[int]] | None
        Optional full-design component partition, given as zero-based variable
        indices per component.  It is remapped into A-space coordinates by
        ``a_space_component_index`` for downstream component solution space optimization (SSO).
    scoring : CompensationScoring
        One policy for initial ranking, built-in objective, final ranking and
        retained score. Satisfaction checks use deficits independently of scores.
        For the native optimizer, including ``functools.partial`` configuration,
        this policy overrides optimizer-bound scoring options.
    use_additional_initial : bool, default=True
        Enable the additional-start source independently of the given start.
    noisy_repeats : bool, default=False
        Retain repeated starts and disable built-in optimizer cache reuse.
        This setting also overrides the native optimizer's bound repeat policy.
    verify_optimizer_evaluation : bool, default=True
        Resolve each returned design against owned base-model evidence before
        decisions. Identical repeatable designs reuse owned evidence;
        new designs are evaluated. False trusts the supplied function or object's evidence.
    maximum_cached_designs : int or None, default=1024
        Bound closest-design storage, discarding oldest rows when full. ``None``
        explicitly permits unbounded retention. Repeatable mode deduplicates.
    requirement_widths : tuple[int, int] or None
        Declared performance/physical column counts, validated against each
        result. An optional base ``get_channel_schema()`` supplies otherwise
        unknown widths and final validity roles. Empty batches preserve declared
        or previously observed widths without base-model work.
    model_work : ModelWorkPolicy
        Operation-total actual base rows across initial/solver/verification
        trials. The policy is independent of optional output retention.
    _a_indices : np.ndarray
        Derived zero-based full-design columns belonging to A space.
    _b_indices : np.ndarray
        Derived zero-based full-design columns belonging to B space.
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
    a_space_order_passes: int | None = 1
    maximum_a_space_path_starts: int = 256
    a_space_normalize_dimensions: bool = True
    a_space_distance_metric: str | Callable[[np.ndarray, np.ndarray], float] = "euclidean"
    a_space_distance_options: Mapping[str, object] = field(default_factory=dict)
    a_space_degenerate_distance_policy: str = "error"
    accept_full_space_sample: bool = False
    use_closest_evaluated: bool = True
    use_sample_current: bool = True
    use_given_initial: bool = True
    use_b_space_center: bool = True
    skip_optimization_if_feasible: bool = True
    maximum_optimizations: int | None = None
    maximum_closest_evaluated: int | None = None
    include_bad_in_closest: bool = False
    append_new_closest: bool = False
    save_a_space_path_order: bool = False
    save_a_space_path_distance: bool = False
    save_b_space_optimal: bool = False
    save_performance_score_optimal: bool = False
    save_optimization_method_output: bool = False
    save_base_evaluator_output_optimization: bool = False
    save_base_evaluator_output_optimal: bool = False
    save_number_initial_evaluations: bool = False
    precomputed_optimal_sample: FloatArray | None = None
    additional_initial_designs: FloatArray | None = None
    component_index: Sequence[Sequence[int]] | None = None
    scoring: CompensationScoring = field(default_factory=CompensationScoring)
    use_additional_initial: bool = True
    noisy_repeats: bool = False
    verify_optimizer_evaluation: bool = True
    maximum_cached_designs: int | None = 1024
    requirement_widths: tuple[int, int] | None = None
    model_work: ModelWorkPolicy = field(default_factory=ModelWorkPolicy)
    model_work_is_composite: ClassVar[bool] = True
    _a_indices: np.ndarray = field(init=False, repr=False)
    _b_indices: np.ndarray = field(init=False, repr=False)
    _a_space_initial_design: FloatArray | None = field(init=False, repr=False, default=None)
    _full_space_bounds: bool = field(init=False, repr=False, default=True)
    _observed_requirement_widths: tuple[int, int] | None = field(
        init=False, repr=False, default=None
    )

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        if not isinstance(self.model_work, ModelWorkPolicy):
            raise TypeError("model_work must be ModelWorkPolicy")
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
            raise ValueError("bounds must cover either full space or B space")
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
            or self.maximum_cached_designs < 1
        ):
            raise ValueError("maximum_cached_designs must be a positive integer or None")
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
        if self.a_space_order_passes is not None and (
            isinstance(self.a_space_order_passes, bool)
            or not isinstance(self.a_space_order_passes, int)
            or self.a_space_order_passes <= 0
        ):
            raise ValueError("a_space_order_passes must be a positive integer or None")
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
            "verify_optimizer_evaluation",
            "skip_optimization_if_feasible",
            "include_bad_in_closest",
            "append_new_closest",
            "save_a_space_path_order",
            "save_a_space_path_distance",
            "save_b_space_optimal",
            "save_performance_score_optimal",
            "save_optimization_method_output",
            "save_base_evaluator_output_optimization",
            "save_base_evaluator_output_optimal",
            "save_number_initial_evaluations",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        self.optimizer_options = dict(self.optimizer_options)
        self.a_space_distance_options = dict(self.a_space_distance_options)
        if self.a_space_degenerate_distance_policy not in ("error", "euclidean", "pseudoinverse"):
            raise ValueError(
                "a_space_degenerate_distance_policy must be error, euclidean, or pseudoinverse"
            )
        for starts in (self.b_space_initial_design, self.additional_initial_designs):
            if starts is not None:
                self._validate_b_design(starts)
        if self.precomputed_optimal_sample is not None:
            self._validate_b_design(self.precomputed_optimal_sample[:, self._b_indices])
            if self.maximum_cached_designs is not None:
                self.precomputed_optimal_sample = self.precomputed_optimal_sample[
                    -self.maximum_cached_designs :
                ].copy()

    @property
    def a_space_lower_bound(self) -> FloatArray | None:
        """Return lower bounds for variables selected into A space.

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
        """Return upper bounds for variables selected into A space.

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

        Returns
        -------
        FloatArray | None
            Initial values of the A-space variables, or ``None`` when the
            configured initial design covered the B space only.
        """
        return self._a_space_initial_design

    @property
    def a_space_component_index(self) -> tuple[tuple[int, ...], ...]:
        """Return the configured component partition expressed in A-space columns.

        Full-design variable indices are converted to their position among the
        A-space variables; indices that belong to the optimized B space are
        dropped, as are components left without any A-space variable.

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
        """Return lower bounds for variables optimized in B space.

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
        """Return upper bounds for variables optimized in B space.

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
        """Interleave A- and B-space vectors into one full design vector."""
        design = np.empty(self.a_space_mask.size, dtype=float)
        design[self._a_indices] = a_space
        design[self._b_indices] = b_space
        return design

    def get_channel_schema(self) -> EvaluationSchema:
        """Declare compensation widths and preserve known base validity roles.

        Returns
        -------
        EvaluationSchema
            Explicit requirement widths, known base widths, or previously observed
            widths, in that order. Unknown groups remain ``None``.

        Notes
        -----
        Querying the base declaration performs no model evaluation. Validity roles
        describe the same retained deficit columns as the base evaluator.
        """
        base = evaluator_schema(self.base_evaluator, None)
        widths: list[int | None] = []
        roles: list[int | None] = []
        for index, name in enumerate(("performance", "physical")):
            base_width = getattr(base, f"{name}_width")
            width = (
                self.requirement_widths[index]
                if self.requirement_widths is not None
                else base_width
            )
            if width is None and self._observed_requirement_widths is not None:
                width = self._observed_requirement_widths[index]
            widths.append(width)
            roles.append(getattr(base, f"{name}_validity_column") if width == base_width else None)
        return EvaluationSchema(widths[0], widths[1], roles[0], roles[1])

    def _evaluate_pair(self, a_space: FloatArray, b_space: FloatArray) -> DesignEvaluation:
        """Evaluate one assembled A/B pair as a single-row design batch."""
        full = self._full_design(a_space, b_space)[None, :]
        result = evaluate(self.base_evaluator, full)
        observed_schema(result, self.get_channel_schema())
        widths = (result.performance_deficit.shape[1], result.physical_feasibility_deficit.shape[1])
        expected = self.requirement_widths or self._observed_requirement_widths
        if expected is not None and widths != expected:
            raise ValueError("base evaluator deficits differ from requirement_widths")
        self._observed_requirement_widths = widths
        return result

    def _validate_b_design(self, design: FloatArray) -> None:
        """Reject compensation designs with NaN values, infinite values, or coordinates outside the
        domain.
        """
        if (
            not np.all(np.isfinite(design))
            or np.any(design < self.b_space_lower_bound)
            or np.any(design > self.b_space_upper_bound)
        ):
            raise ValueError("B-space design must lie within B-space bounds")

    @staticmethod
    def _satisfying(evaluation: DesignEvaluation) -> bool:
        """Return performance satisfaction independently of custom score sign."""
        return bool(np.all(evaluation.performance_deficit <= 0))

    @staticmethod
    def _feasible(evaluation: DesignEvaluation) -> bool:
        """Require a usable model result and satisfied physical constraints for one row."""
        return bool(
            not np.any(evaluation.model_rejected)
            and np.all(evaluation.physical_feasibility_deficit <= 0)
        )

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Select compensating B-space variables for each supplied A design.

        A space contains caller-fixed inputs. B space contains variables adjusted to compensate for
        them.
        The default shortcut stops at the first satisfying, physically feasible initial B design.
        Otherwise, rank evaluated starts and try the configured per-A-row number of solver starts.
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
            Metadata is :class:`CompensationEvaluationOutput`; each optional field is ``None``
            unless its save flag is enabled.
            The ``optimal`` fields retain selected evidence, without a local or global minimum
            certificate.
            Returned violations do not prove that no satisfying B design exists.

        Raises
        ------
        ValueError
            If sample dimensionality is invalid, no initial B-space design can
            be constructed, or a caller-supplied optimizer violates its shape
            input and result rules.
        """
        with _model_work_operation(self.model_work) as budget:
            result = self._evaluate(samples, budget)
            return replace(
                result,
                metadata=replace(
                    cast(CompensationEvaluationOutput, result.metadata), model_work=budget.summary()
                ),
            )

    def _evaluate(self, samples: FloatArray, budget: _ModelWorkBudget) -> DesignEvaluation:
        """Evaluate aligned compensation rows and attribute actual nested model work.

        Parameters
        ----------
        samples : FloatArray
            A-space or explicitly enabled full-design rows.
        budget : _ModelWorkBudget
            Shared operation counter. Its change around each base query includes
            every leaf model in a composed evaluator. Cached evidence adds no work.

        Returns
        -------
        DesignEvaluation
            Deficits and per-A-row actual model counts in input order.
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
            schema = self.get_channel_schema()
            if schema.performance_width is None or schema.physical_width is None:
                raise ValueError("empty compensation evaluation requires requirement_widths")
            widths = (schema.performance_width, schema.physical_width)
            return DesignEvaluation(
                np.empty((0, widths[0])),
                np.empty((0, widths[1])),
                CompensationEvaluationOutput(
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
                    base_evaluator_output_optimization=(
                        () if self.save_base_evaluator_output_optimization else None
                    ),
                    base_evaluator_output_optimal=(
                        () if self.save_base_evaluator_output_optimal else None
                    ),
                    number_initial_evaluations=(
                        np.empty(0, dtype=int) if self.save_number_initial_evaluations else None
                    ),
                ),
            )

        path_order, path_distance = _minimum_distance_path(
            a_samples,
            number_initial_points=self.a_space_order_passes,
            normalize_dimensions=self.a_space_normalize_dimensions,
            metric=self.a_space_distance_metric,
            distance_options=self.a_space_distance_options,
            maximum_initial_points=self.maximum_a_space_path_starts,
            degenerate_distance_policy=self.a_space_degenerate_distance_policy,
        )
        performance_rows: list[FloatArray | None] = [None] * a_samples.shape[0]
        physical_rows: list[FloatArray | None] = [None] * a_samples.shape[0]
        sample_results: list[CompensationSampleResult | None] = [None] * a_samples.shape[0]
        evaluation_counts = np.zeros(a_samples.shape[0], dtype=int)
        final_sources = ["initial"] * a_samples.shape[0]
        initial_cached = (
            np.empty((0, self.a_space_mask.size), dtype=float)
            if self.precomputed_optimal_sample is None
            else self.precomputed_optimal_sample.copy()
        )
        cached_designs = list(initial_cached)
        closest_metric = self.a_space_distance_metric
        closest_options = dict(self.a_space_distance_options)
        if (
            self.use_closest_evaluated
            and isinstance(closest_metric, str)
            and (initial_cached.shape[0] > 0 or a_samples.shape[0] > 1)
        ):
            closest_metric, closest_options = prepare_distance_metric(
                np.vstack((a_samples, initial_cached[:, self._a_indices])),
                closest_metric,
                closest_options,
                degenerate_distance_policy=self.a_space_degenerate_distance_policy,
            )
        optimizer_options = dict(self.optimizer_options)
        native_optimizer = self.optimizer
        while isinstance(native_optimizer, partial):
            native_optimizer = native_optimizer.func
        if native_optimizer is scipy_compensation_optimizer:
            optimizer_options["scoring"] = self.scoring
            optimizer_options["noisy_repeats"] = self.noisy_repeats
        b_space_center = (
            Box(self.b_space_lower_bound, self.b_space_upper_bound).interpolate(
                np.full((1, self._b_indices.size), 0.5)
            )[0]
            if self.use_b_space_center
            else None
        )

        for original_index in path_order:
            a_current = a_samples[original_index]
            starts: list[FloatArray] = []
            if self.use_closest_evaluated and cached_designs:
                cached = np.vstack(cached_designs)
                distances = cdist(
                    a_current[None, :],
                    cached[:, self._a_indices],
                    metric=closest_metric,
                    **closest_options,
                )[0]
                if (
                    self.maximum_closest_evaluated is not None
                    and self.maximum_closest_evaluated < distances.size
                ):
                    limit = self.maximum_closest_evaluated
                    if limit == 0:
                        indices = np.empty(0, dtype=int)
                    else:
                        indices = np.argsort(distances, kind="stable")[:limit]
                else:
                    indices = np.argsort(distances, kind="stable")
                starts.extend(cached[indices][:, self._b_indices])
            if current_b is not None and self.use_sample_current:
                starts.append(current_b[original_index])
            if self.use_given_initial and self.b_space_initial_design is not None:
                starts.append(self.b_space_initial_design)
            if b_space_center is not None:
                starts.append(b_space_center)
            if self.use_additional_initial and self.additional_initial_designs is not None:
                starts.extend(self.additional_initial_designs)
            unique_starts: list[FloatArray] = []
            for start in starts:
                start = np.asarray(start, dtype=float)
                self._validate_b_design(start)
                if self.noisy_repeats or not any(
                    np.array_equal(start, existing) for existing in unique_starts
                ):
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
                """Count every actual base row at the owned model boundary."""
                point = np.asarray(b_design, dtype=float)
                if point.shape != (self._b_indices.size,):
                    raise ValueError("compensation evaluation requires one B-space vector")
                self._validate_b_design(point)
                key = tuple(float(value) for value in point)
                if not self.noisy_repeats and key in owned_cache:
                    return owned_cache[key]
                before_work = budget.summary().total_rows
                result = self._evaluate_pair(a_design, point)
                evaluation_counts[row_index] += budget.summary().total_rows - before_work
                if not self.noisy_repeats:
                    owned_cache[key] = result
                return result

            for start in unique_starts:
                result = evaluate_current(start)
                candidate = CompensationOptimizationStep(
                    start.copy(), result, self.scoring.score(result)
                )
                initial_candidates.append(candidate)
                if (
                    self._satisfying(result)
                    and self._feasible(result)
                    and self.skip_optimization_if_feasible
                ):
                    fulfilling = candidate
                    break

            optimizer_outputs: list[object | None] = []
            optimization_base_outputs: list[object | None] = []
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
                        **optimizer_options,
                    )
                    if optimized.design.shape != (self._b_indices.size,):
                        raise ValueError(
                            "compensation optimizer returned a B-space design with wrong shape"
                        )
                    if (
                        np.any(~np.isfinite(optimized.design))
                        or np.any(optimized.design < self.b_space_lower_bound)
                        or np.any(optimized.design > self.b_space_upper_bound)
                    ):
                        raise ValueError(
                            "compensation optimizer design must lie within B-space bounds"
                        )
                    normalized = (
                        evaluate_current(optimized.design)
                        if self.verify_optimizer_evaluation
                        else coerce_evaluation(optimized.evaluation, 1)
                    )
                    observed_schema(normalized, self.get_channel_schema())
                    optimized = CompensationOptimizationStep(
                        optimized.design,
                        normalized,
                        self.scoring.score(normalized),
                        optimized.optimizer_output,
                    )
                    optimized_candidates.append(optimized)
                    if self.save_optimization_method_output:
                        optimizer_outputs.append(optimized.optimizer_output)
                    if self.save_base_evaluator_output_optimization:
                        optimization_base_outputs.append(optimized.evaluation.metadata)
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
                final_sources[original_index] = (
                    "verified" if self.verify_optimizer_evaluation else "collaborator"
                )
            sample_results[original_index] = CompensationSampleResult(
                best.design.copy() if self.save_b_space_optimal else None,
                best.score if self.save_performance_score_optimal else None,
                len(initial_candidates) if self.save_number_initial_evaluations else None,
                tuple(optimizer_outputs) if self.save_optimization_method_output else None,
                tuple(optimization_base_outputs)
                if self.save_base_evaluator_output_optimization
                else None,
                best.evaluation.metadata if self.save_base_evaluator_output_optimal else None,
            )
            successful = self._satisfying(best.evaluation) and self._feasible(best.evaluation)
            if successful or self.include_bad_in_closest:
                full = self._full_design(a_current, best.design)
                if self.noisy_repeats or not any(
                    np.array_equal(full, existing) for existing in cached_designs
                ):
                    cached_designs.append(full)
                    if self.maximum_cached_designs is not None:
                        cached_designs = cached_designs[-self.maximum_cached_designs :]

        if self.append_new_closest and cached_designs:
            self.precomputed_optimal_sample = np.vstack(cached_designs)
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
            CompensationEvaluationOutput(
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
                base_evaluator_output_optimization=(
                    tuple(
                        cast(
                            tuple[object | None, ...],
                            item.base_outputs_optimization,
                        )
                        for item in retained_results
                    )
                    if self.save_base_evaluator_output_optimization
                    else None
                ),
                base_evaluator_output_optimal=(
                    tuple(item.base_output_optimal for item in retained_results)
                    if self.save_base_evaluator_output_optimal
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
            ),
        )
