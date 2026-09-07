"""Evaluation normalization, deficit scoring, and evaluator adapters.

SSO algorithms consume :class:`~designopt.core.DesignEvaluation` objects with
sample-major performance and physical-feasibility deficit matrices.  This
module normalizes several convenient evaluator result forms to that contract
and provides mapping, surrogate, multi-fidelity, and compensation adapters.
A deficit at or below zero satisfies its requirement; positive values denote
violations.  Empty matrices of shape ``(n_samples, 0)`` represent the verified
absence of that requirement type, whereas ``None`` is reserved for optional
metadata or data that was not retained.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol, cast, runtime_checkable

import numpy as np
from scipy.optimize import Bounds, minimize
from scipy.spatial.distance import cdist

from designopt.core import BottomUpMapping, CallableMapping, MappingResult, SurrogateMapping
from designopt.core import deficit_to_label_score as deficit_to_label_score
from designopt.core import measure_to_deficit as measure_to_deficit
from designopt.core import requirement_space_labels as requirement_space_labels
from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.mapping import Predictor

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
    """Protocol for sample-major design evaluators returning portable data."""

    def evaluate(self, samples: FloatArray) -> object:
        """Evaluate candidate data using the enclosing workflow contract.

        Parameters
        ----------
        samples : FloatArray
            Sample-major values; the leading dimension indexes samples.

        Returns
        -------
        object
            Evaluator-specific outputs whose leading dimension aligns with ``samples``.
        """
        ...


def coerce_evaluation(value: object, number_samples: int) -> DesignEvaluation:
    """Convert a supported evaluator result to :class:`DesignEvaluation`.

    Parameters
    ----------
    value : object
        A ``DesignEvaluation``; a two- or three-item tuple containing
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
        If a tuple has the wrong arity or the result has the wrong row count.
    """

    if isinstance(value, DesignEvaluation):
        result = value
    elif isinstance(value, tuple):
        if len(value) not in (2, 3):
            raise ValueError("evaluator tuples must contain two or three values")
        result = DesignEvaluation(
            np.asarray(value[0], dtype=float),
            np.asarray(value[1], dtype=float),
            None if len(value) == 2 else value[2],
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
            np.asarray(performance, dtype=float),
            np.asarray(physical, dtype=float),
            output,
        )
    if result.performance_deficit.shape[0] != number_samples:
        raise ValueError("evaluator returned the wrong number of sample rows")
    return result


def _attribute(value: object, *names: str) -> object:
    """Return the first available named attribute or reject the result form."""
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    raise TypeError(f"evaluator result lacks any of {names!r}")


def evaluate(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    samples: FloatArray,
) -> DesignEvaluation:
    """Evaluate samples through an evaluator object or ordinary callable.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Object with ``evaluate(samples)`` or callable accepting the same
        sample-major matrix.
    samples : numpy.ndarray, shape (n_samples, n_variables)
        Designs to evaluate.

    Returns
    -------
    DesignEvaluation
        Coerced deficits with exactly ``n_samples`` rows.
    """

    raw = evaluator.evaluate(samples) if hasattr(evaluator, "evaluate") else evaluator(samples)
    return coerce_evaluation(raw, samples.shape[0])


def label_evaluation(
    evaluation: DesignEvaluation,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
) -> DesignLabels:
    """Derive aligned labels and scores from requirement deficits.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Performance and physical-feasibility deficit matrices.
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule combining good performance and physical feasibility into
        acceptable and useful masks.

    Returns
    -------
    DesignLabels
        One-dimensional arrays aligned with evaluation rows.
    """

    good, score = deficit_to_label_score(evaluation.performance_deficit)
    feasible, _ = deficit_to_label_score(evaluation.physical_feasibility_deficit)
    acceptable, useful = requirement_space_labels(requirement_space, good, feasible)
    return DesignLabels(score, good, feasible, acceptable, useful)


@dataclass(frozen=True, slots=True)
class MeasureDeficitOptions(ImmutableArrayRecord):
    """Normalization and weighting controls passed to ``measure_to_deficit``.

    Scalars broadcast across measure columns.  Array values must be compatible
    with the mapping's response width.  ``normalize_with_measure`` chooses
    measure-derived rather than limit-derived normalization.

    Attributes
    ----------
    normalization_factor : object
        Scalar or per-measure divisor used to scale requirement deficits.
    weight : object
        Positive scalar or per-measure weight applied to normalized deficits.
    weight_lower_limit : object | None
        Lower limit, scalar or aligned by variable/requirement.
    weight_upper_limit : object | None
        Upper limit, scalar or aligned by variable/requirement.
    normalize_with_measure : bool
        Whether deficits are normalized by the corresponding region measure.
    """

    normalization_factor: object = np.nan
    weight: object = 1.0
    weight_lower_limit: object | None = None
    weight_upper_limit: object | None = None
    normalize_with_measure: bool = False

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        if not isinstance(self.normalize_with_measure, bool):
            raise TypeError("normalize_with_measure must be a boolean")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class MappingEvaluationOutput(ImmutableArrayRecord):
    """Measures, normalization factors, and mapping-specific metadata.

    Measure and normalization arrays are sample major.  A missing requirement
    family is represented by an array with zero columns.  Mapping metadata may
    be ``None``.

    Attributes
    ----------
    performance_measure : FloatArray
        Per-sample performance-space measure returned by the mapping evaluator.
    physical_feasibility_measure : FloatArray
        Per-sample physical-feasibility measure returned by the mapping evaluator.
    bottom_up_mapping_output : object | None
        Raw auxiliary output returned by the bottom-up mapping callback.
    performance_normalization_factor : FloatArray
        Per-performance-column normalization factors used in this evaluation.
    physical_feasibility_normalization_factor : FloatArray
        Per-feasibility-column normalization factors used in this evaluation.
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


@dataclass(frozen=True, slots=True)
class MappingEvaluator(ImmutableArrayRecord):
    """Evaluate a bottom-up mapping against performance and physical limits.

    Ordinary callables follow the same contract as :class:`CallableMapping`:
    they may return a performance array, ``(performance, physical)`` or
    ``(performance, physical, metadata)``.  Wrapping a callable explicitly is
    useful when it needs parameters, a separate feasibility function, or a
    default feasibility measure.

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

    mapping: BottomUpMapping | Callable[[FloatArray], object]
    performance_lower: float | FloatArray = -np.inf
    performance_upper: float | FloatArray = 0.0
    physical_lower: float | FloatArray = -np.inf
    physical_upper: float | FloatArray = 0.0
    performance_deficit_options: MeasureDeficitOptions = field(
        default_factory=MeasureDeficitOptions
    )
    physical_deficit_options: MeasureDeficitOptions = field(default_factory=MeasureDeficitOptions)

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Evaluate designs and convert mapping measures to deficits.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_variables)
            Sample-major design matrix.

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
        design_sample = np.asarray(samples, dtype=float)
        if design_sample.ndim != 2:
            raise ValueError("samples must be two-dimensional")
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
        """Invoke a mapping object or adapt an ordinary callable."""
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
    """Convert a measure matrix to deficits and normalization factors."""
    return measure_to_deficit(
        measure,
        lower,
        upper,
        options.normalization_factor,
        options.weight,
        weight_lower_limit=options.weight_lower_limit,
        weight_upper_limit=options.weight_upper_limit,
        normalize_with_measure=options.normalize_with_measure,
    )


@dataclass(frozen=True, slots=True)
class FastForwardEvaluator:
    """Evaluate independent fast-forward surrogate models.

    Unlike :class:`MappingEvaluator`, this adapter accepts default *deficits*
    when a model is absent.  It can also mark predictions outside the bounding
    box of requirement-satisfying training designs as bad.

    Attributes
    ----------
    performance_model : Predictor | Callable[[FloatArray], object] | None
        Optional fitted performance predictor; ``None`` selects configured defaults.
    performance_lower : float | FloatArray
        Lower limit, scalar or aligned by variable/requirement.
    performance_upper : float | FloatArray
        Upper limit, scalar or aligned by variable/requirement.
    physical_model : Predictor | Callable[[FloatArray], object] | None
        Optional fitted physical-feasibility predictor.
    physical_lower : float | FloatArray
        Lower limit, scalar or aligned by variable/requirement.
    physical_upper : float | FloatArray
        Upper limit, scalar or aligned by variable/requirement.
    performance_deficit_options : MeasureDeficitOptions
        Normalization and weighting policy for performance measures.
    physical_deficit_options : MeasureDeficitOptions
        Normalization and weighting policy for physical measures.
    performance_default_deficit : object | None
        Deficit row repeated when no performance model is supplied.
    physical_default_deficit : object | None
        Deficit row repeated when no physical model is supplied.
    treat_designs_outside_prediction_range_as_bad : bool
        Whether extrapolated predictions are forced to violating deficits.
    """

    performance_model: Predictor | Callable[[FloatArray], object] | None = None
    performance_lower: float | FloatArray = -np.inf
    performance_upper: float | FloatArray = 0.0
    physical_model: Predictor | Callable[[FloatArray], object] | None = None
    physical_lower: float | FloatArray = -np.inf
    physical_upper: float | FloatArray = 0.0
    performance_deficit_options: MeasureDeficitOptions = field(
        default_factory=MeasureDeficitOptions
    )
    physical_deficit_options: MeasureDeficitOptions = field(default_factory=MeasureDeficitOptions)
    performance_default_deficit: object | None = None
    physical_default_deficit: object | None = None
    treat_designs_outside_prediction_range_as_bad: bool = False

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        if not isinstance(self.treat_designs_outside_prediction_range_as_bad, bool):
            raise TypeError("treat_designs_outside_prediction_range_as_bad must be a boolean")

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Predict and convert a sample-major design array to deficits.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_variables)
            Designs to predict.

        Returns
        -------
        DesignEvaluation
            Surrogate deficits.  Configured defaults replace absent models;
            absent defaults produce zero-column deficit matrices.

        Raises
        ------
        ValueError
            If the design shape or default deficits are invalid, or range
            checking lacks a satisfying fitted training sample.
        """

        design_sample = np.asarray(samples, dtype=float)
        if design_sample.ndim != 2:
            raise ValueError("samples must be two-dimensional")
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
        if self.treat_designs_outside_prediction_range_as_bad:
            if self.performance_model is not None:
                outside = _outside_prediction_range(
                    self.performance_model,
                    design_sample,
                    self.performance_lower,
                    self.performance_upper,
                )
                performance[outside] = np.where(
                    np.isneginf(performance[outside]),
                    -np.inf,
                    np.maximum(np.abs(performance[outside]), np.finfo(float).eps),
                )
            if self.physical_model is not None:
                outside = _outside_prediction_range(
                    self.physical_model,
                    design_sample,
                    self.physical_lower,
                    self.physical_upper,
                )
                physical[outside] = np.where(
                    np.isneginf(physical[outside]),
                    -np.inf,
                    np.maximum(np.abs(physical[outside]), np.finfo(float).eps),
                )
        return DesignEvaluation(performance, physical, base.metadata)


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
    lower: object,
    upper: object,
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
    deficits, _ = measure_to_deficit(measures, lower, upper)
    satisfying = np.all(deficits <= 0.0, axis=1)
    if not np.any(satisfying):
        raise ValueError("prediction-range checking requires a satisfying training design")
    box_lower = np.min(training[satisfying], axis=0)
    box_upper = np.max(training[satisfying], axis=0)
    return np.asarray(
        np.any((samples < box_lower) | (samples > box_upper), axis=1),
        dtype=bool,
    )


@dataclass(frozen=True, slots=True)
class MultiFidelityOutput(ImmutableArrayRecord):
    """Decision mask and retained low- and high-fidelity metadata.

    ``high_output`` is ``None`` when no sample was selected for high fidelity.

    Attributes
    ----------
    is_uncertain : BoolArray
        Boolean state or row-aligned classification mask.
    low_output : object | None
        Raw auxiliary output returned by the low-fidelity evaluator.
    high_output : object | None
        Raw auxiliary output returned for high-fidelity rows.
    """

    is_uncertain: BoolArray
    low_output: object | None
    high_output: object | None


def _decision_accepts_samples(decision: Callable[..., BoolArray]) -> bool:
    """Return whether a decision callable requires the sample and evaluation."""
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
    ``(n_samples,)``.  This is the decision-function contract, in
    which the sample matrix precedes the low-fidelity deficits and evaluator
    output, so that a decision may depend on the designs themselves and not
    only on their deficits.  A single-argument callable receiving just the
    evaluation is still accepted, and is detected from the callable signature.
    Optional positional configuration parameters on a legacy callable do not
    change that classification. Callables whose signature cannot be inspected
    are called with both arguments. High-fidelity rows replace the corresponding
    low-fidelity rows without changing input order.

    Attributes
    ----------
    low_fidelity : DesignEvaluator
        Evaluator applied to every input row.
    high_fidelity : DesignEvaluator
        Evaluator applied only to rows selected by ``decision``.
    decision : Callable[[FloatArray, DesignEvaluation], BoolArray] or \
Callable[[DesignEvaluation], BoolArray]
        Callable returning the row-aligned high-fidelity selection mask, taking
        either the design sample and the low-fidelity evaluation or only the
        latter.
    """

    low_fidelity: DesignEvaluator
    high_fidelity: DesignEvaluator
    decision: (
        Callable[[FloatArray, DesignEvaluation], BoolArray]
        | Callable[[DesignEvaluation], BoolArray]
    )

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Evaluate all rows cheaply and selected uncertain rows accurately.

        Parameters
        ----------
        samples : FloatArray
            Sample-major values; the leading dimension indexes samples.

        Returns
        -------
        DesignEvaluation
            Combined low- and high-fidelity deficits aligned with ``samples``.
        """
        low = evaluate(self.low_fidelity, samples)
        if _decision_accepts_samples(self.decision):
            selected = cast(
                Callable[[FloatArray, DesignEvaluation], BoolArray],
                self.decision,
            )(samples, low)
        else:
            selected = cast(Callable[[DesignEvaluation], BoolArray], self.decision)(low)
        uncertain = np.asarray(selected, dtype=bool)
        if uncertain.shape != (samples.shape[0],):
            raise ValueError("multi-fidelity decision must return shape (n_samples,)")
        performance = low.performance_deficit.copy()
        physical = low.physical_feasibility_deficit.copy()
        high_output: object | None = None
        if np.any(uncertain):
            high = evaluate(self.high_fidelity, samples[uncertain])
            if high.performance_deficit.shape[1] != performance.shape[1]:
                raise ValueError("high- and low-fidelity performance schemas differ")
            if high.physical_feasibility_deficit.shape[1] != physical.shape[1]:
                raise ValueError("high- and low-fidelity physical schemas differ")
            performance[uncertain] = high.performance_deficit
            physical[uncertain] = high.physical_feasibility_deficit
            high_output = high.metadata
        return DesignEvaluation(
            performance,
            physical,
            MultiFidelityOutput(uncertain, low.metadata, high_output),
        )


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
) -> BoolArray:
    """Mark rows whose weighted aggregate scores lie in uncertainty bands.

    A scalar threshold denotes the symmetric interval ``[-value, value]``.
    Explicit lower or upper bounds override the corresponding side of that
    interval.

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

    uncertain = np.zeros(evaluation.performance_deficit.shape[0], dtype=bool)
    for name, deficit, threshold, lower_override, upper_override, weight in (
        (
            "performance",
            evaluation.performance_deficit,
            performance_threshold,
            performance_lower_threshold,
            performance_upper_threshold,
            performance_deficit_weight,
        ),
        (
            "physical feasibility",
            evaluation.physical_feasibility_deficit,
            physical_threshold,
            physical_lower_threshold,
            physical_upper_threshold,
            physical_deficit_weight,
        ),
    ):
        score_weight = 1.0 if weight is None else weight
        _validate_deficit_weight(score_weight, deficit.shape[1], name)
        enabled = threshold is not None or lower_override is not None or upper_override is not None
        if not enabled:
            continue
        if deficit.shape[1] == 0:
            raise ValueError(f"{name} thresholds require at least one deficit column")
        lower, upper = _score_threshold_bounds(
            threshold,
            lower_override,
            upper_override,
            name,
        )
        _, score = deficit_to_label_score(deficit, score_weight)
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


@dataclass(frozen=True, slots=True)
class CompensationOptimizationStep(ImmutableArrayRecord):
    """Result returned by an injected B-space optimizer.

    Attributes
    ----------
    design : FloatArray
        Candidate or optimized design vector.
    evaluation : DesignEvaluation
        Aligned performance and physical-feasibility deficits.
    score : float
        Scalar or row-aligned ranking score.
    optimizer_output : object | None
        Optional backend-specific optimization result.
    """

    design: FloatArray
    evaluation: DesignEvaluation
    score: float
    optimizer_output: object | None = None


class CompensationOptimizer(Protocol):
    """Protocol for bounded B-space optimizers used by compensation evaluation."""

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


@dataclass(frozen=True, slots=True)
class CompensationSampleResult(ImmutableArrayRecord):
    """Independently retained compensation data for one A-space row.

    Attributes
    ----------
    b_space_optimal : FloatArray | None
        Optimal compensating B-space design or aligned retained matrix.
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


@dataclass(frozen=True, slots=True)
class CompensationEvaluationOutput(ImmutableArrayRecord):
    """Independently retained compensation evaluation metadata.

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
        Optimal compensating B-space design or aligned retained matrix.
    performance_score_optimal : FloatArray | None
        Aggregate performance score at the selected B-space design.
    optimization_method_output : tuple[tuple[object | None, ...], ...] | None
        Nested optimizer outputs aligned with compensation samples.
    base_evaluator_output_optimization : tuple[tuple[object | None, ...], ...] | None
        Nested base-evaluator outputs from compensation optimization.
    base_evaluator_output_optimal : tuple[object | None, ...] | None
        Base-evaluator outputs at selected compensated designs.
    number_initial_evaluations : IntArray | None
        Initial evaluation count, or ``None`` when it was not retained.
    """

    a_space_path_order: IntArray | None = None
    a_space_path_distance: FloatArray | None = None
    b_space_optimal: FloatArray | None = None
    performance_score_optimal: FloatArray | None = None
    optimization_method_output: tuple[tuple[object | None, ...], ...] | None = None
    base_evaluator_output_optimization: tuple[tuple[object | None, ...], ...] | None = None
    base_evaluator_output_optimal: tuple[object | None, ...] | None = None
    number_initial_evaluations: IntArray | None = None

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
) -> CompensationOptimizationStep:
    """Minimize performance deficit score over bounded B-space variables.

    Parameters
    ----------
    evaluate_b_space : callable
        Evaluates one B-space vector and returns a single-row evaluation.
    initial_design : numpy.ndarray, shape (n_b,)
        Initial B-space design.
    lower_bound, upper_bound : numpy.ndarray, shape (n_b,)
        Componentwise bounds.
    method : str, default="SLSQP"
        SciPy minimization method.  ``SLSQP`` supports the generated physical
        feasibility constraints.
    minimize_options : mapping, optional
        Options forwarded to :func:`scipy.optimize.minimize`.

    Returns
    -------
    CompensationOptimizationStep
        Optimized design, its evaluation and performance score, and the raw
        SciPy result as ``optimizer_output``.

    Notes
    -----
    Physical deficits are supplied to SciPy as ``-deficit >= 0`` constraints.
    Repeated evaluations of an identical byte representation are cached.
    """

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
        if key not in cache:
            result = evaluate_b_space(point)
            _, score = deficit_to_label_score(result.performance_deficit)
            cache.clear()
            cache[key] = result, float(score[0])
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
        return evaluated(value)[1]

    initial_evaluation, _ = evaluated(initial_design)
    constraints: list[dict[str, object]] = []
    if initial_evaluation.physical_feasibility_deficit.shape[1]:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda value: (
                    -evaluated(np.asarray(value, dtype=float))[0].physical_feasibility_deficit[0]
                ),
            }
        )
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
) -> tuple[np.ndarray, FloatArray]:
    """Choose a nearest-neighbour path with the smallest maximum segment.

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
        Additional keyword arguments passed to ``cdist``.
    maximum_initial_points : int, default=256
        Hard cap on starting rows tried by the quadratic-time greedy path.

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
        span = np.ptp(points, axis=0)
        span[span <= 0.0] = 1.0
        points = (points - np.min(points, axis=0)) / span
    metric_options = dict(distance_options or {})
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


@dataclass(slots=True)
class CompensationEvaluator:
    """Optimize late B-space variables for each early A-space design.

    The class intentionally exposes its persistent precomputed sample because
    enabling ``append_new_closest`` makes evaluation stateful, mirroring the
    original compensation workflow while keeping that mutation explicit.

    The Boolean ``a_space_mask`` partitions the full design vector: true
    entries are supplied by callers (A space), false entries are optimized (B
    space).  Bounds use full-design shape ``(n_variables,)``.  Evaluation
    accepts A-space rows by default, or full-space rows when
    ``accept_full_space_sample`` is enabled, and always returns one deficit row
    per input row in original order.

    Attributes
    ----------
    base_evaluator : DesignEvaluator
        Full-design evaluator used for A/B compensation trials.
    a_space_mask : BoolArray
        Boolean full-design mask; true columns belong to caller-supplied A space.
    design_space_lower : FloatArray
        Lower limit, scalar or aligned by variable/requirement.
    design_space_upper : FloatArray
        Upper limit, scalar or aligned by variable/requirement.
    b_space_initial_design : FloatArray | None
        Optional initial vector for optimized B-space variables.  A full-design
        vector is accepted as well and is split by ``a_space_mask``, its A-space
        part being exposed through ``a_space_initial_design``.
    optimizer : Callable[..., CompensationOptimizationStep]
        Bounded B-space optimization strategy.
    optimizer_options : Mapping[str, object]
        Keyword arguments forwarded to the bounded optimizer.
    a_space_order_passes : int | None
        Number of leading A-space rows tried as path starts; ``None`` tries all.
    maximum_a_space_path_starts : int
        Hard cap on path starting rows, including explicit all-start mode.
    a_space_normalize_dimensions : bool
        Whether A-space path distances use unit-range coordinates.
    a_space_distance_metric : str | Callable[[np.ndarray, np.ndarray], float]
        Distance metric accepted by ``scipy.spatial.distance.cdist``.
    a_space_distance_options : Mapping[str, object]
        Keyword arguments forwarded to the A-space distance metric.
    accept_full_space_sample : bool
        Whether a sample spanning the full compensation space may be accepted.
    use_closest_evaluated : bool
        Whether cached nearby designs contribute B-space starting points.
    use_sample_current : bool
        Whether the current sample is included among compensation candidates.
    use_given_initial : bool
        Whether the configured B-space initial design is tried.
    use_b_space_center : bool
        Whether the B-space bound center is tried as an initial design.
    skip_optimization_if_feasible : bool
        Whether a satisfying initial B design bypasses optimization.
    maximum_optimizations : int | None
        Maximum compensation optimizations; ``None`` imposes no limit.
    maximum_closest_evaluated : int | None
        Maximum nearby evaluated designs considered; ``None`` uses all rows.
    include_bad_in_closest : bool
        Whether unsuccessful optimized designs enter the nearest-design cache.
    append_new_closest : bool
        Whether successful rows persist in ``precomputed_optimal_sample``.
    save_a_space_path_order : bool
        Whether output-space path ordering is retained in evaluator output.
    save_a_space_path_distance : bool
        Whether output-space path distances are retained in evaluator output.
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
        Optional sample-major compensated designs that bypass optimization.
    additional_initial_designs : FloatArray | None
        Additional B-space starting rows tried for every A-space point.
    component_index : Sequence[Sequence[int]] | None
        Optional full-design component partition, given as zero-based variable
        indices per component.  It is remapped into A-space coordinates by
        ``a_space_component_index`` for downstream component SSO.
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
    _a_indices: np.ndarray = field(init=False, repr=False)
    _b_indices: np.ndarray = field(init=False, repr=False)
    _a_space_initial_design: FloatArray | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        if not np.all(np.isin(np.asarray(self.a_space_mask), [False, True])):
            raise ValueError("a_space_mask must contain Boolean or binary entries")
        mask = np.array(self.a_space_mask, dtype=bool, copy=True).reshape(-1)
        lower = np.array(self.design_space_lower, dtype=float, copy=True).reshape(-1)
        upper = np.array(self.design_space_upper, dtype=float, copy=True).reshape(-1)
        if mask.size == 0 or mask.shape != lower.shape or lower.shape != upper.shape:
            raise ValueError("mask and full-space bounds must be equal non-empty vectors")
        if not np.any(mask) or np.all(mask):
            raise ValueError("compensation requires at least one A- and one B-space variable")
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)) or np.any(lower >= upper):
            raise ValueError("full-space bounds must be finite and strictly ordered")
        self.a_space_mask = mask
        self.design_space_lower = lower
        self.design_space_upper = upper
        self._a_indices = np.flatnonzero(mask)
        self._b_indices = np.flatnonzero(~mask)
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

    @property
    def a_space_lower_bound(self) -> FloatArray:
        """Return lower bounds for variables selected into A space.

        Returns
        -------
        FloatArray
            Lower A-space limit for each output dimension.
        """
        return np.asarray(self.design_space_lower[self._a_indices], dtype=float)

    @property
    def a_space_upper_bound(self) -> FloatArray:
        """Return upper bounds for variables selected into A space.

        Returns
        -------
        FloatArray
            Upper A-space limit for each output dimension.
        """
        return np.asarray(self.design_space_upper[self._a_indices], dtype=float)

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
        return np.asarray(self.design_space_lower[self._b_indices], dtype=float)

    @property
    def b_space_upper_bound(self) -> FloatArray:
        """Return upper bounds for variables optimized in B space.

        Returns
        -------
        FloatArray
            Upper B-space limit for each design variable.
        """
        return np.asarray(self.design_space_upper[self._b_indices], dtype=float)

    def _full_design(self, a_space: FloatArray, b_space: FloatArray) -> FloatArray:
        """Interleave A- and B-space vectors into one full design vector."""
        design = np.empty(self.a_space_mask.size, dtype=float)
        design[self._a_indices] = a_space
        design[self._b_indices] = b_space
        return design

    def _evaluate_pair(self, a_space: FloatArray, b_space: FloatArray) -> DesignEvaluation:
        """Evaluate one assembled A/B pair as a single-row design batch."""
        full = self._full_design(a_space, b_space)[None, :]
        return evaluate(self.base_evaluator, full)

    @staticmethod
    def _feasible(evaluation: DesignEvaluation) -> bool:
        """Return whether a one-row evaluation satisfies physical constraints."""
        return bool(
            evaluation.physical_feasibility_deficit.shape[1] == 0
            or np.all(evaluation.physical_feasibility_deficit <= 0)
        )

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Optimize compensating B-space variables for each supplied A design.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_a) or (n_samples, n_variables)
            A-space samples, or full designs when explicitly enabled.

        Returns
        -------
        DesignEvaluation
            Optimal performance and physical deficits in original row order.
            Metadata is :class:`CompensationEvaluationOutput`; each optional
            field is ``None`` unless its save flag is enabled.

        Raises
        ------
        ValueError
            If sample dimensionality is invalid, no initial B-space design can
            be constructed, or an injected optimizer violates its shape
            contract.
        """
        design_sample = np.asarray(samples, dtype=float)
        if design_sample.ndim != 2:
            raise ValueError("samples must be two-dimensional")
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
        if a_samples.shape[0] == 0:
            return DesignEvaluation(
                np.empty((0, 0)),
                np.empty((0, 0)),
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
        )
        performance_rows: list[FloatArray | None] = [None] * a_samples.shape[0]
        physical_rows: list[FloatArray | None] = [None] * a_samples.shape[0]
        sample_results: list[CompensationSampleResult | None] = [None] * a_samples.shape[0]
        initial_cached = (
            np.empty((0, self.a_space_mask.size), dtype=float)
            if self.precomputed_optimal_sample is None
            else self.precomputed_optimal_sample.copy()
        )
        cache_store = np.empty(
            (initial_cached.shape[0] + a_samples.shape[0], self.a_space_mask.size),
            dtype=float,
        )
        cache_count = initial_cached.shape[0]
        cache_store[:cache_count] = initial_cached
        new_cache: list[FloatArray] = []

        for original_index in path_order:
            a_current = a_samples[original_index]
            starts: list[FloatArray] = []
            if self.use_closest_evaluated and cache_count:
                cached = cache_store[:cache_count]
                distances = cdist(
                    a_current[None, :],
                    cached[:, self._a_indices],
                    metric=self.a_space_distance_metric,
                    **dict(self.a_space_distance_options),
                )[0]
                if (
                    self.maximum_closest_evaluated is not None
                    and self.maximum_closest_evaluated < distances.size
                ):
                    limit = self.maximum_closest_evaluated
                    if limit == 0:
                        indices = np.empty(0, dtype=int)
                    else:
                        indices = np.argpartition(distances, limit - 1)[:limit]
                        indices = indices[np.lexsort((indices, distances[indices]))]
                else:
                    indices = np.argsort(distances, kind="stable")
                starts.extend(cached[indices][:, self._b_indices])
            if current_b is not None and self.use_sample_current:
                starts.append(current_b[original_index])
            if self.use_given_initial and self.b_space_initial_design is not None:
                starts.append(self.b_space_initial_design)
            if self.use_b_space_center:
                starts.append((self.b_space_lower_bound + self.b_space_upper_bound) / 2)
            if self.additional_initial_designs is not None:
                starts.extend(self.additional_initial_designs)
            unique_starts: list[FloatArray] = []
            for start in starts:
                clipped = np.clip(
                    np.asarray(start, dtype=float),
                    self.b_space_lower_bound,
                    self.b_space_upper_bound,
                )
                if not any(np.array_equal(clipped, existing) for existing in unique_starts):
                    unique_starts.append(clipped)
            if not unique_starts:
                raise ValueError("no B-space initial design is available")

            initial_candidates: list[CompensationOptimizationStep] = []
            fulfilling: CompensationOptimizationStep | None = None
            for start in unique_starts:
                result = self._evaluate_pair(a_current, start)
                _, score = deficit_to_label_score(result.performance_deficit)
                candidate = CompensationOptimizationStep(start.copy(), result, float(score[0]))
                initial_candidates.append(candidate)
                if (
                    candidate.score <= 0
                    and self._feasible(result)
                    and self.skip_optimization_if_feasible
                ):
                    fulfilling = candidate
                    break

            optimizer_outputs: list[object | None] = []
            optimization_base_outputs: list[object | None] = []
            optimized_candidates: list[CompensationOptimizationStep] = []
            evaluate_current = partial(self._evaluate_pair, a_current.copy())
            if fulfilling is None:
                ranked_initial = sorted(
                    initial_candidates,
                    key=lambda item: (not self._feasible(item.evaluation), item.score),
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
                        **dict(self.optimizer_options),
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
                    normalized = coerce_evaluation(optimized.evaluation, 1)
                    _, actual_score = deficit_to_label_score(normalized.performance_deficit)
                    optimized = CompensationOptimizationStep(
                        optimized.design,
                        normalized,
                        float(actual_score[0]),
                        optimized.optimizer_output,
                    )
                    optimized_candidates.append(optimized)
                    if self.save_optimization_method_output:
                        optimizer_outputs.append(optimized.optimizer_output)
                    if self.save_base_evaluator_output_optimization:
                        optimization_base_outputs.append(optimized.evaluation.metadata)
                    if optimized.score <= 0 and self._feasible(optimized.evaluation):
                        fulfilling = optimized
                        break
            pool = initial_candidates + optimized_candidates
            best = min(
                pool,
                key=lambda item: (not self._feasible(item.evaluation), item.score),
            )
            performance_rows[original_index] = best.evaluation.performance_deficit[0].copy()
            physical_rows[original_index] = best.evaluation.physical_feasibility_deficit[0].copy()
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
            successful = best.score <= 0 and self._feasible(best.evaluation)
            if successful or self.include_bad_in_closest:
                full = self._full_design(a_current, best.design)
                cache_store[cache_count] = full
                cache_count += 1
                new_cache.append(full)

        if self.append_new_closest and new_cache:
            appended = np.vstack(new_cache)
            self.precomputed_optimal_sample = (
                appended
                if self.precomputed_optimal_sample is None
                else np.vstack((self.precomputed_optimal_sample, appended))
            )
        performance = np.vstack([row for row in performance_rows if row is not None])
        physical = np.vstack([row for row in physical_rows if row is not None])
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
            ),
        )
