"""Evaluation normalization, deficit scoring, and evaluator adapters.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.optimize import Bounds, minimize

from designopt.core import BottomUpMapping, CallableMapping, MappingResult, SurrogateMapping
from designopt.core import deficit_to_label_score as deficit_to_label_score
from designopt.core import measure_to_deficit as measure_to_deficit
from designopt.core import requirement_space_labels as requirement_space_labels
from designopt.core.mappings import Predictor

from .models import BoolArray, DesignLabels, EvaluationData, FloatArray, RequirementSpace


@runtime_checkable
class DesignEvaluator(Protocol):
    def evaluate(self, samples: FloatArray) -> object: ...


def coerce_evaluation(value: object, number_samples: int) -> EvaluationData:
    """Convert common evaluator result styles to :class:`EvaluationData`."""

    if isinstance(value, EvaluationData):
        result = value
    elif isinstance(value, tuple):
        if len(value) not in (2, 3):
            raise ValueError("evaluator tuples must contain two or three values")
        result = EvaluationData(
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
        result = EvaluationData(
            np.asarray(performance, dtype=float),
            np.asarray(physical, dtype=float),
            output,
        )
    if result.performance_deficit.shape[0] != number_samples:
        raise ValueError("evaluator returned the wrong number of sample rows")
    return result


def _attribute(value: object, *names: str) -> object:
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    raise TypeError(f"evaluator result lacks any of {names!r}")


def evaluate(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    samples: FloatArray,
) -> EvaluationData:
    raw = evaluator.evaluate(samples) if hasattr(evaluator, "evaluate") else evaluator(samples)
    return coerce_evaluation(raw, samples.shape[0])


def label_evaluation(
    evaluation: EvaluationData,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
) -> DesignLabels:
    good, score = deficit_to_label_score(evaluation.performance_deficit)
    feasible, _ = deficit_to_label_score(evaluation.physical_feasibility_deficit)
    acceptable, useful = requirement_space_labels(requirement_space, good, feasible)
    return DesignLabels(score, good, feasible, acceptable, useful)


@dataclass(frozen=True, slots=True)
class MeasureDeficitOptions:
    """Normalization and weighting controls passed to ``measure_to_deficit``."""

    normalization_factor: object = np.nan
    weight: object = 1.0
    weight_lower_limit: object | None = None
    weight_upper_limit: object | None = None
    normalize_with_measure: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.normalize_with_measure, bool):
            raise TypeError("normalize_with_measure must be a boolean")


@dataclass(frozen=True, slots=True)
class MappingEvaluationOutput:
    """Measures, normalization factors, and details returned by a mapping evaluation."""

    performance_measure: FloatArray
    physical_feasibility_measure: FloatArray
    bottom_up_mapping_output: object | None
    performance_normalization_factor: FloatArray
    physical_feasibility_normalization_factor: FloatArray

    @property
    def measures(self) -> FloatArray:
        """Compatibility alias for the performance measures."""

        return self.performance_measure

    @property
    def mapping_output(self) -> object | None:
        """Compatibility alias for additional bottom-up mapping output."""

        return self.bottom_up_mapping_output


@dataclass(frozen=True, slots=True)
class MappingEvaluator:
    """Evaluate a bottom-up mapping against performance and physical limits.

    Ordinary callables follow the same contract as :class:`CallableMapping`:
    they may return a performance array, ``(performance, physical)`` or
    ``(performance, physical, metadata)``.  Wrapping a callable explicitly is
    useful when it needs parameters, a separate feasibility function, or a
    default feasibility measure.
    """

    mapping: BottomUpMapping | Callable[[FloatArray], object]
    performance_lower: float | FloatArray = -np.inf
    performance_upper: float | FloatArray = 0.0
    physical_lower: float | FloatArray = -np.inf
    physical_upper: float | FloatArray = 0.0
    performance_deficit_options: MeasureDeficitOptions = field(
        default_factory=MeasureDeficitOptions
    )
    physical_deficit_options: MeasureDeficitOptions = field(
        default_factory=MeasureDeficitOptions
    )

    def evaluate(self, samples: FloatArray) -> EvaluationData:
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
        return EvaluationData(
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
        if hasattr(self.mapping, "response"):
            return self.mapping.response(samples)
        return CallableMapping(self.mapping).response(samples)


def _measure_or_empty(measure: FloatArray | None, n_sample: int) -> FloatArray:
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
    physical_deficit_options: MeasureDeficitOptions = field(
        default_factory=MeasureDeficitOptions
    )
    performance_default_deficit: object | None = None
    physical_default_deficit: object | None = None
    treat_designs_outside_prediction_range_as_bad: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.treat_designs_outside_prediction_range_as_bad, bool):
            raise TypeError("treat_designs_outside_prediction_range_as_bad must be a boolean")

    def evaluate(self, samples: FloatArray) -> EvaluationData:
        """Predict and convert a sample-major design array to requirement deficits."""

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
                performance[outside] = np.abs(performance[outside])
            if self.physical_model is not None:
                outside = _outside_prediction_range(
                    self.physical_model,
                    design_sample,
                    self.physical_lower,
                    self.physical_upper,
                )
                physical[outside] = np.abs(physical[outside])
        return EvaluationData(performance, physical, base.metadata)


SurrogateEvaluator = FastForwardEvaluator


def _repeat_deficit_default(value: object | None, n_sample: int, name: str) -> FloatArray:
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
class MultiFidelityOutput:
    is_uncertain: BoolArray
    low_output: object | None
    high_output: object | None


@dataclass(frozen=True, slots=True)
class MultiFidelityEvaluator:
    low_fidelity: DesignEvaluator
    high_fidelity: DesignEvaluator
    decision: Callable[[EvaluationData], BoolArray]

    def evaluate(self, samples: FloatArray) -> EvaluationData:
        low = evaluate(self.low_fidelity, samples)
        uncertain = np.asarray(self.decision(low), dtype=bool)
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
        return EvaluationData(
            performance,
            physical,
            MultiFidelityOutput(uncertain, low.metadata, high_output),
        )


def score_threshold_decision(
    evaluation: EvaluationData,
    *,
    performance_threshold: float | tuple[float, float] | None = None,
    physical_threshold: float | tuple[float, float] | None = None,
) -> BoolArray:
    uncertain = np.zeros(evaluation.performance_deficit.shape[0], dtype=bool)
    for deficit, threshold in (
        (evaluation.performance_deficit, performance_threshold),
        (evaluation.physical_feasibility_deficit, physical_threshold),
    ):
        if threshold is None or deficit.shape[1] == 0:
            continue
        _, score = deficit_to_label_score(deficit)
        if isinstance(threshold, tuple):
            lower, upper = threshold
        else:
            lower, upper = -threshold, threshold
        uncertain |= (score >= lower) & (score <= upper)
    return uncertain


@dataclass(frozen=True, slots=True)
class CompensationOptimizationStep:
    """Result returned by an injected B-space optimizer."""

    design: FloatArray
    evaluation: EvaluationData
    score: float
    optimizer_output: object | None = None


class CompensationOptimizer(Protocol):
    def __call__(
        self,
        evaluate_b_space: Callable[[FloatArray], EvaluationData],
        initial_design: FloatArray,
        lower_bound: FloatArray,
        upper_bound: FloatArray,
    ) -> CompensationOptimizationStep: ...


@dataclass(frozen=True, slots=True)
class CompensationSampleResult:
    """Optimization trace and selected B-space design for one A-space row."""

    b_space_optimal: FloatArray
    performance_score_optimal: float
    number_initial_evaluations: int
    optimizer_outputs: tuple[object | None, ...]
    base_outputs_optimization: tuple[object | None, ...]
    base_output_optimal: object | None


@dataclass(frozen=True, slots=True)
class CompensationEvaluationOutput:
    a_space_path_order: np.ndarray
    a_space_path_distance: FloatArray
    samples: tuple[CompensationSampleResult, ...]


def scipy_compensation_optimizer(
    evaluate_b_space: Callable[[FloatArray], EvaluationData],
    initial_design: FloatArray,
    lower_bound: FloatArray,
    upper_bound: FloatArray,
) -> CompensationOptimizationStep:
    """Bounded SLSQP compensation optimizer with physical deficits as constraints."""

    cache: dict[bytes, tuple[EvaluationData, float]] = {}

    def evaluated(value: FloatArray) -> tuple[EvaluationData, float]:
        point = np.asarray(value, dtype=float)
        key = point.tobytes()
        if key not in cache:
            result = evaluate_b_space(point)
            _, score = deficit_to_label_score(result.performance_deficit)
            cache[key] = result, float(score[0])
        return cache[key]

    def objective(value: FloatArray) -> float:
        return evaluated(value)[1]

    initial_evaluation, _ = evaluated(initial_design)
    constraints: list[dict[str, object]] = []
    if initial_evaluation.physical_feasibility_deficit.shape[1]:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda value: -evaluated(np.asarray(value, dtype=float))[0]
                .physical_feasibility_deficit[0],
            }
        )
    optimized = minimize(
        objective,
        initial_design,
        method="SLSQP",
        bounds=Bounds(lower_bound, upper_bound),
        constraints=constraints,
    )
    design = np.asarray(optimized.x, dtype=float)
    final_evaluation, score = evaluated(design)
    return CompensationOptimizationStep(design, final_evaluation, score, optimized)


def _minimum_distance_path(samples: FloatArray) -> tuple[np.ndarray, FloatArray]:
    """Stable nearest-neighbour path used to improve B-space warm starts."""

    number_samples = samples.shape[0]
    if number_samples == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    remaining = set(range(1, number_samples))
    order = [0]
    distances = [0.0]
    while remaining:
        current = order[-1]
        candidate = min(
            remaining,
            key=lambda index: (float(np.linalg.norm(samples[index] - samples[current])), index),
        )
        distances.append(float(np.linalg.norm(samples[candidate] - samples[current])))
        order.append(candidate)
        remaining.remove(candidate)
    return np.asarray(order, dtype=int), np.asarray(distances, dtype=float)


@dataclass(slots=True)
class CompensationEvaluator:
    """Optimize late B-space variables for each early A-space design.

    The class intentionally exposes its persistent precomputed sample because
    enabling ``append_new_closest`` makes evaluation stateful, mirroring the
    original compensation workflow while keeping that mutation explicit.
    """

    base_evaluator: DesignEvaluator
    a_space_mask: BoolArray
    design_space_lower: FloatArray
    design_space_upper: FloatArray
    b_space_initial_design: FloatArray | None = None
    optimizer: CompensationOptimizer = scipy_compensation_optimizer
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
    precomputed_optimal_sample: FloatArray | None = None
    additional_initial_designs: FloatArray | None = None
    _a_indices: np.ndarray = field(init=False, repr=False)
    _b_indices: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mask = np.asarray(self.a_space_mask, dtype=bool).reshape(-1)
        lower = np.asarray(self.design_space_lower, dtype=float).reshape(-1)
        upper = np.asarray(self.design_space_upper, dtype=float).reshape(-1)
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
            initial = np.asarray(self.b_space_initial_design, dtype=float).reshape(-1)
            if initial.shape != (self._b_indices.size,):
                raise ValueError("b_space_initial_design has the wrong dimension")
            self.b_space_initial_design = initial
        if self.precomputed_optimal_sample is not None:
            cached = np.asarray(self.precomputed_optimal_sample, dtype=float)
            if cached.ndim != 2 or cached.shape[1] != mask.size:
                raise ValueError("precomputed_optimal_sample must contain full-space rows")
            self.precomputed_optimal_sample = cached.copy()
        if self.additional_initial_designs is not None:
            additional = np.asarray(self.additional_initial_designs, dtype=float)
            if additional.ndim == 1:
                additional = additional[None, :]
            if additional.ndim != 2 or additional.shape[1] != self._b_indices.size:
                raise ValueError("additional_initial_designs must contain B-space rows")
            self.additional_initial_designs = additional.copy()
        if self.maximum_optimizations is not None and self.maximum_optimizations < 0:
            raise ValueError("maximum_optimizations must be nonnegative")

    @property
    def a_space_lower_bound(self) -> FloatArray:
        return np.asarray(self.design_space_lower[self._a_indices], dtype=float)

    @property
    def a_space_upper_bound(self) -> FloatArray:
        return np.asarray(self.design_space_upper[self._a_indices], dtype=float)

    @property
    def b_space_lower_bound(self) -> FloatArray:
        return np.asarray(self.design_space_lower[self._b_indices], dtype=float)

    @property
    def b_space_upper_bound(self) -> FloatArray:
        return np.asarray(self.design_space_upper[self._b_indices], dtype=float)

    def _full_design(self, a_space: FloatArray, b_space: FloatArray) -> FloatArray:
        design = np.empty(self.a_space_mask.size, dtype=float)
        design[self._a_indices] = a_space
        design[self._b_indices] = b_space
        return design

    def _evaluate_pair(self, a_space: FloatArray, b_space: FloatArray) -> EvaluationData:
        full = self._full_design(a_space, b_space)[None, :]
        return evaluate(self.base_evaluator, full)

    @staticmethod
    def _feasible(evaluation: EvaluationData) -> bool:
        return bool(
            evaluation.physical_feasibility_deficit.shape[1] == 0
            or np.all(evaluation.physical_feasibility_deficit <= 0)
        )

    def evaluate(self, samples: FloatArray) -> EvaluationData:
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
            return EvaluationData(
                np.empty((0, 0)),
                np.empty((0, 0)),
                CompensationEvaluationOutput(np.empty(0, dtype=int), np.empty(0), ()),
            )

        path_order, path_distance = _minimum_distance_path(a_samples)
        performance_rows: list[FloatArray | None] = [None] * a_samples.shape[0]
        physical_rows: list[FloatArray | None] = [None] * a_samples.shape[0]
        sample_results: list[CompensationSampleResult | None] = [None] * a_samples.shape[0]
        cached = (
            np.empty((0, self.a_space_mask.size), dtype=float)
            if self.precomputed_optimal_sample is None
            else self.precomputed_optimal_sample.copy()
        )
        new_cache: list[FloatArray] = []

        for original_index in path_order:
            a_current = a_samples[original_index]
            starts: list[FloatArray] = []
            if self.use_closest_evaluated and cached.shape[0]:
                distances = np.linalg.norm(cached[:, self._a_indices] - a_current, axis=1)
                indices = np.argsort(distances, kind="stable")
                if self.maximum_closest_evaluated is not None:
                    indices = indices[: self.maximum_closest_evaluated]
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
                maximum = len(ranked_initial) if self.maximum_optimizations is None else min(
                    self.maximum_optimizations, len(ranked_initial)
                )
                for initial_candidate in ranked_initial[:maximum]:
                    optimized = self.optimizer(
                        evaluate_current,
                        initial_candidate.design,
                        self.b_space_lower_bound,
                        self.b_space_upper_bound,
                    )
                    if optimized.design.shape != (self._b_indices.size,):
                        raise ValueError(
                            "compensation optimizer returned a B-space design with wrong shape"
                        )
                    optimized_candidates.append(optimized)
                    optimizer_outputs.append(optimized.optimizer_output)
                    optimization_base_outputs.append(optimized.evaluation.metadata)
                    if optimized.score <= 0 and self._feasible(optimized.evaluation):
                        fulfilling = optimized
                        break
            pool = optimized_candidates if optimized_candidates else initial_candidates
            best = fulfilling or min(
                pool,
                key=lambda item: (not self._feasible(item.evaluation), item.score),
            )
            performance_rows[original_index] = best.evaluation.performance_deficit[0].copy()
            physical_rows[original_index] = best.evaluation.physical_feasibility_deficit[0].copy()
            sample_results[original_index] = CompensationSampleResult(
                best.design.copy(),
                best.score,
                len(initial_candidates),
                tuple(optimizer_outputs),
                tuple(optimization_base_outputs),
                best.evaluation.metadata,
            )
            successful = best.score <= 0 and self._feasible(best.evaluation)
            if successful or self.include_bad_in_closest:
                full = self._full_design(a_current, best.design)
                cached = np.vstack((cached, full))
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
        return EvaluationData(
            performance,
            physical,
            CompensationEvaluationOutput(
                path_order,
                path_distance,
                tuple(item for item in sample_results if item is not None),
            ),
        )
