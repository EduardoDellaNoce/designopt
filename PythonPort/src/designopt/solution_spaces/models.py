"""Typed models shared by solution-space algorithms.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from designopt.core import DesignEvaluation as DesignEvaluation
from designopt.core import RequirementSpace as RequirementSpace
from designopt.core._arrays import read_only_array
from designopt.geometry import Box as Box

if TYPE_CHECKING:
    from .component import (
        ComponentChoiceStrategy,
        ComponentTrimResult,
        CutCostStrategy,
        CutDiagnostics,
        OptimalComponentChoiceStrategy,
        TrimmingMethodStrategy,
    )
    from .regions import CandidateRegion, ComponentLayout, SamplingResult

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type IntArray = NDArray[np.int_]
type Schedule = int | tuple[int, ...]
_LOGGING_LEVELS = ("all", "trace", "debug", "info", "warn", "error", "off")


def _immutable_array_value(value: object) -> object:
    """Copy array payloads recursively while preserving typed tuple structure."""

    if isinstance(value, np.ndarray):
        return read_only_array(value)
    if isinstance(value, tuple):
        return tuple(_immutable_array_value(item) for item in value)
    return value


class _ImmutableArrayRecord:
    """Provide true array immutability to frozen solution-space result records."""

    __slots__ = ()

    def __post_init__(self) -> None:
        for record_field in fields(cast(Any, self)):
            value = getattr(self, record_field.name)
            immutable = _immutable_array_value(value)
            if immutable is not value:
                object.__setattr__(self, record_field.name, immutable)


def _coerce_enum[EnumT: StrEnum](
    value: object,
    enum_type: type[EnumT],
    *,
    aliases: Mapping[str, EnumT] | None = None,
) -> EnumT:
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        normalized = value.casefold().replace("-", "_")
        if aliases is not None and normalized in aliases:
            return aliases[normalized]
        for member in enum_type:
            if normalized in (
                member.name.casefold().replace("-", "_"),
                member.value.casefold().replace("-", "_"),
            ):
                return member
    raise TypeError(f"value must be a {enum_type.__name__}")


class GrowthAdaptationStrategy(Protocol):
    """Compute a multiplicative exploration-growth factor."""

    def __call__(
        self,
        purity: float,
        target_purity: float,
        dimension: int,
        acceptable_fraction_of_increase: float,
    ) -> float: ...


class TrimmingOrderStrategy(Protocol):
    """Return full-sample trimming indices, with one order per column."""

    def __call__(
        self,
        is_exclude: object,
        score: object,
        *,
        mode: TrimmingOrderMode,
        rng: np.random.Generator,
    ) -> IntArray: ...


class BoxTrimmingStrategy(Protocol):
    """Trim a box using evaluated sample labels."""

    def __call__(
        self,
        samples: object,
        is_viable: object,
        order: object,
        candidate_box: Box,
        *,
        measure: Callable[[Box, float], float],
        slack: float,
        passes: TrimmingPasses,
    ) -> tuple[Box, float]: ...


class ComponentSamplingStrategy(Protocol):
    """Generate evaluated designs and optional padding designs."""

    def __call__(
        self,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        number_samples: int,
        rng: np.random.Generator,
    ) -> SamplingResult: ...


class ComponentTrimmingStrategy(Protocol):
    """Trim a sequence of component candidate regions."""

    def __call__(
        self,
        samples: object,
        is_viable: object,
        order: object,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        **kwargs: object,
    ) -> ComponentTrimResult: ...


class ComponentShapeStrategy(Protocol):
    """Generate full-design samples that define component boundaries."""

    def __call__(
        self,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        sampling_box: Box,
        shape_type: ShapeType,
        rng: np.random.Generator,
    ) -> FloatArray: ...


class CandidateRegionConstructor(Protocol):
    """Construct one component region from global and initial local bounds."""

    def __call__(self, bounds: Box, initial_bounds: Box) -> CandidateRegion: ...


def coerce_box(value: object) -> Box:
    """Convert a point or a 2-by-dimension lower/upper bound array to a box."""

    if isinstance(value, Box):
        return value
    array = np.asarray(value, dtype=float)
    if array.ndim == 1:
        return Box(array, array)
    if array.ndim != 2 or array.shape[0] != 2:
        raise ValueError("a box must be a point or a 2-by-dimension array")
    return Box(array[0], array[1])


class OptimizationPhase(StrEnum):
    """Exploration or consolidation phase of stochastic SSO."""

    EXPLORATION = "exploration"
    CONSOLIDATION = "consolidation"


class LeannessPolicy(StrEnum):
    """Policy controlling when redundant candidate-space geometry is removed."""

    ALWAYS = "always"
    END_ONLY = "end_only"
    NEVER = "never"


class ShapeType(StrEnum):
    """Advanced or simple component shape-sampling policy."""

    ADVANCED = "advanced"
    SIMPLE = "simple"


class TrimmingPasses(StrEnum):
    """Number of candidate trimming passes performed in one iteration."""

    SINGLE = "single"
    REDUCED = "reduced"
    FULL = "full"


class TrimmingOrderMode(StrEnum):
    """Ordering strategy used when testing candidate cuts."""

    LOW_TO_HIGH = "low_to_high"
    HIGH_TO_LOW = "high_to_low"
    BOTH = "both"
    RANDOM = "random"


# One canonical evaluation record is shared by core mappings and solution spaces.
EvaluationData = DesignEvaluation


@dataclass(frozen=True, slots=True)
class DesignLabels(_ImmutableArrayRecord):
    """Aligned performance, feasibility, requirement-space, and score arrays."""

    score: FloatArray
    is_good_performance: BoolArray
    is_physically_feasible: BoolArray
    is_acceptable: BoolArray
    is_useful: BoolArray

    @property
    def is_acceptable_and_useful(self) -> BoolArray:
        return self.is_acceptable & self.is_useful


@dataclass(frozen=True, slots=True)
class IterationTimings:
    """Wall-clock contributions recorded for one SSO iteration."""

    adapt_growth_rate: float = 0.0
    grow: float = 0.0
    generate: float = 0.0
    evaluate: float = 0.0
    label: float = 0.0
    trim: float = 0.0
    convergence: float = 0.0
    total: float = 0.0


@dataclass(frozen=True, slots=True)
class SsoIterationRecord(_ImmutableArrayRecord):
    """Common retained state and metrics for one stochastic SSO iteration."""

    phase: OptimizationPhase
    growth_rate: float
    number_evaluated_samples: int
    number_good_designs: int
    number_physically_feasible_designs: int
    number_acceptable_and_useful_designs: int
    number_acceptable_designs: int
    number_useful_designs: int
    measure_before_trim: float
    measure_after_trim: float
    purity: float
    evaluated_samples: FloatArray | None = None
    evaluation: EvaluationData | None = None
    labels: DesignLabels | None = None
    evaluation_output: object | None = None
    design_score: FloatArray | None = None
    is_good_performance: BoolArray | None = None
    is_physically_feasible: BoolArray | None = None
    is_acceptable: BoolArray | None = None
    is_useful: BoolArray | None = None
    timings: IterationTimings = field(default_factory=IterationTimings)


@dataclass(frozen=True, slots=True)
class BoxIterationRecord(SsoIterationRecord):
    """One box-SSO iteration with candidate geometry before and after trimming."""

    box_before_trim: Box | None = None
    box_after_trim: Box | None = None


@dataclass(frozen=True, slots=True)
class ComponentIterationRecord(SsoIterationRecord):
    """One component-SSO iteration with per-component and padding diagnostics."""

    component_measure_before_trim: FloatArray = field(
        default_factory=lambda: np.empty(0, dtype=float)
    )
    component_measure_after_trim: FloatArray = field(
        default_factory=lambda: np.empty(0, dtype=float)
    )
    padding_samples: FloatArray | None = None
    sampling_box_before_trim: Box | None = None
    sampling_box_after_trim: Box | None = None
    candidate_regions_before_trim: tuple[object, ...] | None = None
    candidate_regions_after_trim: tuple[object, ...] | None = None
    trimming_diagnostics: tuple[CutDiagnostics, ...] = ()
    number_padding_samples_generated: int = 0
    number_padding_samples_used: int = 0
    number_shape_samples_used: int = 0


@dataclass(frozen=True, slots=True)
class SsoOptimizationResult(_ImmutableArrayRecord):
    """Common reproducible inputs, random state, options, and iteration trace."""

    initial_design: object
    design_space: Box
    options: CommonSsoOptions
    initial_rng_state: Mapping[str, Any]
    iterations: tuple[SsoIterationRecord, ...]


@dataclass(frozen=True, slots=True)
class BoxOptimizationResult(SsoOptimizationResult):
    """Final box candidate and its complete typed optimization trace."""

    candidate_box: Box
    iterations: tuple[BoxIterationRecord, ...]


@dataclass(frozen=True, slots=True)
class ComponentOptimizationResult(SsoOptimizationResult):
    """Final component regions, layout, and complete typed optimization trace."""

    candidate_regions: tuple[object, ...]
    component_indices: tuple[IntArray, ...]
    iterations: tuple[ComponentIterationRecord, ...]


@dataclass(frozen=True, kw_only=True, slots=True)
class CommonSsoOptions:
    """Options common to box and component stochastic optimization."""

    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2
    apply_leanness: LeannessPolicy = LeannessPolicy.ALWAYS
    number_samples: Schedule = 100
    exploration_samples: Schedule | None = None
    consolidation_samples: Schedule | None = None
    growth_rate: float = 0.1
    adaptive_growth: bool = True
    do_not_adapt_on_full_purity: bool = True
    minimum_growth_rate: float = 0.0
    maximum_growth_rate: float = 0.2
    minimum_purity_for_adaptation: float = 0.001
    maximum_purity_for_adaptation: float = 0.999
    minimum_growth_factor: float = 0.2
    maximum_growth_factor: float = 1.5
    target_accepted_fraction: float = 0.7
    minimum_purity_reset: float = 0.15
    exploration_measure_tolerance: float = 1e-2
    consolidation_purity: float = 1.0
    maximum_iterations: int = 40
    maximum_function_evaluations: int | None = None
    maximum_exploration_iterations: int | None = None
    maximum_consolidation_iterations: int | None = None
    fixed_exploration_iterations: bool = True
    fixed_consolidation_iterations: bool = True
    trimming_order: TrimmingOrderMode = TrimmingOrderMode.LOW_TO_HIGH
    growth_adaptation: GrowthAdaptationStrategy | None = None
    trimming_orderer: TrimmingOrderStrategy | None = None
    # Independent retention controls.  The four grouped
    # fields below remain as backwards-compatible Python conveniences; a
    # grouped field enables its corresponding independent controls.
    save_evaluated_samples: bool = False
    save_evaluation_output: bool = False
    save_design_score: bool = False
    save_is_good_performance: bool = False
    save_is_physically_feasible: bool = False
    save_is_acceptable: bool = False
    save_is_useful: bool = False
    save_samples: bool = False
    save_evaluation: bool = False
    save_labels: bool = False
    save_spaces: bool = False
    random_state: int | np.random.Generator | None = None
    logging_level: str | int = "info"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "requirement_space",
            _coerce_enum(self.requirement_space, RequirementSpace),
        )
        object.__setattr__(
            self,
            "apply_leanness",
            _coerce_enum(self.apply_leanness, LeannessPolicy),
        )
        object.__setattr__(
            self,
            "trimming_order",
            _coerce_enum(
                self.trimming_order,
                TrimmingOrderMode,
                aliases={
                    "score_low_to_high": TrimmingOrderMode.LOW_TO_HIGH,
                    "score_high_to_low": TrimmingOrderMode.HIGH_TO_LOW,
                    "score_both": TrimmingOrderMode.BOTH,
                },
            ),
        )
        for name in ("growth_rate", "minimum_growth_rate", "maximum_growth_rate"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.minimum_growth_rate > self.maximum_growth_rate:
            raise ValueError("minimum_growth_rate must not exceed maximum_growth_rate")
        for name in (
            "minimum_purity_for_adaptation",
            "maximum_purity_for_adaptation",
            "target_accepted_fraction",
            "minimum_purity_reset",
            "consolidation_purity",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.minimum_purity_for_adaptation > self.maximum_purity_for_adaptation:
            raise ValueError(
                "minimum_purity_for_adaptation must not exceed "
                "maximum_purity_for_adaptation"
            )
        if self.minimum_growth_factor > self.maximum_growth_factor:
            raise ValueError("minimum_growth_factor must not exceed maximum_growth_factor")
        for name in ("minimum_growth_factor", "maximum_growth_factor"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not np.isfinite(self.exploration_measure_tolerance) or (
            self.exploration_measure_tolerance < 0
        ):
            raise ValueError("exploration_measure_tolerance must be finite and nonnegative")
        for name in (
            "maximum_iterations",
            "maximum_function_evaluations",
            "maximum_exploration_iterations",
            "maximum_consolidation_iterations",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        for name in (
            "adaptive_growth",
            "do_not_adapt_on_full_purity",
            "fixed_exploration_iterations",
            "fixed_consolidation_iterations",
            "save_evaluated_samples",
            "save_evaluation_output",
            "save_design_score",
            "save_is_good_performance",
            "save_is_physically_feasible",
            "save_is_acceptable",
            "save_is_useful",
            "save_samples",
            "save_evaluation",
            "save_labels",
            "save_spaces",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        if self.random_state is not None and not isinstance(
            self.random_state,
            (int, np.random.Generator),
        ):
            raise TypeError("random_state must be an integer seed, Generator, or None")
        if isinstance(self.random_state, bool):
            raise TypeError("random_state integer seeds cannot be boolean")
        if not isinstance(self.logging_level, (str, int)) or isinstance(
            self.logging_level,
            bool,
        ):
            raise TypeError("logging_level must be a logging level name or integer")
        if isinstance(self.logging_level, str):
            if self.logging_level.casefold() not in _LOGGING_LEVELS:
                raise ValueError(f"logging_level must be one of {_LOGGING_LEVELS}")
        elif not 1 <= self.logging_level <= len(_LOGGING_LEVELS):
            raise ValueError("numeric logging_level must lie between 1 and 7")
        _validate_schedule(self.number_samples, "number_samples", positive=True)
        if self.exploration_samples is not None:
            _validate_schedule(self.exploration_samples, "exploration_samples", positive=True)
        if self.consolidation_samples is not None:
            _validate_schedule(self.consolidation_samples, "consolidation_samples", positive=True)

    def sample_count(self, phase: OptimizationPhase, iteration: int) -> int:
        schedule = (
            self.exploration_samples
            if phase is OptimizationPhase.EXPLORATION
            else self.consolidation_samples
        )
        return _schedule_value(self.number_samples if schedule is None else schedule, iteration)

    def random_generator(
        self,
        rng: np.random.Generator | None = None,
    ) -> np.random.Generator:
        """Resolve the explicit call generator before the configured random state."""

        if rng is not None:
            return rng
        if isinstance(self.random_state, np.random.Generator):
            return self.random_state
        return np.random.default_rng(self.random_state)

    def allows_logging(self, event_level: str) -> bool:
        """Return whether the configured threshold admits an event."""

        normalized = event_level.casefold()
        if normalized not in _LOGGING_LEVELS[1:-1]:
            raise ValueError("event_level must be trace, debug, info, warn, or error")
        threshold = (
            _LOGGING_LEVELS.index(self.logging_level.casefold())
            if isinstance(self.logging_level, str)
            else self.logging_level - 1
        )
        return threshold < len(_LOGGING_LEVELS) - 1 and _LOGGING_LEVELS.index(
            normalized
        ) >= threshold

    def phase_iterations(self) -> tuple[int, int]:
        exploration = self.maximum_exploration_iterations
        consolidation = self.maximum_consolidation_iterations
        if self.maximum_function_evaluations is not None:
            budget = self.maximum_function_evaluations
            if exploration is None and consolidation is None:
                exploration_budget = budget // 2
                consolidation_budget = budget - exploration_budget
                exploration = _iterations_within_budget(
                    self._phase_schedule(OptimizationPhase.EXPLORATION), exploration_budget
                )
                consolidation = _iterations_within_budget(
                    self._phase_schedule(OptimizationPhase.CONSOLIDATION),
                    consolidation_budget,
                )
            elif consolidation is None:
                assert exploration is not None
                remaining = max(
                    0,
                    budget
                    - _evaluations_for_iterations(
                        self._phase_schedule(OptimizationPhase.EXPLORATION), exploration
                    ),
                )
                consolidation = _iterations_within_budget(
                    self._phase_schedule(OptimizationPhase.CONSOLIDATION), remaining
                )
            elif exploration is None:
                remaining = max(
                    0,
                    budget
                    - _evaluations_for_iterations(
                        self._phase_schedule(OptimizationPhase.CONSOLIDATION), consolidation
                    ),
                )
                exploration = _iterations_within_budget(
                    self._phase_schedule(OptimizationPhase.EXPLORATION), remaining
                )
        if exploration is None and consolidation is None:
            exploration = self.maximum_iterations // 2
            consolidation = self.maximum_iterations - exploration
        elif exploration is None:
            assert consolidation is not None
            exploration = max(0, self.maximum_iterations - consolidation)
        elif consolidation is None:
            consolidation = max(0, self.maximum_iterations - exploration)
        return exploration, consolidation

    def _phase_schedule(self, phase: OptimizationPhase) -> Schedule:
        schedule = (
            self.exploration_samples
            if phase is OptimizationPhase.EXPLORATION
            else self.consolidation_samples
        )
        return self.number_samples if schedule is None else schedule


@dataclass(frozen=True, kw_only=True, slots=True)
class BoxSsoOptions(CommonSsoOptions):
    """Box-specific trimming, measurement, sampling, and strategy controls."""

    trimming_slack: float = 0.5
    trimming_passes: TrimmingPasses = TrimmingPasses.FULL
    measure: Callable[[Box, float], float] | None = None
    sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None
    trimmer: BoxTrimmingStrategy | None = None
    save_candidate_box_before_trim: bool = False
    save_candidate_box_after_trim: bool = False

    def __post_init__(self) -> None:
        super(BoxSsoOptions, self).__post_init__()
        object.__setattr__(
            self,
            "trimming_passes",
            _coerce_enum(self.trimming_passes, TrimmingPasses),
        )
        if not 0 <= self.trimming_slack <= 1:
            raise ValueError("trimming_slack must lie in [0, 1]")
        for name in (
            "save_candidate_box_before_trim",
            "save_candidate_box_after_trim",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")


@dataclass(frozen=True, kw_only=True, slots=True)
class ComponentSsoOptions(CommonSsoOptions):
    """Component-specific padding, shape, construction, and trimming controls."""

    minimum_padding: Schedule | None = None
    maximum_padding: Schedule | None = None
    use_padding: bool = True
    use_shape_samples_exploration: bool = True
    use_shape_samples_consolidation: bool = True
    shape_samples_useful_exploration: bool = False
    shape_samples_useful_consolidation: bool = False
    shape_type: ShapeType | None = None
    shape_type_exploration: ShapeType = ShapeType.ADVANCED
    shape_type_consolidation: ShapeType = ShapeType.SIMPLE
    reuse_previous_samples: bool = False
    save_padding_samples: bool = False
    save_sampling_box_before_trim: bool = False
    save_sampling_box_after_trim: bool = False
    save_candidate_regions_before_trim: bool = False
    save_candidate_regions_after_trim: bool = False
    trimming_slack: float = 0.5
    trimming_passes: TrimmingPasses = TrimmingPasses.REDUCED
    candidate_sampler: ComponentSamplingStrategy | None = None
    padding_sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None
    shape_sampler: ComponentShapeStrategy | None = None
    candidate_constructor: CandidateRegionConstructor | None = None
    trimmer: ComponentTrimmingStrategy | None = None
    trimming_method: TrimmingMethodStrategy | None = None
    optimal_choice: OptimalComponentChoiceStrategy | None = None
    cut_cost: CutCostStrategy | None = None
    component_choice: ComponentChoiceStrategy | None = None
    prune_redundant_cuts: bool = True
    detailed_planar_redundancy: bool = True

    def __post_init__(self) -> None:
        super(ComponentSsoOptions, self).__post_init__()
        object.__setattr__(
            self,
            "trimming_passes",
            _coerce_enum(self.trimming_passes, TrimmingPasses),
        )
        if self.minimum_padding is not None:
            _validate_schedule(self.minimum_padding, "minimum_padding")
        if self.maximum_padding is not None:
            _validate_schedule(self.maximum_padding, "maximum_padding")
        if not 0 <= self.trimming_slack <= 1:
            raise ValueError("trimming_slack must lie in [0, 1]")
        for name in (
            "use_padding",
            "use_shape_samples_exploration",
            "use_shape_samples_consolidation",
            "shape_samples_useful_exploration",
            "shape_samples_useful_consolidation",
            "reuse_previous_samples",
            "save_padding_samples",
            "save_sampling_box_before_trim",
            "save_sampling_box_after_trim",
            "save_candidate_regions_before_trim",
            "save_candidate_regions_after_trim",
            "prune_redundant_cuts",
            "detailed_planar_redundancy",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        shape_override = (
            None if self.shape_type is None else _coerce_enum(self.shape_type, ShapeType)
        )
        object.__setattr__(self, "shape_type", shape_override)
        for name in ("shape_type_exploration", "shape_type_consolidation"):
            object.__setattr__(
                self,
                name,
                shape_override
                if shape_override is not None
                else _coerce_enum(getattr(self, name), ShapeType),
            )

    def padding_limits(self, iteration: int) -> tuple[int, int | None]:
        minimum = 0 if self.minimum_padding is None else _schedule_value(
            self.minimum_padding, iteration
        )
        maximum = None if self.maximum_padding is None else _schedule_value(
            self.maximum_padding, iteration
        )
        return minimum, maximum


def _validate_schedule(schedule: Schedule, name: str, *, positive: bool = False) -> None:
    values: Sequence[int] = (schedule,) if isinstance(schedule, int) else schedule
    minimum = 1 if positive else 0
    if len(values) == 0 or any(
        isinstance(value, bool) or not isinstance(value, int) or value < minimum
        for value in values
    ):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must contain {qualifier} integers")


def _schedule_value(schedule: Schedule, iteration: int) -> int:
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if isinstance(schedule, int):
        return schedule
    return schedule[min(iteration, len(schedule) - 1)]


def _evaluations_for_iterations(schedule: Schedule, iterations: int) -> int:
    if isinstance(schedule, int):
        return schedule * iterations
    specified = min(iterations, len(schedule))
    total = sum(schedule[:specified])
    return total + max(0, iterations - len(schedule)) * schedule[-1]


def _iterations_within_budget(schedule: Schedule, budget: int) -> int:
    if isinstance(schedule, int):
        return budget // schedule
    cumulative = np.cumsum(schedule, dtype=np.int64)
    specified = int(np.count_nonzero(cumulative <= budget))
    if specified < len(schedule):
        return specified
    return specified + (budget - int(cumulative[-1])) // schedule[-1]


@dataclass(frozen=True, slots=True)
class BoxRunMetrics:
    """Aligned time series derived from a box optimization result."""

    phase: tuple[OptimizationPhase, ...]
    evaluations: IntArray
    cumulative_evaluations: IntArray
    purity: FloatArray
    measure_before_trim: FloatArray
    measure_after_trim: FloatArray
    normalized_measure: FloatArray
    growth_rate: FloatArray
    cumulative_time: FloatArray


@dataclass(frozen=True, slots=True)
class ComponentRunMetrics(BoxRunMetrics):
    """Box-style metrics augmented with component and padding time series."""

    generated_padding: IntArray
    used_padding: IntArray
    padding_ratio: FloatArray
    shape_samples: IntArray
    component_measure_before_trim: FloatArray
    component_measure_after_trim: FloatArray
