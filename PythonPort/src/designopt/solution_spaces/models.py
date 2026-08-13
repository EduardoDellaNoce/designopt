"""Typed models shared by solution-space algorithms.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from designopt.core import DesignEvaluation as DesignEvaluation
from designopt.core import RequirementSpace as RequirementSpace
from designopt.geometry import Box as Box

if TYPE_CHECKING:
    from .component import ComponentChoiceStrategy, CutCostStrategy, CutDiagnostics

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type IntArray = NDArray[np.int_]
type Schedule = int | tuple[int, ...]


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
    EXPLORATION = "exploration"
    CONSOLIDATION = "consolidation"


class LeannessPolicy(StrEnum):
    ALWAYS = "always"
    END_ONLY = "end_only"
    NEVER = "never"


class TrimmingPasses(StrEnum):
    SINGLE = "single"
    REDUCED = "reduced"
    FULL = "full"


class TrimmingOrderMode(StrEnum):
    LOW_TO_HIGH = "low_to_high"
    HIGH_TO_LOW = "high_to_low"
    BOTH = "both"
    RANDOM = "random"


# One canonical evaluation record is shared by core mappings and solution spaces.
EvaluationData = DesignEvaluation


@dataclass(frozen=True, slots=True)
class DesignLabels:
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
    adapt_growth_rate: float = 0.0
    grow: float = 0.0
    generate: float = 0.0
    evaluate: float = 0.0
    label: float = 0.0
    trim: float = 0.0
    convergence: float = 0.0
    total: float = 0.0


@dataclass(frozen=True, slots=True)
class SsoIterationRecord:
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
    timings: IterationTimings = field(default_factory=IterationTimings)


@dataclass(frozen=True, slots=True)
class BoxIterationRecord(SsoIterationRecord):
    box_before_trim: Box | None = None
    box_after_trim: Box | None = None


@dataclass(frozen=True, slots=True)
class ComponentIterationRecord(SsoIterationRecord):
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


@dataclass(frozen=True, slots=True)
class SsoOptimizationResult:
    initial_design: object
    design_space: Box
    options: CommonSsoOptions
    initial_rng_state: Mapping[str, Any]
    iterations: tuple[SsoIterationRecord, ...]


@dataclass(frozen=True, slots=True)
class BoxOptimizationResult(SsoOptimizationResult):
    candidate_box: Box
    iterations: tuple[BoxIterationRecord, ...]


@dataclass(frozen=True, slots=True)
class ComponentOptimizationResult(SsoOptimizationResult):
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
    save_samples: bool = False
    save_evaluation: bool = False
    save_labels: bool = False
    save_spaces: bool = False

    def __post_init__(self) -> None:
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
        if self.maximum_iterations < 0:
            raise ValueError("maximum_iterations must be nonnegative")
        _validate_schedule(self.number_samples, "number_samples")
        if self.exploration_samples is not None:
            _validate_schedule(self.exploration_samples, "exploration_samples")
        if self.consolidation_samples is not None:
            _validate_schedule(self.consolidation_samples, "consolidation_samples")

    def sample_count(self, phase: OptimizationPhase, iteration: int) -> int:
        schedule = (
            self.exploration_samples
            if phase is OptimizationPhase.EXPLORATION
            else self.consolidation_samples
        )
        return _schedule_value(self.number_samples if schedule is None else schedule, iteration)

    def phase_iterations(self) -> tuple[int, int]:
        exploration = self.maximum_exploration_iterations
        consolidation = self.maximum_consolidation_iterations
        if exploration is None and consolidation is None:
            exploration = self.maximum_iterations // 2
            consolidation = self.maximum_iterations - exploration
        elif exploration is None:
            assert consolidation is not None
            exploration = max(0, self.maximum_iterations - consolidation)
        elif consolidation is None:
            consolidation = max(0, self.maximum_iterations - exploration)
        return exploration, consolidation


@dataclass(frozen=True, kw_only=True, slots=True)
class BoxSsoOptions(CommonSsoOptions):
    trimming_slack: float = 0.5
    trimming_passes: TrimmingPasses = TrimmingPasses.FULL
    measure: Callable[[Box, float], float] | None = None
    sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None

    def __post_init__(self) -> None:
        super(BoxSsoOptions, self).__post_init__()
        if not 0 <= self.trimming_slack <= 1:
            raise ValueError("trimming_slack must lie in [0, 1]")


@dataclass(frozen=True, kw_only=True, slots=True)
class ComponentSsoOptions(CommonSsoOptions):
    minimum_padding: Schedule = 0
    maximum_padding: Schedule = 10_000
    use_padding: bool = True
    use_shape_samples_exploration: bool = True
    use_shape_samples_consolidation: bool = False
    reuse_previous_samples: bool = False
    trimming_slack: float = 0.5
    cut_cost: CutCostStrategy | None = None
    component_choice: ComponentChoiceStrategy | None = None
    prune_redundant_cuts: bool = True
    detailed_planar_redundancy: bool = True

    def __post_init__(self) -> None:
        super(ComponentSsoOptions, self).__post_init__()
        _validate_schedule(self.minimum_padding, "minimum_padding")
        _validate_schedule(self.maximum_padding, "maximum_padding")
        if not 0 <= self.trimming_slack <= 1:
            raise ValueError("trimming_slack must lie in [0, 1]")


def _validate_schedule(schedule: Schedule, name: str) -> None:
    values: Sequence[int] = (schedule,) if isinstance(schedule, int) else schedule
    if len(values) == 0 or any(not isinstance(value, int) or value < 0 for value in values):
        raise ValueError(f"{name} must contain nonnegative integers")


def _schedule_value(schedule: Schedule, iteration: int) -> int:
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if isinstance(schedule, int):
        return schedule
    return schedule[min(iteration, len(schedule) - 1)]


@dataclass(frozen=True, slots=True)
class BoxRunMetrics:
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
    generated_padding: IntArray
    component_measure_before_trim: FloatArray
    component_measure_after_trim: FloatArray
