"""Define controls for gradient methods, population methods, and initial feasibility recovery.

Validate control values before solver work. Keep retention limits separate from iteration and
callback work limits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.random import Generator

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.evaluation import EvaluationOptions
from designopt.point.line_search import GoldenSectionOptions
from designopt.point.problem import EvaluationBudget, _normalize_real_fields
from designopt.point.results import StopCallback


def _validate_integer(value: object, name: str, minimum: int) -> None:
    """Validate one non-boolean integer control.

    Require an integer at or above the supplied minimum and reject booleans.
    Work and retention controls need discrete counts rather than truth values.
    """

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        qualifier = "nonnegative" if minimum == 0 else f"at least {minimum}"
        raise ValueError(f"{name} must be {qualifier}.")


@dataclass(frozen=True, slots=True, eq=False)
class FeasibleStartOptions(ImmutableArrayRecord):
    """Scoped recovery controls used before a wrapper's main solver.

    Set separate recovery work limits, randomness, and optional callback row limits.
    The recovery phase minimizes positive inequality residuals plus squared equality residuals.
    The main solver continues from the returned candidate even if the recovery attempt remains
    infeasible.
    Recovery termination and original residual feasibility are separate evidence.

    Polishing runs a local solver after population search.
    A random generator stores and advances the state used to produce reproducible draws.

    Parameters
    ----------
    continuous_max_iterations : int
        Sequential Least Squares Programming (SLSQP) recovery iterations;
        default 200. Its ftol remains the constraint
        tolerance floored at ``1e-12``.
    integer_max_iterations : int
        Differential-evolution recovery iterations; default 50.
    integer_population_size : int
        Differential-evolution population multiplier per variable; default 8.
    integer_polish : bool
        Enable differential-evolution local polishing; default False.
    generator : numpy.random.Generator | None
        Explicit recovery generator. Omitted, use the main population solver's
        generator when available. The same generator advances through both phases.
    evaluation_budget : EvaluationBudget | None
        Independent recovery callback row caps. The enclosing problem's caps
        also apply to the entire workflow, including recovery and final checks.
    """

    continuous_max_iterations: int = 200
    integer_max_iterations: int = 50
    integer_population_size: int = 8
    integer_polish: bool = False
    generator: Generator | None = None
    evaluation_budget: EvaluationBudget | None = None

    def __post_init__(self) -> None:
        """Validate recovery counts, generator, and independent callback budget.

        Require discrete work limits before model evaluation.
        Validate a supplied Generator; None remains allowed for the generator and callback budget.
        Recovery uses its own settings while the enclosing workflow can impose a total row cap.
        """
        _validate_integer(self.continuous_max_iterations, "continuous_max_iterations", 0)
        _validate_integer(self.integer_max_iterations, "integer_max_iterations", 0)
        _validate_integer(self.integer_population_size, "integer_population_size", 1)
        if not isinstance(self.integer_polish, bool):
            raise TypeError("integer_polish must be a boolean.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be numpy.random.Generator or None.")
        if self.evaluation_budget is not None and not isinstance(
            self.evaluation_budget, EvaluationBudget
        ):
            raise TypeError("evaluation_budget must be EvaluationBudget or None.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class LocalOptions(ImmutableArrayRecord):
    """Shared controls for local derivative-based methods.

    Control derivative-based solver work, direction calculation, and retained records.
    Separate retention controls preserve work counts when callers discard detailed trace data.

    The Hessian contains second derivatives. float64 eps is the gap between 1 and the next
    larger double-precision value.
    A stride keeps records at a chosen iteration spacing.

    Attributes
    ----------
    history_stride : int
        Retain the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration.
    history_limit : int | None
        Maximum retained iteration records after stride thinning. None keeps
        every selected record; a positive cap keeps the most recent records.
    retain_evaluations : bool
        Retain objective decomposition records at accepted endpoints.
    retain_line_search : bool
        Retain the detailed line-search evaluation trace.
    retain_derivatives : bool
        Retain gradients, directions, and method curvature matrices. False
        stores empty arrays and disables corresponding trace visualizations.
    max_iterations : int
        Maximum number of algorithm iterations.
    objective_tolerance : float
        Absolute objective-change convergence tolerance.
    gradient_step : float
        Finite-difference step size used when estimating gradients numerically.
    hessian_step : float
        Positive Hessian finite-difference step; default cube root of float64 eps.
    curvature_tolerance : float
        Finite nonnegative curvature threshold used by quasi-Newton updates;
        default ``1e-12``.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
    line_search : GoldenSectionOptions
        Controls for the golden-section line search along the descent direction.
    evaluation : EvaluationOptions
        Scalarization, constraint penalties, barriers, and merit weights.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    history_limit: int | None = None
    history_stride: int = 1
    max_iterations: int = 100
    objective_tolerance: float = 1e-6
    gradient_step: float = np.sqrt(np.finfo(np.float64).eps)
    hessian_step: float = np.cbrt(np.finfo(np.float64).eps)
    curvature_tolerance: float = 1e-12
    retain_evaluations: bool = True
    retain_line_search: bool = True
    retain_derivatives: bool = True
    normalize_direction: bool = False
    line_search: GoldenSectionOptions = field(default_factory=GoldenSectionOptions)
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate derivative steps, stopping controls, and retained-history settings.

        Require finite tolerances, positive derivative steps, and matching option records.
        Discrete retention controls change stored evidence rather than completed solver work.
        """
        _normalize_real_fields(self)
        if self.history_limit is not None:
            _validate_integer(self.history_limit, "history_limit", 1)
        _validate_integer(self.history_stride, "history_stride", 1)
        _validate_integer(self.max_iterations, "max_iterations", 0)
        if self.objective_tolerance < 0.0 or not np.isfinite(self.objective_tolerance):
            raise ValueError("objective_tolerance must be finite and nonnegative.")
        if self.gradient_step <= 0.0 or not np.isfinite(self.gradient_step):
            raise ValueError("gradient_step must be finite and positive.")
        if self.hessian_step <= 0.0 or not np.isfinite(self.hessian_step):
            raise ValueError("hessian_step must be finite and positive.")
        if self.curvature_tolerance < 0.0 or not np.isfinite(self.curvature_tolerance):
            raise ValueError("curvature_tolerance must be finite and nonnegative.")
        if not isinstance(self.line_search, GoldenSectionOptions):
            raise TypeError("line_search must be GoldenSectionOptions.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        for name in ("retain_evaluations", "retain_line_search", "retain_derivatives"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if not isinstance(self.normalize_direction, bool):
            raise TypeError("normalize_direction must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class PopulationOptions(ImmutableArrayRecord):
    """Shared controls for population methods.

    Control population size, random sampling, stopping rules, and retained generations.
    A population maintains several candidate designs rather than one local iterate.

    The supplied NumPy Generator stores the random state used for sampling and variation.
    Reusing it advances that state; equal fresh seeds reproduce the same draws for the same calls.

    Attributes
    ----------
    history_stride : int
        Retain the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration.
    history_limit : int | None
        Maximum retained iteration records after stride thinning. None keeps
        every selected record; a positive cap keeps the most recent records.
    max_iterations : int
        Maximum number of algorithm iterations.
    population_size : int
        Number of candidate solutions maintained in the population.
    population_tolerance : float
        Convergence tolerance on the spread of objective values across the population.
        Only the default criterion uses it; a supplied convergence_function does not.
    evaluation : EvaluationOptions
        Scalarization, constraint penalties, barriers, and merit weights.
    generator : Generator | None
        NumPy Generator controlling random operations; integer seeds are not accepted.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    history_limit: int | None = None
    history_stride: int = 1
    max_iterations: int = 100
    population_size: int = 40
    population_tolerance: float = 1e-5
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate population size, work limits, stopping controls, and explicit random state.

        Require discrete counts and a finite nonnegative convergence tolerance.
        A supplied Generator owns its random state instead of changing NumPy's global state.
        """
        _normalize_real_fields(self)
        if self.history_limit is not None:
            _validate_integer(self.history_limit, "history_limit", 1)
        _validate_integer(self.history_stride, "history_stride", 1)
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.population_size, "population_size", 1)
        if self.population_tolerance < 0.0 or not np.isfinite(self.population_tolerance):
            raise ValueError("population_tolerance must be finite and nonnegative.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)
