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
from designopt.core.validation import validate_integer
from designopt.point.evaluation import EvaluationOptions
from designopt.point.line_search import GoldenSectionOptions
from designopt.point.problem import EvaluationBudget, _normalize_real_fields
from designopt.point.results import StopCallback


def _validate_rng(value: object, name: str = "rng") -> None:
    """Validate one random-generator control before any solver work.

    A random number generator (RNG) control accepts a NumPy ``Generator``, a nonnegative integer
    seed, or None. A seed is an integer that sets the initial state of a new generator. The
    solver later converts the value with ``numpy.random.default_rng``: a Generator is used
    directly, an integer seed creates a new generator at each solve, and None draws fresh
    operating-system entropy. Booleans are rejected, because ``True`` is not a meaningful seed.

    Parameters
    ----------
    value : object
        Candidate control value.
    name : str
        Field name used in the error messages.

    Raises
    ------
    TypeError
        ``value`` is not a Generator, a non-boolean integer, or None.
    ValueError
        ``value`` is a negative integer; NumPy seeds must be nonnegative.
    """

    if value is None or isinstance(value, Generator):
        return
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a numpy.random.Generator, an integer seed, or None.")
    if value < 0:
        raise ValueError(f"{name} integer seed must be nonnegative.")


@dataclass(frozen=True, slots=True, eq=False)
class FeasibleStartOptions(ImmutableArrayRecord):
    """Scoped recovery controls used before a wrapper's main solver.

    Set separate recovery work limits, randomness, and optional callback row limits. The recovery
    phase minimizes positive inequality residuals plus squared equality residuals. The main solver
    continues from the returned candidate even if the recovery attempt remains infeasible. Recovery
    termination and original residual feasibility are separate evidence.

    Polishing runs a local solver after population search.
    A random number generator (RNG) stores and advances the state used to produce reproducible
    draws. A seed is an integer that sets the initial state of a new generator.

    Parameters
    ----------
    continuous_max_iterations : int
        Sequential Least Squares Programming (SLSQP) recovery iterations;
        default 200. Its ftol remains the constraint
        tolerance floored at ``1e-12``.
    integer_max_iterations : int
        Differential-evolution recovery iterations; default 50. A nonnegative integer.
    integer_population_size : int
        Differential-evolution population multiplier per variable; default 8. A positive integer.
    integer_polish : bool
        Enable differential-evolution local polishing; default False.
    rng : numpy.random.Generator | int | None
        Recovery random generator: a Generator, a nonnegative integer seed, or None. None uses
        the ``rng`` of the main solver options when that record has one. ``solve`` converts that
        main ``rng`` into one Generator before the run, so the same generator advances through
        the recovery and the main solver, and one integer seed reproduces both phases. Only
        integer recovery (SciPy differential evolution) draws random values.
    evaluation_budget : EvaluationBudget | None
        Independent recovery callback row caps. The enclosing problem's caps
        also apply to the entire workflow, including recovery and final checks.
    """

    continuous_max_iterations: int = 200
    integer_max_iterations: int = 50
    integer_population_size: int = 8
    integer_polish: bool = False
    rng: Generator | int | None = None
    evaluation_budget: EvaluationBudget | None = None

    def __post_init__(self) -> None:
        """Validate recovery counts, random generator, and independent callback budget.

        Require discrete work limits before model evaluation.
        Validate the random generator control; None remains allowed for it and for the callback
        budget. Recovery uses its own settings while the enclosing workflow can impose a total
        row cap.
        """
        validate_integer(self.continuous_max_iterations, "continuous_max_iterations", minimum=0)
        validate_integer(self.integer_max_iterations, "integer_max_iterations", minimum=0)
        validate_integer(self.integer_population_size, "integer_population_size", minimum=1)
        if not isinstance(self.integer_polish, bool):
            raise TypeError("integer_polish must be a boolean.")
        _validate_rng(self.rng)
        if self.evaluation_budget is not None and not isinstance(
            self.evaluation_budget, EvaluationBudget
        ):
            raise TypeError("evaluation_budget must be EvaluationBudget or None.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class LocalOptions(ImmutableArrayRecord):
    """Shared controls for local derivative-based methods.

    Control derivative-based solver work, direction calculation, stop rules, and retained records.
    Separate retention controls preserve work counts when callers discard detailed trace data.

    Steepest descent, conjugate gradient, quasi-Newton, and modified Newton use two stop
    tolerances. ``objective_tolerance`` decides when progress has become small.
    ``gradient_tolerance`` then decides whether that stop is a convergence certificate.
    The solver computes one more gradient g at the accepted design x and measures the infinity
    norm of the projected gradient mapping ``x - clip(x - g, lower, upper)``.
    This norm is zero exactly when no bound-feasible first-order descent remains, which is
    first-order stationarity for a box. A value at most ``gradient_tolerance`` gives CONVERGED.
    A larger value gives STALLED, which is not a success.

    The Hessian contains second derivatives. float64 eps is the gap between 1 and the next larger
    double-precision value. A stride keeps records at a chosen iteration spacing.

    Attributes
    ----------
    history_stride : int
        Retain the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration. A positive integer.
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
        Maximum number of algorithm iterations. A nonnegative integer.
    objective_tolerance : float
        Finite nonnegative tolerance on the absolute change of the evaluator scalar between
        accepted designs; default ``1e-6``. A change at most this value stops the search.
        The stop is a success only if the projected-gradient check also passes.
    gradient_tolerance : float
        Finite nonnegative tolerance on the infinity norm of the projected gradient mapping
        ``x - clip(x - g, lower, upper)``; default ``1e-6``. It is absolute. The subtraction
        ``x - g`` is a gradient step with step size one. A component equals ``g_i`` when that step
        stays inside the bounds; otherwise its magnitude equals the distance to the crossed bound.
        The measure therefore depends on the scaling of the objective and the design
        coordinates. Finite-difference gradients carry rounding noise of about
        ``eps * |f| / h``, where ``h = gradient_step * max(1, |x_i|)`` is the probe step.
        A large objective magnitude can therefore need a larger tolerance or an analytic
        ``gradient_function``.
    gradient_step : float
        Finite-difference step size used when estimating gradients numerically.
    hessian_step : float
        Positive Hessian finite-difference step; default cube root of float64 eps.
    curvature_tolerance : float
        Finite nonnegative curvature threshold used by quasi-Newton updates;
        default ``1e-12``.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
        Only the line-search copy is rescaled. The conjugate-gradient recurrence keeps the
        unnormalized projected direction. A line search that selects the same point for any
        positive direction scale, such as the default golden-section search or an exact
        search, then gives the same iterates in exact arithmetic.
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
    gradient_tolerance: float = 1e-6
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
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.objective_tolerance < 0.0 or not np.isfinite(self.objective_tolerance):
            raise ValueError("objective_tolerance must be finite and nonnegative.")
        if self.gradient_tolerance < 0.0 or not np.isfinite(self.gradient_tolerance):
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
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

    The random number generator (RNG) stores the random state used for sampling and variation.
    The solver converts ``rng`` with ``numpy.random.default_rng`` and records the state of the
    converted generator before its first draw in ``initial_rng_state`` of the result.
    A supplied Generator advances with each solve. An integer seed creates a new generator at
    each solve, so repeated solves with the same options give the same draws.

    Attributes
    ----------
    history_stride : int
        Retain the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration. A positive integer.
    history_limit : int | None
        Maximum retained iteration records after stride thinning. None keeps
        every selected record; a positive cap keeps the most recent records.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    population_size : int
        Number of candidate solutions maintained in the population. A positive integer.
    population_tolerance : float
        Convergence tolerance on the spread of objective values across the population.
        Only the default criterion uses it; a supplied convergence_function does not.
    evaluation : EvaluationOptions
        Scalarization, constraint penalties, barriers, and merit weights.
    rng : Generator | int | None
        Random generator of the initial sampling and the variation steps: a NumPy Generator,
        a nonnegative integer seed, or None for fresh operating-system entropy.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    history_limit: int | None = None
    history_stride: int = 1
    max_iterations: int = 100
    population_size: int = 40
    population_tolerance: float = 1e-5
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate population size, work limits, stopping controls, and the random generator.

        Require discrete counts and a finite nonnegative convergence tolerance.
        The random generator control owns its random state instead of changing NumPy's global
        state.
        """
        _normalize_real_fields(self)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.population_size, "population_size", minimum=1)
        if self.population_tolerance < 0.0 or not np.isfinite(self.population_tolerance):
            raise ValueError("population_tolerance must be finite and nonnegative.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)
