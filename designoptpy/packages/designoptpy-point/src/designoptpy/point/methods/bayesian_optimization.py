# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bayesian optimization of a bounded scalar objective with a Gaussian-process surrogate.

Bayesian optimization suits expensive objectives with few continuous variables. A surrogate is
a cheap model fitted to the observations. Here it is a Gaussian process (GP), which predicts a
mean and an uncertainty at every design. An acquisition function turns this prediction into a
score: a low predicted mean and a large uncertainty both raise it. The solver evaluates the
designs with the best scores, refits the model, and repeats. Each evaluation thus goes where the
model expects an improvement or knows little. The model itself costs more with each observation.

The algorithm has four steps:

1. Evaluate the initial designs and select the incumbent (best candidate so far): the lowest
   objective among the feasible observations, or among all observations when none is feasible.
2. Fit a GP to the newest observations, when the next acquisition needs a model or the result
   keeps one.
3. Maximize the acquisition with a local search from each trial start. Evaluate the
   highest-scored candidates, by default only those not observed yet, and update the incumbent
   from all observations.
4. Stop at a feasible objective threshold, a limit or budget, a requested stop, or when no new
   candidate is left. Optionally evaluate the selected design once more and return this fresh
   observation. Only a fresh observation shows that a noisy or stateful objective still meets
   the target at that design.

Gaussian process. The model writes the standardized response ``t`` as a trend
``h(u) @ beta``, plus a zero-mean random function with the covariance
``k(u, u') = s2 * rho(r)``, plus independent observation noise of variance ``noise``:

- ``u`` is the standardized design: each coordinate minus its mean, divided by its sample
  standard deviation. The responses are standardized in the same way. The length scale is then
  independent of the design units, and ``s2`` and ``noise`` are multiples of the response
  variance, so the uncertainty scale follows the data. The input center does not change the
  predictions of an identified model: every kernel depends only on coordinate differences, and
  every basis with an intercept contains each shift of its own columns. Such a basis also
  absorbs the response center exactly.
- ``r = ||u - u'|| / length_scale`` is the scaled distance. All coordinates share one length
  scale: the kernel is isotropic.
- ``rho`` is the correlation of the kernel family. The squared exponential
  ``exp(-r**2 / 2)`` gives an infinitely differentiable surface. The Matern 5/2 kernel
  ``(1 + sqrt(5) r + 5 r**2 / 3) exp(-sqrt(5) r)`` gives a twice differentiable surface, the
  Matern 3/2 kernel ``(1 + sqrt(3) r) exp(-sqrt(3) r)`` a once differentiable surface, and the
  exponential kernel ``exp(-r)`` a continuous but rough one. The rational quadratic
  ``(1 + r**2 / (2 alpha))**(-alpha)`` mixes squared exponentials of many length scales; a
  large shape ``alpha`` approaches the squared exponential.
- ``h(u)`` holds the mean-basis columns: none (``zero``), ``[1]`` (``constant``),
  ``[1, u]`` (``linear``), or ``[1, u, u**2]`` (``quadratic``). The quadratic basis has no
  cross products, so it has ``1 + 2 d`` columns instead of ``(d + 1)(d + 2) / 2`` for ``d``
  coordinates and needs fewer training rows. The zero basis has no coefficient to absorb a
  shift, so it does not center the responses: its prior mean stays zero in response units.

For a fixed covariance ``K = k(U, U) + noise * I`` of the training designs ``U``, the
coefficients ``beta`` are the generalized least-squares (GLS) solution, which weights each
residual by ``K^-1``. A Cholesky factorization ``K = L @ L.T`` gives every solve without an
explicit inverse. With the cross-covariance ``k`` between a query and the training designs,
the prediction is:

- mean ``h(u) @ beta + k @ K^-1 (t - H @ beta)``, where ``H`` holds the basis rows of ``U``;
- latent variance ``s2 - ||L^-1 k||**2``, which equals ``s2 - k @ K^-1 @ k`` and needs only one
  triangular solve.

The latent variance describes the modeled function; the response variance adds ``noise``. A
new evaluation reduces the latent variance but not the noise, so the acquisitions use the
latent variance. Predictions treat ``beta`` as known (a plug-in estimate), so they omit the
variance of the estimated coefficients.

Fit. Integration over the unknown function values gives the Gaussian density of the
observations: the marginal likelihood. For each covariance, the fit inserts the GLS ``beta``
(a profile likelihood). It then maximizes the result over the length scale, ``s2``,
``noise``, and the rational-quadratic shape (type-II maximum likelihood). This calibrates the
predictive variance that the acquisitions use. The search works in logarithmic coordinates,
which keep every setting positive. Lower bounds keep the kernel finite and the covariance well
conditioned for nearly duplicate designs; no setting has an upper bound.

The likelihood can have several local maxima, for example a smooth noisy fit and a
near-interpolating fit. A local search finds the one near its start. The data-based start
gives half of the response variance to the signal and half to the noise, a neutral point
between these two. Tradeoff: on small data sets the fit can therefore stop at a smoother,
noisier model than an interpolating start would, and the acquisition choices change. A warm
start (``warm_start_hyperparameters``) begins each refit at the settings of the previous fit
of the same response. These settings belong to the standardization of the previous data, so
the start lies near, not at, the previous optimum. The search usually needs fewer likelihood
evaluations, but it can stay in the basin of the previous optimum, so the models, the selected
designs, and the work counts can change.

Acquisition. With the improvement ``I = current_best - mean - exploration``, the latent
standard deviation ``s``, and ``z = I / s``:

- expected improvement (EI) is ``I * Phi(z) + s * phi(z)``, the average of ``max(I, 0)`` over
  the predicted distribution;
- probability of improvement (PI) is ``Phi(z)``, the probability of beating the target.

``Phi`` and ``phi`` are the standard normal distribution and density functions. A zero
deviation gives the deterministic limits: ``max(I, 0)`` for EI, and 1 or 0 for PI. The
exploration offset lowers the target, so the score prefers uncertain regions to small
predicted gains.

Constraints. Actual constraint residuals always decide the incumbent and the final
feasibility. Models only guide the acquisition search, in one of three ways:

- Direct constraints: the search queries the constraint callbacks, which costs evaluations.
- Surrogate constraints: one model per constraint column; the search requires the predicted
  means to satisfy the constraints. A predicted mean gives no probability of feasibility.
- Modeled feasibility: one model per inequality column. For column ``j`` with the latent mean
  ``mu_j(x)``, the latent deviation ``sigma_j(x)``, and the tolerance ``t_j``, the column
  probability is ``Phi((t_j - mu_j) / sigma_j)``; a zero deviation gives 1 when
  ``mu_j <= t_j`` and 0 otherwise. The probability of feasibility ``PF(x)`` is the product
  over the columns. The search maximizes ``acquisition(x) * PF(x)`` without constraints, or
  ``PF(x)`` alone while no observation is feasible. With expected improvement as the
  acquisition, the product is the expected feasible improvement (Schonlau, Welch, and Jones
  1998; Gardner et al. 2014 call it constrained expected improvement). It rewards designs that
  are likely feasible and likely better, and it needs neither a feasible region in the search
  nor a constraint query. It assumes conditionally independent constraint columns; correlated
  constraints make it too small or too large. It guides the search; it does not certify feasibility.

Work budgets. The evaluation budget of the problem counts callback rows. Two more budgets
(``max_model_fits`` and ``max_acquisition_rows``) limit the work of the surrogate. One model fit is
one fit of one response: the objective or one constraint column. One acquisition row is one design
at which the solver evaluates its search score.

Limits. Each likelihood evaluation costs ``O(n**3)`` operations, and the model stores
``O(n**2)`` numbers for ``n`` training rows. A basis with more columns than training rows, or
with dependent columns, is not identified; the fit then uses the minimum-norm coefficients. The
zero basis assumes responses that vary around zero. The solver does not search kernel families
or per-coordinate length scales; a ``model_trainer`` can supply such a model. Tradeoff: a
fixed family is cheaper and repeats without random choices, but it can fit a response worse
than a searched family.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import bayesian_optimization, BayesianOptions
>>> result = bayesian_optimization(problem, options=BayesianOptions(
...     initial_evaluations=3, max_iterations=1, trial_batch_size=4,
...     rng=7,
... ))
>>> bool(result.objective_value <= 1.0 + 1e-12)
True
>>> acquisition_step = result.history[0]
>>> bool(np.all(problem.bounds.contains(acquisition_step.candidate_points)))
True
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal, Protocol

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import OptimizeResult, minimize
from scipy.special import erfcx, ndtr

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import (
    DEFAULT_CONSTRAINT_TOLERANCE,
    Bounds,
    ConstraintValues,
    OptimizationProblem,
    _as_real_scalar,
    _normalize_real_fields,
)
from designoptpy.point.results import (
    BayesianOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)

# Lower limit of the length scale and of the signal standard deviation. The fit uses it as
# the only limit of these two settings: the length scale in standardized design units and the
# signal standard deviation in response units. A zero length scale or signal would make the
# kernel undefined or singular.
_KERNEL_SCALE_FLOOR = 1e-6
# Floor of the data-based start values, and the offset of a fitted noise start: a fitted noise
# standard deviation starts at least this far above its lower bound, not on the bound.
_START_FLOOR = 1e-3

# Kernel families of the point Gaussian process: the correlation as a function of the scaled
# distance between two standardized designs. One length scale is shared by all coordinates.
type GaussianKernelName = Literal[
    "squared_exponential", "exponential", "matern32", "matern52", "rational_quadratic"
]
# Mean-basis families of the point Gaussian process: the trend columns on standardized designs.
type GaussianBasisName = Literal["zero", "constant", "linear", "quadratic"]
# Score that the acquisition search of an iteration optimized: the plain acquisition, the
# acquisition times the probability of feasibility, or the probability alone.
type BayesianAcquisitionKind = Literal["acquisition", "feasibility_weighted", "feasibility"]
# Kinds of the response of one model fit (see BayesianResponse).
_RESPONSE_KINDS: tuple[Literal["objective", "inequality", "equality"], ...] = (
    "objective",
    "inequality",
    "equality",
)
_KERNEL_NAMES: tuple[GaussianKernelName, ...] = (
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
)
_BASIS_NAMES: tuple[GaussianBasisName, ...] = ("zero", "constant", "linear", "quadratic")
# The exact gradients of the likelihood and the acquisition use the formulas of this family.
_ANALYTIC_FAMILY_TEXT = "kernel='squared_exponential' and basis='constant'"


@dataclass(frozen=True, slots=True, eq=False)
class BayesianOptions(ImmutableArrayRecord):
    """Options of :func:`bayesian_optimization`.

    The covariance settings ``kernel_length_scale``, ``signal_variance``, and ``noise`` are in the
    standardized units of the module docstring. With ``fit_hyperparameters``, they and
    ``rational_quadratic_alpha`` are the start values of each likelihood fit; otherwise they are
    fixed. None selects the data-based value of :meth:`GaussianProcess.fit`. The same policy fits
    the objective model and every constraint model.

    Attributes
    ----------
    max_iterations : int, default=30
        Largest number of acquisition iterations, at least 0.
    initial_evaluations : int, default=10
        Target number of initial observations, at least 1, including the initial designs of the
        problem. The solver samples the rest. The removal of exact repeats can leave fewer.
    trial_batch_size : int, default=100
        Number of trial starts of the acquisition search per iteration, at least 1.
    evaluate_from_batch : int, default=1
        Largest number of highest-scored candidates evaluated per iteration, in
        [1, trial_batch_size].
    allow_repeated_evaluations : bool, default=False
        False removes exact repeats from the initial designs (``initial_points`` of
        :class:`~designoptpy.point.BayesianOptimizationResult` states the order) and skips
        observed candidates. True lets a noisy objective be evaluated again at an observed
        design.
    initial_exploration : float, default=0.2
        Exploration offset of the first iteration, finite and at least 0. The built-in
        acquisitions subtract it from the improvement target; a custom acquisition can use it
        differently. ``exploration_update`` of :func:`bayesian_optimization` sets the later
        offsets.
    objective_threshold : float, default=-inf
        A feasible incumbent at or below this value stops the run. Any value except NaN; negative
        infinity disables the stop.
    constraint_tolerance : float | None, default=None
        Feasibility tolerance of every constraint column, finite and at least 0. None keeps the
        tolerance of each constraint source, and ``1e-6`` for a residual without one.
    rng : Generator | int | None, default=None
        Random source of the initial and trial samples: a NumPy Generator, an integer seed of at
        least 0, or None for fresh operating-system entropy.
    kernel_length_scale : float | None, default=None
        Start (or fixed) length scale in standardized design units, finite and positive.
    signal_variance : float | None, default=None
        Start (or fixed) signal variance in standardized response units, finite and positive.
    noise : float | None, default=None
        Start (or fixed) noise variance in standardized response units, finite and at least 0. A
        fit raises a smaller start to the noise lower bound.
    fit_hyperparameters : bool, default=True
        True fits the covariance settings by maximum likelihood at every model fit. False keeps
        the start values fixed.
    noise_standard_deviation_lower_bound : float | None, default=None
        Finite lower bound, at least 0, of the fitted noise standard deviation in response units.
        None uses the default of :meth:`GaussianProcess.fit`, which also states when to change it.
    hyperparameter_max_iterations : int, default=100
        Iteration limit of each likelihood fit, at least 1.
    likelihood_gradient : {'finite_difference', 'analytic'}, default="finite_difference"
        Gradient of the likelihood fit, with the tradeoff stated in :meth:`GaussianProcess.fit`.
        ``'analytic'`` requires ``kernel='squared_exponential'`` and ``basis='constant'``.
    acquisition_max_iterations : int, default=100
        Iteration limit of each built-in acquisition search, at least 1. This search is SciPy
        sequential least squares programming (SLSQP).
    acquisition_gradient : {'finite_difference', 'analytic'}, default="finite_difference"
        Gradient of the built-in SLSQP search. ``'finite_difference'`` lets SciPy estimate it with
        ``n_variables + 1`` acquisition calls per gradient. ``'analytic'`` passes the exact
        gradient of the built-in acquisition with one value-and-gradient call, and scores the
        candidates in one batched call. It requires a built-in acquisition, the built-in search,
        ``kernel='squared_exponential'``, ``basis='constant'``, and a model of exactly the type
        :class:`GaussianProcess` of that family. It excludes ``modeled_feasibility``. Tradeoff:
        SLSQP follows another gradient, so a seeded run can differ from the default in low-order
        digits, and then in the evaluated designs.
    max_training_samples : int | None, default=None
        Number of newest observations of each model fit, at least 1, or None for all. Tradeoff: a
        window lowers the cubic fit cost, but the older observations then leave the fitted surface
        and its uncertainty, which can change the acquisition choices and the solution quality. The
        incumbent and the repeat test always use all observations.
    reevaluate_final_candidate : bool, default=False
        True evaluates the objective and all constraints once more at the selected design after
        the loop, appends this fresh observation, and returns it. It refits no model. A fresh
        infeasible observation withdraws a threshold success with FINAL_FEASIBILITY_FAILED, and a
        fresh objective above the threshold withdraws it with FINAL_OBJECTIVE_THRESHOLD_FAILED. A
        fresh observation that reaches the threshold gives OBJECTIVE_THRESHOLD, except after
        STOPPED. If the budget denies the fresh observation, the result keeps the selected
        observation with MAX_EVALUATIONS and ``feasible=None``. The fresh rows count in the
        evaluation counts.
    stop_callback : StopCallback | None, default=None
        Called with each completed iteration record, also the record of an iteration that found no
        new candidate. A True return stops the run with STOPPED.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th iteration record, at least 1.
    history_limit : int | None, default=None
        Keep at most this many of the most recent records, at least 0. Zero keeps none, and None
        keeps all. ``n_iterations`` and ``stop_callback`` still see every iteration.
    retain_surrogates : bool, default=True
        True keeps the fitted models: the initial model, the models of each recorded iteration, and
        the final model. False keeps none and skips every fit
        that no later acquisition needs, for example the fit after the last batch.
    retain_trial_points : bool, default=True
        True keeps the trial starts, the candidates, and the optimizer outputs in each iteration
        record, for acquisition plots.
    kernel : GaussianKernelName, default="squared_exponential"
        Kernel family of every built-in model: ``'squared_exponential'``, ``'exponential'``,
        ``'matern32'``, ``'matern52'``, or ``'rational_quadratic'`` (see the module docstring).
    basis : GaussianBasisName, default="constant"
        Mean basis of every built-in model: ``'zero'``, ``'constant'``, ``'linear'``, or
        ``'quadratic'`` (see the module docstring).
    rational_quadratic_alpha : float | None, default=None
        Start (or fixed) shape of the rational-quadratic kernel, finite and positive. Only valid
        with ``kernel='rational_quadratic'``. None starts at 1.
    use_surrogate_constraints : bool, default=False
        True constrains the acquisition search with the predicted constraint means and makes no
        constraint query. False queries the constraint callbacks. Each query evaluates only the
        residual group that SciPy requests: a separate inequality or equality callback runs once
        per request of its group, and a combined callback runs once per request. These queries
        count toward the evaluation budget.
    modeled_feasibility : bool, default=False
        True fits one model per inequality column at the start of each iteration, with the
        objective policy (window, family, warm start). The search then maximizes the score of the
        module docstring without constraints and without constraint queries. The column tolerances
        are ``constraint_tolerance`` when set, else the tolerances of the observed columns. It
        needs inequality constraints only, and it excludes ``use_surrogate_constraints`` and
        ``acquisition_gradient='analytic'``.
    max_model_fits : int | None, default=None
        Largest number of model fits of the run, at least 1, or None for no limit. The initial fit
        is always allowed. An iteration starts only when all its fits fit the budget: one objective
        fit for a stale model and one fit per constraint model. When the budget denies the refit
        after a batch, the iteration keeps its record without a new model. The run then stops after
        this record with MAX_MODEL_FITS, or STOPPED on a stop request, and returns no surrogate,
        because no model describes all observations.
    max_acquisition_rows : int | None, default=None
        Largest number of acquisition rows of the run, at least 1, or None for no limit. An
        iteration does not start without a remaining row. A request beyond the remaining rows is
        denied before evaluation: the iteration keeps no record, does not count, and the run stops
        with MAX_ACQUISITION_ROWS. Tradeoff: SLSQP does not know its request count in advance, so
        the budget stops a search instead of shortening it, and the work of the last iteration is
        lost.
    warm_start_hyperparameters : bool, default=False
        True starts each refit of a response at the fitted settings of its previous fit, with the
        tradeoff of the module docstring. The configured start values then apply only to the first
        fit of each response. A ``model_trainer`` receives the previous model in
        :attr:`BayesianFitContext.previous`. It requires ``fit_hyperparameters=True``.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain, or two fields form an
        excluded combination.
    """

    allow_repeated_evaluations: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    retain_surrogates: bool = True
    retain_trial_points: bool = True
    max_iterations: int = 30
    initial_evaluations: int = 10
    trial_batch_size: int = 100
    evaluate_from_batch: int = 1
    initial_exploration: float = 0.2
    objective_threshold: float = -np.inf
    constraint_tolerance: float | None = None
    rng: Generator | int | None = None
    kernel_length_scale: float | None = None
    signal_variance: float | None = None
    noise: float | None = None
    use_surrogate_constraints: bool = False
    fit_hyperparameters: bool = True
    noise_standard_deviation_lower_bound: float | None = None
    hyperparameter_max_iterations: int = 100
    likelihood_gradient: Literal["finite_difference", "analytic"] = "finite_difference"
    acquisition_max_iterations: int = 100
    acquisition_gradient: Literal["finite_difference", "analytic"] = "finite_difference"
    max_training_samples: int | None = None
    reevaluate_final_candidate: bool = False
    stop_callback: StopCallback | None = None
    kernel: GaussianKernelName = "squared_exponential"
    basis: GaussianBasisName = "constant"
    rational_quadratic_alpha: float | None = None
    modeled_feasibility: bool = False
    max_model_fits: int | None = None
    max_acquisition_rows: int | None = None
    warm_start_hyperparameters: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains and the errors."""
        _normalize_real_fields(self)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in (
            "allow_repeated_evaluations",
            "retain_surrogates",
            "retain_trial_points",
            "reevaluate_final_candidate",
            "modeled_feasibility",
            "warm_start_hyperparameters",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        for name in ("max_model_fits", "max_acquisition_rows"):
            if getattr(self, name) is not None:
                validate_integer(getattr(self, name), name, minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.initial_evaluations, "initial_evaluations", minimum=1)
        validate_integer(self.trial_batch_size, "trial_batch_size", minimum=1)
        validate_integer(self.evaluate_from_batch, "evaluate_from_batch", minimum=1)
        validate_integer(
            self.hyperparameter_max_iterations, "hyperparameter_max_iterations", minimum=1
        )
        validate_integer(self.acquisition_max_iterations, "acquisition_max_iterations", minimum=1)
        object.__setattr__(
            self,
            "likelihood_gradient",
            parse_choice(
                self.likelihood_gradient,
                ("finite_difference", "analytic"),
                name="likelihood_gradient",
            ),
        )
        object.__setattr__(
            self,
            "acquisition_gradient",
            parse_choice(
                self.acquisition_gradient,
                ("finite_difference", "analytic"),
                name="acquisition_gradient",
            ),
        )
        if self.max_training_samples is not None:
            validate_integer(self.max_training_samples, "max_training_samples", minimum=1)
        if self.evaluate_from_batch > self.trial_batch_size:
            raise ValueError("evaluate_from_batch must not exceed trial_batch_size.")
        if self.initial_exploration < 0.0 or not np.isfinite(self.initial_exploration):
            raise ValueError("initial_exploration must be finite and nonnegative.")
        if np.isnan(self.objective_threshold):
            raise ValueError("objective_threshold must not be NaN.")
        if self.constraint_tolerance is not None and (
            self.constraint_tolerance < 0.0 or not np.isfinite(self.constraint_tolerance)
        ):
            raise ValueError("constraint_tolerance must be finite and nonnegative.")
        _validate_rng(self.rng)
        if self.kernel_length_scale is not None and (
            self.kernel_length_scale <= 0.0 or not np.isfinite(self.kernel_length_scale)
        ):
            raise ValueError("kernel_length_scale must be finite and positive.")
        if self.signal_variance is not None and (
            self.signal_variance <= 0.0 or not np.isfinite(self.signal_variance)
        ):
            raise ValueError("signal_variance must be finite and positive.")
        if self.noise is not None and (self.noise < 0.0 or not np.isfinite(self.noise)):
            raise ValueError("noise must be finite and nonnegative.")
        if self.noise_standard_deviation_lower_bound is not None and (
            self.noise_standard_deviation_lower_bound < 0.0
            or not np.isfinite(self.noise_standard_deviation_lower_bound)
        ):
            raise ValueError("noise_standard_deviation_lower_bound must be finite and nonnegative.")
        if not isinstance(self.use_surrogate_constraints, bool) or not isinstance(
            self.fit_hyperparameters, bool
        ):
            raise TypeError("use_surrogate_constraints and fit_hyperparameters must be booleans.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        kernel, basis, _ = _resolved_family(self.kernel, self.basis, self.rational_quadratic_alpha)
        object.__setattr__(self, "kernel", kernel)
        object.__setattr__(self, "basis", basis)
        default_family = self.kernel == "squared_exponential" and self.basis == "constant"
        if self.likelihood_gradient == "analytic" and not default_family:
            raise ValueError(f"likelihood_gradient='analytic' requires {_ANALYTIC_FAMILY_TEXT}.")
        if self.acquisition_gradient == "analytic" and not default_family:
            raise ValueError(f"acquisition_gradient='analytic' requires {_ANALYTIC_FAMILY_TEXT}.")
        if self.warm_start_hyperparameters and not self.fit_hyperparameters:
            raise ValueError("warm_start_hyperparameters requires fit_hyperparameters=True.")
        if self.modeled_feasibility and self.use_surrogate_constraints:
            raise ValueError("modeled_feasibility and use_surrogate_constraints are exclusive.")
        if self.modeled_feasibility and self.acquisition_gradient == "analytic":
            raise ValueError(
                "acquisition_gradient='analytic' does not support modeled_feasibility."
            )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BayesianIteration(IterationRecord):
    """Record of one acquisition iteration: the search, the evaluated batch, and the refit.

    The scores come from the model and the incumbent before the evaluation
    (``previous_surrogate`` and ``previous_best_value``). ``surrogate`` is the model refitted after
    the evaluation. The record thus keeps the model that made the decisions apart from the model
    that the decisions produced. ``point`` and ``objective_value`` hold the incumbent after this
    iteration.

    Attributes
    ----------
    exploration : float
        Exploration offset of this iteration.
    trial_points : FloatArray
        Starts of the acquisition search, shape (trial_batch_size, n_variables). Zero rows when
        ``retain_trial_points`` is False.
    candidate_points : FloatArray
        Designs that the search returned, clipped to the bounds, one per trial start. Zero rows
        when ``retain_trial_points`` is False.
    predicted_improvement : FloatArray
        Search score of each candidate, shape (trial_batch_size,), kept also when
        ``retain_trial_points`` is False. ``acquisition_kind`` names the score.
    evaluated_points : FloatArray
        Candidates evaluated in this iteration, shape (n_evaluated, n_variables). Zero rows when
        the search returned no new design and the run stopped with NO_FEASIBLE_STEP.
    evaluated_objectives : FloatArray
        Objective values at ``evaluated_points``.
    surrogate : object | None
        Objective model refitted after the evaluations of this iteration; without evaluations, the
        unchanged ``previous_surrogate``. None when ``retain_surrogates`` is False, or after a
        denied refit (see ``BayesianOptions.max_model_fits``). The final status does not show a
        denied refit, because a fresh final observation can change it.
    previous_surrogate : object | None
        Model that scored the candidates. None when ``retain_surrogates`` is False. Acquisition
        plots need it.
    previous_best_value : float | None
        Incumbent objective that the scores used as ``current_best``. None marks missing evidence.
    evaluation_offset : int | None
        Number of observations before this iteration, independent of history thinning. None marks
        missing evidence.
    acquisition_uncertainty_kind : {'latent'} | None
        Uncertainty kind of the scores: ``'latent'`` for the built-in acquisitions, None for a
        custom acquisition, whose kind the solver does not know.
    training_sample_count : int | None
        Number of observations of the refit after this iteration; without evaluations, the count of
        the unchanged model. None when no refit followed: ``retain_surrogates`` is False, or the
        model-fit budget denied the refit.
    acquisition_optimizer_outputs : tuple[AcquisitionOptimizerOutput, ...]
        Search evidence of each trial start, in start order. Empty when ``retain_trial_points`` is
        False.
    acquisition_kind : {'acquisition', 'feasibility_weighted', 'feasibility'}
        Score that the search optimized: the acquisition without modeled feasibility, the
        acquisition times ``PF`` with a feasible observation, or ``PF`` alone without one.
    predicted_feasibility : FloatArray | None
        ``PF`` at each candidate, shape (trial_batch_size,), in [0, 1], kept also when
        ``retain_trial_points`` is False. None without modeled feasibility.
    previous_feasibility_model : FeasibilityModel | None
        Feasibility model of this search, which redraws the optimized score. None without modeled
        feasibility or when ``retain_surrogates`` is False. Tradeoff: each record keeps one model
        per inequality column.
    """

    exploration: float
    trial_points: FloatArray
    candidate_points: FloatArray
    predicted_improvement: FloatArray
    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    surrogate: object | None = None
    previous_surrogate: object | None = None
    previous_best_value: float | None = None
    evaluation_offset: int | None = None
    acquisition_uncertainty_kind: Literal["latent"] | None = "latent"
    training_sample_count: int | None = None
    acquisition_optimizer_outputs: tuple[AcquisitionOptimizerOutput, ...] = ()
    acquisition_kind: BayesianAcquisitionKind = "acquisition"
    predicted_feasibility: FloatArray | None = None
    previous_feasibility_model: FeasibilityModel | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AcquisitionOptimizerOutput(ImmutableArrayRecord):
    """Evidence of one acquisition search from one trial start.

    The built-in SLSQP search reports every field. A custom ``acquisition_optimizer`` can return
    this record instead of a design vector to keep its own evidence. None marks evidence that the
    optimizer did not report; it never means nonconvergence or zero work.

    Attributes
    ----------
    design : FloatArray
        Design that the optimizer returned, before clipping, a finite vector of shape
        (n_variables,). Required.
    negative_acquisition : float | None
        Finite minimized negative search score at ``design``, as the optimizer reports it. The
        solver clips ``design`` to the bounds and scores it again, so the stored score can differ
        when the optimizer left the bounds.
    converged : bool | None
        Convergence report of the optimizer. For SLSQP it includes constraint satisfaction at the
        SLSQP tolerance.
    termination : str | None
        Termination text of the optimizer.
    iterations : int | None
        Number of optimizer iterations, at least 0.
    acquisition_evaluations : int | None
        Number of calls of the minimized function, at least 0. A value-and-gradient call counts
        once. For SLSQP, the calls of its finite-difference gradient count too.

    Raises
    ------
    TypeError
        ``converged`` is not a bool, ``termination`` is not a string, or a count is not an integer
        (a bool is not an integer); None is valid for each.
    ValueError
        ``design`` is not a finite vector, ``negative_acquisition`` is not one finite value, or a
        count is negative.
    TypeError, ValueError
        ``design`` or ``negative_acquisition`` cannot be converted to real numbers, for example a
        ``dict`` or a complex value.
    """

    design: FloatArray
    negative_acquisition: float | None = None
    converged: bool | None = None
    termination: str | None = None
    iterations: int | None = None
    acquisition_evaluations: int | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states the errors."""
        design = as_float_array(self.design, name="design")
        if design.ndim != 1 or not np.all(np.isfinite(design)):
            raise ValueError("design must be a finite design vector.")
        object.__setattr__(self, "design", design)
        if self.negative_acquisition is not None:
            value = _as_real_scalar(self.negative_acquisition, name="negative_acquisition")
            if not np.isfinite(value):
                raise ValueError("negative_acquisition must be finite when supplied.")
            object.__setattr__(self, "negative_acquisition", value)
        if self.converged is not None and not isinstance(self.converged, bool):
            raise TypeError("converged must be a boolean or None.")
        if self.termination is not None and not isinstance(self.termination, str):
            raise TypeError("termination must be a string or None.")
        for name in ("iterations", "acquisition_evaluations"):
            count = getattr(self, name)
            if count is not None:
                object.__setattr__(self, name, validate_integer(count, name, minimum=0))
        ImmutableArrayRecord.__post_init__(self)


class SurrogateModel(Protocol):
    """Structural type of an objective or constraint model: any object with ``predict``.

    The solver, the built-in acquisitions, and the plots call only ``predict``, so a model need not
    inherit from :class:`GaussianProcess`. A Protocol expresses this structural typing.
    """

    def predict(
        self, points: ArrayLike, *, uncertainty_kind: Literal["response", "latent"] = "response"
    ) -> GaussianProcessPrediction:
        """Return predictive means and standard deviations at design rows.

        Parameters
        ----------
        points : array_like
            One design vector or design rows, shape (n_points, n_variables).
        uncertainty_kind : {'response', 'latent'}
            ``'response'`` includes the observation noise; ``'latent'`` excludes it.

        Returns
        -------
        GaussianProcessPrediction
            Means and standard deviations, shape (n_points,) each.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class FeasibilityModel(ImmutableArrayRecord):
    """Probability of feasibility ``PF`` from one model per inequality constraint column.

    The module docstring defines ``PF``. The solver computes it only through this record, so the
    acquisition search, the iteration record, and the plots use one formula.

    Attributes
    ----------
    inequality_models : tuple[SurrogateModel, ...]
        One fitted model per inequality column, in column order; at least one. The record keeps the
        models as given, not copies.
    tolerances : FloatArray
        Tolerance of each column, finite and at least 0, shape (n_models,). A column residual
        ``r`` is feasible when ``r <= tolerance``.

    Raises
    ------
    ValueError
        No model is supplied, or the tolerances are not one finite nonnegative value per model.
    """

    inequality_models: tuple[SurrogateModel, ...]
    tolerances: FloatArray

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states the errors."""
        models = tuple(self.inequality_models)
        if not models:
            raise ValueError("FeasibilityModel needs at least one inequality model.")
        tolerances = as_float_array(self.tolerances, name="tolerances").reshape(-1)
        if (
            tolerances.size != len(models)
            or not np.all(np.isfinite(tolerances))
            or np.any(tolerances < 0.0)
        ):
            raise ValueError(
                "tolerances must hold one finite nonnegative value per inequality model."
            )
        object.__setattr__(self, "inequality_models", models)
        object.__setattr__(self, "tolerances", tolerances)
        ImmutableArrayRecord.__post_init__(self)

    def probability(self, points: ArrayLike) -> FloatArray:
        """Return the probability of feasibility at design rows.

        Parameters
        ----------
        points : array_like
            One design vector or design rows, shape (n, n_variables).

        Returns
        -------
        FloatArray
            ``PF`` of each row, shape (n,), in [0, 1].

        Raises
        ------
        ValueError
            A model prediction is not one finite mean and one finite nonnegative deviation per row.
        """
        rows = as_float_array(points, name="points")
        rows = rows.reshape(1, -1) if rows.ndim == 1 else rows
        probability = np.ones(rows.shape[0], dtype=np.float64)
        for model, tolerance in zip(self.inequality_models, self.tolerances, strict=True):
            prediction = model.predict(rows, uncertainty_kind="latent")
            mean = as_float_array(prediction.mean, name="feasibility mean").reshape(-1)
            deviation = as_float_array(
                prediction.standard_deviation, name="feasibility deviation"
            ).reshape(-1)
            if (
                mean.shape != (rows.shape[0],)
                or deviation.shape != (rows.shape[0],)
                or not np.all(np.isfinite(mean))
                or not np.all(np.isfinite(deviation))
                or np.any(deviation < 0.0)
            ):
                raise ValueError(
                    "feasibility models must predict one finite mean and one finite "
                    "nonnegative deviation per row."
                )
            # A zero deviation leaves no uncertainty: the column is feasible exactly when its
            # mean meets the tolerance.
            column = (mean <= tolerance).astype(np.float64)
            spread = deviation > 0.0
            column[spread] = _standard_normal_cdf((tolerance - mean[spread]) / deviation[spread])
            probability *= column
        return probability


BayesianSampler = Callable[[Bounds, int, Generator, str], FloatArray]


AcquisitionFunction = Callable[[FloatArray, SurrogateModel, float, float], FloatArray]


AcquisitionOptimizer = Callable[
    [
        Callable[[FloatArray], float],
        FloatArray,
        Bounds,
        Sequence[dict[str, object]],
    ],
    FloatArray | AcquisitionOptimizerOutput,
]


ExplorationUpdate = Callable[[float, float, int], float]


@dataclass(frozen=True, slots=True)
class BayesianResponse:
    """Response of one model fit: the objective or one constraint column.

    The solver fits one model per response. With ``use_surrogate_constraints`` each inequality and
    each equality column is a response; with ``modeled_feasibility`` each inequality column is one.
    A model trainer receives this record in its :class:`BayesianFitContext`. The record is frozen
    and hashable, so a trainer can use it as a dictionary key: to keep its own state per response,
    or to choose another model family for one response.

    Attributes
    ----------
    kind : {'objective', 'inequality', 'equality'}
        Kind of the response. Letter case and ``_`` against ``-`` do not count (the choice-name
        rule of :mod:`designoptpy.core.choices`); the record stores the canonical name.
    column : int | None
        Zero-based column in ``ConstraintValues.inequality`` or ``ConstraintValues.equality``, at
        least 0. None for the objective, and only for it.

    Raises
    ------
    TypeError
        ``kind`` is not a string, or ``column`` is not an integer or None.
    ValueError
        ``kind`` names no known kind, ``column`` is negative, or ``column`` does not match
        ``kind``.

    Examples
    --------
    >>> BayesianResponse("objective")
    BayesianResponse(kind='objective', column=None)
    >>> BayesianResponse("Inequality", 0)
    BayesianResponse(kind='inequality', column=0)
    """

    kind: Literal["objective", "inequality", "equality"]
    column: int | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states the errors."""
        kind = parse_choice(self.kind, _RESPONSE_KINDS, name="kind")
        object.__setattr__(self, "kind", kind)
        if kind == "objective":
            if self.column is not None:
                raise ValueError("column must be None for the objective response.")
            return
        if self.column is None:
            raise ValueError(f"column must be a nonnegative integer for an {kind} response.")
        object.__setattr__(self, "column", validate_integer(self.column, "column", minimum=0))


@dataclass(frozen=True, slots=True, eq=False)
class BayesianFitContext(ImmutableArrayRecord):
    """State of one model fit that the solver passes to a model trainer.

    The solver builds one context per trainer call. With ``warm_start_hyperparameters``,
    ``previous`` is the model that the trainer returned at the previous fit of the same response in
    the same run. It is None at the first fit of each response, and always None without the option.
    The trainer decides how to use it; :func:`fit_bayesian_model` starts its likelihood search
    there, as the built-in fit does.

    Attributes
    ----------
    response : BayesianResponse
        Response of this fit.
    previous : SurrogateModel | None
        Model of the previous fit of ``response``, or None. The record holds the object itself, not
        a copy.

    Raises
    ------
    TypeError
        ``response`` is not a :class:`BayesianResponse`, or ``previous`` is neither None nor an
        object with a callable ``predict``.
    """

    response: BayesianResponse
    previous: SurrogateModel | None = field(metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states the errors."""
        if not isinstance(self.response, BayesianResponse):
            raise TypeError("response must be a BayesianResponse.")
        if self.previous is not None and not callable(getattr(self.previous, "predict", None)):
            raise TypeError("previous must be None or a model with a callable predict method.")
        ImmutableArrayRecord.__post_init__(self)


ModelTrainer = Callable[
    [FloatArray, FloatArray, BayesianOptions, BayesianFitContext], SurrogateModel
]
"""Caller-supplied model fit: ``(points, values, options, context) -> model``.

The ``model_trainer`` parameter of :func:`bayesian_optimization` documents the contract.
"""


@account_evaluations
def bayesian_optimization(
    problem: OptimizationProblem,
    *,
    options: BayesianOptions | None = None,
    sampling_function: BayesianSampler | None = None,
    acquisition_function: AcquisitionFunction | None = None,
    acquisition_optimizer: AcquisitionOptimizer | None = None,
    exploration_update: ExplorationUpdate | None = None,
    model_trainer: ModelTrainer | None = None,
) -> BayesianOptimizationResult:
    """Minimize a bounded scalar objective by Bayesian optimization with a Gaussian process.

    The module docstring explains the method and its limits. Each callback replaces one built-in
    part of the method.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with continuous variables and finite bounds. Its initial designs count toward
        ``options.initial_evaluations``.
    options : BayesianOptions | None
        None uses ``BayesianOptions()``.
    sampling_function : BayesianSampler | None
        ``(bounds, count, rng, phase) -> designs`` with ``phase`` ``'initial'`` or ``'trial'``. It
        returns ``count`` finite designs inside the bounds, shape ``(count, n_variables)``. A zero
        count does not call it. None samples uniformly inside the bounds.
    acquisition_function : AcquisitionFunction | None
        ``(points, model, current_best, exploration) -> scores``. It accepts one design vector or
        design rows, and returns one finite score of at least 0 per design; a larger score is
        better. None uses :func:`expected_improvement`. Pass :func:`probability_of_improvement`
        for probability of improvement.
    acquisition_optimizer : AcquisitionOptimizer | None
        ``(negative_score, start, bounds, constraints) -> design | output``. It minimizes
        ``negative_score`` from a copy of ``start``. ``constraints`` is a tuple of SciPy constraint
        dictionaries: an inequality requires nonnegative values, and an equality zero values. It
        returns an :class:`AcquisitionOptimizerOutput`, or a finite array-like design of shape
        ``(n_variables,)``, which the solver keeps as an output without evidence. The solver clips
        the design to the bounds before it scores it. None uses SciPy SLSQP.
    exploration_update : ExplorationUpdate | None
        ``(initial, current, iteration) -> offset``, called from the second iteration on with the
        one-based iteration number. It returns the next offset, finite and at least 0. None halves
        the offset at each of these iterations.
    model_trainer : ModelTrainer | None
        ``(points, values, options, context) -> model``, called once per model fit. ``points`` and
        ``values`` are copies of the training window (the newest ``options.max_training_samples``
        observations), shapes ``(n_samples, n_variables)`` and ``(n_samples,)``. ``options`` is the
        options record of the run, and ``context`` a :class:`BayesianFitContext`. The model must
        satisfy :class:`SurrogateModel`. None uses :func:`fit_bayesian_model`. The trainer
        ``lambda points, values, options, context: fit_bayesian_model(points, values, options,
        previous=context.previous)`` reproduces this built-in fit, with and without warm starts.

    Returns
    -------
    BayesianOptimizationResult
        The incumbent with all observations, the models, the counts, and the iteration records.
        :class:`~designoptpy.point.OptimizationStatus` defines each status. Here NO_FEASIBLE_STEP
        means that every candidate of an iteration was observed already; this iteration counts in
        ``n_iterations`` and keeps its record. A fresh final observation is the last observation
        row. A denied evaluation batch ends the run with MAX_EVALUATIONS and the incumbent of the
        earlier observations; the interrupted iteration keeps no record. A denied initial batch
        returns the first planned design with a NaN objective and no observation.

    Raises
    ------
    TypeError
        ``model_trainer`` returns an object without a callable ``predict``, or an object that is
        not exactly a :class:`GaussianProcess` with ``acquisition_gradient='analytic'``.
        ``acquisition_optimizer`` returns a value that is neither an
        :class:`AcquisitionOptimizerOutput` nor convertible to a real array.
    ValueError
        The problem has integer variables or a nonfinite bound, or its initial designs exceed
        ``initial_evaluations``. A sampler output, an objective value, an exploration offset, an
        acquisition score, or an optimizer design (also None or a numeric string) is invalid.
        ``acquisition_gradient='analytic'`` meets a custom acquisition, a custom optimizer, or a
        model of another family. With ``modeled_feasibility``, a problem without constraints or
        with an equality source raises before any callback. A combined constraint callback whose
        initial residuals hold an equality column or no inequality column raises after the
        initial evaluation, because only then are its columns known.
    """

    options = BayesianOptions() if options is None else options
    problem.require_continuous("bayesian_optimization")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("Bayesian optimization requires finite bounds.")
    if options.modeled_feasibility:
        # The sources decide before any callback. A combined callback shows its column counts
        # only after the initial evaluation, which is checked there.
        _check_modeled_feasibility_sources(problem)
    # Convert the rng control once and keep the state before the first draw for replay.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    initial_count = problem.initial_design.shape[0]
    if initial_count > options.initial_evaluations:
        raise ValueError("initial designs cannot exceed initial_evaluations.")
    sampled = _bayesian_samples(
        problem.bounds,
        options.initial_evaluations - initial_count,
        generator,
        "initial",
        sampling_function,
    )
    points = np.vstack((problem.initial_design, sampled))
    if not options.allow_repeated_evaluations:
        points = np.unique(points, axis=0)
    initial_points = points.copy()
    # Step 1: Evaluate the initial observations. A denied batch leaves no observation.
    try:
        objectives = _objective_values(problem, points)
        constraints = _constraint_values(problem, points)
    except EvaluationBudgetExceededError as error:
        return _denied_initial_bayesian_result(problem, points, error, options, initial_rng_state)
    if options.modeled_feasibility:
        _check_modeled_feasibility_columns(constraints)
    best_index, feasible_exists = _best_index(objectives, constraints, options.constraint_tolerance)
    best_point, best_objective_value = points[best_index].copy(), float(objectives[best_index])
    initial_point, initial_objective_value = best_point.copy(), best_objective_value
    # Work counters of the surrogate. Each fit of one response column is one model fit; each
    # design at which the search score is evaluated is one acquisition row.
    model_fits = 0
    acquisition_rows = 0
    rows_denied = False
    # Last model of each response (built-in or from the trainer), kept only with warm starts:
    # the previous model of the next fit of that response.
    previous_models: dict[BayesianResponse, SurrogateModel] = {}

    def train(
        train_points: FloatArray, values: FloatArray, response: BayesianResponse
    ) -> tuple[SurrogateModel, int]:
        """Fit one response, count the fit, and keep the model for the next warm start.

        Returns the model and the number of observations that it used.
        """
        nonlocal model_fits
        model_fits += 1
        context = BayesianFitContext(
            response,
            previous_models.get(response) if options.warm_start_hyperparameters else None,
        )
        fitted, count = _train_model(train_points, values, options, model_trainer, context)
        if options.warm_start_hyperparameters:
            previous_models[response] = fitted
        return fitted, count

    def request_rows(count: int) -> None:
        """Grant ``count`` acquisition rows; deny them with ``_AcquisitionRowsDeniedError``."""
        nonlocal acquisition_rows, rows_denied
        if (
            options.max_acquisition_rows is not None
            and acquisition_rows + count > options.max_acquisition_rows
        ):
            rows_denied = True
            raise _AcquisitionRowsDeniedError
        acquisition_rows += count

    # Step 2: Fit models only when an acquisition needs them or retained output asks for them.
    # The model of the newest observations is current; a stale model is refit before use.
    model: SurrogateModel | None = None
    model_is_current = False
    training_sample_count: int | None = None
    if options.retain_surrogates:
        # The initial fit is always allowed: the budget is at least one.
        model, training_sample_count = train(points, objectives, BayesianResponse("objective"))
        model_is_current = True
    initial_model = model
    history: list[BayesianIteration] = []
    completed_iterations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    budget_message = ""
    acquisition: AcquisitionFunction = acquisition_function or expected_improvement
    built_in_acquisition = (
        acquisition is expected_improvement or acquisition is probability_of_improvement
    )
    # The built-in acquisitions declare latent uncertainty; a custom policy declares none.
    acquisition_uncertainty_kind: Literal["latent"] | None = (
        "latent" if built_in_acquisition else None
    )
    analytic_gradient = options.acquisition_gradient == "analytic"
    if analytic_gradient and (not built_in_acquisition or acquisition_optimizer is not None):
        raise ValueError(
            "acquisition_gradient='analytic' requires a built-in acquisition and the built-in "
            "SLSQP search."
        )
    exploration = options.initial_exploration
    # Step 3: Acquisition iterations.
    for iteration in range(1, options.max_iterations + 1):
        if feasible_exists and best_objective_value <= options.objective_threshold:
            status = OptimizationStatus.OBJECTIVE_THRESHOLD
            break
        if (
            options.max_acquisition_rows is not None
            and acquisition_rows >= options.max_acquisition_rows
        ):
            status = OptimizationStatus.MAX_ACQUISITION_ROWS
            break
        # The iteration needs one objective fit for a stale model and one fit per constraint
        # model. It starts only when all of them fit the budget.
        needed_fits = int(model is None or not model_is_current)
        if options.modeled_feasibility:
            needed_fits += constraints.inequality.shape[1]
        elif options.use_surrogate_constraints and problem.has_constraints:
            needed_fits += constraints.inequality.shape[1] + constraints.equality.shape[1]
        if options.max_model_fits is not None and model_fits + needed_fits > options.max_model_fits:
            status = OptimizationStatus.MAX_MODEL_FITS
            break
        if model is None or not model_is_current:
            model, training_sample_count = train(points, objectives, BayesianResponse("objective"))
            model_is_current = True
        if iteration > 1:
            exploration = (
                exploration / 2.0
                if exploration_update is None
                else _as_real_scalar(
                    exploration_update(options.initial_exploration, exploration, iteration),
                    name="exploration_update",
                )
            )
            if exploration < 0.0 or not np.isfinite(exploration):
                raise ValueError("exploration_update must return a finite nonnegative value.")
        trial_points = _bayesian_samples(
            problem.bounds,
            options.trial_batch_size,
            generator,
            "trial",
            sampling_function,
        )
        candidate_points = np.empty_like(trial_points)
        improvements = np.empty(options.trial_batch_size)
        # One optimizer output per trial start, in start order.
        optimizer_outputs: list[AcquisitionOptimizerOutput] = []
        bounds = list(zip(problem.bounds.lower, problem.bounds.upper, strict=True))
        constraint_models = _constraint_models(
            constraints,
            points,
            train,
            fit_inequalities=options.use_surrogate_constraints or options.modeled_feasibility,
            fit_equalities=options.use_surrogate_constraints,
        )
        feasibility_model = (
            FeasibilityModel(
                constraint_models[0],
                _inequality_tolerances(constraints, options.constraint_tolerance),
            )
            if options.modeled_feasibility
            else None
        )
        acquisition_kind: BayesianAcquisitionKind = (
            "acquisition"
            if feasibility_model is None
            else "feasibility_weighted"
            if feasible_exists
            else "feasibility"
        )
        feasibility_values = np.full(options.trial_batch_size, np.nan)
        scipy_constraints: list[dict[str, object]] = []
        # Modeled feasibility replaces every constraint of the acquisition search.
        if problem.has_constraints and feasibility_model is None:
            if options.use_surrogate_constraints:
                inequality_models, equality_models = constraint_models
                scipy_constraints.extend(
                    {
                        "type": "ineq",
                        "fun": lambda candidate_point, model=model: (
                            -_surrogate_constraint_mean(candidate_point, model=model)
                        ),
                    }
                    for model in inequality_models
                )
                scipy_constraints.extend(
                    {
                        "type": "eq",
                        "fun": lambda candidate_point, model=model: _surrogate_constraint_mean(
                            candidate_point, model=model
                        ),
                    }
                    for model in equality_models
                )
            else:
                # Each dictionary evaluates only its own residual group, so a separate
                # inequality or equality callback runs once per SciPy request.
                if constraints.inequality.shape[1]:
                    scipy_constraints.append(
                        {
                            "type": "ineq",
                            "fun": partial(_direct_constraint, problem=problem, group="inequality"),
                        }
                    )
                if constraints.equality.shape[1]:
                    scipy_constraints.append(
                        {
                            "type": "eq",
                            "fun": partial(_direct_constraint, problem=problem, group="equality"),
                        }
                    )
        search_score = partial(
            _search_score,
            acquisition=acquisition,
            model=model,
            current_best=best_objective_value,
            exploration=exploration,
            feasibility_model=feasibility_model,
            feasible_exists=feasible_exists,
            request_rows=request_rows,
        )
        acquisition_objective = partial(_negative_search_score, search_score=search_score)
        # With the analytic option, SLSQP receives the value and the exact gradient together.
        value_and_gradient: Callable[[FloatArray], tuple[float, FloatArray]] | None = None
        if analytic_gradient:
            # The exact gradient needs the known form of the built-in Gaussian process.
            if type(model) is not GaussianProcess:
                raise TypeError("acquisition_gradient='analytic' requires a GaussianProcess model.")
            if model.kernel != "squared_exponential" or model.basis != "constant":
                raise ValueError(
                    "acquisition_gradient='analytic' requires a GaussianProcess with "
                    f"{_ANALYTIC_FAMILY_TEXT}."
                )
            value_and_gradient = partial(
                _counted_value_and_gradient,
                function=partial(
                    _negative_acquisition_and_gradient,
                    acquisition=acquisition,
                    model=model,
                    current_best=best_objective_value,
                    exploration=exploration,
                ),
                request_rows=request_rows,
            )

        # Direct acquisition constraint queries count toward the evaluation budget. A denied
        # query ends the run; this interrupted iteration keeps no record.
        try:
            for index, start in enumerate(trial_points):
                if acquisition_optimizer is None:
                    result = minimize(
                        acquisition_objective if value_and_gradient is None else value_and_gradient,
                        start,
                        method="SLSQP",
                        # True: the objective returns its value and its exact gradient.
                        # None: SciPy estimates the gradient by forward differences.
                        jac=None if value_and_gradient is None else True,
                        bounds=bounds,
                        constraints=scipy_constraints,
                        options={
                            "maxiter": options.acquisition_max_iterations,
                            "disp": False,
                        },
                    )
                    output = _slsqp_output(result, start)
                else:
                    output = _custom_optimizer_output(
                        acquisition_optimizer(
                            acquisition_objective,
                            start.copy(),
                            problem.bounds,
                            tuple(scipy_constraints),
                        ),
                        start,
                    )
                if rows_denied:
                    # A custom optimizer may catch the denial; the solver flag still decides.
                    raise _AcquisitionRowsDeniedError
                optimizer_outputs.append(output)
                candidate_points[index] = np.clip(
                    output.design, problem.bounds.lower, problem.bounds.upper
                )
                if not analytic_gradient:
                    improvements[index], feasibility_values[index] = search_score(
                        candidate_points[index]
                    )
            if analytic_gradient:
                # A built-in acquisition of a GaussianProcess scores each row independently, so
                # one batched call scores every candidate.
                request_rows(candidate_points.shape[0])
                improvements = np.asarray(
                    acquisition(candidate_points, model, best_objective_value, exploration),
                    dtype=np.float64,
                )
        except EvaluationBudgetExceededError as error:
            status = OptimizationStatus.MAX_EVALUATIONS
            budget_message = (
                f"The evaluation budget denied a {error.callback_kind} batch of "
                f"{error.requested_rows} rows during the acquisition search."
            )
            break
        except _AcquisitionRowsDeniedError:
            # The denied iteration keeps no record and does not count; its fits stay counted.
            status = OptimizationStatus.MAX_ACQUISITION_ROWS
            break
        predicted_feasibility = None if feasibility_model is None else feasibility_values
        retained_feasibility_model = feasibility_model if options.retain_surrogates else None
        if not np.all(np.isfinite(improvements)) or np.any(improvements < 0.0):
            raise ValueError(
                "acquisition_function must return finite nonnegative predicted improvement."
            )
        selected_points: list[FloatArray] = []
        for candidate_index in np.argsort(-improvements, kind="stable"):
            candidate = candidate_points[candidate_index]
            if not options.allow_repeated_evaluations:
                known = np.any(np.all(points == candidate, axis=1))
                duplicate = any(np.array_equal(candidate, previous) for previous in selected_points)
                if known or duplicate:
                    continue
            selected_points.append(candidate)
            if len(selected_points) == options.evaluate_from_batch:
                break
        if not selected_points:
            # The acquisition search ran, but every candidate is already evaluated. Count and
            # record this iteration: its trial points, candidates, and scores explain the
            # stop. The incumbent and the model stay.
            completed_iterations = iteration
            current_record = BayesianIteration(
                iteration=iteration,
                point=best_point.copy(),
                objective_value=best_objective_value,
                exploration=exploration,
                trial_points=trial_points
                if options.retain_trial_points
                else np.empty((0, problem.bounds.dimension)),
                candidate_points=candidate_points
                if options.retain_trial_points
                else np.empty((0, problem.bounds.dimension)),
                predicted_improvement=improvements,
                evaluated_points=np.empty((0, problem.bounds.dimension)),
                evaluated_objectives=np.empty(0),
                surrogate=model if options.retain_surrogates else None,
                previous_surrogate=model if options.retain_surrogates else None,
                previous_best_value=best_objective_value,
                evaluation_offset=points.shape[0],
                acquisition_uncertainty_kind=acquisition_uncertainty_kind,
                training_sample_count=training_sample_count if options.retain_surrogates else None,
                acquisition_optimizer_outputs=tuple(optimizer_outputs)
                if options.retain_trial_points
                else (),
                acquisition_kind=acquisition_kind,
                predicted_feasibility=predicted_feasibility,
                previous_feasibility_model=retained_feasibility_model,
            )
            history.append(current_record)
            _retain_history(history, options.history_stride, options.history_limit)
            # A stop request of the completed iteration takes priority.
            if options.stop_callback is not None and options.stop_callback(current_record):
                status = OptimizationStatus.STOPPED
            else:
                status = OptimizationStatus.NO_FEASIBLE_STEP
            break
        evaluate_points = np.asarray(selected_points)
        previous_model = model
        previous_best_value = best_objective_value
        evaluation_offset = points.shape[0]
        # A denied batch adds no observation and ends the run with the incumbent.
        try:
            evaluate_objectives = _objective_values(problem, evaluate_points)
            evaluate_constraints = _constraint_values(problem, evaluate_points)
        except EvaluationBudgetExceededError as error:
            status = OptimizationStatus.MAX_EVALUATIONS
            budget_message = (
                f"The evaluation budget denied a {error.callback_kind} batch of "
                f"{error.requested_rows} rows of the selected candidates."
            )
            break
        points = np.vstack((points, evaluate_points))
        objectives = np.concatenate((objectives, evaluate_objectives))
        constraints = ConstraintValues(
            np.vstack((constraints.inequality, evaluate_constraints.inequality)),
            np.vstack((constraints.equality, evaluate_constraints.equality)),
            inequality_tolerance=constraints.inequality_tolerance,
            equality_tolerance=constraints.equality_tolerance,
        )
        # The model no longer covers the newest observations. Refit now only for retained
        # output; otherwise the next acquisition, if any, refits at its start.
        model_is_current = False
        record_training_count: int | None = None
        # A refit beyond the model-fit budget is skipped; the run stops after this record.
        refit_denied = (
            options.retain_surrogates
            and options.max_model_fits is not None
            and model_fits >= options.max_model_fits
        )
        if options.retain_surrogates and not refit_denied:
            model, training_sample_count = train(points, objectives, BayesianResponse("objective"))
            model_is_current = True
            record_training_count = training_sample_count
        best_index, feasible_exists = _best_index(
            objectives, constraints, options.constraint_tolerance
        )
        best_point, best_objective_value = points[best_index].copy(), float(objectives[best_index])
        current_record = BayesianIteration(
            iteration=iteration,
            point=best_point.copy(),
            objective_value=best_objective_value,
            exploration=exploration,
            trial_points=trial_points
            if options.retain_trial_points
            else np.empty((0, problem.bounds.dimension)),
            candidate_points=candidate_points
            if options.retain_trial_points
            else np.empty((0, problem.bounds.dimension)),
            predicted_improvement=improvements,
            evaluated_points=evaluate_points,
            evaluated_objectives=evaluate_objectives,
            # A denied refit leaves no model that describes all observations.
            surrogate=model if options.retain_surrogates and not refit_denied else None,
            previous_surrogate=previous_model if options.retain_surrogates else None,
            previous_best_value=previous_best_value,
            evaluation_offset=evaluation_offset,
            acquisition_uncertainty_kind=acquisition_uncertainty_kind,
            training_sample_count=record_training_count,
            acquisition_optimizer_outputs=tuple(optimizer_outputs)
            if options.retain_trial_points
            else (),
            acquisition_kind=acquisition_kind,
            predicted_feasibility=predicted_feasibility,
            previous_feasibility_model=retained_feasibility_model,
        )
        completed_iterations = iteration
        history.append(current_record)
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(current_record):
            status = OptimizationStatus.STOPPED
            break
        if refit_denied:
            status = OptimizationStatus.MAX_MODEL_FITS
            break
    if (
        status is OptimizationStatus.MAX_ITERATIONS
        and feasible_exists
        and best_objective_value <= options.objective_threshold
    ):
        status = OptimizationStatus.OBJECTIVE_THRESHOLD
    # The returned model must describe all observations. With retained models, every batch was
    # refit unless the model-fit budget denied the refit; without them, no model is stored.
    final_model = model if options.retain_surrogates and model_is_current else None

    # Step 4: Optionally replace the selected observation by a fresh complete observation.
    # For a noisy or stateful objective, only a fresh observation shows that the returned design
    # still meets the target. A fresh observation does not refit the retained models. The fresh
    # observation qualifies the returned design; solver_status keeps the stop of the loop.
    solver_status = status
    final_reevaluated: bool | None = None
    if options.reevaluate_final_candidate:
        fresh_point = best_point.reshape(1, -1)
        try:
            fresh_objectives = _objective_values(problem, fresh_point)
            fresh_constraints = _constraint_values(problem, fresh_point)
        except EvaluationBudgetExceededError:
            # The selected observation stays, but the requested final evidence is unavailable;
            # the accounting boundary then reports feasible=None.
            final_reevaluated = False
            status = OptimizationStatus.MAX_EVALUATIONS
            budget_message = (
                "The evaluation budget denied the requested fresh final observation; the result "
                "keeps the selected observation without final feasibility evidence."
            )
        else:
            final_reevaluated = True
            points = np.vstack((points, fresh_point))
            objectives = np.concatenate((objectives, fresh_objectives))
            constraints = ConstraintValues(
                np.vstack((constraints.inequality, fresh_constraints.inequality)),
                np.vstack((constraints.equality, fresh_constraints.equality)),
                inequality_tolerance=constraints.inequality_tolerance,
                equality_tolerance=constraints.equality_tolerance,
            )
            best_index = points.shape[0] - 1
            best_objective_value = float(fresh_objectives[0])
            # From here on, feasible_exists describes the returned (fresh) observation.
            feasible_exists = bool(fresh_constraints.feasible(options.constraint_tolerance)[0])
            fresh_threshold_reached = (
                feasible_exists and best_objective_value <= options.objective_threshold
            )
            if solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD and not feasible_exists:
                status = OptimizationStatus.FINAL_FEASIBILITY_FAILED
            elif solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD and (
                not fresh_threshold_reached
            ):
                status = OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED
            elif fresh_threshold_reached and solver_status is not OptimizationStatus.STOPPED:
                # A stop_callback stop keeps STOPPED and claims no success.
                status = OptimizationStatus.OBJECTIVE_THRESHOLD

    messages = {
        OptimizationStatus.OBJECTIVE_THRESHOLD: "Objective threshold reached.",
        OptimizationStatus.STOPPED: "Stopped by callback.",
        OptimizationStatus.NO_FEASIBLE_STEP: "Acquisition returned no unevaluated design.",
        OptimizationStatus.MAX_ITERATIONS: "Maximum iterations reached.",
        OptimizationStatus.MAX_EVALUATIONS: budget_message,
        OptimizationStatus.FINAL_FEASIBILITY_FAILED: (
            "The fresh final observation violates the constraints, so it withdraws the earlier "
            "objective-threshold success."
        ),
        OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED: (
            "The fresh final objective is above the threshold, so it withdraws the earlier "
            "objective-threshold success."
        ),
        OptimizationStatus.MAX_MODEL_FITS: "The model-fit budget denied a model fit.",
        OptimizationStatus.MAX_ACQUISITION_ROWS: (
            "The acquisition-row budget denied an acquisition request."
        ),
    }
    return BayesianOptimizationResult(
        problem=problem,
        point=best_point,
        objective_value=best_objective_value,
        status=status,
        solver_status=solver_status,
        success=status is OptimizationStatus.OBJECTIVE_THRESHOLD,
        useful_completion=(
            feasible_exists
            and np.isfinite(best_objective_value)
            and status
            in (
                OptimizationStatus.OBJECTIVE_THRESHOLD,
                OptimizationStatus.MAX_ITERATIONS,
                OptimizationStatus.NO_FEASIBLE_STEP,
                OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED,
            )
        ),
        message=messages[status],
        n_iterations=completed_iterations,
        counts=EvaluationCounts(),
        initial_point=initial_point,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        evaluated_points=points,
        evaluated_objectives=objectives,
        evaluated_constraints=constraints,
        selected_observation_index=best_index,
        surrogate=final_model,
        initial_surrogate=initial_model,
        initial_points=initial_points,
        objective_threshold=options.objective_threshold,
        constraint_tolerance=options.constraint_tolerance,
        initial_rng_state=initial_rng_state,
        training_sample_count=training_sample_count,
        final_reevaluated=final_reevaluated,
        model_fits=model_fits,
        acquisition_rows=acquisition_rows,
    )


@dataclass(frozen=True, slots=True, eq=False)
class GaussianProcessPrediction(ImmutableArrayRecord):
    """Aligned predictive means and standard deviations, with their uncertainty kind.

    The named kind keeps acquisitions and plots from mixing the response and the latent variance
    (see the module docstring).

    Attributes
    ----------
    mean : FloatArray
        Finite predictive mean of each query, shape (n_points,).
    standard_deviation : FloatArray
        Finite predictive standard deviation of each query, at least 0, shape (n_points,).
    uncertainty_kind : {'response', 'latent'}
        ``'response'`` includes the observation noise; ``'latent'`` excludes it.

    Raises
    ------
    ValueError
        The arrays are not aligned finite vectors, a deviation is negative, or the kind is unknown.
    """

    mean: FloatArray
    standard_deviation: FloatArray
    uncertainty_kind: Literal["response", "latent"] = "response"

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states the errors."""
        mean = as_float_array(self.mean, name="mean")
        deviation = as_float_array(self.standard_deviation, name="standard_deviation")
        if (
            mean.ndim != 1
            or deviation.shape != mean.shape
            or not np.all(np.isfinite(mean))
            or not np.all(np.isfinite(deviation))
            or np.any(deviation < 0)
        ):
            raise ValueError("mean and standard_deviation must be aligned finite vectors")
        object.__setattr__(
            self,
            "uncertainty_kind",
            parse_choice(self.uncertainty_kind, ("response", "latent"), name="uncertainty_kind"),
        )
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "standard_deviation", deviation)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class GaussianProcess(ImmutableArrayRecord):
    """Read-only Gaussian process with a chosen kernel and mean basis.

    Construction standardizes the data, computes the GLS coefficients, and factors the covariance
    once. The module docstring explains the model. :meth:`fit` chooses the covariance settings by
    maximum likelihood, and :meth:`predict` returns means and deviations in response units. The
    constructor defaults of the three covariance settings apply only to direct construction;
    :meth:`fit` starts a setting left at None from a data-based value.

    Attributes
    ----------
    training_points : FloatArray
        Finite design rows in design units, shape (n_samples, n_variables).
    training_values : FloatArray
        One finite response per row in response units, shape (n_samples,).
    length_scale : float
        Shared length scale in standardized design units, positive.
    signal_variance : float
        Prior signal variance ``s2`` in standardized response units, positive.
    noise : float
        Observation-noise variance in standardized response units, at least 0.
    kernel : GaussianKernelName
        Kernel family (see the module docstring).
    basis : GaussianBasisName
        Mean-basis family (see the module docstring).
    rational_quadratic_alpha : float | None
        Shape of the rational-quadratic kernel, finite and positive. None resolves to 1 for this
        kernel, and the record stores the shape used. Must be None for another kernel.

    Raises
    ------
    ValueError
        The data, a setting, or the family is invalid, or the standardization or the fitted
        weights leave the finite float64 range.
    numpy.linalg.LinAlgError
        The covariance is not positive definite at this noise, for example for duplicate designs
        with too little noise.

    Notes
    -----
    A design coordinate whose deviation is below ``sqrt(eps)`` (about 1.49e-8, for example with
    one training row), or whose values are all equal, is not standardized: it keeps center 0 and
    scale 1. Rounding noise of a constant coordinate thus does not become a unit spread. Limit: a
    coordinate whose real spread is below about 1.5e-8 stays in design units; rescale it before
    fitting. The standardized responses are ``t = (y - center_y) / std_y``; a zero spread gives
    ``std_y = 1``.
    """

    training_points: FloatArray
    training_values: FloatArray
    length_scale: float = 1.0
    signal_variance: float = 1.0
    noise: float = 1e-8
    kernel: GaussianKernelName = "squared_exponential"
    basis: GaussianBasisName = "constant"
    rational_quadratic_alpha: float | None = None
    _input_center: FloatArray = field(init=False, repr=False)
    _input_scale: FloatArray = field(init=False, repr=False)
    _response_center: float = field(init=False, repr=False)
    _response_scale: float = field(init=False, repr=False)
    _standardized_points: FloatArray = field(init=False, repr=False)
    _factor: tuple[FloatArray, bool] = field(init=False, repr=False)
    _beta: FloatArray = field(init=False, repr=False)
    _alpha: FloatArray = field(init=False, repr=False)
    _log_likelihood: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Standardize the data, profile the basis coefficients, and freeze the model."""
        _normalize_real_fields(self)
        points, values = _training_data(self.training_points, self.training_values)
        if (
            not np.isfinite(self.length_scale)
            or not np.isfinite(self.signal_variance)
            or not np.isfinite(self.noise)
            or self.length_scale <= 0.0
            or self.signal_variance <= 0.0
            or self.noise < 0.0
        ):
            raise ValueError(
                "length_scale and signal_variance must be positive and noise nonnegative."
            )
        kernel, basis, shape = _resolved_family(
            self.kernel, self.basis, self.rational_quadratic_alpha
        )
        object.__setattr__(self, "kernel", kernel)
        object.__setattr__(self, "basis", basis)
        input_center, input_scale = _input_standardization(points)
        response_center, response_scale, _ = _family_response_standardization(values, self.basis)
        standardized_points = (points - input_center) / input_scale
        standardized_values = (values - response_center) / response_scale
        factor, beta, alpha, log_likelihood = _profile_fit(
            standardized_points,
            standardized_values,
            self.length_scale,
            self.signal_variance,
            self.noise,
            kernel=self.kernel,
            basis=self.basis,
            rational_quadratic_alpha=shape,
        )
        object.__setattr__(self, "rational_quadratic_alpha", shape)
        object.__setattr__(self, "training_points", points)
        object.__setattr__(self, "training_values", values)
        object.__setattr__(self, "_input_center", input_center)
        object.__setattr__(self, "_input_scale", input_scale)
        object.__setattr__(self, "_response_center", response_center)
        object.__setattr__(self, "_response_scale", response_scale)
        object.__setattr__(self, "_standardized_points", standardized_points)
        object.__setattr__(self, "_factor", factor)
        object.__setattr__(self, "_beta", beta)
        object.__setattr__(self, "_alpha", alpha)
        object.__setattr__(self, "_log_likelihood", log_likelihood)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def signal_standard_deviation(self) -> float:
        """Prior signal standard deviation in response units, ``std_y * sqrt(signal_variance)``."""
        return self._response_scale * float(np.sqrt(self.signal_variance))

    @property
    def noise_standard_deviation(self) -> float:
        """Observation-noise standard deviation in response units, ``std_y * sqrt(noise)``."""
        return self._response_scale * float(np.sqrt(self.noise))

    @property
    def constant_mean(self) -> float | None:
        """GLS constant mean in response units, ``center_y + std_y * beta_0``, or None.

        Predictions far from every training design tend to this value. None for every basis other
        than ``"constant"``; :attr:`basis_coefficients` holds their coefficients.
        """
        if self.basis != "constant":
            return None
        return self._response_center + self._response_scale * float(self._beta[0])

    @property
    def basis_coefficients(self) -> FloatArray:
        """Read-only GLS coefficients ``beta`` of the mean basis, in standardized response units.

        The order is ``[1, u_1 .. u_d, u_1**2 .. u_d**2]``, as far as the basis has these columns.
        The trend in response units is ``center_y + std_y * h(u) @ beta``. The shape is (0,) for
        ``"zero"``, (1,) for ``"constant"``, ``(1 + n_variables,)`` for ``"linear"``, and
        ``(1 + 2 * n_variables,)`` for ``"quadratic"``.
        """
        return self._beta

    def predict(
        self, points: ArrayLike, *, uncertainty_kind: Literal["response", "latent"] = "response"
    ) -> GaussianProcessPrediction:
        """Return posterior means and standard deviations at finite query designs.

        The module docstring gives the formulas. The results are in response units. A latent
        variance that rounding makes negative is clipped to 0.

        Parameters
        ----------
        points : array_like
            One design vector or design rows with the training width.
        uncertainty_kind : {'response', 'latent'}
            ``'response'`` includes the observation noise; ``'latent'`` excludes it.

        Returns
        -------
        GaussianProcessPrediction
            Mean and standard deviation of each query, shape (n_points,) each.

        Raises
        ------
        ValueError
            A query is not finite or has another width, or the kind is unknown.
        """

        uncertainty_kind = parse_choice(
            uncertainty_kind, ("response", "latent"), name="uncertainty_kind"
        )
        query = as_float_array(points, name="points")
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if (
            query.ndim != 2
            or query.shape[1] != self.training_points.shape[1]
            or not np.all(np.isfinite(query))
        ):
            raise ValueError("points must be finite with the training_points width.")
        standardized_query = (query - self._input_center) / self._input_scale
        cross = self.signal_variance * self._query_correlation(standardized_query)
        standardized_mean = (
            _basis_matrix(standardized_query, self.basis) @ self._beta + cross.T @ self._alpha
        )
        # Whitened cross-covariance L^-1 k: one forward solve with the lower Cholesky factor.
        whitened = solve_triangular(self._factor[0], cross, lower=True, check_finite=False)
        variance = np.maximum(self.signal_variance - np.sum(whitened * whitened, axis=0), 0.0)
        if uncertainty_kind == "response":
            variance = variance + self.noise
        return GaussianProcessPrediction(
            mean=np.asarray(
                self._response_center + self._response_scale * standardized_mean, dtype=np.float64
            ),
            standard_deviation=self._response_scale * np.sqrt(variance),
            uncertainty_kind=uncertainty_kind,
        )

    def _predict_mean(self, point: ArrayLike) -> float:
        """Return the predictive mean at one design, without the variance solve.

        The value equals ``predict(point).mean[0]``: the method uses the same operations but skips
        the ``O(n**2)`` triangular solve of the variance.

        Raises
        ------
        ValueError
            The point is not one finite design with the training width, or the mean is not finite.
        """
        query = as_float_array(point, name="points")
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if (
            query.ndim != 2
            or query.shape != (1, self.training_points.shape[1])
            or not np.all(np.isfinite(query))
        ):
            raise ValueError("points must be one finite design with the training_points width.")
        standardized_query = (query - self._input_center) / self._input_scale
        cross = self.signal_variance * self._query_correlation(standardized_query)
        standardized_mean = (
            _basis_matrix(standardized_query, self.basis) @ self._beta + cross.T @ self._alpha
        )
        mean = float(
            np.asarray(
                self._response_center + self._response_scale * standardized_mean, dtype=np.float64
            )[0]
        )
        if not np.isfinite(mean):
            raise ValueError("mean and standard_deviation must be aligned finite vectors")
        return mean

    def _latent_prediction_and_gradient(
        self, point: FloatArray
    ) -> tuple[float, float, FloatArray, FloatArray]:
        """Return the latent mean and deviation at one design, and their design gradients.

        Both values equal ``predict(point, uncertainty_kind="latent")``. The gradients are in
        response units per design unit. A latent variance that :meth:`predict` clips to zero gives a
        zero deviation gradient, the gradient of the clipped branch. The formulas hold only for
        ``kernel="squared_exponential"`` with ``basis="constant"``.

        Parameters
        ----------
        point : FloatArray
            Finite design vector, shape (n_variables,).

        Returns
        -------
        mean, deviation : float
            Predictive mean and latent standard deviation (at least 0), in response units.
        mean_gradient, deviation_gradient : FloatArray
            Their gradients, shape (n_variables,) each.

        Notes
        -----
        With ``u = (x - center) / scale`` and ``k_i = s2 * exp(-0.5 * ||U_i - u||**2 / l**2)``, the
        chain rule gives ``dk_i/dx = k_i * (U_i - u) / (l**2 * scale)``. The standardized mean
        ``beta + k @ alpha`` has the gradient ``alpha @ dk/dx``. The latent variance
        ``v = s2 - k @ K^-1 @ k`` has the gradient ``-2 (K^-1 k) @ dk/dx``, because ``K`` is
        symmetric. One backward solve gives ``K^-1 k = L.T^-1 (L^-1 k)`` from the whitened vector of
        :meth:`predict`. The deviation ``std_y * sqrt(v)`` has the gradient
        ``std_y * (dv/dx) / (2 * sqrt(v))`` for ``v > 0``.
        """
        query = np.asarray(point, dtype=np.float64).reshape(1, -1)
        standardized_query = (query - self._input_center) / self._input_scale
        cross = self.signal_variance * self._query_correlation(standardized_query)
        # The constant basis has the single coefficient beta_0.
        standardized_mean = self._beta[0] + cross.T @ self._alpha
        # The whitened form of predict, then the backward solve that gives K^-1 k.
        whitened = solve_triangular(self._factor[0], cross, lower=True, check_finite=False)
        solved = solve_triangular(
            self._factor[0], whitened, lower=True, trans="T", check_finite=False
        )
        variance = np.maximum(self.signal_variance - np.sum(whitened * whitened, axis=0), 0.0)
        mean = float(
            np.asarray(
                self._response_center + self._response_scale * standardized_mean, dtype=np.float64
            )[0]
        )
        deviation = float((self._response_scale * np.sqrt(variance))[0])
        # Kernel gradient dk_i/dx, shape (n_training, n_variables).
        kernel_gradient = (
            cross[:, :1]
            * (self._standardized_points - standardized_query)
            / (self.length_scale**2 * self._input_scale)
        )
        mean_gradient = self._response_scale * (self._alpha @ kernel_gradient)
        deviation_gradient = np.zeros(query.shape[1], dtype=np.float64)
        if deviation > 0.0:
            variance_gradient = -2.0 * (solved[:, 0] @ kernel_gradient)
            deviation_gradient = (
                self._response_scale * variance_gradient / (2.0 * np.sqrt(variance[0]))
            )
        return mean, deviation, mean_gradient, deviation_gradient

    def _query_correlation(self, standardized_query: FloatArray) -> FloatArray:
        """Return the kernel correlations of the training designs and standardized query rows.

        The result has the shape (n_training, n_queries).
        """
        return _correlation(
            self._standardized_points,
            standardized_query,
            self.length_scale,
            self.kernel,
            self.rational_quadratic_alpha,
        )

    def log_marginal_likelihood(self) -> float:
        """Return the profile log marginal likelihood of the training responses, in response units.

        The standardized value is
        ``-0.5 * r @ K^-1 @ r - 0.5 * log(det(K)) - 0.5 * n * log(2 * pi)``, with the residual
        ``r = t - H @ beta``. The method subtracts ``n * log(std_y)``, the change-of-variables term
        of the response scaling. This term does not depend on the covariance settings, so both
        forms rank models in the same order.

        Returns
        -------
        float
            Finite log likelihood.
        """

        return self._log_likelihood - self.training_values.size * float(
            np.log(self._response_scale)
        )

    @classmethod
    def fit(
        cls,
        training_points: ArrayLike,
        training_values: ArrayLike,
        *,
        length_scale: float | None = None,
        signal_variance: float | None = None,
        noise: float | None = None,
        optimize_hyperparameters: bool = True,
        noise_standard_deviation_lower_bound: float | None = None,
        max_iterations: int = 100,
        likelihood_gradient: Literal["finite_difference", "analytic"] = "finite_difference",
        kernel: GaussianKernelName = "squared_exponential",
        basis: GaussianBasisName = "constant",
        rational_quadratic_alpha: float | None = None,
    ) -> GaussianProcess:
        """Construct a Gaussian process and optionally fit its covariance settings.

        Without ``optimize_hyperparameters``, the method returns the model with the given settings.
        Otherwise it maximizes the profile log marginal likelihood (see the module docstring) over
        the length scale, the signal variance, the noise, and, for the rational-quadratic kernel,
        the shape. It does not search kernel or basis families. The steps are:

        1. Standardize the responses with the center of the basis family, and find the noise lower
           bound in response units.
        2. Choose the start of each setting left at None. The length scale is the mean column
           standard deviation of the standardized designs, at least ``1e-3``: 1 unless a coordinate
           is near-constant, and ``1e-3`` for one row. Neighboring designs then start with a
           correlation that neither vanishes nor stays near 1. The signal and noise standard
           deviations are ``max(1e-3, std(y) / sqrt(2))`` in response units, where ``std(y)`` is
           the sample standard deviation, zero for one row. A fitted noise starts at least ``1e-3``
           above its lower bound, so the search does not begin on the bound; a fixed noise is at
           least the bound. A shape left at None starts at 1.
        3. Convert the lower limits to standardized units. The noise lower bound and the floor
           ``1e-6`` of the signal standard deviation, both in response units, become the variances
           ``(limit / std_y)**2``. The floor of the length scale is ``1e-6`` in standardized design
           units, and the floor of the shape is ``1e-6``.
        4. Raise each start below its floor to the floor, and construct the starting model.
        5. Minimize the negative profile log marginal likelihood over the logarithms of the settings
           with bounded limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS-B). The floors are
           the lower bounds; there are no upper bounds. A likelihood that keeps rising toward a very
           long length scale or a very large signal variance can therefore move the search far. A
           setting whose covariance cannot be factored scores the largest float64 value, so the
           search retreats from it.
        6. Return the fitted model only when its likelihood is at least that of the starting model,
           else the starting model. This guards against an optimizer that stops at a worse point.

        Parameters
        ----------
        training_points : array_like
            Finite training designs, shape (n_samples, n_variables).
        training_values : array_like
            One finite response per design, flattened to (n_samples,).
        length_scale : float | None
            Positive start (or fixed) length scale in standardized design units, or None.
        signal_variance : float | None
            Positive start (or fixed) signal variance in standardized response units, or None.
        noise : float | None
            Start (or fixed) noise variance in standardized response units, at least 0, or None.
        optimize_hyperparameters : bool
            True fits the settings. False uses them unchanged, without the floors and the noise
            lower bound; a None setting still uses its data-based start.
        noise_standard_deviation_lower_bound : float | None
            Finite lower bound, at least 0, of the fitted noise standard deviation in response
            units. None uses ``max(1e-3, 0.01 * std(y))``, which keeps the covariance well
            conditioned for nearly duplicate designs. With this default, the fit smooths a response
            that varies by less than about 0.1 near ``1e-3`` as noise; pass a smaller bound or
            rescale such a response.
        max_iterations : int
            L-BFGS-B iteration limit, at least 1.
        likelihood_gradient : {'finite_difference', 'analytic'}
            ``'finite_difference'`` lets SciPy estimate the gradient by forward differences: four
            likelihood evaluations per gradient, each with a new distance matrix and a
            factorization. ``'analytic'`` computes the squared distances once per fit and passes the
            exact gradient, with one factorization and one inverse per evaluation. It requires
            ``kernel="squared_exponential"`` and ``basis="constant"``; the method checks this also
            without ``optimize_hyperparameters``. Tradeoff: the covariance entries round differently
            and the search follows another path, so the fitted settings can differ within the
            optimizer tolerance, and a seeded Bayesian run can then differ.
        kernel : GaussianKernelName
            Kernel family (see the module docstring).
        basis : GaussianBasisName
            Mean-basis family (see the module docstring).
        rational_quadratic_alpha : float | None
            Finite positive start (or fixed) shape of the rational-quadratic kernel, or None. Only
            valid with ``kernel="rational_quadratic"``.

        Returns
        -------
        GaussianProcess
            The fitted model.

        Raises
        ------
        ValueError
            The data, a setting, the family, the noise lower bound, the iteration limit, or the
            gradient choice is invalid.
        numpy.linalg.LinAlgError
            The starting covariance is not positive definite.
        """

        points, values = _training_data(training_points, training_values)
        kernel, basis, shape = _resolved_family(kernel, basis, rational_quadratic_alpha)
        likelihood_gradient = parse_choice(
            likelihood_gradient, ("finite_difference", "analytic"), name="likelihood_gradient"
        )
        if likelihood_gradient == "analytic" and (
            kernel != "squared_exponential" or basis != "constant"
        ):
            raise ValueError(f"likelihood_gradient='analytic' requires {_ANALYTIC_FAMILY_TEXT}.")
        # Step 1: Standardize the responses and find the noise lower bound in response units.
        response_center, response_scale, response_spread = _family_response_standardization(
            values, basis
        )
        if noise_standard_deviation_lower_bound is None:
            noise_floor = max(1e-3, 0.01 * response_spread)
        else:
            noise_floor = _as_real_scalar(
                noise_standard_deviation_lower_bound, name="noise_standard_deviation_lower_bound"
            )
            if noise_floor < 0.0 or not np.isfinite(noise_floor):
                raise ValueError(
                    "noise_standard_deviation_lower_bound must be finite and nonnegative."
                )
        # Step 2: The data-based start of each setting that the caller left at None.
        data_length_scale, data_signal_variance, data_noise = _hyperparameter_start_values(
            points,
            response_spread,
            response_scale,
            noise_floor,
            fitted_noise=optimize_hyperparameters,
        )
        length_scale = data_length_scale if length_scale is None else length_scale
        signal_variance = data_signal_variance if signal_variance is None else signal_variance
        noise = data_noise if noise is None else noise
        if not optimize_hyperparameters:
            return cls(
                points,
                values,
                length_scale=length_scale,
                signal_variance=signal_variance,
                noise=noise,
                kernel=kernel,
                basis=basis,
                rational_quadratic_alpha=shape,
            )
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        # Step 3: Convert the response-unit floors (signal standard deviation and noise standard
        # deviation) to standardized variances.
        noise_variance_floor = (noise_floor / response_scale) ** 2
        signal_variance_floor = (_KERNEL_SCALE_FLOOR / response_scale) ** 2
        # Step 4: Raise starting values below the floors and build the starting model.
        start = cls(
            points,
            values,
            length_scale=max(length_scale, _KERNEL_SCALE_FLOOR),
            signal_variance=max(signal_variance, signal_variance_floor),
            noise=max(noise, noise_variance_floor),
            kernel=kernel,
            basis=basis,
            rational_quadratic_alpha=None if shape is None else max(shape, _KERNEL_SCALE_FLOOR),
        )
        # Step 5: Maximize the likelihood in logarithmic coordinates with lower bounds only. A floor
        # that is zero, or that underflows to zero, has no finite logarithm, so that setting then
        # has no lower bound in these coordinates. The rational-quadratic shape is the fourth
        # coordinate, with the floor 1e-6.
        floors = [_KERNEL_SCALE_FLOOR, signal_variance_floor, noise_variance_floor]
        # A zero noise start has no logarithm; start the search just above zero instead.
        starts = [start.length_scale, start.signal_variance, max(start.noise, 1e-300)]
        if start.rational_quadratic_alpha is not None:
            floors.append(_KERNEL_SCALE_FLOOR)
            starts.append(start.rational_quadratic_alpha)
        log_bounds = tuple(
            (float(np.log(floor)) if floor > 0.0 else None, None) for floor in floors
        )
        starting_parameters = np.log(np.array(starts))
        # The likelihood uses the standardized designs and responses of the starting model, so
        # fitting, construction, and prediction share one transformation.
        standardized_values = (values - response_center) / response_scale
        objective = partial(
            _negative_profile_log_likelihood,
            standardized_points=start._standardized_points,
            standardized_values=standardized_values,
            kernel=kernel,
            basis=basis,
        )
        if likelihood_gradient == "analytic":
            # The squared distances do not depend on the settings, so they are computed once.
            result = minimize(
                partial(
                    _negative_profile_log_likelihood_and_gradient,
                    squared_distances=_squared_distances(start._standardized_points),
                    standardized_values=standardized_values,
                ),
                starting_parameters,
                method="L-BFGS-B",
                jac=True,
                bounds=log_bounds,
                options={"maxiter": max_iterations},
            )
        else:
            result = minimize(
                objective,
                starting_parameters,
                method="L-BFGS-B",
                bounds=log_bounds,
                options={"maxiter": max_iterations},
            )
        parameters = np.asarray(result.x, dtype=np.float64)
        if parameters.shape != starting_parameters.shape or not np.all(np.isfinite(parameters)):
            return start
        fitted_settings = np.exp(parameters)
        try:
            fitted = cls(
                points,
                values,
                length_scale=float(fitted_settings[0]),
                signal_variance=float(fitted_settings[1]),
                noise=float(fitted_settings[2]),
                kernel=kernel,
                basis=basis,
                rational_quadratic_alpha=float(fitted_settings[3])
                if fitted_settings.size == 4
                else None,
            )
        except (np.linalg.LinAlgError, ValueError):
            return start
        # Step 6: Keep the fitted model only when it is not worse than the start.
        return (
            fitted if fitted.log_marginal_likelihood() >= start.log_marginal_likelihood() else start
        )


def _training_data(
    training_points: ArrayLike, training_values: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Return validated finite training rows and their responses, flattened to (n_samples,).

    Raises
    ------
    ValueError
        The arrays have incompatible shapes, are empty, or hold a value that is not finite.
    """
    points = as_float_array(training_points, name="training_points")
    values = as_float_array(training_values, name="training_values").reshape(-1)
    if points.ndim != 2 or points.shape[0] != values.size:
        raise ValueError("training_points and training_values are incompatible.")
    if points.size == 0 or not np.all(np.isfinite(points)) or not np.all(np.isfinite(values)):
        raise ValueError("training_points and training_values must be nonempty and finite.")
    return points, values


def _input_standardization(points: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the center and the scale of the design standardization, shape (n_variables,) each.

    :class:`GaussianProcess` states the rule. The test for all-equal values also catches a large
    constant column, whose rounded mean can give a computed deviation above ``sqrt(eps)``.

    Raises
    ------
    ValueError
        A column mean or standard deviation leaves the finite float64 range.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(points, axis=0)
        spread = (
            np.std(points, axis=0, ddof=1) if points.shape[0] > 1 else np.zeros(points.shape[1])
        )
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(spread)):
        raise ValueError(
            "training_points cannot be standardized within the finite numerical range."
        )
    near_constant = (spread < np.sqrt(np.finfo(np.float64).eps)) | np.all(
        points == points[0], axis=0
    )
    return np.where(near_constant, 0.0, mean), np.where(near_constant, 1.0, spread)


def _response_standardization(values: FloatArray) -> tuple[float, float, float]:
    """Return the mean, the scale, and the spread of the response standardization.

    The spread is the sample standard deviation, zero for one row. The scale equals the spread,
    except that a zero spread gives the scale 1. The scale also converts the signal and noise
    settings between standardized and response units.

    Raises
    ------
    ValueError
        The mean or the standard deviation leaves the finite float64 range.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        response_mean = float(np.mean(values))
        response_spread = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    if not np.isfinite(response_mean) or not np.isfinite(response_spread):
        raise ValueError(
            "training_values cannot be standardized within the finite numerical range."
        )
    response_scale = response_spread if response_spread > 0.0 else 1.0
    return response_mean, response_scale, response_spread


def _family_response_standardization(
    values: FloatArray, basis: GaussianBasisName
) -> tuple[float, float, float]:
    """Return the response center, scale, and spread of one basis family.

    The center is 0 for the ``"zero"`` basis and the mean otherwise (see :class:`GaussianProcess`).
    :func:`_response_standardization` gives the scale, the spread, and the errors.
    """
    response_mean, response_scale, response_spread = _response_standardization(values)
    return (0.0 if basis == "zero" else response_mean), response_scale, response_spread


def _resolved_family(
    kernel: object, basis: object, rational_quadratic_alpha: float | None
) -> tuple[GaussianKernelName, GaussianBasisName, float | None]:
    """Return the canonical kernel and basis names and the resolved rational-quadratic shape.

    The shape is 1 for ``kernel="rational_quadratic"`` without a shape, and None for another
    kernel. A shape with another kernel raises instead of being ignored.

    Raises
    ------
    TypeError
        A name is not a string, or the shape is not a real scalar.
    ValueError
        A name is unknown, the shape is not finite and positive, or a shape comes with another
        kernel.
    """
    kernel_name = parse_choice(kernel, _KERNEL_NAMES, name="kernel")
    basis_name = parse_choice(basis, _BASIS_NAMES, name="basis")
    if kernel_name != "rational_quadratic":
        if rational_quadratic_alpha is not None:
            raise ValueError(
                "rational_quadratic_alpha applies only to kernel='rational_quadratic'."
            )
        return kernel_name, basis_name, None
    if rational_quadratic_alpha is None:
        return kernel_name, basis_name, 1.0
    shape = _as_real_scalar(rational_quadratic_alpha, name="rational_quadratic_alpha")
    if not np.isfinite(shape) or shape <= 0.0:
        raise ValueError("rational_quadratic_alpha must be finite and positive.")
    return kernel_name, basis_name, shape


def _hyperparameter_start_values(
    points: FloatArray,
    response_spread: float,
    response_scale: float,
    noise_floor: float,
    *,
    fitted_noise: bool,
) -> tuple[float, float, float]:
    """Return the data-based start ``(length_scale, signal_variance, noise)`` in standardized units.

    Step 2 of :meth:`GaussianProcess.fit` states the rule. ``noise_floor`` is the noise lower bound
    in response units. ``fitted_noise`` adds the start offset above this bound.
    """
    center, scale = _input_standardization(points)
    standardized = (points - center) / scale
    column_spread = (
        np.std(standardized, axis=0, ddof=1) if points.shape[0] > 1 else np.zeros(points.shape[1])
    )
    length_scale = max(_START_FLOOR, float(np.mean(column_spread)))
    signal_deviation = max(_START_FLOOR, response_spread / np.sqrt(2.0))
    noise_deviation = max(_START_FLOOR, response_spread / np.sqrt(2.0))
    noise_deviation = max(
        noise_deviation, noise_floor + _START_FLOOR if fitted_noise else noise_floor
    )
    return (
        length_scale,
        float((signal_deviation / response_scale) ** 2),
        float((noise_deviation / response_scale) ** 2),
    )


def _correlation(
    left: FloatArray,
    right: FloatArray,
    length_scale: float,
    kernel: GaussianKernelName,
    rational_quadratic_alpha: float | None,
) -> FloatArray:
    """Return the unit-amplitude kernel correlations of two standardized row sets.

    The module docstring gives the formulas. The function sums the squared scaled differences one
    coordinate at a time, so it stores no three-dimensional difference array.

    Parameters
    ----------
    left, right : FloatArray
        Standardized design rows of equal width.
    length_scale : float
        Positive length scale in standardized units.
    kernel : GaussianKernelName
        Validated kernel family.
    rational_quadratic_alpha : float | None
        Positive finite shape for ``"rational_quadratic"``, else None.

    Returns
    -------
    FloatArray
        Correlations in [0, 1], shape (n_left, n_right).

    Notes
    -----
    The code guards the floating-point limits of each family, with the squared scaled distance
    ``d2``:

    - A distant query can overflow ``d2`` to infinity. The function returns the correlation 0,
      the limit of every family.
    - Where the exponential factor of a Matern kernel underflows to 0, the correlation is 0. This
      avoids the product ``inf * 0`` of an overflowed polynomial factor.
    - The rational quadratic is ``exp(-alpha * log1p(q))`` with ``q = (d2 / 2) / alpha``.
      Division of ``d2 / 2`` by ``alpha``, not of ``d2`` by ``2 alpha``, keeps every finite
      positive shape valid: ``2 alpha`` overflows above about ``9e307``. Halving is exact outside
      the subnormal range, so both forms give the same bits. Where ``q`` overflows at a finite
      distance, ``1 + q`` equals ``q`` in float64, so ``log(d2 / 2) - log(alpha)`` replaces
      ``log1p(q)`` exactly. ``log1p`` keeps a small ``q`` of a large shape, so the kernel
      approaches the squared exponential without rounding to 1.
    """
    distance_squared = np.zeros((left.shape[0], right.shape[0]), dtype=np.float64)
    with np.errstate(over="ignore"):
        for column in range(left.shape[1]):
            difference = (left[:, [column]] - right[:, column]) / length_scale
            distance_squared += np.square(difference)
    if kernel == "squared_exponential":
        return np.exp(-0.5 * distance_squared)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if kernel == "rational_quadratic":
            assert rational_quadratic_alpha is not None
            shape = rational_quadratic_alpha
            half_distance_squared = 0.5 * distance_squared
            ratio = half_distance_squared / shape
            log_term = np.where(
                np.isfinite(ratio),
                np.log1p(ratio),
                np.log(half_distance_squared) - np.log(shape),
            )
            correlation = np.exp(-shape * log_term)
            return np.where(np.isinf(distance_squared), 0.0, correlation)
        distance = np.sqrt(distance_squared)
        if kernel == "exponential":
            return np.exp(-distance)
        if kernel == "matern32":
            scaled = np.sqrt(3.0) * distance
            polynomial = 1.0 + scaled
        else:
            scaled = np.sqrt(5.0) * distance
            polynomial = 1.0 + scaled + 5.0 * distance_squared / 3.0
        decay = np.exp(-scaled)
        return np.where(decay > 0.0, polynomial * decay, 0.0)


def _basis_matrix(standardized_points: FloatArray, basis: GaussianBasisName) -> FloatArray:
    """Return the mean-basis columns ``H`` of standardized rows, shape (n, n_basis).

    The module docstring lists the columns of each basis family.
    """
    count = standardized_points.shape[0]
    if basis == "zero":
        return np.empty((count, 0), dtype=np.float64)
    ones = np.ones((count, 1), dtype=np.float64)
    if basis == "constant":
        return ones
    if basis == "linear":
        return np.hstack((ones, standardized_points))
    return np.hstack((ones, standardized_points, np.square(standardized_points)))


def _profile_fit(
    standardized_points: FloatArray,
    standardized_values: FloatArray,
    length_scale: float,
    signal_variance: float,
    noise: float,
    *,
    kernel: GaussianKernelName,
    basis: GaussianBasisName,
    rational_quadratic_alpha: float | None,
) -> tuple[tuple[FloatArray, bool], FloatArray, FloatArray, float]:
    """Factor one GP covariance and profile its basis coefficients by GLS.

    The function builds ``K = signal_variance * R + noise * I`` with the kernel correlations ``R``.
    The constant basis uses :func:`_profile_constant_mean`, every other basis
    :func:`_profile_basis_mean`. Both evaluate the profile log likelihood
    ``-0.5 * r @ alpha - sum(log(diag(L))) - 0.5 * n * log(2 * pi)`` with ``r = t - H @ beta``;
    the middle term equals ``-0.5 * log(det(K))``.

    Parameters
    ----------
    standardized_points : FloatArray
        Standardized design rows, shape (n, n_variables).
    standardized_values : FloatArray
        Standardized responses ``t``, shape (n,).
    length_scale, signal_variance : float
        Positive covariance settings in standardized units.
    noise : float
        Noise variance in standardized response units, at least 0.
    kernel : GaussianKernelName
        Validated kernel family.
    basis : GaussianBasisName
        Validated basis family.
    rational_quadratic_alpha : float | None
        Positive finite shape for the rational-quadratic kernel, else None.

    Returns
    -------
    factor : tuple[FloatArray, bool]
        Lower Cholesky factor of ``K`` in the ``scipy.linalg.cho_factor`` form.
    beta : FloatArray
        GLS coefficients in standardized response units, shape (n_basis,).
    alpha : FloatArray
        Prediction weights ``K^-1 (t - H @ beta)``, shape (n,).
    log_likelihood : float
        Profile log marginal likelihood in standardized units.

    Raises
    ------
    numpy.linalg.LinAlgError
        ``K`` is not positive definite.
    ValueError
        The factor, the coefficients, or the weights are not finite.
    """
    sample_count = standardized_values.size
    covariance = signal_variance * _correlation(
        standardized_points, standardized_points, length_scale, kernel, rational_quadratic_alpha
    )
    covariance.flat[:: sample_count + 1] += noise
    if basis == "constant":
        factor, constant, alpha, log_likelihood = _profile_constant_mean(
            covariance, standardized_values
        )
        return factor, np.array([constant]), alpha, log_likelihood
    return _profile_basis_mean(
        covariance, standardized_values, _basis_matrix(standardized_points, basis)
    )


def _profile_constant_mean(
    covariance: FloatArray, standardized_values: FloatArray
) -> tuple[tuple[FloatArray, bool], float, FloatArray, float]:
    """Run :func:`_profile_fit` for the constant basis, from the built covariance ``K``.

    The GLS constant is ``beta = (1 @ K^-1 t) / (1 @ K^-1 1)``, returned as a float. The
    function does not change ``covariance``. The other outputs and the errors are those of
    :func:`_profile_fit`.
    """
    sample_count = standardized_values.size
    factor = cho_factor(covariance, lower=True, check_finite=False)
    solved_ones = cho_solve(factor, np.ones(sample_count), check_finite=False)
    solved_values = cho_solve(factor, standardized_values, check_finite=False)
    beta = float(np.sum(solved_values) / np.sum(solved_ones))
    alpha = solved_values - beta * solved_ones
    residual = standardized_values - beta
    log_likelihood = float(
        -0.5 * residual @ alpha
        - np.sum(np.log(np.diag(factor[0])))
        - 0.5 * sample_count * np.log(2.0 * np.pi)
    )
    if (
        not np.all(np.isfinite(factor[0]))
        or not np.isfinite(beta)
        or not np.all(np.isfinite(alpha))
        or not np.isfinite(log_likelihood)
    ):
        raise ValueError("GaussianProcess fitted weights leave the finite numerical range.")
    return factor, beta, alpha, log_likelihood


def _profile_basis_mean(
    covariance: FloatArray, standardized_values: FloatArray, basis_matrix: FloatArray
) -> tuple[tuple[FloatArray, bool], FloatArray, FloatArray, float]:
    """Run :func:`_profile_fit` for a nonconstant basis, from the built covariance ``K``.

    Without basis columns (``"zero"``), ``beta`` is empty and ``alpha = K^-1 t``. Otherwise
    ``beta`` solves the whitened least-squares problem ``min ||L^-1 H beta - L^-1 t||``: whitening
    by ``L^-1`` turns GLS into ordinary least squares. ``numpy.linalg.lstsq(rcond=None)`` treats
    singular values at or below ``eps * max(n, p)`` times the largest one as zero. A
    rank-deficient basis thus gets the minimum-norm coefficients instead of an error. The function
    does not change ``covariance``. The outputs and the errors are those of :func:`_profile_fit`;
    ``lstsq`` can also raise ``LinAlgError`` when it does not converge.
    """
    sample_count = standardized_values.size
    factor = cho_factor(covariance, lower=True, check_finite=False)
    if basis_matrix.shape[1] == 0:
        beta = np.empty(0, dtype=np.float64)
        residual = standardized_values
    else:
        whitened_basis = solve_triangular(factor[0], basis_matrix, lower=True, check_finite=False)
        whitened_values = solve_triangular(
            factor[0], standardized_values, lower=True, check_finite=False
        )
        beta = np.linalg.lstsq(whitened_basis, whitened_values, rcond=None)[0]
        residual = standardized_values - basis_matrix @ beta
    alpha = cho_solve(factor, residual, check_finite=False)
    log_likelihood = float(
        -0.5 * residual @ alpha
        - np.sum(np.log(np.diag(factor[0])))
        - 0.5 * sample_count * np.log(2.0 * np.pi)
    )
    if (
        not np.all(np.isfinite(factor[0]))
        or not np.all(np.isfinite(beta))
        or not np.all(np.isfinite(alpha))
        or not np.isfinite(log_likelihood)
    ):
        raise ValueError("GaussianProcess fitted weights leave the finite numerical range.")
    return factor, beta, alpha, log_likelihood


def _negative_profile_log_likelihood(
    log_parameters: FloatArray,
    *,
    standardized_points: FloatArray,
    standardized_values: FloatArray,
    kernel: GaussianKernelName = "squared_exponential",
    basis: GaussianBasisName = "constant",
) -> float:
    """Return the negative profile log marginal likelihood of logarithmic GP settings.

    ``log_parameters`` holds the logarithms of the length scale, the signal variance, and the
    noise, shape (3,), and also of the shape for the rational-quadratic kernel, shape (4,). A
    singular covariance or a nonfinite result scores the largest finite float64 value, so the
    bounded optimizer rejects that setting without an exception.
    """

    with np.errstate(over="ignore"):
        settings = np.exp(log_parameters)
    if not np.all(np.isfinite(settings)):
        return float(np.finfo(np.float64).max)
    length_scale, signal_variance, noise = settings[:3]
    try:
        *_, log_likelihood = _profile_fit(
            standardized_points,
            standardized_values,
            float(length_scale),
            float(signal_variance),
            float(noise),
            kernel=kernel,
            basis=basis,
            rational_quadratic_alpha=float(settings[3]) if settings.size == 4 else None,
        )
    except (np.linalg.LinAlgError, ValueError):
        return float(np.finfo(np.float64).max)
    return -log_likelihood


def _squared_distances(points: FloatArray) -> FloatArray:
    """Return the squared Euclidean distances between the rows of ``points``, shape (n, n).

    The matrix does not depend on the kernel settings, so a likelihood fit computes it once.
    """
    distance_squared = np.zeros((points.shape[0], points.shape[0]), dtype=np.float64)
    with np.errstate(over="ignore"):
        for column in range(points.shape[1]):
            distance_squared += np.square(points[:, [column]] - points[:, column])
    return distance_squared


def _negative_profile_log_likelihood_and_gradient(
    log_parameters: FloatArray,
    *,
    squared_distances: FloatArray,
    standardized_values: FloatArray,
) -> tuple[float, FloatArray]:
    """Return the negative profile log likelihood of logarithmic settings and its exact gradient.

    The function serves ``likelihood_gradient="analytic"``. It builds
    ``K = s2 * exp(-0.5 * D2 / l**2) + noise * I`` from the precomputed squared distances ``D2``.
    ``log_parameters`` holds the logarithms of ``l``, ``s2``, and ``noise``. An invalid setting
    gives the largest finite float64 value and a zero gradient of shape (3,).

    Notes
    -----
    The GLS constant maximizes the likelihood for each setting, so the derivative of the profile
    likelihood equals the partial derivative at fixed ``beta`` (the envelope theorem):
    ``dL/dtheta = 0.5 * sum(W * dK/dtheta)`` with ``W = alpha alpha' - K^-1``. In logarithmic
    coordinates, ``dK/dlog(l) = s2 * R * D2 / l**2``, ``dK/dlog(s2) = s2 * R``, and
    ``dK/dlog(noise) = noise * I``, with the correlation matrix ``R``. One evaluation costs one
    factorization and one inverse, instead of the four factorizations of a forward-difference
    gradient.
    """
    invalid = (float(np.finfo(np.float64).max), np.zeros(3))
    with np.errstate(over="ignore"):
        length_scale, signal_variance, noise = np.exp(log_parameters)
    if not (np.isfinite(length_scale) and np.isfinite(signal_variance) and np.isfinite(noise)):
        return invalid
    with np.errstate(over="ignore"):
        scaled_distances = squared_distances / length_scale**2
    correlation = np.exp(-0.5 * scaled_distances)
    signal = signal_variance * correlation
    covariance = signal.copy()
    covariance.flat[:: standardized_values.size + 1] += noise
    try:
        factor, _, alpha, log_likelihood = _profile_constant_mean(covariance, standardized_values)
    except (np.linalg.LinAlgError, ValueError):
        return invalid
    weights = np.outer(alpha, alpha) - cho_solve(
        factor, np.eye(standardized_values.size), check_finite=False
    )
    # A correlation of zero has a zero derivative, also where D2 / l**2 overflowed to inf.
    with np.errstate(invalid="ignore"):
        length_derivative = np.where(correlation > 0.0, signal * scaled_distances, 0.0)
    gradient = -0.5 * np.array(
        [
            np.sum(weights * length_derivative),
            np.sum(weights * signal),
            noise * np.trace(weights),
        ]
    )
    if not np.all(np.isfinite(gradient)):
        return invalid
    return -log_likelihood, gradient


def _standard_normal_cdf(z: FloatArray) -> FloatArray:
    """Return the standard normal distribution function ``Phi(z)``, with the shape of ``z``.

    SciPy ``ndtr`` keeps the full relative accuracy in both tails, without the cancellation of
    ``1 - Phi(-z)``. Infinities give 0 and 1.
    """
    return np.asarray(ndtr(z), dtype=np.float64)


def _standard_normal_pdf(z: FloatArray) -> FloatArray:
    """Return the standard normal density ``phi(z) = exp(-z**2 / 2) / sqrt(2 * pi)``.

    For ``|z|`` above about 38.6 the result underflows to 0, which is also the correct limit.
    """
    return np.asarray(np.exp(-0.5 * np.square(z)) / np.sqrt(2.0 * np.pi), dtype=np.float64)


def expected_improvement(
    points: ArrayLike,
    model: SurrogateModel,
    current_best: float,
    exploration: float = 0.0,
) -> FloatArray:
    """Return the expected improvement (EI) of a minimization at each query design.

    The module docstring defines EI; the function uses the latent uncertainty. A zero deviation
    gives ``max(I, 0)``. A tiny positive deviation gives ``z = +/-inf`` and reaches the same limit
    without NaN, so no cutoff in objective units is necessary. The function converts its scalar
    inputs, but it does not check the sign of ``exploration``; :func:`bayesian_optimization` does.

    Parameters
    ----------
    points : array_like
        One design vector or design rows, shape (n_points, n_variables).
    model : SurrogateModel
        Fitted objective model.
    current_best : float
        Improvement reference: the incumbent objective. A NaN gives NaN scores.
    exploration : float
        Offset subtracted from the improvement target.

    Returns
    -------
    FloatArray
        EI of each design in objective units, at least 0, shape (n_points,). The score can
        overflow if the expected gain exceeds the floating-point range.

    Notes
    -----
    For a large negative standardized gain, the two Gaussian terms nearly cancel.
    The calculation combines their logarithmic tail factor with the deviation before
    exponentiation. This preserves measurable gains even when the density rounds to zero.
    """

    current_best = _as_real_scalar(current_best, name="current_best")
    exploration = _as_real_scalar(exploration, name="exploration")
    prediction = model.predict(points, uncertainty_kind="latent")
    return _expected_gain(current_best, prediction.mean, prediction.standard_deviation, exploration)


def _expected_gain(
    best: float, mean: FloatArray, deviation: FloatArray, exploration: float
) -> FloatArray:
    """Scale only rows where subtracting finite costs overflows."""
    with np.errstate(over="ignore"):
        delta = best - mean - exploration
        overflow = np.isinf(delta)
        if not overflow.any():
            return _normal_improvement(delta, deviation)
        # Three finite terms fit after division by four. Expected gain scales
        # with both the mean improvement and its standard deviation.
        delta[overflow] = best / 4 - mean[overflow] / 4 - exploration / 4
        gains = np.empty_like(delta)
        gains[~overflow] = _normal_improvement(delta[~overflow], deviation[~overflow])
        gains[overflow] = _normal_improvement(delta[overflow], deviation[overflow] / 4, unit=4.0)
        return gains


def _log_normal_shortfall(t: FloatArray) -> FloatArray:
    """Return log expected improvement in standard units for shortfalls above six deviations."""
    # The scaled complementary error function gives Phi(-t) / phi(t) without
    # rounding either probability to zero. Beyond 60 deviations even a product
    # with two maximal float scales vanishes.
    with np.errstate(over="ignore"):
        bounded = np.minimum(t, 60.0)
        ratio = np.sqrt(np.pi / 2) * erfcx(bounded / np.sqrt(2))
        return np.asarray(
            -0.5 * (t**2 + np.log(2 * np.pi)) + np.log1p(-bounded * ratio), dtype=np.float64
        )


def _normal_improvement(
    improvement: FloatArray, standard_deviation: FloatArray, *, unit: float = 1.0
) -> FloatArray:
    """Return expected positive gains in the original objective units."""
    # Zero deviation gives the deterministic limit max(I, 0).
    result = unit * np.maximum(improvement, 0.0)
    positive = standard_deviation > 0.0
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        z = improvement[positive] / standard_deviation[positive]
        scale = standard_deviation[positive]
        gains = unit * np.maximum(
            improvement[positive] * _standard_normal_cdf(z) + scale * _standard_normal_pdf(z), 0.0
        )
        tail = z < -6.0
        if tail.any():
            gains[tail] = np.exp(np.log(unit * scale[tail]) + _log_normal_shortfall(-z[tail]))
        result[positive] = gains
    return result


def probability_of_improvement(
    points: ArrayLike,
    model: SurrogateModel,
    current_best: float,
    exploration: float = 0.0,
) -> FloatArray:
    """Return the probability of improvement (PI) of a minimization at each query design.

    The module docstring defines PI; the function uses the latent uncertainty. A zero deviation
    gives 1 for a strictly positive improvement and 0 otherwise. A zero improvement with a positive
    deviation gives 0.5. The function converts its scalar inputs, but it does not check the sign of
    ``exploration``; :func:`bayesian_optimization` does.

    Parameters
    ----------
    points : array_like
        One design vector or design rows, shape (n_points, n_variables).
    model : SurrogateModel
        Fitted objective model.
    current_best : float
        Improvement reference: the incumbent objective. A NaN can give NaN scores.
    exploration : float
        Offset subtracted from the improvement target.

    Returns
    -------
    FloatArray
        PI of each design in [0, 1], shape (n_points,). An overflowed improvement gives 0 or 1.
    """

    current_best = _as_real_scalar(current_best, name="current_best")
    exploration = _as_real_scalar(exploration, name="exploration")
    prediction = model.predict(points, uncertainty_kind="latent")
    improvement = current_best - prediction.mean - exploration
    # Zero deviation: the deterministic limit, one for a strict improvement and zero otherwise.
    result = (improvement > 0.0).astype(np.float64)
    positive = prediction.standard_deviation > 0.0
    # PI = Phi(I / s): the probability that the model value lies below the improvement target.
    with np.errstate(over="ignore", divide="ignore"):
        result[positive] = _standard_normal_cdf(
            improvement[positive] / prediction.standard_deviation[positive]
        )
    return result


def _objective_values(problem: OptimizationProblem, points: FloatArray) -> FloatArray:
    """Return one finite objective value per design row, shape (n_samples,).

    The model needs a scalar response, so the solver aggregates no objective vector.

    Raises
    ------
    ValueError
        The objective does not return one finite value per row.
    """
    values = as_float_array(problem.objective(points), name="objective").reshape(-1)
    if values.size != points.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("Bayesian objective must return one finite scalar per point.")
    return values


def _constraint_values(problem: OptimizationProblem, points: FloatArray) -> ConstraintValues:
    """Return the constraint residuals of design rows, with the tolerance of each source."""
    return problem.evaluate_constraints(points)


def _best_index(
    objectives: FloatArray, constraints: ConstraintValues, tolerance: float | None
) -> tuple[int, bool]:
    """Return the incumbent row and whether any observation is feasible.

    The incumbent is the lowest objective among the feasible rows, or among all rows when none is
    feasible; the flag then marks it as an infeasible fallback. Ties select the first row.
    ``tolerance`` None keeps the tolerance of each constraint source.
    """
    feasible = constraints.feasible(tolerance)
    valid = feasible if np.any(feasible) else np.ones(objectives.size, dtype=bool)
    indices = np.flatnonzero(valid)
    return int(indices[np.argmin(objectives[valid])]), bool(np.any(feasible))


def _constraint_models(
    constraints: ConstraintValues,
    points: FloatArray,
    train: Callable[[FloatArray, FloatArray, BayesianResponse], tuple[SurrogateModel, int]],
    *,
    fit_inequalities: bool,
    fit_equalities: bool,
) -> tuple[tuple[SurrogateModel, ...], tuple[SurrogateModel, ...]]:
    """Return one fitted model per requested constraint column, as (inequality, equality) tuples.

    Each fit goes through ``train``, so it follows the objective policy (window, family, warm
    start) and counts as one model fit. A group that is not requested gives an empty tuple.
    """
    # Column j of each residual matrix is the response BayesianResponse(kind, j).
    inequality = (
        tuple(
            train(points, constraints.inequality[:, j], BayesianResponse("inequality", j))[0]
            for j in range(constraints.inequality.shape[1])
        )
        if fit_inequalities
        else ()
    )
    equality = (
        tuple(
            train(points, constraints.equality[:, j], BayesianResponse("equality", j))[0]
            for j in range(constraints.equality.shape[1])
        )
        if fit_equalities
        else ()
    )
    return inequality, equality


def fit_bayesian_model(
    points: ArrayLike,
    values: ArrayLike,
    options: BayesianOptions,
    *,
    previous: SurrogateModel | None = None,
) -> GaussianProcess:
    """Fit one Gaussian process with the model-fit policy of the Bayesian solver.

    This is the built-in model fit of :func:`bayesian_optimization`, for the objective and each
    constraint column. It passes these fields of ``options`` to :meth:`GaussianProcess.fit`:
    ``kernel_length_scale``, ``signal_variance``, ``noise``, ``rational_quadratic_alpha``,
    ``fit_hyperparameters``, ``noise_standard_deviation_lower_bound``,
    ``hyperparameter_max_iterations``, ``likelihood_gradient``, ``kernel``, and ``basis``. It reads
    no other field; the caller chooses the training rows. A model trainer can call it and
    post-process the returned model.

    Parameters
    ----------
    points : array_like
        Finite training designs, shape (n_samples, n_variables).
    values : array_like
        One finite response per design, flattened to (n_samples,).
    options : BayesianOptions
        Source of the fit settings.
    previous : SurrogateModel | None
        Previous fit of the same response for a warm start, or None. Its fitted ``length_scale``,
        ``signal_variance``, and ``noise`` replace the configured start values, and so does its
        shape when both kernels are ``'rational_quadratic'``. Without ``fit_hyperparameters``
        these become the fixed settings. The annotation accepts any model, so that a trainer can
        pass ``context.previous`` unchanged, but only a :class:`GaussianProcess` is valid.

    Returns
    -------
    GaussianProcess
        Model of the family of ``options``, fitted to ``points`` and ``values``.

    Raises
    ------
    TypeError
        ``options`` is not a :class:`BayesianOptions`, or ``previous`` is neither None nor a
        :class:`GaussianProcess`.
    ValueError
        The data or a start value is invalid (see :meth:`GaussianProcess.fit`).
    numpy.linalg.LinAlgError
        The starting covariance is not positive definite.
    """

    if not isinstance(options, BayesianOptions):
        raise TypeError("options must be a BayesianOptions record.")
    if previous is not None and not isinstance(previous, GaussianProcess):
        raise TypeError("previous must be a GaussianProcess or None.")
    return GaussianProcess.fit(
        points,
        values,
        length_scale=options.kernel_length_scale if previous is None else previous.length_scale,
        signal_variance=(options.signal_variance if previous is None else previous.signal_variance),
        noise=options.noise if previous is None else previous.noise,
        optimize_hyperparameters=options.fit_hyperparameters,
        noise_standard_deviation_lower_bound=options.noise_standard_deviation_lower_bound,
        max_iterations=options.hyperparameter_max_iterations,
        likelihood_gradient=options.likelihood_gradient,
        kernel=options.kernel,
        basis=options.basis,
        rational_quadratic_alpha=(
            previous.rational_quadratic_alpha
            if previous is not None
            and options.kernel == "rational_quadratic"
            and previous.kernel == "rational_quadratic"
            else options.rational_quadratic_alpha
        ),
    )


def _train_model(
    points: FloatArray,
    values: FloatArray,
    options: BayesianOptions,
    model_trainer: ModelTrainer | None,
    context: BayesianFitContext,
) -> tuple[SurrogateModel, int]:
    """Fit the built-in model or the trainer's model to the training window.

    The window is the newest ``options.max_training_samples`` rows, or all rows for None. A
    trainer receives copies of the window. Returns the model and the window size.

    Raises
    ------
    TypeError
        The model has no callable ``predict``.
    """

    count = (
        points.shape[0]
        if options.max_training_samples is None
        else min(points.shape[0], options.max_training_samples)
    )
    window_points, window_values = points[-count:], values[-count:]
    model = (
        fit_bayesian_model(window_points, window_values, options, previous=context.previous)
        if model_trainer is None
        else model_trainer(window_points.copy(), window_values.copy(), options, context)
    )
    if not callable(getattr(model, "predict", None)):
        raise TypeError("model_trainer must return a model with a callable predict method.")
    return model, count


def _bayesian_samples(
    bounds: Bounds,
    count: int,
    generator: Generator,
    phase: str,
    sampling_function: BayesianSampler | None,
) -> FloatArray:
    """Return ``count`` finite design rows inside the bounds, from the default or custom sampler.

    A zero count returns zero rows without a sampler call. The function checks the rows before any
    callback evaluates them.

    Raises
    ------
    ValueError
        The sampler returns another shape, a nonfinite value, or a row outside the bounds.
    """

    if count == 0:
        return np.empty((0, bounds.dimension), dtype=np.float64)
    samples = (
        generator.uniform(bounds.lower, bounds.upper, size=(count, bounds.dimension))
        if sampling_function is None
        else as_float_array(
            sampling_function(bounds, count, generator, phase), name="sampling_function"
        )
    )
    if samples.shape != (count, bounds.dimension) or not np.all(np.isfinite(samples)):
        raise ValueError(
            "sampling_function must return the requested number of finite bounded points."
        )
    if not np.all(bounds.contains(samples)):
        raise ValueError("sampling_function returned points outside the design bounds.")
    return samples


def _direct_constraint(
    point: FloatArray,
    *,
    problem: OptimizationProblem,
    group: Literal["inequality", "equality"],
) -> FloatArray:
    """Return the residuals of one group at one design, in the SciPy sign convention.

    DesignOptPy inequalities are ``c <= 0``, while SciPy requires nonnegative inequality values.
    The function therefore negates inequalities and returns equalities unchanged. It evaluates only
    the requested group, with
    :meth:`~designoptpy.point.problem.OptimizationProblem.evaluate_constraint_group`. Source
    tolerances do not apply here.
    """

    values = problem.evaluate_constraint_group(point, group).reshape(-1)
    return values if group == "equality" else -values


def _surrogate_constraint_mean(point: FloatArray, *, model: SurrogateModel) -> float:
    """Return the predicted mean of one constraint model at one design.

    A :class:`GaussianProcess` uses its mean-only path, which gives the mean of ``predict`` without
    the variance solve. Another model answers through ``predict``.
    """
    if type(model) is GaussianProcess:
        return model._predict_mean(point)
    return float(model.predict(point).mean[0])


def _slsqp_output(result: OptimizeResult, start: FloatArray) -> AcquisitionOptimizerOutput:
    """Return the evidence of one built-in SLSQP search.

    The output holds ``result.x``, a finite ``result.fun``, ``result.success``,
    ``result.message``, ``result.nit``, and ``result.nfev``. A field that the result does not hold
    is None; for example, SciPy reports no iteration count when the bounds fix every variable. If
    SciPy returns no design, the design is ``start`` and the value is None, because ``result.fun``
    then describes no returned design.
    """
    if result.x is None:
        design, value = start, None
    else:
        design = np.asarray(result.x, dtype=np.float64)
        reported_value = result.get("fun")
        value = None if reported_value is None else float(reported_value)
        if value is not None and not np.isfinite(value):
            value = None
    iterations = result.get("nit")
    evaluations = result.get("nfev")
    return AcquisitionOptimizerOutput(
        design=design,
        negative_acquisition=value,
        converged=bool(result.success),
        termination=str(result.message),
        iterations=None if iterations is None else int(iterations),
        acquisition_evaluations=None if evaluations is None else int(evaluations),
    )


def _custom_optimizer_output(returned: object, start: FloatArray) -> AcquisitionOptimizerOutput:
    """Return the checked output of one custom acquisition optimizer call.

    An :class:`AcquisitionOptimizerOutput` is used as returned. Any other value is a design: the
    function converts it to a real array and wraps it in an output without evidence. The shape
    check comes before the wrapping, so a wrong design gives the solver's message, not the
    message of the record.

    Raises
    ------
    TypeError
        The value is not an output and cannot be converted to a real array, for example a
        ``dict`` or a nonnumeric string.
    ValueError
        The design is not one finite vector with the shape of ``start``, for example a numeric
        string or None, which convert to zero-dimensional arrays.
    """
    if isinstance(returned, AcquisitionOptimizerOutput):
        output: AcquisitionOptimizerOutput | None = returned
        design = returned.design
    else:
        output = None
        try:
            design = as_float_array(returned, name="acquisition_optimizer")
        except (TypeError, ValueError) as error:
            raise TypeError(
                "acquisition_optimizer must return a design vector or an "
                "AcquisitionOptimizerOutput."
            ) from error
    if design.shape != start.shape or not np.all(np.isfinite(design)):
        raise ValueError("acquisition_optimizer must return one finite design vector.")
    return AcquisitionOptimizerOutput(design=design) if output is None else output


class _AcquisitionRowsDeniedError(Exception):
    """Signal that the acquisition-row budget denied a score request of the current iteration.

    The solver raises it before the denied rows are evaluated and catches it around the
    acquisition search, so the iteration keeps no record.
    """


def _check_modeled_feasibility_sources(problem: OptimizationProblem) -> None:
    """Require inequality constraint sources only, before any callback runs.

    Linear rows and separate callbacks show their residual groups before evaluation. A combined
    callback shows its columns only after the initial evaluation, which
    :func:`_check_modeled_feasibility_columns` checks.

    Raises
    ------
    ValueError
        The problem has an equality source, or no constraint source.
    """
    linear = problem.linear_constraints
    nonlinear = problem.constraints
    has_equality_rows = (
        linear is not None
        and linear.equality_matrix is not None
        and np.asarray(linear.equality_matrix).shape[0] > 0
    )
    if has_equality_rows or (nonlinear is not None and nonlinear.equality is not None):
        raise ValueError("modeled_feasibility supports inequality constraints only.")
    if not problem.has_constraints:
        raise ValueError("modeled_feasibility requires inequality constraints.")


def _check_modeled_feasibility_columns(constraints: ConstraintValues) -> None:
    """Require inequality columns and no equality column in the evaluated residuals.

    Raises
    ------
    ValueError
        The residuals hold an equality column, or no inequality column.
    """
    if constraints.equality.shape[1]:
        raise ValueError("modeled_feasibility supports inequality constraints only.")
    if not constraints.inequality.shape[1]:
        raise ValueError("modeled_feasibility requires inequality constraints.")


def _inequality_tolerances(constraints: ConstraintValues, override: float | None) -> FloatArray:
    """Return the tolerance of each inequality column, by the rule of ``ConstraintValues.feasible``.

    ``override`` applies to every column. Otherwise each column keeps its source tolerance, and a
    column without one uses ``DEFAULT_CONSTRAINT_TOLERANCE``.
    """
    source = constraints.inequality_tolerance if override is None else override
    if source is None:
        source = DEFAULT_CONSTRAINT_TOLERANCE
    count = constraints.inequality.shape[1]
    return np.broadcast_to(np.asarray(source, dtype=np.float64), (count,)).copy()


def _search_score(
    point: FloatArray,
    *,
    acquisition: AcquisitionFunction,
    model: SurrogateModel,
    current_best: float,
    exploration: float,
    feasibility_model: FeasibilityModel | None,
    feasible_exists: bool,
    request_rows: Callable[[int], None],
) -> tuple[float, float]:
    """Return the search score of one design and its probability of feasibility.

    The function requests one acquisition row first, so a denied request evaluates nothing. Without
    a feasibility model, the score is the acquisition and the probability is NaN. With one, the
    score is the acquisition times ``PF`` when a feasible observation exists, and ``PF`` alone
    otherwise.

    Raises
    ------
    TypeError, ValueError
        The acquisition does not return one real scalar, or a feasibility model predicts an
        invalid value.
    _AcquisitionRowsDeniedError
        The acquisition-row budget denies the row.
    """
    request_rows(1)
    if feasibility_model is None:
        value = _as_real_scalar(
            acquisition(point, model, current_best, exploration), name="acquisition_function"
        )
        return value, np.nan
    feasibility = float(feasibility_model.probability(point)[0])
    if not feasible_exists:
        return feasibility, feasibility
    value = _as_real_scalar(
        acquisition(point, model, current_best, exploration), name="acquisition_function"
    )
    return value * feasibility, feasibility


def _negative_search_score(
    point: FloatArray, *, search_score: Callable[[FloatArray], tuple[float, float]]
) -> float:
    """Return the negative search score of one design, for the minimizing optimizer."""
    return -search_score(point)[0]


def _counted_value_and_gradient(
    point: FloatArray,
    *,
    function: Callable[[FloatArray], tuple[float, FloatArray]],
    request_rows: Callable[[int], None],
) -> tuple[float, FloatArray]:
    """Request one acquisition row, then return the value and the gradient of ``function``."""
    request_rows(1)
    return function(point)


def _negative_acquisition_and_gradient(
    point: FloatArray,
    *,
    acquisition: AcquisitionFunction,
    model: GaussianProcess,
    current_best: float,
    exploration: float,
) -> tuple[float, FloatArray]:
    """Return the negative built-in acquisition at one design and its exact gradient.

    The value is the negated score of :func:`expected_improvement` or
    :func:`probability_of_improvement` with the latent prediction of ``model``. SLSQP minimizes it
    with ``jac=True``. The zero-deviation branches keep the deterministic limits.

    Returns
    -------
    value : float
        Negative acquisition.
    gradient : FloatArray
        Its gradient, shape (n_variables,).

    Notes
    -----
    With ``I = current_best - mean - exploration``, the deviation ``s``, and ``z = I / s``, EI
    has the partial derivatives ``dEI/dI = Phi(z)`` and ``dEI/ds = phi(z)``, so
    ``dEI/dx = -Phi(z) * dmean/dx + phi(z) * ds/dx``. PI has
    ``dPI/dx = phi(z) * (dI/dx - z * ds/dx) / s``. For ``s = 0``, EI is ``max(I, 0)`` with the
    gradient ``-dmean/dx`` where ``I > 0``, and PI is a step with the gradient zero.
    When expected improvement rounds to zero, the search uses a zero gradient.
    Otherwise a large derivative can offset a small density.
    """
    mean, deviation, mean_gradient, deviation_gradient = model._latent_prediction_and_gradient(
        point
    )
    improvement = current_best - mean - exploration
    scale = 1.0
    if acquisition is expected_improvement and np.isinf(improvement):
        scale = 4.0
        improvement = current_best / scale - mean / scale - exploration / scale
        deviation /= scale
    improvement_gradient = -mean_gradient
    no_gradient = np.zeros_like(mean_gradient)
    if deviation > 0.0:
        with np.errstate(over="ignore", divide="ignore"):
            z = np.asarray(improvement / deviation, dtype=np.float64)
        cdf = float(_standard_normal_cdf(z))
        pdf = float(_standard_normal_pdf(z))
        if acquisition is expected_improvement:
            value = float(
                _normal_improvement(np.array([improvement]), np.array([deviation]), unit=scale)[0]
            )
            if value == 0.0:
                gradient = no_gradient
            elif abs(z) > 35.0:
                # Apply the density in two factors. The density alone can round to
                # zero before multiplication by a large derivative. In the lower
                # tail, the Mills ratio gives the probability divided by density.
                with np.errstate(over="ignore", under="ignore"):
                    root_pdf = np.exp(-0.25 * z**2) / (2 * np.pi) ** 0.25
                    gradient = root_pdf * (root_pdf * deviation_gradient)
                    if z < 0:
                        ratio = np.sqrt(np.pi / 2) * erfcx(-z / np.sqrt(2))
                        gradient += (root_pdf * ratio) * (root_pdf * improvement_gradient)
                    else:
                        gradient += improvement_gradient
            else:
                gradient = cdf * improvement_gradient + (
                    pdf * deviation_gradient if pdf > 0.0 else no_gradient
                )
        else:
            value = cdf
            gradient = (
                pdf * (improvement_gradient - float(z) * deviation_gradient) / deviation
                if pdf > 0.0
                else no_gradient
            )
    elif acquisition is expected_improvement:
        value = scale * max(improvement, 0.0)
        gradient = improvement_gradient if improvement > 0.0 else no_gradient
    else:
        value = float(improvement > 0.0)
        gradient = no_gradient
    return -value, -gradient


def _denied_initial_bayesian_result(
    problem: OptimizationProblem,
    planned_points: FloatArray,
    error: EvaluationBudgetExceededError,
    options: BayesianOptions,
    initial_rng_state: Mapping[str, Any],
) -> BayesianOptimizationResult:
    """Return the MAX_EVALUATIONS result of a run whose initial batch the budget denied.

    No observation exists. The result holds the first planned design with a NaN objective, which
    marks the value as unavailable, empty observation arrays, and
    ``selected_observation_index=None``. The accounting boundary then reports ``feasible=None``.
    """
    dimension = problem.bounds.dimension
    return BayesianOptimizationResult(
        problem=problem,
        point=planned_points[0].copy(),
        objective_value=float("nan"),
        status=OptimizationStatus.MAX_EVALUATIONS,
        success=False,
        useful_completion=False,
        message=f"The evaluation budget denied the initial {error.callback_kind} batch.",
        n_iterations=0,
        counts=EvaluationCounts(),
        initial_point=planned_points[0].copy(),
        initial_objective_value=float("nan"),
        evaluated_points=np.empty((0, dimension)),
        evaluated_objectives=np.empty(0),
        evaluated_constraints=ConstraintValues.empty(0),
        selected_observation_index=None,
        surrogate=None,
        initial_surrogate=None,
        initial_points=None,
        objective_threshold=options.objective_threshold,
        constraint_tolerance=options.constraint_tolerance,
        initial_rng_state=initial_rng_state,
    )
