# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Search a bounded scalar objective with Gaussian-process Bayesian optimization.

The function accepts continuous design bounds, initial observations, and optional sampling,
training, and acquisition callbacks.
It returns the best callback-feasible design, all observations, fitted surrogate,
counts, and retained acquisition records.
If no feasible observation exists, it returns the unconstrained observation minimum
with separate feasibility evidence.
It generates trial starts, optimizes acquisition from each start, evaluates selected
candidates, and refits the surrogate.
Expected improvement (EI) is the default acquisition; probability of
improvement (PI) is available through ``acquisition_function=probability_of_improvement``.
Success and converged require a feasible objective-threshold result.
useful_completion separately identifies finite feasible results at a threshold,
completed budget, or no-new-design stop.

The algorithm has four steps:

1. The function evaluates the initial designs and selects the incumbent (best candidate so far):
   the lowest objective among the feasible observations.
2. It fits a Gaussian process (GP) to the newest ``max_training_samples`` observations (all by
   default). It fits only when an acquisition iteration needs the model or ``retain_surrogates``
   asks for it.
3. It optimizes the acquisition from each trial start and evaluates the highest-ranked new
   candidates. It then updates the incumbent from all observations.
4. The run stops at a feasible objective threshold, the iteration limit, no new candidate, a
   requested stop, or a denied callback batch. Optionally the function evaluates the selected
   design once more (``reevaluate_final_candidate``) and returns that fresh observation.

An iteration whose acquisition search returns only known designs did real work: trial sampling
and acquisition optimization. It counts in ``n_iterations`` and keeps a record with its trial
points, candidates, and scores and empty evaluated arrays. The run then stops with
NO_FEASIBLE_STEP. The stop callback receives this record too, as it receives every completed
iteration. A true result then gives STOPPED.

The default GP is the Bayesian-optimization standard: one isotropic squared-exponential kernel with
a constant prior mean, fitted by maximum marginal likelihood on standardized inputs and responses.
The fit chooses the length scale, the signal variance, and the noise variance. The constant mean is
the generalized least-squares (GLS) coefficient of each covariance trial (a profile likelihood).

The noise standard deviation has the lower bound ``max(1e-3, 0.01 * std(y))`` in response units.
Here std is the sample standard deviation. The bound keeps the covariance well conditioned for
nearly duplicate designs. The length scale and the signal standard deviation are at least
``1e-6``, which keeps the kernel finite; no setting has an upper bound. The search starts at
data-based values: length scale 1 on standardized designs, and signal and noise standard deviations
``std(y) / sqrt(2)``. The likelihood can have several local maxima, so the start decides which
one the local search finds. Tradeoff: this start gives half of the response variance to noise.
On small data sets the fit can therefore stop at a smoother, noisier model than a
near-interpolating start, and acquisition choices change.

Each design coordinate is centered by its mean and divided by its sample standard deviation. A
coordinate whose deviation is below ``sqrt(eps)`` stays in design units. Here eps is the float64
machine epsilon, and ``sqrt(eps)`` is about 1.49e-8. Standardized inputs make the length scale
independent of the units of each coordinate with a larger deviation. Fitted variances make the
uncertainty scale follow the responses. EI and PI use the predictive variance, and the marginal
likelihood calibrates that variance. A search that minimizes a cross-validation loss would tune only
the mean.

The default fits one isotropic squared-exponential kernel with a constant mean. ``kernel`` and
``basis`` select another family: the exponential, Matern 3/2, Matern 5/2, or rational-quadratic
kernel, and the zero, linear, or pure quadratic mean basis. The solver does not search families
or per-coordinate length scales; a ``model_trainer`` can supply such a model. Tradeoff: a fixed
family is cheaper and repeats without random choices, but it can fit a response worse than a
searched family. Limits: a basis with more columns than training rows is not identified (the
fit uses minimum-norm coefficients), and the zero basis assumes responses that vary around
zero. Each fit costs about n**3/3 operations per likelihood evaluation and 8*n**2 bytes for n
training rows; ``max_training_samples`` limits n.

Acquisition uses the surrogate estimates to balance predicted improvement and uncertain regions.
The exploration offset subtracts from the improvement target and halves after the first iteration
by default. SciPy sequential least squares programming (SLSQP) is the default acquisition
optimizer. When ``retain_trial_points`` is true, the record of each iteration keeps the
optimizer evidence of every start (:class:`AcquisitionOptimizerOutput`): the design,
convergence, termination text, iterations, and acquisition calls. A custom optimizer that
returns only a design reports this evidence as unavailable (None).
Direct constraint checks or surrogate constraint means restrict acquisition; actual
residuals qualify the incumbent. The result retains the selected observation index and its original
constraint residuals. Repeated coordinates remain distinct observations; final qualification does
not combine a recorded objective with a fresh constraint-only measurement. Surrogate mean
constraints do not provide a probabilistic feasibility guarantee. BayesianIteration uses the
pre-evaluation model for its scores and the refitted model for its retained surrogate.

The evaluation budget of the problem counts every objective and constraint row, including direct
acquisition constraint queries and the fresh final observation. Each direct query evaluates only
the residual group that SciPy requests, so a separate inequality or equality callback runs once per
request of its own group, and a combined callback runs once per request. A denied batch ends the
run with status MAX_EVALUATIONS; an interrupted acquisition iteration keeps no record. A denied
initial batch leaves no observation: the result holds the first planned design with a NaN
objective and ``selected_observation_index=None``.

Three options change the search of a constrained or a costly problem; all are off by default:

- Modeled feasibility (``modeled_feasibility=True``). The solver fits one model per inequality
  column at the start of each iteration and searches without constraints and without constraint
  queries. With a feasible observation, the search score of a design ``x`` is
  ``acquisition(x) * PF(x)``; without one, it is ``PF(x)`` alone. ``PF(x)`` is the probability of
  feasibility: the product over the inequality columns ``j`` of
  ``Phi((t_j - mu_j(x)) / sigma_j(x))``, with the column tolerance ``t_j``, the latent mean
  ``mu_j`` and deviation ``sigma_j`` of the column model, and the standard normal distribution
  function ``Phi``. A zero deviation gives 1 when ``mu_j <= t_j`` and 0 otherwise. Each iteration
  records its ``acquisition_kind``: ``"feasibility_weighted"`` or ``"feasibility"``.
- Work budgets (``max_model_fits`` and ``max_acquisition_rows``). One model fit is one fit of one
  response column; one acquisition row is one design at which the solver evaluates its search
  score. A budget that denies work stops the run with MAX_MODEL_FITS or MAX_ACQUISITION_ROWS.
  Both budgets are independent of the evaluation budget, and neither stop is a useful
  completion.
- Warm-started fits (``warm_start_hyperparameters=True``). Each refit of a response starts its
  hyperparameter search at the fitted values of the previous fit of the same response. A
  ``model_trainer`` receives the previous model of the response in its fit context
  (:class:`BayesianFitContext`) and can pass it to :func:`fit_bayesian_model`, the public
  built-in fit.

Theory. The product of the improvement and the probability of feasibility is the expected
feasible improvement (Schonlau, Welch, and Jones 1998; Gardner et al. 2014 call it constrained
expected improvement). It rewards designs that are likely feasible and likely better, and it
needs neither a feasible region in the search nor a constraint query. The probability guides the
search only: actual residuals decide the incumbent. The product assumes conditionally independent
constraint columns; correlated constraints make it too small or too large. A warm start saves
likelihood evaluations, but the previous values belong to the standardization of the previous
data, so the start lies near, not at, the previous optimum. The search can stay near that
optimum, so models, selected designs, and work counts can change.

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

Here, feasible means that the configured optimization constraints are satisfied.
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
from scipy.special import ndtr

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
    """Configure Gaussian-process Bayesian sampling, acquisition, and retained evidence.

    The defaults are ten initial rows, 30 acquisition iterations, 100 trial starts, and one newly
    evaluated candidate per iteration. Expected improvement uses initial_exploration=0.2 as an
    improvement-target offset. objective_threshold defaults to negative infinity; source constraints
    retain their own tolerances unless constraint_tolerance overrides them. By default the options
    deduplicate observations, retain trial designs and surrogates, and keep every acquisition
    record. use_surrogate_constraints=False evaluates constraints directly during acquisition
    optimization.
    Each acquisition and hyperparameter solve has a 100-iteration default solver budget. These
    budgets control surrogate-guided exploration rather than an optimality certificate.

    The Gaussian process (GP) works on standardized data: each design coordinate and each response
    column is shifted by its mean and divided by its sample standard deviation. A design coordinate
    whose deviation is below ``sqrt(eps)`` (about 1.49e-8) stays in design units.
    kernel_length_scale, signal_variance, and noise are therefore in standardized units. By default
    (fit_hyperparameters=True) they are the starting values of a maximum-marginal-likelihood fit
    after every batch; otherwise they are fixed. The default None of each one selects the data-based
    value of the training data (see :meth:`GaussianProcess.fit`). The same policy fits the objective
    GP and each surrogate constraint GP. Standardization makes predictions independent of the design
    and response units. Rescaling the coordinates or the responses rescales the predictions and
    changes nothing else, provided every coordinate deviation stays at least ``sqrt(eps)``.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    allow_repeated_evaluations : bool
        False deduplicates initial designs and excludes known acquisition
        candidates. True enables explicit noisy repeated evaluations.
    history_stride : int
        The history retains the first and latest acquisition iterations, and every history_stride
        iterations. A positive integer.
    history_limit : int | None
        Optional nonnegative cap on retained acquisition records; zero stores no
        acquisition history while iteration counts and callbacks remain complete.
    retain_surrogates : bool
        True retains the fitted models: the initial model, a refitted model per recorded
        acquisition iteration, and the final model in the result. Default True. False stores no
        model and
        lets the solver skip every fit that no later acquisition needs, for example the fit
        after the last batch.
    retain_trial_points : bool
        Whether to retain trial and optimized candidate designs for acquisition plots.
    initial_evaluations : int
        Target initial observation count, including supplied designs;
        exact deduplication can reduce the evaluated count.
    trial_batch_size : int
        Number of candidate points drawn per iteration when maximizing the
        acquisition function. A positive integer.
    evaluate_from_batch : int
        Number of top-ranked candidates from each trial batch that are
        actually evaluated on the objective. A positive integer, at most ``trial_batch_size``.
    initial_exploration : float
        Offset subtracted from the built-in improvement target.
        Custom acquisition callbacks can use a different interpretation. Finite and nonnegative.
    objective_threshold : float
        Objective value at or below which the search stops early.
        Any value except NaN; negative infinity disables the early stop.
    constraint_tolerance : float | None
        Explicit global feasibility override. None honors each constraint
        source's tolerance, falling back to 1e-6 for unannotated residuals.
    rng : Generator | int | None
        Random generator of the initial and trial design samples: a NumPy Generator, a
        nonnegative integer seed, or None for fresh operating-system entropy.
    kernel_length_scale : float | None
        Starting (or fixed) shared length scale of the kernel in standardized design units.
        Finite and positive when supplied. None (default) uses the
        data-based value ``max(1e-3, mean column standard deviation of the standardized
        designs)``, which is 1 unless a coordinate is near-constant.
    signal_variance : float | None
        Starting (or fixed) prior signal variance of the GP in standardized response units, a
        multiple of the response variance. Finite and positive when supplied. None (default)
        uses the data-based signal standard deviation ``max(1e-3, std(y) / sqrt(2))``, which is
        the variance 0.5 for a response spread above about 0.0014.
    noise : float | None
        Starting (or fixed) observation-noise variance in standardized response units. Finite
        and nonnegative when supplied; a fit raises a smaller start to the noise lower bound.
        None (default) uses the data-based noise standard deviation
        ``max(1e-3, std(y) / sqrt(2))``. A fitted noise is raised to the noise lower bound plus
        ``1e-3``, and a fixed noise to the lower bound. The noise is added to the kernel diagonal
        and to the response predictive variance. Tradeoff: the data-based start gives half of the
        response variance to noise. On small data sets a fit can therefore stop at a smoother,
        noisier model than a near-interpolating start, and acquisition choices change.
    use_surrogate_constraints : bool
        If true, acquisition uses predicted constraint means as constraints.
        Otherwise, it evaluates constraints directly, one requested residual group per SciPy
        constraint query. Actual residuals determine final feasibility. Predicted means do not
        establish a feasibility probability.
    fit_hyperparameters : bool
        Whether the length scale, signal variance, and noise variance are refit by maximizing
        the marginal likelihood after each batch of evaluations. Default True. The length scale
        (standardized design units) and the signal standard deviation (response units) are at
        least ``1e-6``, which keeps the kernel finite. The noise standard
        deviation is at least ``noise_standard_deviation_lower_bound``. No setting has an upper
        bound. The starting values do not limit the fitted settings.
    noise_standard_deviation_lower_bound : float | None
        Lower bound of the fitted noise standard deviation in response units. None (default)
        uses ``max(1e-3, 0.01 * std(y))`` of the training responses y. The fit converts it to
        the standardized variance ``(bound / std(y))**2``. A
        response that varies by less than about 0.1 is then smoothed near the absolute bound
        1e-3; pass a smaller bound or rescale such a response. Finite and nonnegative when
        supplied. The fitted noise variance has no upper bound.
    hyperparameter_max_iterations : int
        Maximum number of optimizer iterations used when fitting kernel
        hyperparameters. A positive integer.
    likelihood_gradient : {'finite_difference', 'analytic'}
        Gradient of the hyperparameter fit of every built-in model, passed to
        :meth:`GaussianProcess.fit`. The default ``'finite_difference'`` keeps the SciPy
        forward differences. ``'analytic'`` computes the squared distances once per fit and
        passes the exact likelihood gradient, with one factorization and one inverse per
        evaluation. It requires the default family, ``kernel='squared_exponential'`` and
        ``basis='constant'``. Tradeoff: the fitted settings can differ within the optimizer
        tolerance, so a seeded run can differ from the default.
    acquisition_max_iterations : int
        Maximum number of optimizer iterations used when maximizing the
        acquisition function. A positive integer.
    acquisition_gradient : {'finite_difference', 'analytic'}
        Gradient of the acquisition that the built-in SLSQP search uses. The default
        ``'finite_difference'`` lets SciPy estimate each gradient by forward differences, with
        ``n_variables + 1`` single-design acquisition calls per gradient. ``'analytic'`` passes
        the exact gradient of :func:`expected_improvement` or
        :func:`probability_of_improvement` through the :class:`GaussianProcess` prediction,
        with one value-and-gradient evaluation per SLSQP request, and scores the optimized
        candidates in one batched acquisition call. It requires a built-in acquisition, the
        built-in SLSQP search, the default family (``kernel='squared_exponential'`` and
        ``basis='constant'``), and a model of type :class:`GaussianProcess` of that family (the
        built-in fit, or a ``model_trainer`` that returns one). Tradeoff: the SLSQP iterates
        follow another gradient, so the candidate designs, their scores, and therefore a seeded
        run can differ from the default in low-order digits, and then in the evaluated designs.
        The default keeps the finite differences and their results.
    max_training_samples : int | None
        Number of newest observations used for each model fit, or None (default) for all. A
        positive integer when supplied. Incumbent selection and repeat exclusion always use all
        observations. A finite window lowers the cubic fitting cost but excludes older responses
        from the fitted surface and its uncertainty, which can change acquisition choices and
        solution quality.
    reevaluate_final_candidate : bool
        Default False reuses the objective and constraints of the selected observation. True
        evaluates the objective and all constraints once more at the selected design after the
        loop, appends this fresh observation, and returns it. A fresh infeasible observation
        withdraws an earlier threshold success with status FINAL_FEASIBILITY_FAILED. A fresh
        objective above the threshold withdraws it with status
        FINAL_OBJECTIVE_THRESHOLD_FAILED. If the budget
        denies the fresh observation, the result keeps the selected observation, ``feasible`` is
        None, and the status is MAX_EVALUATIONS. The fresh rows count toward the evaluation
        counts. This evidence matters for noisy or stateful objectives.
    stop_callback : StopCallback | None
        Optional callback called after each completed acquisition iteration, also after the
        iteration that finds no unevaluated candidate. A true return value requests termination.
        The status is then STOPPED with ``success=False``, also when the incumbent or a fresh
        final observation reaches ``objective_threshold``.
    kernel : GaussianKernelName
        Kernel family of every built-in model (objective and surrogate constraints):
        ``'squared_exponential'`` (default), ``'exponential'``, ``'matern32'``, ``'matern52'``,
        or ``'rational_quadratic'``. With the scaled distance ``r`` between two standardized
        designs (one shared length scale), the correlations are ``exp(-r**2 / 2)``,
        ``exp(-r)``, ``(1 + sqrt(3) r) exp(-sqrt(3) r)``,
        ``(1 + sqrt(5) r + 5 r**2 / 3) exp(-sqrt(5) r)``, and
        ``(1 + r**2 / (2 alpha))**(-alpha)``. The squared exponential gives the smoothest
        surface; the exponential gives a continuous but rough one; the Matern kernels lie in
        between; the rational quadratic mixes length scales. See :class:`GaussianProcess`.
    basis : GaussianBasisName
        Mean basis of every built-in model: ``'zero'`` (zero prior mean in response units),
        ``'constant'`` (default), ``'linear'`` (``[1, u]``), or ``'quadratic'``
        (``[1, u, u**2]``, no cross products) on the standardized designs ``u``. The fit
        profiles the basis coefficients by generalized least squares.
    rational_quadratic_alpha : float | None
        Starting (or fixed) shape ``alpha`` of the rational-quadratic kernel. Finite and positive
        when supplied; only valid with ``kernel='rational_quadratic'``. None (default) starts at
        1. With fit_hyperparameters=True the fit also chooses the shape, with the lower bound
        ``1e-6``.
    modeled_feasibility : bool
        Default False. True fits one model per inequality column at the start of each
        iteration, with the objective-model policy (window, family, warm start), and searches
        the acquisition without constraints and without constraint queries. The search score
        is ``acquisition * PF`` with a feasible observation and ``PF`` alone without one, where
        ``PF`` is the probability of feasibility of :class:`FeasibilityModel`. The column
        tolerances are ``constraint_tolerance`` when set, else the tolerances of the observed
        constraint columns. It needs a problem with inequality constraints only, excludes
        ``use_surrogate_constraints``, and does not support ``acquisition_gradient='analytic'``.
        The probability guides the search; actual residuals still decide the incumbent.
    max_model_fits : int | None
        Positive maximum number of model fits of the run, or None (default) for no limit. One
        fit is one call of the built-in fit or of ``model_trainer`` for one response column.
        The initial fit is always allowed. An iteration starts only when its fits fit the
        budget: one objective fit when the model is stale and one fit per constraint model.
        A denied refit after a batch keeps the record without a new model; the run then stops
        after that record and returns no surrogate, because no model describes all
        observations. That stop gives MAX_MODEL_FITS, or STOPPED when ``stop_callback``
        requests a stop at that record (the stop request has priority).
    max_acquisition_rows : int | None
        Positive maximum number of acquisition rows of the run, or None (default) for no limit.
        One row is one design at which the solver evaluates its search score. An iteration
        does not start without a remaining row. A request beyond the remaining rows is denied
        before evaluation: the iteration keeps no record, does not count, and the run stops with
        MAX_ACQUISITION_ROWS. Tradeoff: SLSQP does not know its request count in advance, so the
        budget stops a search instead of shortening it, and the work of the last iteration is
        lost.
    warm_start_hyperparameters : bool
        Default False. True starts each refit of a response (the objective or one constraint
        column) at the fitted ``length_scale``, ``signal_variance``, ``noise``, and, for the
        rational-quadratic kernel, ``rational_quadratic_alpha`` of the previous fit of the same
        response. The configured start values apply to the first fit of each response only. It
        requires ``fit_hyperparameters=True``. With a ``model_trainer``, the solver passes the
        model that the trainer returned at the previous fit of the same response in
        :attr:`BayesianFitContext.previous`, and the trainer decides how to use it;
        :func:`fit_bayesian_model` uses it as the built-in fit does. Tradeoff: fewer likelihood
        evaluations, but the previous values belong to the standardization of the previous data,
        so the search can stay near the previous optimum, and models, selected designs, and work
        counts can change. The solver keeps the last model of each response until its next fit.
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
        """Validate acquisition budgets, kernel starting values, callbacks, and retention controls.

        The method requires positive kernel starting values because fitting uses logarithmic
        coordinates. It permits infinite objective thresholds and a zero history limit.
        Negative infinity disables threshold stopping.
        A zero history limit keeps callbacks and completed work without retained records.
        The method freezes the validated arrays and configuration.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`BayesianOptions`.

        Returns
        -------
        None
            The method validates and initializes this BayesianOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError, ValueError
            A Bayesian control has an unsupported type, shape, or value.
        """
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
    """Record one acquisition search, selected evaluation batch, and surrogate refit.

    The stored acquisition scores come from previous_surrogate and previous_best_value. surrogate
    contains the model refitted after evaluated_points and evaluated_objectives are added.
    evaluation_offset counts all earlier observations independently of history retention.
    acquisition_uncertainty_kind identifies latent uncertainty for built-in improvement functions.
    Latent uncertainty excludes observation noise; an undeclared custom policy remains None. This
    separation preserves which model generated the acquisition decisions.

    Attributes
    ----------
    exploration : float
        Offset used in this acquisition cycle before any later update.
    trial_points : FloatArray
        Starting designs for acquisition optimization, shape (trial_batch_size, n_variables).
    candidate_points : FloatArray
        Bounded designs returned by acquisition optimization, one per trial start.
    predicted_improvement : FloatArray
        Acquisition scores at candidate_points, evaluated with the pre-evaluation model.
    evaluated_points : FloatArray
        Selected rows actually evaluated in this cycle; repeats are allowed when configured.
        Zero rows, shape (0, n_variables), when the acquisition returned no new design and the
        run stopped with NO_FEASIBLE_STEP.
    evaluated_objectives : FloatArray
        Observed scalar objectives at this cycle's evaluated_points.
    surrogate : object | None
        Objective surrogate refitted after this iteration's evaluations, kept so
        the per-iteration progress view can be reconstructed from the trace. Without new
        evaluations it is the unchanged current model, equal to ``previous_surrogate``. None
        when ``retain_surrogates`` is False, or after a denied refit: the model-fit budget had
        no fit left for the refit after this iteration's evaluations. The acquisition loop then
        stops after this record with MAX_MODEL_FITS, or with STOPPED when ``stop_callback``
        requests a stop at this record (the stop request has priority). A fresh final
        observation can still change the final status, so the status does not identify a
        denied refit. The models of the earlier records stay.
    previous_surrogate, previous_best_value : object | None, float | None
        Pre-evaluation model and incumbent (best candidate so far) used for this acquisition.
        Missing evidence is unavailable and acquisition plotting requires it.
    evaluation_offset : int | None
        Number of actual evaluations before this cycle, independent of retention.
    acquisition_uncertainty_kind : {'latent', 'response'} | None
        Named uncertainty used by the built-in acquisitions (latent); None for
        custom acquisitions whose uncertainty policy is not declared here.
    training_sample_count : int | None
        Number of newest observations used by the objective refit after this iteration's
        evaluations, at most ``max_training_samples``. None means that no refit followed this
        iteration: either no later acquisition needed it and ``retain_surrogates`` is False, or
        the model-fit budget denied it (a denied refit, also with ``retain_surrogates`` True,
        with any final status; see ``surrogate``). An iteration without new evaluations reports
        the count of the unchanged current model when ``retain_surrogates`` is True.
    acquisition_optimizer_outputs : tuple[AcquisitionOptimizerOutput, ...]
        Evidence of the acquisition search from each trial start: one output per row of
        ``trial_points``, in start order. Empty when ``retain_trial_points`` is False, as the
        trial and candidate arrays. Default empty.
    acquisition_kind : {'acquisition', 'feasibility_weighted', 'feasibility'}
        Score that the acquisition search optimized and ``predicted_improvement`` holds:
        ``'acquisition'`` (default) without modeled feasibility, ``'feasibility_weighted'``
        (the acquisition times the probability of feasibility) with a feasible observation,
        and ``'feasibility'`` (the probability alone) without one.
    predicted_feasibility : FloatArray | None
        Probability of feasibility at each candidate, shape ``(n_candidates,)``, values in
        ``[0, 1]``: the values that the search score used. Kept also when
        ``retain_trial_points`` is False, as ``predicted_improvement``. None without modeled
        feasibility.
    previous_feasibility_model : FeasibilityModel | None
        Feasibility model of this acquisition: the inequality models fitted at the start of the
        iteration and their tolerances. It redraws the exact score that the search optimized.
        Kept when ``retain_surrogates`` is True and modeled feasibility is on, else None (the
        retention rule of ``previous_surrogate``). Tradeoff: each retained record keeps one
        model per inequality column.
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
    acquisition_uncertainty_kind: Literal["latent", "response"] | None = "latent"
    training_sample_count: int | None = None
    acquisition_optimizer_outputs: tuple[AcquisitionOptimizerOutput, ...] = ()
    acquisition_kind: BayesianAcquisitionKind = "acquisition"
    predicted_feasibility: FloatArray | None = None
    previous_feasibility_model: FeasibilityModel | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AcquisitionOptimizerOutput(ImmutableArrayRecord):
    """Store the evidence of one acquisition search from one trial start.

    Behavior. The record holds the design that the acquisition optimizer returned for one trial
    start and the evidence that the optimizer reported about its search. ``None`` marks evidence
    that the optimizer did not report. A design-only optimizer reports none. The built-in SLSQP
    search (sequential least squares programming) reports every field. A custom
    ``acquisition_optimizer`` can return this record instead of a design vector to keep its own
    evidence.

    Theory. Convergence of this local search is separate from the acquisition score that the
    solver stores. The solver clips ``design`` to the bounds and scores the clipped candidate
    again, so ``predicted_improvement`` can differ from ``-negative_acquisition`` when the
    optimizer left the bounds. Missing evidence stays unavailable: it is never converted into
    convergence or zero work.

    Attributes
    ----------
    design : FloatArray
        The optimizer's design before clipping, a finite vector of shape (n_variables,).
        Required. The solver requires the problem width.
    negative_acquisition : float | None
        Finite value of the minimized negative acquisition at ``design``, as the optimizer
        reports it, or None (default) when not reported.
    converged : bool | None
        The optimizer's own convergence report, or None (default) when not reported. For SLSQP
        it includes constraint satisfaction at the SLSQP tolerance.
    termination : str | None
        The optimizer's termination text, or None (default) when not reported.
    iterations : int | None
        Nonnegative number of optimizer iterations, or None (default) when not reported.
    acquisition_evaluations : int | None
        Nonnegative number of negative-acquisition calls made by the optimizer, or None
        (default) when not reported. A value-and-gradient call counts once.
    """

    design: FloatArray
    negative_acquisition: float | None = None
    converged: bool | None = None
    termination: str | None = None
    iterations: int | None = None
    acquisition_evaluations: int | None = None

    def __post_init__(self) -> None:
        """Validate the design and the reported evidence, then freeze the record.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`AcquisitionOptimizerOutput`.

        Returns
        -------
        None
            The method validates and initializes this AcquisitionOptimizerOutput instance in
            place. It returns no value.

        Raises
        ------
        TypeError
            ``converged`` is not a boolean or None, ``termination`` is not a string or None, or
            ``iterations`` or ``acquisition_evaluations`` is not an integer or None (a boolean
            is not an integer).
        ValueError
            ``design`` is not a finite one-dimensional vector, ``negative_acquisition`` is not
            one finite real value, or a count is negative.
        TypeError, ValueError
            ``design`` or ``negative_acquisition`` cannot be converted to real numbers, for
            example a ``dict`` or a complex value; the conversion error passes through.
        """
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
    """Structural type of a Bayesian objective or constraint model: an object with ``predict``.

    The solver, the built-in acquisitions, and the plots call only ``predict``. Any object with
    this method can serve as a model; it need not inherit from :class:`GaussianProcess`. Matching
    a type by its methods instead of its class is structural typing, expressed by a Protocol. For a
    model of type :class:`GaussianProcess`, the solver computes surrogate-constraint means with a
    private mean-only path that gives the same means as ``predict`` without the variance solve.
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
            'response' includes observation noise; 'latent' describes the noise-free process.

        Returns
        -------
        GaussianProcessPrediction
            Mean and standard deviation of shape (n_points,) each.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class FeasibilityModel(ImmutableArrayRecord):
    """Probability of feasibility from one model per inequality constraint column.

    The record bundles the inequality models that modeled feasibility fits at the start of an
    iteration, and their column tolerances. :meth:`probability` gives the probability of
    feasibility ``PF``. The solver computes ``PF`` only through this record, so the acquisition
    search, the iteration record, and the progress views use one formula.

    Attributes
    ----------
    inequality_models : tuple[SurrogateModel, ...]
        One fitted model per inequality column, in column order; at least one. The models are
        kept as given (not copied).
    tolerances : FloatArray
        Finite nonnegative acceptance tolerance of each column, shape ``(n_models,)``: a column
        residual ``r`` is feasible when ``r <= tolerance``.

    Raises
    ------
    ValueError
        No model is supplied, or the tolerances are not one finite nonnegative value per model.

    Notes
    -----
    For column ``j`` with latent mean ``mu_j(x)``, latent deviation ``sigma_j(x)``, and tolerance
    ``t_j``, the column probability is ``Phi((t_j - mu_j) / sigma_j)``, with the standard normal
    distribution function ``Phi``. A zero deviation gives the indicator ``mu_j <= t_j``. ``PF`` is
    the product of the column probabilities, which assumes conditionally independent columns.
    The probability guides a search; it does not certify feasibility.
    """

    inequality_models: tuple[SurrogateModel, ...]
    tolerances: FloatArray

    def __post_init__(self) -> None:
        """Validate the models and their tolerances, then store a read-only tolerance vector.

        The method has no explicit inputs. It reads ``inequality_models`` and ``tolerances``.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            No model is supplied, or the tolerances are not one finite nonnegative value per
            model.
        """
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
            One design vector or design rows, shape ``(n, n_variables)``.

        Returns
        -------
        FloatArray
            ``PF`` of each row, shape ``(n,)``, values in ``[0, 1]``.

        Raises
        ------
        ValueError
            A model prediction is not one finite mean and one finite nonnegative deviation per
            row.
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
    """Name the response of one model fit: the objective or one constraint column.

    The solver fits one model per response. The objective is one response. With
    ``use_surrogate_constraints``, each inequality and each equality column of the constraint
    residuals is one response too; with ``modeled_feasibility``, each inequality column is one.
    A model trainer receives this record in its :class:`BayesianFitContext`, so it can tell the
    objective from a constraint column. The record is frozen and hashable, so it can be a
    dictionary key: a trainer can keep its own state per response, or choose another model
    family for one response.

    Attributes
    ----------
    kind : {'objective', 'inequality', 'equality'}
        Kind of the response. The choice-name rule of :mod:`designoptpy.core.choices` applies
        (letter case and ``_`` against ``-`` do not count), and the record stores the
        canonical name.
    column : int | None
        Zero-based column in the residual matrix of ``kind``: ``ConstraintValues.inequality``
        or ``ConstraintValues.equality``. None (default) for the objective. A nonnegative
        integer for a constraint column.

    Raises
    ------
    TypeError
        ``kind`` is not a string, or ``column`` is not an integer or None.
    ValueError
        ``kind`` names no known kind, ``column`` is negative, ``column`` is not None for the
        objective, or ``column`` is None for a constraint column.

    Notes
    -----
    Cross-implementation interface: DesignOptRs keeps the record name, the three kind names,
    and the zero-based column. Its record is the enumeration
    ``BayesianResponse { Objective, Inequality(usize), Equality(usize) }`` with the methods
    ``kind_str()`` and ``column()``.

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
        """Store the canonical kind and check that the column matches the kind.

        The method has no explicit inputs. It reads ``kind`` and ``column``.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            ``kind`` is not a string, or ``column`` is not an integer or None.
        ValueError
            ``kind`` names no known kind, ``column`` is negative, or ``column`` is None exactly
            when ``kind`` is not ``'objective'``.
        """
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

    The solver builds one context per call of the trainer. ``response`` names what the call
    fits. ``previous`` is the model that the trainer returned at the previous fit of the same
    response in the same run, when ``warm_start_hyperparameters`` is true. It is None at the
    first fit of each response, and always None when the option is false. The trainer decides
    what to do with it; :func:`fit_bayesian_model` uses it as the start of the likelihood
    search, as the built-in fit does.

    Attributes
    ----------
    response : BayesianResponse
        Response of this fit.
    previous : SurrogateModel | None
        Model of the previous fit of ``response``, or None. The record keeps the object itself,
        not a copy, so the trainer receives its own object again.

    Raises
    ------
    TypeError
        ``response`` is not a :class:`BayesianResponse`, or ``previous`` is neither None nor an
        object with a callable ``predict``.

    Notes
    -----
    Cross-implementation interface: DesignOptRs keeps the record name and both fields:
    ``BayesianFitContext { response: BayesianResponse,
    previous: Option<&Rc<dyn SurrogateModel>> }``.
    """

    response: BayesianResponse
    previous: SurrogateModel | None = field(metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Check the field types.

        The method has no explicit inputs. It reads ``response`` and ``previous``.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            ``response`` is not a :class:`BayesianResponse`, or ``previous`` is neither None nor
            an object with a callable ``predict``.
        """
        if not isinstance(self.response, BayesianResponse):
            raise TypeError("response must be a BayesianResponse.")
        if self.previous is not None and not callable(getattr(self.previous, "predict", None)):
            raise TypeError("previous must be None or a model with a callable predict method.")
        ImmutableArrayRecord.__post_init__(self)


ModelTrainer = Callable[
    [FloatArray, FloatArray, BayesianOptions, BayesianFitContext], SurrogateModel
]
"""Caller-supplied model fit: ``(points, values, options, context) -> model``.

The solver calls the trainer once per model fit. ``points`` and ``values`` are copies of the
training window, the newest ``options.max_training_samples`` observations, with shapes
``(n_samples, n_variables)`` and ``(n_samples,)``. ``options`` is the BayesianOptions record of
the run. ``context`` is a :class:`BayesianFitContext`. The returned model must satisfy
:class:`SurrogateModel`. The one-line trainer
``lambda points, values, options, context: fit_bayesian_model(points, values, options,
previous=context.previous)`` reproduces the built-in fit, with and without warm starts.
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
    """Minimize a bounded scalar objective with a Gaussian process (GP) surrogate.

    The function uses the supplied BayesianOptions or their defaults with continuous finite design
    bounds. It preserves valid seeds, samples missing initial rows, and excludes exact repeats
    unless repeated evaluations are enabled. It optimizes expected or probability of improvement
    from trial starts and evaluates the highest-ranked new candidates. It uses SciPy sequential
    least squares programming (SLSQP) for acquisition optimization unless a callback replaces it.
    The function returns observations, the best callback-feasible candidate, fitted models, and
    acquisition history. If no observation is feasible, it uses the unconstrained observation
    minimum with separate failure evidence. Actual constraint residuals qualify feasible
    threshold success; surrogate predictions alone cannot certify it. Final feasibility uses the
    selected observation's original residuals. A repeated coordinate cannot replace that
    observation's objective or constraints.

    A surrogate is a predictive model fitted to objective observations. An acquisition function
    scores where to evaluate next using predicted improvement and uncertainty. Expected improvement
    averages possible improvement sizes; probability of improvement measures the chance of beating
    the target.

    With ``modeled_feasibility``, each iteration fits one model per inequality column and
    searches the score ``acquisition * PF`` (with a feasible observation) or ``PF`` (without
    one) with no constraint and no constraint query; see :class:`FeasibilityModel`. The
    ``max_model_fits`` and ``max_acquisition_rows`` budgets count the model fits and the scored
    acquisition rows, and a denied fit or row request stops the run with MAX_MODEL_FITS or
    MAX_ACQUISITION_ROWS. ``warm_start_hyperparameters`` starts each refit at the previous fitted
    values of the same response. The result reports ``model_fits`` and ``acquisition_rows``.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : BayesianOptions | None
        Initial-sample, iteration, candidate, exploration, and random-generator
        controls; :class:`BayesianOptions` defaults are used when omitted.
    sampling_function : BayesianSampler | None
        Optional ``(bounds, count, rng, phase) -> samples`` callback.
        phase is 'initial' or 'trial'. The callback returns finite real in-box designs with
        shape ``(count, n_variables)``. A zero count does not call the sampler.
        If omitted, the function samples uniformly within bounds.
    acquisition_function : AcquisitionFunction | None
        Optional ``(points, model, current_best, exploration) -> scores`` callback.
        The callback accepts one design vector or sample-major design rows. It returns one finite
        nonnegative score per design. Larger scores receive higher selection priority.
        If omitted, the function uses :func:`expected_improvement`. Pass
        ``acquisition_function=probability_of_improvement`` to use probability of improvement.
    acquisition_optimizer : AcquisitionOptimizer | None
        Optional ``(negative_acquisition, start, bounds, constraints) -> design | output``
        callback. start is a copy. The callback minimizes the supplied scalar. It returns either
        a finite real design vector with shape ``(n_variables,)`` or an
        :class:`AcquisitionOptimizerOutput` whose ``design`` has that shape. Any array-like
        design, such as a list of numbers, is valid; the solver records it as an output without
        evidence (every evidence field None). The method clips the design to bounds before
        scoring it. constraints is a tuple of SciPy dictionaries: inequalities require
        nonnegative values, and equalities require zero values. If omitted, the function uses
        sequential least squares programming (SLSQP) and records its convergence flag,
        termination message, iteration count, and acquisition call count.
    exploration_update : ExplorationUpdate | None
        Optional callback returning the next nonnegative exploration offset from
        its initial value, current value, and one-based (first index is 1) iteration. By default the
        offset is halved after the first iteration.
    model_trainer : ModelTrainer | None
        Optional ``(copied_points, copied_values, options, context) -> model`` callback, called
        once per model fit. Points have shape ``(n_samples, n_variables)`` and scalar responses
        have shape ``(n_samples,)``; they are the newest ``options.max_training_samples``
        observations. options is the BayesianOptions record. context is a
        :class:`BayesianFitContext`: the :class:`BayesianResponse` of the fit, and, with
        ``warm_start_hyperparameters``, the model that the trainer returned at the previous
        fit of the same response (None at the first fit of each response, and always None
        without the option). The model must satisfy :class:`SurrogateModel`: it needs a
        callable ``predict(points, *, uncertainty_kind)`` that returns a
        :class:`GaussianProcessPrediction`. If omitted, the function uses
        :func:`fit_bayesian_model`. The trainer ``lambda points, values, options, context:
        fit_bayesian_model(points, values, options, previous=context.previous)`` reproduces
        this built-in fit, with and without warm starts.

    Returns
    -------
    BayesianOptimizationResult
        Best callback-feasible design, or the observation minimum when none is feasible.
        The result includes observations, constraints, the fitted surrogate, status, and history.
        A fresh final observation (``reevaluate_final_candidate``) is the last observation row. A
        denied initial batch returns the first planned design with a NaN objective, no
        observation (``selected_observation_index=None``), and status MAX_EVALUATIONS.

    Raises
    ------
    TypeError
        ``model_trainer`` returns an object without a callable ``predict``, or an object that
        is not a :class:`GaussianProcess` while ``options.acquisition_gradient`` is
        ``'analytic'``. ``acquisition_optimizer`` returns a value that is not an
        :class:`AcquisitionOptimizerOutput` and cannot be converted to a real array, for
        example a ``dict`` or a nonnumeric string.
    ValueError
        An option, a sampler output, an objective value, or an acquisition score is invalid, or
        ``options.acquisition_gradient`` is ``'analytic'`` with a custom acquisition function, a
        custom acquisition optimizer, or a ``model_trainer`` that returns a
        :class:`GaussianProcess` of another family than ``kernel='squared_exponential'`` with
        ``basis='constant'``. ``acquisition_optimizer`` returns a design that is not one finite
        vector of the problem width; a numeric string or None gives this error. With
        ``modeled_feasibility``: a problem without a constraint source or with an equality source
        raises before any callback; a combined constraint callback whose evaluated initial
        residuals hold an equality column or no inequality column raises after the initial
        evaluation and before any model fit, because only then are its column counts known.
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
        """Fit one response column, count the fit, and keep its model for the next warm start.

        Parameters
        ----------
        train_points : FloatArray
            All observed design rows, shape (n, n_variables).
        values : FloatArray
            Observed values of the response, shape (n,).
        response : BayesianResponse
            Response of the fit: the objective, or one inequality or equality column.

        Returns
        -------
        model : SurrogateModel
            Fitted model.
        training_sample_count : int
            Number of newest observations used by the fit.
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
        """Grant ``count`` acquisition rows, or deny the request before any evaluation.

        Parameters
        ----------
        count : int
            Number of designs that the next score evaluation scores.

        Returns
        -------
        None
            No return value; the granted rows join ``acquisition_rows``.

        Raises
        ------
        _AcquisitionRowsDeniedError
            The request exceeds the remaining rows of ``max_acquisition_rows``.
        """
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
    acquisition_uncertainty_kind: Literal["latent", "response"] | None = (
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
    # still meets the target. A fresh observation does not refit the retained models.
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
            solver_status = status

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
    """Store aligned predictive means, standard deviations, and the uncertainty kind.

    The record requires finite one-dimensional arrays with equal shape and nonnegative deviations.
    Response uncertainty includes observation noise; latent uncertainty describes the underlying
    process. The named quantity prevents acquisition and plots from silently mixing these two
    variances.

    Attributes
    ----------
    mean : FloatArray
        Predictive mean at each query point.
    standard_deviation : FloatArray
        Predictive standard deviation at each query point.
    uncertainty_kind : {'response', 'latent'}
        Response includes observation noise; latent describes the process itself.
    """

    mean: FloatArray
    standard_deviation: FloatArray
    uncertainty_kind: Literal["response", "latent"] = "response"

    def __post_init__(self) -> None:
        """Validate and freeze aligned scalar prediction vectors.

        The method requires finite means, nonnegative finite deviations, and a response or latent
        uncertainty label. It rejects inconsistent shapes before the predictions reach acquisition
        or plotting code.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`GaussianProcessPrediction`.

        Returns
        -------
        None
            The method validates and initializes this GaussianProcessPrediction instance in
            place. It returns no value.
        """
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
    """Fit a read-only Gaussian process (GP) with a chosen kernel and mean basis.

    Behavior. The model stores finite design rows and one finite scalar response per row. It
    standardizes each design coordinate, ``u = (x - center_x) / scale_x``. The center is the mean
    and the scale is the sample standard deviation. A coordinate whose deviation is below
    ``sqrt(eps)`` (about 1.49e-8, for example with one training row) keeps center 0 and scale 1. The
    model standardizes the responses, ``t = (y - center_y) / std_y``; a zero response standard
    deviation becomes one. The center ``center_y`` is the response mean, except for the
    ``"zero"`` basis, whose center is 0. The same transformations serve the likelihood fit, the
    model construction, and the predictions.

    The model treats ``t`` as a trend ``h(u)' beta`` plus a zero-mean GP with an isotropic
    covariance ``k(u, u') = signal_variance * rho(r)`` and independent observation noise of
    variance ``noise``. Here ``r = ||u - u'|| / length_scale`` is the scaled distance and
    ``rho`` the correlation of the kernel family (``kernel``):

    - ``"squared_exponential"`` (default): ``rho = exp(-r**2 / 2)``;
    - ``"exponential"``: ``rho = exp(-r)``;
    - ``"matern32"``: ``rho = (1 + sqrt(3) r) exp(-sqrt(3) r)``;
    - ``"matern52"``: ``rho = (1 + sqrt(5) r + 5 r**2 / 3) exp(-sqrt(5) r)``;
    - ``"rational_quadratic"``: ``rho = (1 + r**2 / (2 alpha))**(-alpha)`` with the shape
      ``alpha = rational_quadratic_alpha``.

    The basis family (``basis``) sets the trend columns ``h(u)``: ``"zero"`` has none (zero
    prior mean in response units), ``"constant"`` (default) is ``[1]``, ``"linear"`` is
    ``[1, u]``, and ``"quadratic"`` is ``[1, u, u**2]`` without cross products. For the given
    covariance ``K = k(U, U) + noise * I``, the coefficients ``beta`` are the generalized
    least-squares (GLS) solution. For the constant basis this is
    ``(1' K^-1 t) / (1' K^-1 1)``. For the linear and quadratic bases it is the minimum-norm least
    squares solution of the whitened system ``L^-1 H beta = L^-1 t``, where ``K = L L'``.
    Construction factors ``K`` once by Cholesky decomposition. :meth:`predict` returns means and
    standard deviations in response units. :meth:`fit` chooses the covariance settings by
    maximum marginal likelihood.

    Theory. A Gaussian process is a probabilistic function model specified by a mean and a
    covariance. Isotropic means one distance scale is shared by all standardized coordinates.
    Standardized inputs make that length scale independent of the design units. The ``sqrt(eps)``
    threshold keeps the rounding noise of a constant coordinate from becoming a
    unit spread. The input center has no effect on the predictions of an identified model: every
    kernel depends only on coordinate differences, and every basis with an intercept contains
    each shift of its own columns. Standardized responses make ``signal_variance`` and ``noise``
    multiples of the response variance, so the uncertainty scale follows the data. Response
    standardization adds no hidden intercept: a basis with an intercept absorbs any constant shift
    exactly, so ``center_y + std_y * beta_0`` is the GLS constant of the raw responses. The zero
    basis has no coefficient to absorb a shift, so it keeps the center 0; otherwise its zero
    prior mean would become the sample mean. The kernel families differ in smoothness: the
    squared exponential gives an infinitely differentiable surface, the Matern 5/2 and 3/2
    kernels twice and once differentiable surfaces, and the exponential a continuous but rough
    one. The rational quadratic is a mixture of squared exponentials with many length scales;
    a large ``alpha`` approaches the squared exponential. Cholesky factorization writes a
    positive definite covariance as a triangular matrix times its transpose, so solves need no
    explicit inverse. Predictions treat ``beta`` as known (a plug-in estimate); they omit the
    extra variance of the estimated coefficients.

    Limits. Training costs about n**3/3 operations and 8*n**2 bytes for n rows. Data whose mean
    or standard deviation leaves the float64 range raise ``ValueError`` (plain formulas, no rescue
    arithmetic). Duplicate designs with too little noise give a singular covariance. A coordinate
    whose genuine spread is below about 1.5e-8 is not rescaled, so its length scale is in design
    units; rescale such a coordinate before fitting. A basis with more columns than training
    rows, or with dependent columns, is not identified: the coefficients are then the
    minimum-norm solution. The zero basis assumes responses that vary around zero.

    Attributes
    ----------
    training_points : FloatArray
        Finite design-row matrix in design units, shape (n_samples, n_variables).
    training_values : FloatArray
        One finite scalar response per stored design row, in response units.
    length_scale : float
        Positive shared kernel distance scale in standardized design units, default 1.
    signal_variance : float
        Positive prior signal variance in standardized response units, default 1.
    noise : float
        Nonnegative observation-noise variance in standardized response units, default 1e-8.
        It is added to the training kernel diagonal and to the response predictive variance.
        These three defaults apply only to direct construction. :meth:`fit` and
        :class:`BayesianOptions` start from the data-based values instead.
    kernel : GaussianKernelName
        Kernel family, default ``"squared_exponential"``.
    basis : GaussianBasisName
        Mean basis family, default ``"constant"``.
    rational_quadratic_alpha : float | None
        Positive finite shape of the rational-quadratic kernel. None (default) resolves to 1 for
        ``kernel="rational_quadratic"``; the stored value is the shape used. Must be None for
        another kernel.
    signal_standard_deviation, noise_standard_deviation : float
        Read-only square roots of ``signal_variance`` and ``noise`` converted to response units
        (multiplied by ``std_y``).
    basis_coefficients : FloatArray
        Read-only GLS coefficients ``beta`` in standardized response units, shape (n_basis,):
        0 for ``"zero"``, 1 for ``"constant"``, ``1 + n_variables`` for ``"linear"``, and
        ``1 + 2 * n_variables`` for ``"quadratic"``.
    constant_mean : float | None
        Read-only GLS constant mean ``mean_y + std_y * beta`` in response units for
        ``basis="constant"``; predictions far from every training design tend to this value.
        None for every other basis.

    Raises
    ------
    ValueError
        Training data, hyperparameters, or the family are invalid, or the standardization or
        the fitted weights leave the finite numerical range.
    numpy.linalg.LinAlgError
        The covariance is not positive definite at the supplied noise variance.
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
        """Standardize the data, profile the basis coefficients, and freeze the fitted model.

        Steps: the method validates the data, the covariance settings, and the family. It
        standardizes the inputs and the responses (center 0 for the ``"zero"`` basis). It
        factors the covariance and computes the GLS coefficients ``beta`` and the prediction
        weights ``K^-1 (t - H beta)``. It records the profile log marginal likelihood.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`GaussianProcess`.

        Returns
        -------
        None
            The method validates and initializes this GaussianProcess instance in place. It
            returns no value.

        Raises
        ------
        ValueError
            Training data, hyperparameters, the family, or fitted arithmetic are invalid.
        numpy.linalg.LinAlgError
            The covariance is not positive definite at the supplied noise variance.
        """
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
        """Prior signal standard deviation in response units, ``std_y * sqrt(signal_variance)``.

        The property has no explicit inputs. It reads ``_response_scale`` and ``signal_variance``
        from this GaussianProcess instance.

        Returns
        -------
        float
            Prior signal standard deviation in original response units.
        """
        return self._response_scale * float(np.sqrt(self.signal_variance))

    @property
    def noise_standard_deviation(self) -> float:
        """Observation-noise standard deviation in response units, ``std_y * sqrt(noise)``.

        The property has no explicit inputs. It reads ``_response_scale`` and ``noise`` from this
        GaussianProcess instance.

        Returns
        -------
        float
            Observation-noise standard deviation in original response units.
        """
        return self._response_scale * float(np.sqrt(self.noise))

    @property
    def constant_mean(self) -> float | None:
        """GLS constant mean in response units, ``mean_y + std_y * beta``, for a constant basis.

        The property has no explicit inputs. It reads ``basis``, ``_beta``,
        ``_response_center``, and ``_response_scale`` from this GaussianProcess instance.

        Returns
        -------
        float | None
            Fitted constant mean in original response units for ``basis="constant"``. GLS means
            generalized least squares. None for every other basis, whose trend is not one
            constant; :attr:`basis_coefficients` holds its coefficients.
        """
        if self.basis != "constant":
            return None
        return self._response_center + self._response_scale * float(self._beta[0])

    @property
    def basis_coefficients(self) -> FloatArray:
        """GLS coefficients of the mean basis in standardized response units.

        The coefficients ``beta`` multiply the basis columns ``h(u)`` of the standardized
        designs ``u``, in the order ``[1, u_1 .. u_d, u_1**2 .. u_d**2]`` (as far as the basis
        has them). The trend in response units is ``center_y + std_y * h(u)' beta``.

        The property has no explicit inputs. It reads ``_beta`` from this GaussianProcess
        instance.

        Returns
        -------
        FloatArray
            Read-only coefficient vector, shape (n_basis,): 0 for ``"zero"``, 1 for
            ``"constant"``, ``1 + n_variables`` for ``"linear"``, and ``1 + 2 * n_variables``
            for ``"quadratic"``.
        """
        return self._beta

    def predict(
        self, points: ArrayLike, *, uncertainty_kind: Literal["response", "latent"] = "response"
    ) -> GaussianProcessPrediction:
        """Return posterior means and deviations for finite query design rows.

        The method normalizes a single vector to one query row and requires the training variable
        width. It standardizes the queries with the training center and scale. It predicts in
        standardized units and converts the mean and the standard deviation back to response units.
        The standardized mean is the basis trend plus the kernel term, ``h(u)' beta + k' alpha``.
        The default uncertainty_kind='response' adds observation noise to latent posterior variance.
        For 'latent', the method reports the variance of the underlying process instead. It clips
        small negative calculated latent variances to zero before taking square roots.
        Cross-covariance and the fitted Cholesky factor condition predictions on the stored
        observations.

        The latent variance uses the whitened form ``s2 - ||L^-1 k||**2``. Here ``K = L L'`` is
        the Cholesky factorization of the training covariance and ``k`` the cross-covariance of
        a query. The form equals ``s2 - k' K^-1 k``, because ``k' K^-1 k = (L^-1 k)' (L^-1 k)``.
        It needs one forward triangular solve instead of a forward and a backward solve. Its
        rounding differs from the product form in the last digits.

        Posterior predictions condition the model on the stored observations.
        Cross-covariance measures dependence between query and training designs.
        Cholesky factors permit solving the covariance system without explicitly inverting it.

        Parameters
        ----------
        points : array_like
            Design points with one sample per row to evaluate.
        uncertainty_kind : {'response', 'latent'}
            Response uncertainty includes observation noise variance. Latent
            uncertainty describes the underlying noise-free process.

        Returns
        -------
        GaussianProcessPrediction
            Predictive mean and standard deviation at each query point.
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
        """Return the predictive mean at one design without the deviation.

        The method validates the query and computes the mean with the operations of
        :meth:`predict`, so the value equals ``predict(point).mean[0]``. It skips the
        triangular solves of the variance, which cost ``O(n**2)`` for ``n`` training rows.
        Surrogate constraints read only this mean.

        Parameters
        ----------
        point : array_like
            One finite design vector or one design row with the training width.

        Returns
        -------
        float
            Predictive mean in response units.

        Raises
        ------
        ValueError
            The point is not one finite design with the training width, or the mean is not
            finite.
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
        """Return the latent mean and deviation at one design and their design gradients.

        Behavior. The method takes one finite design vector inside the training width. It
        computes the mean and the latent standard deviation with the operations of
        :meth:`predict`, so both equal ``predict(point, uncertainty_kind="latent")``. It also
        returns their gradients with respect to the design coordinates, in response units per
        design unit. A latent variance that :meth:`predict` clips to zero gives a zero deviation
        and a zero deviation gradient, the gradient of the flat clipped branch. The formulas hold
        only for the default family, ``kernel="squared_exponential"`` with ``basis="constant"``;
        the solver calls the method only for that family.

        Theory. With the standardized query ``u = (x - center) / scale`` and the kernel vector
        ``k_i = s2 * exp(-0.5 * ||U_i - u||**2 / l**2)``, the chain rule gives
        ``dk_i/dx = k_i * (U_i - u) / (l**2 * scale)``. The standardized mean
        ``beta + k' alpha`` has the gradient ``alpha' dk/dx``. The standardized latent variance
        ``v = s2 - k' K^-1 k`` has the gradient ``-2 (K^-1 k)' dk/dx``, because ``K`` is
        symmetric. The method computes ``v = s2 - ||L^-1 k||**2`` as :meth:`predict` does, and
        then ``K^-1 k = L'^-1 (L^-1 k)`` with one backward solve for the gradient. The response
        scaling multiplies the mean gradient by ``std_y``. The deviation
        ``std_y * sqrt(v)`` has the gradient ``std_y * (dv/dx) / (2 * sqrt(v))`` for ``v > 0``.

        Parameters
        ----------
        point : FloatArray
            Finite design vector, shape (n_variables,).

        Returns
        -------
        mean : float
            Predictive mean in response units.
        deviation : float
            Latent predictive standard deviation in response units, nonnegative.
        mean_gradient : FloatArray
            Gradient of the mean, shape (n_variables,).
        deviation_gradient : FloatArray
            Gradient of the deviation, shape (n_variables,); zero when the deviation is zero.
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
        """Return the kernel correlations between the training designs and standardized queries.

        Parameters
        ----------
        standardized_query : FloatArray
            Query rows in the standardized design units of this model, shape
            (n_queries, n_variables).

        Returns
        -------
        FloatArray
            Correlations in [0, 1] of this model's kernel family, shape (n_training, n_queries).
        """
        return _correlation(
            self._standardized_points,
            standardized_query,
            self.length_scale,
            self.kernel,
            self.rational_quadratic_alpha,
        )

    def log_marginal_likelihood(self) -> float:
        """Return the profile log marginal likelihood of the training responses.

        The marginal likelihood is the probability density of the observed responses under the
        GP, after integrating over the unknown function values. Its logarithm combines the data
        fit ``-0.5 * r' K^-1 r`` (residual ``r = t - H beta``). It also contains the covariance
        size ``-0.5 * log(det(K))`` and the Gaussian normalization ``-0.5 * n * log(2 * pi)``.
        Profile means that the basis coefficients ``beta`` are the GLS coefficients of the same
        covariance.
        The value is reported in response units: the standardized value minus
        ``n * log(std_y)``, the change-of-variables term of the response scaling. This term does
        not depend on the covariance settings, so both forms rank models the same way.

        The property has no explicit inputs. It reads ``_log_likelihood``, ``_response_scale``,
        and ``training_values`` from this GaussianProcess instance.

        Returns
        -------
        float
            Finite profile log marginal likelihood of the training responses.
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
        """Construct a Gaussian process (GP) and optionally fit its covariance settings.

        Behavior. A setting left at None starts at the data-based value of the training data
        (step 2). If optimize_hyperparameters is False, the method returns the model with these
        settings. Otherwise it maximizes the profile log marginal likelihood over the length
        scale, the signal variance, and the noise variance (type-II maximum likelihood). For
        ``kernel="rational_quadratic"`` the search also fits the shape ``alpha``, so it has four
        parameters instead of three. ``kernel`` and ``basis`` select the family of
        :class:`GaussianProcess`; the fit does not search families. The steps are:

        1. The method standardizes the responses with the center of the basis family (the mean,
           or 0 for the ``"zero"`` basis) and finds the noise lower bound in response units.
        2. It chooses the start of each setting that is None, with the data-based rule. The
           length scale is ``max(1e-3, mean column standard deviation of the
           standardized designs)``, which is 1 unless a coordinate is near-constant. The signal
           standard deviation is ``max(1e-3, std(y) / sqrt(2))``. The noise standard deviation
           is ``max(1e-3, std(y) / sqrt(2))``, raised to the noise lower bound plus ``1e-3`` for
           a fitted noise and to the lower bound for a fixed noise. It converts both deviations
           to standardized variances, ``(deviation / std_y)**2``. A rational-quadratic shape
           left at None starts at 1.
        3. It converts the lower limits from response units to standardized variances. The noise
           lower bound becomes ``(bound / std_y)**2`` and the signal standard deviation floor
           ``1e-6`` becomes ``(1e-6 / std_y)**2``. The length-scale floor is ``1e-6`` in
           standardized design units, and the rational-quadratic shape floor is ``1e-6``.
        4. It raises starting values below these floors to the floors and constructs the starting
           model.
        5. It minimizes the negative profile log marginal likelihood over the logarithms of the
           three (or four) settings with bounded limited-memory Broyden-Fletcher-Goldfarb-Shanno
           (L-BFGS-B), a quasi-Newton method that approximates curvature from gradient changes.
           The search has the floors as lower bounds and no upper bounds.
        6. It returns the fitted model only when its likelihood is not worse than the starting
           model; otherwise it returns the starting model.

        Theory. The marginal likelihood calibrates the predictive variance that expected and
        probability of improvement use. Logarithmic coordinates keep every setting positive.
        The length scale and the signal standard deviation (response units) have the lower
        bound ``1e-6`` and no upper limit; the bound keeps the covariance away from a zero
        length scale or a zero signal, where it is undefined or singular. The default noise
        lower bound ``max(1e-3, 0.01 * std(y))`` keeps the covariance well conditioned for
        nearly duplicate designs. ``std(y)`` uses the n - 1 denominator and is zero for one
        row. The fitted noise has no upper bound.

        The starting values only set where the search begins; they do not constrain the fitted
        settings. The marginal likelihood can have several local maxima, for example a
        noise-dominated smooth fit and a near-interpolating fit. A local search finds the one near
        its start. The data-based start gives half of the response variance to the signal and
        half to the noise, a neutral start between a smooth noisy model and an interpolating
        one. Without a fit, these start values are the fixed default. The ``1e-3`` offset of a
        fitted noise start keeps the search from beginning on its lower bound.
        The acceptance rule guards against an optimizer that stops at a worse point.

        Without upper bounds, a likelihood that keeps rising toward a very long length scale or a
        very large signal variance can move the search far. A setting whose covariance cannot be
        factored scores the largest float64 value, so the search retreats from it.

        Parameters
        ----------
        training_points : array_like
            Training designs with one sample per row with shape ``(n_samples, n_variables)``.
        training_values : array_like
            Scalar response for each training design; flattened to ``(n_samples,)``.
        length_scale : float | None
            Positive starting (or fixed) length scale in standardized design units, or None for
            the data-based start. The fit raises a smaller start to ``1e-6``.
        signal_variance : float | None
            Positive starting (or fixed) signal variance in standardized response units, or None
            for the data-based start. The fit raises a smaller start to ``(1e-6 / std_y)**2``.
        noise : float | None
            Nonnegative starting (or fixed) noise variance in standardized response units, or
            None for the data-based start. The fit raises a smaller start to the noise lower
            bound.
        optimize_hyperparameters : bool
            Whether to fit the three settings by maximum marginal likelihood. If False, the
            supplied values are used unchanged, without the floors or the noise lower bound. A
            None setting uses its data-based start.
        noise_standard_deviation_lower_bound : float | None
            Finite nonnegative lower bound of the fitted noise standard deviation in response
            units, or None for ``max(1e-3, 0.01 * std(y))``.
        max_iterations : int
            Positive L-BFGS-B iteration limit.
        likelihood_gradient : {'finite_difference', 'analytic'}
            Gradient of the likelihood search. The default ``'finite_difference'`` lets SciPy
            estimate it by forward differences: four likelihood evaluations, each with a new
            distance matrix and a factorization, per gradient. ``'analytic'`` computes the squared
            distances of the standardized designs once per fit and passes the exact gradient
            ``0.5 * sum((alpha alpha' - K^-1) * dK/dtheta)``, with one factorization and one
            inverse per evaluation. It requires the default family,
            ``kernel="squared_exponential"`` and ``basis="constant"``. The method checks the
            choice and this restriction also when ``optimize_hyperparameters`` is False, so an
            inconsistent call raises instead of being ignored. Tradeoff: the covariance
            entries round differently and the search follows another path, so the fitted settings
            can differ within the optimizer tolerance, and a seeded Bayesian run can then differ.
            The acceptance rule against the starting model stays.
        kernel : GaussianKernelName
            Kernel family: ``"squared_exponential"`` (default), ``"exponential"``,
            ``"matern32"``, ``"matern52"``, or ``"rational_quadratic"``.
        basis : GaussianBasisName
            Mean basis family: ``"zero"``, ``"constant"`` (default), ``"linear"``, or
            ``"quadratic"``.
        rational_quadratic_alpha : float | None
            Finite positive starting (or fixed) shape of the rational-quadratic kernel, or None
            to start at 1. Only valid with ``kernel="rational_quadratic"``. The fit raises a
            smaller start to ``1e-6``.

        Returns
        -------
        GaussianProcess
            The fitted model instance.

        Raises
        ------
        ValueError
            The data, a setting, the family, the noise lower bound, the iteration limit, or the
            likelihood gradient choice is invalid, or ``likelihood_gradient="analytic"`` is
            combined with another family than the default.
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
    """Return validated finite training design rows and their aligned scalar responses.

    Parameters
    ----------
    training_points : array_like
        Design rows, shape (n_samples, n_variables).
    training_values : array_like
        One scalar response per row; flattened to shape (n_samples,).

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The design matrix and the response vector.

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
    """Return the design center and scale of the input standardization.

    Behavior. A standardized coordinate is ``u_j = (x_j - center_j) / scale_j``. For a column
    whose sample standard deviation (divisor n - 1) is at least ``sqrt(eps)``, about 1.49e-8,
    the center is the column mean and the scale is that deviation. A column whose deviation is
    below ``sqrt(eps)`` is near-constant: center 0 and scale 1 leave it in design units. An
    exactly constant column, which includes every column of one training row, is also
    near-constant, whatever the rounding of its mean.

    Theory. Standardization gives every coordinate unit spread, so a fixed length scale means a
    distance in sample standard deviations of each coordinate. A constant column carries no
    distance information, so it stays unchanged. The absolute threshold keeps the
    rounding noise of a constant column from becoming a unit spread. The exact-constant test
    keeps that promise also for large constant values, whose rounded mean can give a computed
    deviation above ``sqrt(eps)``. The center does not change predictions of an identified model:
    every kernel depends only on coordinate differences, and every basis with an intercept
    contains each shift of its own columns. Limits: the threshold
    is in design units, so a coordinate whose genuine spread is below about 1.5e-8 is not
    rescaled; rescale such a coordinate before fitting. The plain formulas apply (no rescue
    arithmetic). The ``GaussianProcessSurrogate`` of designoptpy-surrogate applies the same rule;
    designoptpy-point does not depend on that package, so this module states the rule itself.

    Parameters
    ----------
    points : FloatArray
        Validated finite design rows, shape (n_samples, n_variables).

    Returns
    -------
    center, scale : FloatArray
        Per-coordinate center and positive scale, shape (n_variables,) each. A near-constant
        column gets center 0 and scale 1.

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
    """Return the mean and scale statistics that standardize the GP responses.

    The function uses the sample mean and the sample standard deviation with the n - 1
    denominator. One row has no spread, so its standard deviation is zero. Only a zero
    standard deviation gives the scale one, which leaves the responses unscaled. The response
    scale also converts the noise and signal settings between standardized and response units.

    Parameters
    ----------
    values : FloatArray
        Validated finite responses, shape (n_samples,).

    Returns
    -------
    response_mean, response_scale : float
        Response mean and positive response scale.
    response_spread : float
        Response standard deviation before the zero-to-one replacement, used by the default
        noise lower bound ``max(1e-3, 0.01 * response_spread)``.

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
    """Return the response center and scale of one basis family, and the response spread.

    Behavior. The scale and the spread are those of :func:`_response_standardization`. The
    center is the response mean for the constant, linear, and quadratic bases, and 0 for the
    ``"zero"`` basis.

    Theory. A basis with an intercept absorbs any constant shift of the responses, so centering
    changes nothing but rounding. The zero basis has no coefficient. Centering would then turn
    its zero prior mean into a sample-mean prior mean, so its center stays 0 and its prior mean
    stays zero in response units.

    Parameters
    ----------
    values : FloatArray
        Validated finite responses, shape (n_samples,).
    basis : GaussianBasisName
        Validated mean basis family.

    Returns
    -------
    response_center, response_scale : float
        Response center and positive response scale: ``t = (y - center) / scale``.
    response_spread : float
        Response standard deviation before the zero-to-one replacement.

    Raises
    ------
    ValueError
        The mean or the standard deviation leaves the finite float64 range.
    """
    response_mean, response_scale, response_spread = _response_standardization(values)
    return (0.0 if basis == "zero" else response_mean), response_scale, response_spread


def _resolved_family(
    kernel: object, basis: object, rational_quadratic_alpha: float | None
) -> tuple[GaussianKernelName, GaussianBasisName, float | None]:
    """Check one kernel and basis family and return its canonical names and shape.

    Behavior. The kernel must be one of the five kernel names and the basis one of the four
    basis names, matched under the choice-name rule of :mod:`designoptpy.core.choices`. For
    ``kernel="rational_quadratic"``, a shape of None resolves to 1 and a supplied shape must
    be finite and positive. Another kernel has no shape, so a supplied shape raises instead of
    being ignored.

    Parameters
    ----------
    kernel : object
        Candidate kernel name.
    basis : object
        Candidate basis name.
    rational_quadratic_alpha : float | None
        Candidate rational-quadratic shape, or None.

    Returns
    -------
    tuple
        ``(kernel, basis, shape)``: the canonical kernel and basis names, and the positive
        finite shape for the rational-quadratic kernel or None for every other kernel.

    Raises
    ------
    TypeError
        The kernel or the basis is not a string, or the shape is not a real scalar.
    ValueError
        The kernel or the basis name is unknown, the shape is not finite and positive, or a
        shape is supplied with another kernel.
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
    """Return the data-based start of the three covariance settings.

    Behavior. The length scale is ``max(1e-3, mean(std(u_j)))`` over the columns ``u_j`` of the
    standardized designs. It is 1 when every coordinate is rescaled, smaller when a near-constant
    coordinate stays in design units, and ``1e-3`` for one row. The signal and noise standard
    deviations are ``max(1e-3, std(y) / sqrt(2))`` in response units. A fitted noise starts at
    least ``noise_floor + 1e-3``, a fixed noise at least ``noise_floor``. The two deviations are
    returned as standardized variances ``(deviation / response_scale)**2``, the units of
    :class:`GaussianProcess`.

    Theory. The length scale matches the typical spread of the standardized coordinates, so
    the start correlation of neighboring designs neither vanishes nor stays near 1. The signal
    and noise values split the response variance equally, a neutral start between a smooth
    noisy model and an interpolating one. The noise offset ``1e-3`` keeps a fitted noise from
    starting on its lower bound. ``designoptpy-surrogate`` uses the same rule;
    designoptpy-point does not depend on that package, so this module states the rule itself.

    Parameters
    ----------
    points : FloatArray
        Validated finite training designs, shape (n_samples, n_variables).
    response_spread : float
        Sample standard deviation of the training responses, zero for one row.
    response_scale : float
        Positive response scale of :func:`_response_standardization`.
    noise_floor : float
        Noise standard deviation lower bound in response units.
    fitted_noise : bool
        True when the fit optimizes the noise; then the start keeps the ``1e-3`` offset above
        ``noise_floor``.

    Returns
    -------
    length_scale, signal_variance, noise : float
        Length scale in standardized design units, and signal and noise variances in
        standardized response units.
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
    """Return the unit-amplitude kernel correlation matrix of two row sets.

    Behavior. The function adds the squared scaled coordinate differences
    ``d2 = sum(((left_i - right_j) / length_scale)**2)`` one coordinate at a time, so no
    three-dimensional difference array is stored. With ``r = sqrt(d2)`` it returns:

    - ``"squared_exponential"``: ``exp(-0.5 * d2)``;
    - ``"exponential"``: ``exp(-r)``;
    - ``"matern32"``: ``(1 + sqrt(3) r) exp(-sqrt(3) r)``;
    - ``"matern52"``: ``(1 + sqrt(5) r + 5 d2 / 3) exp(-sqrt(5) r)``;
    - ``"rational_quadratic"``: ``exp(-alpha * log1p(q))`` with the ratio
      ``q = (d2 / 2) / alpha``, which equals ``(1 + d2 / (2 alpha))**(-alpha)``. Where ``q``
      overflows for a finite ``d2``, ``log1p(q)`` becomes ``log(d2 / 2) - log(alpha)``.

    Nearby designs have a correlation near one; distant designs have a correlation near zero.

    Theory. A query far outside the data can overflow ``d2`` to infinity, whose correlation zero
    is the correct limit of every family; the function returns that zero explicitly. Where the
    exponential factor of a Matern kernel underflows to zero, the correlation is zero; this
    avoids the undefined product ``inf * 0`` of an overflowed polynomial factor. The rational
    quadratic divides ``d2 / 2`` by ``alpha`` instead of dividing ``d2`` by ``2 alpha``, so
    every finite positive shape works: ``2 alpha`` overflows for ``alpha`` above about
    ``9e307``. Halving and doubling are exact in float64 outside the subnormal range, so both
    forms round the same exact quotient once and give the same bits. A very small shape can
    overflow ``q`` at a finite distance. ``1 + q`` then equals ``q`` in float64, so the
    logarithmic form is exact there. ``log1p`` keeps a small ratio ``q`` for a large shape, so
    the rational quadratic approaches the squared exponential ``exp(-d2 / 2)`` without
    rounding to one.

    Parameters
    ----------
    left, right : FloatArray
        Standardized design rows with the same coordinate width.
    length_scale : float
        Positive distance scale in standardized units.
    kernel : GaussianKernelName
        Validated kernel family.
    rational_quadratic_alpha : float | None
        Positive finite shape for ``"rational_quadratic"``; ignored (None) for the others.

    Returns
    -------
    FloatArray
        Correlation matrix in [0, 1] with shape (n_left, n_right).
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
    """Return the mean-basis columns ``H`` of standardized design rows.

    Behavior. The columns are: none for ``"zero"`` (shape (n, 0)), ``[1]`` for
    ``"constant"``, ``[1, u]`` for ``"linear"``, and ``[1, u, u**2]`` for ``"quadratic"``
    (a pure quadratic: squares of each coordinate, no cross products).

    Theory. The trend ``H beta`` is the prior mean of the standardized responses. A pure
    quadratic adds one curvature per coordinate with ``1 + 2 d`` columns instead of the
    ``(d + 1)(d + 2) / 2`` columns of a full quadratic, so it needs fewer training rows.

    Parameters
    ----------
    standardized_points : FloatArray
        Standardized design rows ``u``, shape (n, n_variables).
    basis : GaussianBasisName
        Validated basis family.

    Returns
    -------
    FloatArray
        Basis matrix, shape (n, n_basis) with n_basis 0, 1, ``1 + n_variables``, or
        ``1 + 2 * n_variables``.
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
    """Factor one GP covariance and profile its basis coefficients by generalized least squares.

    Steps: the function builds ``K = signal_variance * R + noise * I`` with the correlation R of
    the kernel family and factors ``K = L L'``. It computes the GLS coefficients ``beta`` of the
    basis family and the weights ``alpha = K^-1 (t - H beta)``. Then it evaluates the profile
    log marginal likelihood ``-0.5 * r' alpha - sum(log(diag(L))) - 0.5 * n * log(2 * pi)``
    with ``r = t - H beta``. The middle term equals ``-0.5 * log(det(K))``. GLS weights each
    residual by the inverse covariance, so correlated observations count less than independent
    ones. The constant basis uses :func:`_profile_constant_mean`; the other bases use
    :func:`_profile_basis_mean`.

    Parameters
    ----------
    standardized_points : FloatArray
        Standardized design rows, shape (n, n_variables).
    standardized_values : FloatArray
        Standardized responses t, shape (n,).
    length_scale, signal_variance : float
        Positive covariance settings in standardized units.
    noise : float
        Nonnegative noise variance in standardized response units.
    kernel : GaussianKernelName
        Validated kernel family.
    basis : GaussianBasisName
        Validated basis family.
    rational_quadratic_alpha : float | None
        Positive finite shape for the rational-quadratic kernel, else None.

    Returns
    -------
    factor : tuple[FloatArray, bool]
        Lower Cholesky factor of K in the ``scipy.linalg.cho_factor`` form.
    beta : FloatArray
        GLS basis coefficients in standardized response units, shape (n_basis,).
    alpha : FloatArray
        Prediction weights ``K^-1 (t - H beta)``, shape (n,).
    log_likelihood : float
        Profile log marginal likelihood in standardized units.

    Raises
    ------
    numpy.linalg.LinAlgError
        K is not positive definite.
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
    """Factor a GP covariance and profile its constant mean by generalized least squares.

    The function performs the steps of :func:`_profile_fit` for the constant basis after the
    covariance is built: the Cholesky factor ``K = L L'``, the GLS constant
    ``beta = (1' K^-1 t) / (1' K^-1 1)``, the weights ``alpha = K^-1 (t - beta)``, and the
    profile log marginal likelihood.

    Parameters
    ----------
    covariance : FloatArray
        Covariance ``K`` with the noise on its diagonal, shape (n, n). The function does not
        change it.
    standardized_values : FloatArray
        Standardized responses t, shape (n,).

    Returns
    -------
    factor : tuple[FloatArray, bool]
        Lower Cholesky factor of K in the ``scipy.linalg.cho_factor`` form.
    beta : float
        GLS constant mean in standardized response units.
    alpha : FloatArray
        Prediction weights ``K^-1 (t - beta)``, shape (n,).
    log_likelihood : float
        Profile log marginal likelihood in standardized units.

    Raises
    ------
    numpy.linalg.LinAlgError
        K is not positive definite.
    ValueError
        The factor, the coefficient, or the weights are not finite.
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
    """Factor a GP covariance and profile the coefficients of a general basis.

    Behavior. The function factors ``K = L L'``. Without basis columns (the ``"zero"`` basis),
    the coefficients are empty and the weights are ``alpha = K^-1 t``. Otherwise the
    coefficients ``beta`` solve the whitened least-squares problem
    ``min ||L^-1 H beta - L^-1 t||`` with the minimum-norm rule of
    ``numpy.linalg.lstsq(rcond=None)``, and ``alpha = K^-1 (t - H beta)``. The profile log
    marginal likelihood is ``-0.5 * r' alpha - sum(log(diag(L))) - 0.5 * n * log(2 * pi)``
    with ``r = t - H beta``.

    Theory. Whitening by ``L^-1`` turns generalized least squares into ordinary least squares,
    whose normal equations are ``H' K^-1 H beta = H' K^-1 t``. The singular value decomposition
    of ``lstsq`` treats singular values at or below ``eps * max(n, p)`` times the largest one as
    zero, so a rank-deficient basis (for example a near-constant coordinate, or more columns
    than rows) gets the minimum-norm coefficients instead of an error.

    Parameters
    ----------
    covariance : FloatArray
        Covariance ``K`` with the noise on its diagonal, shape (n, n). The function does not
        change it.
    standardized_values : FloatArray
        Standardized responses t, shape (n,).
    basis_matrix : FloatArray
        Basis columns ``H`` of the standardized designs, shape (n, n_basis); n_basis may be 0.

    Returns
    -------
    factor : tuple[FloatArray, bool]
        Lower Cholesky factor of K in the ``scipy.linalg.cho_factor`` form.
    beta : FloatArray
        GLS basis coefficients in standardized response units, shape (n_basis,).
    alpha : FloatArray
        Prediction weights ``K^-1 (t - H beta)``, shape (n,).
    log_likelihood : float
        Profile log marginal likelihood in standardized units.

    Raises
    ------
    numpy.linalg.LinAlgError
        K is not positive definite, or the least-squares solve does not converge.
    ValueError
        The factor, the coefficients, or the weights are not finite.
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
    """Return the minimization score of logarithmic Gaussian-process (GP) settings.

    The function exponentiates log_parameters to obtain the positive length scale, signal
    variance, and noise variance, and for the rational-quadratic kernel the shape. It negates
    the profile log marginal likelihood of :func:`_profile_fit`. A singular covariance or a
    result outside the float64 range returns the largest finite float64 value, so the bounded
    optimizer rejects that setting without an exception.

    Parameters
    ----------
    log_parameters : FloatArray
        Natural logarithms of the length scale, the signal variance, and the noise variance,
        shape (3,), followed by the rational-quadratic shape for that kernel, shape (4,).
    standardized_points : FloatArray
        Standardized training design rows, shape (n, n_variables).
    standardized_values : FloatArray
        Standardized training responses, shape (n,).
    kernel : GaussianKernelName
        Validated kernel family, default ``"squared_exponential"``.
    basis : GaussianBasisName
        Validated basis family, default ``"constant"``.

    Returns
    -------
    float
        Finite score to minimize: the negative profile log marginal likelihood, or the largest
        finite float64 value for an invalid setting.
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
    """Return the matrix of squared Euclidean distances between the rows of one point set.

    The function adds the squared coordinate differences one coordinate at a time, so no
    three-dimensional difference array is stored. The matrix does not depend on the kernel
    settings, so a likelihood fit computes it once.

    Parameters
    ----------
    points : FloatArray
        Finite standardized design rows, shape (n, n_variables).

    Returns
    -------
    FloatArray
        Symmetric nonnegative matrix ``||u_i - u_j||**2``, shape (n, n), with a zero diagonal.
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
    """Return the negative profile log likelihood of logarithmic GP settings and its gradient.

    Behavior. The function evaluates the score of :func:`_negative_profile_log_likelihood`
    from precomputed squared distances, ``K = s2 * exp(-0.5 * D2 / l**2) + noise * I``, and
    returns its exact gradient with respect to the logarithms of ``l``, ``s2``, and ``noise``.
    A singular covariance or a result outside the float64 range returns the largest finite
    float64 value with a zero gradient, so the bounded optimizer rejects that setting.

    Theory. The constant mean ``beta`` maximizes the likelihood for each setting, so the
    derivative of the profile likelihood equals the partial derivative at fixed ``beta`` (the
    envelope theorem): ``dL/dtheta = 0.5 * sum(W * dK/dtheta)`` with
    ``W = alpha alpha' - K^-1``. The covariance derivatives in logarithmic coordinates are
    ``dK/dlog(l) = s2 * R * D2 / l**2``, ``dK/dlog(s2) = s2 * R``, and
    ``dK/dlog(noise) = noise * I``, where ``R`` is the correlation matrix. One evaluation costs
    one factorization and one inverse, instead of the four factorizations of a forward-
    difference gradient of three settings.

    Parameters
    ----------
    log_parameters : FloatArray
        Natural logarithms of the length scale, the signal variance, and the noise variance,
        shape (3,).
    squared_distances : FloatArray
        Squared distances of the standardized training designs, shape (n, n).
    standardized_values : FloatArray
        Standardized training responses, shape (n,).

    Returns
    -------
    value : float
        Negative profile log marginal likelihood, or the largest finite float64 value.
    gradient : FloatArray
        Gradient of the value, shape (3,); zero for an invalid setting.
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
    """Return the standard normal cumulative distribution function, written Phi(z).

    Phi(z) is the probability that a standard normal variable (mean 0, variance 1) is at most
    ``z``. The improvement measures use it as the probability that the model value lies below
    the improvement target. SciPy ``scipy.special.ndtr`` evaluates it with full relative
    accuracy in both tails, so no cancellation from ``1 - Phi(-z)`` occurs.

    Parameters
    ----------
    z : FloatArray
        Real standardized values. Every real value is valid; infinities give 0 and 1.

    Returns
    -------
    FloatArray
        Probabilities in ``[0, 1]`` with the shape of ``z``.
    """
    return np.asarray(ndtr(z), dtype=np.float64)


def _standard_normal_pdf(z: FloatArray) -> FloatArray:
    """Return the standard normal probability density function, written phi(z).

    phi(z) = exp(-z**2 / 2) / sqrt(2 * pi) is the density of a standard normal variable at ``z``.
    Expected improvement uses it for the part of the average improvement that the model
    uncertainty adds. The closed form is exact; for ``|z|`` above about 38.6 the result
    underflows to zero, which is also the correct limit.

    Parameters
    ----------
    z : FloatArray
        Real standardized values.

    Returns
    -------
    FloatArray
        Nonnegative densities, at most ``1 / sqrt(2 * pi)``, with the shape of ``z``.
    """
    return np.asarray(np.exp(-0.5 * np.square(z)) / np.sqrt(2.0 * np.pi), dtype=np.float64)


def expected_improvement(
    points: ArrayLike,
    model: SurrogateModel,
    current_best: float,
    exploration: float = 0.0,
) -> FloatArray:
    """Return expected improvement (EI) for minimization at each query design.

    The function requests latent Gaussian-process uncertainty, which excludes observation noise.
    It defines improvement as current_best minus predicted mean minus exploration. When the
    deviation is positive, it uses Gaussian cumulative-probability and density terms. For exactly
    zero deviation, it returns the positive part of the improvement. For finite valid inputs, EI
    is nonnegative and uses objective-value units. The outer optimizer validates its nonnegative
    exploration policy; this helper converts real scalar inputs without that policy check.

    Expected improvement averages the positive improvement over the Gaussian predicted-value
    distribution. A zero-uncertainty prediction instead has one fixed possible value. The Gaussian
    formula is exact for every positive deviation, so no absolute cutoff in objective units is
    used: such a cutoff would depend on the objective scale. A tiny deviation gives a standardized
    improvement ``z = +/-inf``. Then ``Phi(+/-inf)`` is one or zero and ``phi(+/-inf)`` is zero.
    The formula therefore reaches the deterministic limit without NaN.

    The Gaussian branch returns ``max(I * Phi(z) + s * phi(z), 0)``. For ``z`` below about -37,
    the two terms are subnormal numbers of almost equal size and opposite sign, and the exact
    value is smaller than their rounding error. A cumulative probability that keeps subnormal
    tail values then gives a tiny negative sum, for example ``-1.24e-322`` at ``z = -38.4``. The
    clamp is exact: the true value is nonnegative, so only a result below the rounding error of
    the two terms changes, and it becomes zero. A NaN score stays NaN. SciPy ``ndtr`` returns zero
    instead of subnormal values below about ``z = -37.7``, so with it the sum stays nonnegative
    already. The clamp keeps the nonnegative result independent of that tail behavior, and the
    solver check that rejects a negative score then reports only a negative custom acquisition.

    Parameters
    ----------
    points : array_like
        Design points with one sample per row to evaluate.
    model : SurrogateModel
        Fitted surrogate model used to predict responses.
    current_best : float
        Best observed scalar objective value, the improvement reference. With a finite value
        and finite ``exploration``, scores are finite unless ``current_best - mean -
        exploration`` overflows. A NaN input propagates to NaN scores.
    exploration : float
        Real scalar improvement-target offset, default zero; the outer optimizer requires it
        nonnegative.

    Returns
    -------
    FloatArray
        Nonnegative expected improvement for each query row, shape
        ``(n_points,)``, in objective-value units.
    """

    current_best = _as_real_scalar(current_best, name="current_best")
    exploration = _as_real_scalar(exploration, name="exploration")
    prediction = model.predict(points, uncertainty_kind="latent")
    improvement = current_best - prediction.mean - exploration
    standard_deviation = prediction.standard_deviation
    # Zero deviation: the deterministic limit max(I, 0).
    result = np.maximum(improvement, 0.0)
    positive = standard_deviation > 0.0
    with np.errstate(over="ignore", divide="ignore"):
        z = improvement[positive] / standard_deviation[positive]
        # EI = I * Phi(I / s) + s * phi(I / s), with improvement I and deviation s. The exact
        # value is nonnegative; the clamp removes a negative rounding residue of the far tail.
        result[positive] = np.maximum(
            improvement[positive] * _standard_normal_cdf(z)
            + standard_deviation[positive] * _standard_normal_pdf(z),
            0.0,
        )
    return result


def probability_of_improvement(
    points: ArrayLike,
    model: SurrogateModel,
    current_best: float,
    exploration: float = 0.0,
) -> FloatArray:
    """Return minimization probability of improvement (PI) for each query design.

    The function requests latent Gaussian-process uncertainty and subtracts exploration from the
    improvement target. For positive deviation, it uses the Gaussian probability of beating that
    target. For exactly zero deviation, it returns one for strictly positive improvement and zero
    for no improvement. For finite valid inputs, results lie in [0, 1]. The outer optimizer
    validates its exploration policy; this helper only converts its scalar inputs.

    The probability integrates predicted values below the improvement target.
    With zero uncertainty, the prediction either beats that target or does not. The Gaussian
    formula is exact for every positive deviation. A tiny deviation gives ``z = +/-inf`` and
    ``Phi(z)`` in {0, 1}, the deterministic limit. Zero improvement gives one half.

    Parameters
    ----------
    points : array_like
        Design points with one sample per row to evaluate.
    model : SurrogateModel
        Fitted surrogate model used to predict responses.
    current_best : float
        Best observed scalar objective value, the improvement reference. With a finite value
        and finite ``exploration``, scores lie in ``[0, 1]``; an overflowed improvement maps to
        zero or one. A NaN input can propagate to NaN scores.
    exploration : float
        Real scalar improvement-target offset, default zero; the outer optimizer requires it
        nonnegative.

    Returns
    -------
    FloatArray
        Improvement probability for each query row, shape ``(n_points,)``,
        with values in ``[0, 1]``.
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
    """Return one finite scalar objective per design row.

    The function evaluates problem.objective, flattens its real result, and requires the supplied
    row count. This Bayesian model uses scalar responses rather than automatic multiobjective
    aggregation.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose objective callback is evaluated.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).

    Returns
    -------
    FloatArray
        Finite objective values, shape (n_samples,).

    Raises
    ------
    ValueError
        The output does not hold one finite value per row.
    """
    values = as_float_array(problem.objective(points), name="objective").reshape(-1)
    if values.size != points.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("Bayesian objective must return one finite scalar per point.")
    return values


def _constraint_values(problem: OptimizationProblem, points: FloatArray) -> ConstraintValues:
    """Return evaluated residual rows or empty constraint families for the sample count.

    The function evaluates the linear rows and the nonlinear callbacks of the problem. Without
    constraint sources, it returns empty families with ``points.shape[0]`` rows.
    Each residual column keeps the feasibility tolerance of its source.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose constraint sources are evaluated.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).

    Returns
    -------
    ConstraintValues
        Inequality and equality residuals with n_samples rows and per-column tolerances.
    """
    return problem.evaluate_constraints(points)


def _best_index(
    objectives: FloatArray, constraints: ConstraintValues, tolerance: float | None
) -> tuple[int, bool]:
    """Return the lowest objective index and whether any feasible observation exists.

    If at least one row is feasible, the function compares only feasible rows.
    Otherwise, it compares all objective values without ranking constraint violation.
    This fallback identifies a candidate while retaining the absence of feasible
    evidence. Ties select the first row.

    Parameters
    ----------
    objectives : FloatArray
        Finite objective values, shape (n_observations,).
    constraints : ConstraintValues
        Residuals of the same observations, with n_observations rows.
    tolerance : float | None
        Nonnegative feasibility tolerance for every column, or None to use the tolerance of
        each constraint source.

    Returns
    -------
    index : int
        Row of the lowest objective among the feasible rows, or among all rows when none is
        feasible.
    any_feasible : bool
        True when at least one row is feasible. False marks the index as an infeasible
        fallback.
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
    """Return one fitted model per requested constraint column.

    Surrogate constraints fit the inequality and the equality columns; modeled feasibility fits
    the inequality columns only. Each fit uses the shared training policy of the objective
    model, including the ``max_training_samples`` window and the warm start, and counts as one
    model fit. The predicted means or probabilities guide the acquisition but do not guarantee
    actual feasibility.

    Parameters
    ----------
    constraints : ConstraintValues
        Observed residuals, one row per row of ``points``.
    points : FloatArray
        Observed design rows, shape (n_observations, n_variables).
    train : Callable
        Counting fit of one response column: ``train(points, values, response)``.
    fit_inequalities, fit_equalities : bool, keyword-only
        Whether to fit the inequality and the equality columns.

    Returns
    -------
    tuple[tuple[SurrogateModel, ...], tuple[SurrogateModel, ...]]
        One model per fitted inequality column and one per fitted equality column; an empty
        tuple for a group that is not fitted.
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

    This function is the built-in model fit of :func:`bayesian_optimization`, for the objective
    and for each constraint column. It passes these fields of ``options`` to
    :meth:`GaussianProcess.fit`: the start values ``kernel_length_scale``, ``signal_variance``,
    ``noise``, and ``rational_quadratic_alpha``; the switch ``fit_hyperparameters``; the
    ``noise_standard_deviation_lower_bound``; the iteration limit
    ``hyperparameter_max_iterations``; the ``likelihood_gradient``; and the ``kernel`` and
    ``basis`` family. It reads no other field. In particular, the caller chooses the training
    rows: the solver passes its training window (``max_training_samples``).

    With ``previous`` (a warm start), the fitted ``length_scale``, ``signal_variance``, and
    ``noise`` of ``previous`` replace the configured start values. When ``options.kernel`` and
    ``previous.kernel`` are both ``'rational_quadratic'``, the fitted shape of ``previous`` also
    replaces the configured shape start. With ``fit_hyperparameters=False`` the start values are
    the fixed settings, so the settings of ``previous`` are then used without a fit.

    A model trainer that returns ``fit_bayesian_model(points, values, options,
    previous=context.previous)`` reproduces the built-in fit of the solver exactly, with and
    without ``warm_start_hyperparameters``. A trainer can also post-process the returned model
    and keep the warm start of the built-in fit.

    Parameters
    ----------
    points : array_like
        Finite training designs, shape ``(n_samples, n_variables)``, one design per row.
    values : array_like
        One finite scalar response per design, flattened to ``(n_samples,)``.
    options : BayesianOptions
        Record that supplies the fit settings listed above.
    previous : SurrogateModel | None, default=None, keyword-only
        Previous fit of the same response, a :class:`GaussianProcess`, or None for the
        configured start values. The annotation accepts any model, so a trainer can pass
        ``context.previous`` unchanged. A model of another type raises ``TypeError``.

    Returns
    -------
    GaussianProcess
        Model of the family of ``options``, fitted to ``points`` and ``values``.

    Raises
    ------
    TypeError
        ``options`` is not a :class:`BayesianOptions` record, or ``previous`` is neither None
        nor a :class:`GaussianProcess`.
    ValueError
        The training data or a start value is invalid (see :meth:`GaussianProcess.fit`).
    numpy.linalg.LinAlgError
        The starting covariance is not positive definite.

    Notes
    -----
    Theory of the warm start. The fitted values of ``previous`` belong to the standardized
    coordinates of its own training rows. This fit standardizes with the current rows, so the
    start lies near, not at, the previous optimum. The likelihood search then usually needs
    fewer evaluations. It can also stay in the basin of the previous optimum, so the fitted
    model can differ from a fit with the configured starts. Tradeoff: in a run, the selected
    designs and the work counts can change too.

    Cross-implementation interface: DesignOptRs keeps the name, the rule, and the error text
    ``previous must be a GaussianProcess or None``:
    ``fit_bayesian_model(points, values, options, previous: Option<&dyn SurrogateModel>)
    -> Result<GaussianProcess>``.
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
    """Fit a built-in or caller-supplied model to the newest observations.

    The function keeps the newest ``options.max_training_samples`` rows (all rows when None), the
    training window. If model_trainer is supplied, it passes copies of these rows with
    BayesianOptions and the fit context; otherwise it calls :func:`fit_bayesian_model` with
    the previous model of the context. It requires a callable ``predict``, the structural
    :class:`SurrogateModel` contract, so acquisition can use the prediction interface. The
    window bounds the cubic fitting cost; incumbent selection and repeat exclusion still use
    all rows.

    Parameters
    ----------
    points : FloatArray
        Finite design rows of all observations, shape (n, n_variables).
    values : FloatArray
        Finite training values of all observations, shape (n,).
    options : BayesianOptions
        Settings passed to the built-in fit or to ``model_trainer``.
    model_trainer : ModelTrainer | None
        Caller-supplied fitting callback, or None.
    context : BayesianFitContext
        Response of the fit and the previous model of that response (None without a warm
        start). The built-in fit starts at the previous model; a trainer receives the context.

    Returns
    -------
    model : SurrogateModel
        Fitted model.
    training_sample_count : int
        Number of newest observations used by the fit.

    Raises
    ------
    TypeError
        ``model_trainer`` returns an object without a callable ``predict``.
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
    """Return the requested finite bounded initial or trial design rows.

    For count=0, the function returns a zero-row matrix without invoking a sampler.
    Otherwise, it uses bounded uniform sampling or the supplied callback with bounds,
    count, generator, and phase.
    It validates exact shape and in-box coordinates before any model callback evaluates
    those designs.

    Parameters
    ----------
    bounds : Bounds
        Finite design bounds.
    count : int
        Nonnegative number of rows to return.
    generator : Generator
        Random generator of the default uniform draws, also passed to a custom sampler.
    phase : str
        Sampling phase passed to a custom sampler: ``"initial"`` or ``"trial"``.
    sampling_function : BayesianSampler | None
        Custom sampler, or None for uniform sampling inside the bounds.

    Returns
    -------
    FloatArray
        Finite design rows inside the bounds, shape (count, n_variables).

    Raises
    ------
    ValueError
        The sampler returns another shape, a non-finite value, or a row outside the bounds.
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
    """Adapt one design's residuals of one group to SciPy dictionary-constraint signs.

    The function returns equality residuals unchanged and negates inequalities.
    DesignOptPy uses c<=0, while SciPy expects nonnegative inequality values.
    It evaluates only the requested group with
    :meth:`~designoptpy.point.problem.OptimizationProblem.evaluate_constraint_group`: the
    linear rows of the group and the nonlinear callbacks of the group. A separate callback of
    the other group does not run; a combined callback runs once per group request.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    problem : OptimizationProblem
        Problem whose constraint sources are evaluated.
    group : {"inequality", "equality"}
        ``"equality"`` returns equality residuals; ``"inequality"`` returns negated inequality
        residuals.

    Returns
    -------
    FloatArray
        Residual vector in the SciPy sign convention: zero for satisfied equalities and
        nonnegative for satisfied inequalities. Source tolerances do not apply here.
    """

    values = problem.evaluate_constraint_group(point, group).reshape(-1)
    return values if group == "equality" else -values


def _surrogate_constraint_mean(point: FloatArray, *, model: SurrogateModel) -> float:
    """Return the predicted mean of one surrogate constraint model at one design.

    The function uses the mean-only path of a :class:`GaussianProcess`, which gives the same
    value as ``predict`` without the variance solve. Any other model answers through its
    ``predict`` method, as the :class:`SurrogateModel` contract states.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    model : SurrogateModel
        Fitted model of one constraint residual column.

    Returns
    -------
    float
        Predicted residual mean in residual units.
    """
    if type(model) is GaussianProcess:
        return model._predict_mean(point)
    return float(model.predict(point).mean[0])


def _slsqp_output(result: OptimizeResult, start: FloatArray) -> AcquisitionOptimizerOutput:
    """Return the evidence of one built-in SLSQP acquisition search.

    Behavior. The function keeps the SLSQP design ``result.x``, the final negative acquisition
    ``result.fun`` when it is finite, the convergence flag ``result.success``, the termination
    text ``result.message``, the iteration count ``result.nit``, and the call count
    ``result.nfev``. If SciPy returns no design, the design is ``start`` and the value is None,
    because ``result.fun`` then does not describe the returned design; the other reported fields
    stay. A count or value that the result does not hold is None. For example, SciPy reports no
    iteration count when the bounds fix every variable, because it then runs no iteration.

    Theory. ``result.nfev`` counts every call of the minimized function, also the calls of the
    forward-difference gradient. With an exact gradient (``jac=True``) each call returns the
    value and the gradient, so it counts once. SLSQP is sequential least squares programming.
    A missing field stays unavailable instead of becoming zero work.

    Parameters
    ----------
    result : scipy.optimize.OptimizeResult
        Result of ``scipy.optimize.minimize(method="SLSQP")``.
    start : FloatArray
        Trial start of the search, shape (n_variables,).

    Returns
    -------
    AcquisitionOptimizerOutput
        Output with every evidence field that SLSQP reports.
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

    Behavior. An :class:`AcquisitionOptimizerOutput` is used as returned. Every other value is a
    design vector: the function converts it with the real-array rule of the solver, so a list or
    tuple of numbers stays valid, and wraps it in an output without evidence. A value that the
    conversion rejects, for example a ``dict`` or a nonnumeric string, raises ``TypeError``. The
    design must then be one finite vector with the shape of ``start``. A value that converts but
    has another shape, for example a numeric string or None (a zero-dimensional array), raises
    the shape error.

    Theory. The shape check runs before the wrapping, so a wrong design keeps the solver's
    message instead of the record's own message. A design-only optimizer reports no evidence, and
    the record keeps that evidence unavailable (None) instead of reporting nonconvergence or zero
    work.

    Parameters
    ----------
    returned : object
        Value returned by the custom acquisition optimizer: a design vector, an
        :class:`AcquisitionOptimizerOutput`, or an invalid value to reject.
    start : FloatArray
        Trial start of the search, shape (n_variables,).

    Returns
    -------
    AcquisitionOptimizerOutput
        The returned record, or a design-only record of the returned vector.

    Raises
    ------
    TypeError
        The value is not a record and cannot be converted to a real array.
    ValueError
        The design is not one finite vector of shape ``start.shape``.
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
    acquisition search, so the iteration keeps no record and the run ends with
    MAX_ACQUISITION_ROWS.
    """


def _check_modeled_feasibility_sources(problem: OptimizationProblem) -> None:
    """Require inequality constraint sources only, before any callback runs.

    The residual groups of a problem are known before evaluation for linear rows and for the
    separate ``inequality`` and ``equality`` callbacks. A ``combined`` callback returns both
    groups, so its column counts are checked after the initial evaluation
    (:func:`_check_modeled_feasibility_columns`).

    Parameters
    ----------
    problem : OptimizationProblem
        Problem of the run.

    Returns
    -------
    None
        No return value.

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
    """Require evaluated inequality columns and no equality column, before any model fit.

    Parameters
    ----------
    constraints : ConstraintValues
        Evaluated residuals of the initial observations.

    Returns
    -------
    None
        No return value.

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
    """Return the acceptance tolerance of each inequality column.

    The rule is that of :meth:`ConstraintValues.feasible`: an explicit ``override`` applies to
    every column; otherwise each column keeps its source tolerance, and a column without one
    uses ``DEFAULT_CONSTRAINT_TOLERANCE`` (``1e-6``).

    Parameters
    ----------
    constraints : ConstraintValues
        Observed residuals with their source tolerances.
    override : float | None
        ``BayesianOptions.constraint_tolerance``.

    Returns
    -------
    FloatArray
        One finite nonnegative tolerance per inequality column.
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

    The function first requests one acquisition row, so a denied request evaluates nothing.
    Without a feasibility model, the score is the acquisition. With one, it is the acquisition
    times the probability of feasibility when a feasible observation exists, and the
    probability alone otherwise. The probability at the same design belongs to the same row.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    acquisition : AcquisitionFunction
        Acquisition callback; larger values are better.
    model : SurrogateModel
        Objective model fitted before this acquisition.
    current_best : float
        Objective of the incumbent: the lowest feasible observed objective, or the lowest
        observed objective when no observation is feasible.
    exploration : float
        Exploration offset of this iteration.
    feasibility_model : FeasibilityModel | None
        Inequality models of this iteration, or None without modeled feasibility.
    feasible_exists : bool
        Whether a feasible observation exists.
    request_rows : Callable[[int], None]
        Grants rows or raises when the acquisition-row budget denies them.

    Returns
    -------
    score : float
        Search score of the design; larger is better.
    feasibility : float
        Probability of feasibility of the design, or NaN without a feasibility model.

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
    """Return the negative search score of one design for the minimizing optimizer.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    search_score : Callable[[FloatArray], tuple[float, float]]
        :func:`_search_score` with the settings of the iteration.

    Returns
    -------
    float
        Negative search score; the sign change converts maximization to minimization.
    """
    return -search_score(point)[0]


def _counted_value_and_gradient(
    point: FloatArray,
    *,
    function: Callable[[FloatArray], tuple[float, FloatArray]],
    request_rows: Callable[[int], None],
) -> tuple[float, FloatArray]:
    """Request one acquisition row, then return the analytic value and gradient of the score.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    function : Callable[[FloatArray], tuple[float, FloatArray]]
        Negative built-in acquisition with its exact gradient.
    request_rows : Callable[[int], None]
        Grants rows or raises when the acquisition-row budget denies them.

    Returns
    -------
    tuple[float, FloatArray]
        Value and gradient of ``function`` at ``point``.
    """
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

    Behavior. The function evaluates :func:`expected_improvement` or
    :func:`probability_of_improvement` at one design with the latent prediction of a
    :class:`GaussianProcess`, and returns the negated value and gradient for SLSQP
    minimization (``jac=True``). The value equals the negated search score of
    :func:`_search_score` without modeled feasibility. The zero-deviation branches keep the
    deterministic
    limits of the two acquisitions.

    Theory. With the improvement ``I = current_best - mean - exploration``, the deviation
    ``s``, and ``z = I / s``, expected improvement ``EI = I * Phi(z) + s * phi(z)`` has the
    partial derivatives ``dEI/dI = Phi(z)`` and ``dEI/ds = phi(z)``, so
    ``dEI/dx = -Phi(z) * dmean/dx + phi(z) * ds/dx``. Probability of improvement
    ``PI = Phi(z)`` has ``dPI/dx = phi(z) * (dI/dx - z * ds/dx) / s``. For ``s = 0``, EI is
    ``max(I, 0)`` with the gradient ``-dmean/dx`` where ``I > 0``, and PI is a step with the
    gradient zero. A density ``phi(z)`` of zero (``|z|`` above about 38.6) removes the
    deviation term, also when ``ds/dx`` is very large. The EI value is clamped at zero, as in
    :func:`expected_improvement`; the clamp changes only a far-tail value below the rounding
    error of its two terms. Where it acts, the value is zero near the design, so the gradient
    is zero; elsewhere the gradient of the formula stays in use.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    acquisition : AcquisitionFunction
        :func:`expected_improvement` or :func:`probability_of_improvement`.
    model : GaussianProcess
        Model fitted before this acquisition.
    current_best : float
        Objective of the incumbent, the improvement reference.
    exploration : float
        Exploration offset of this iteration.

    Returns
    -------
    value : float
        Negative acquisition value.
    gradient : FloatArray
        Gradient of the negative acquisition, shape (n_variables,).
    """
    mean, deviation, mean_gradient, deviation_gradient = model._latent_prediction_and_gradient(
        point
    )
    improvement = current_best - mean - exploration
    improvement_gradient = -mean_gradient
    no_gradient = np.zeros_like(mean_gradient)
    if deviation > 0.0:
        with np.errstate(over="ignore", divide="ignore"):
            z = np.asarray(improvement / deviation, dtype=np.float64)
        cdf = float(_standard_normal_cdf(z))
        pdf = float(_standard_normal_pdf(z))
        if acquisition is expected_improvement:
            # The clamp of expected_improvement keeps this value equal to its score. Where the
            # rounded sum is negative, the clamped value is zero near this design, so its
            # gradient is zero. A NaN sum fails the comparison and stays NaN.
            raw = improvement * cdf + deviation * pdf
            if raw < 0.0:
                value = 0.0
                gradient = no_gradient
            else:
                value = raw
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
        value = max(improvement, 0.0)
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
    """Return the budget-stop result of a run whose initial observation batch was denied.

    No observation exists, so no incumbent, model, or feasibility evidence exists either. The
    function returns the first planned design with a NaN objective (the unavailable value), empty
    observation arrays, ``selected_observation_index=None``, and status MAX_EVALUATIONS. The NaN
    objective marks the objective as unavailable. The accounting boundary then reports
    ``feasible=None``.

    Parameters
    ----------
    problem : OptimizationProblem
        Solved problem.
    planned_points : FloatArray
        Planned initial designs that were not evaluated, shape (n_initial, n_variables).
    error : EvaluationBudgetExceededError
        Budget denial of the initial batch, including the type of the denied callback.
    options : BayesianOptions
        Options of the run, for the recorded threshold and tolerance.
    initial_rng_state : Mapping[str, Any]
        Bit-generator state before the first random draw.

    Returns
    -------
    BayesianOptimizationResult
        Result with ``success`` False and no observation.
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
