# Changelog

## Unreleased

- Behavior change: integer controls use the core rule `designopt.core.validation.validate_integer`. The options
  records keep their error types: `TypeError` for a wrong type and `ValueError` for a value below the minimum. The
  messages now state the requirement and the received value. The private `designopt.point.options._validate_integer`
  is removed.
- Behavior change: `ObjectiveLogger` and `ConstraintLogger` raise `TypeError` instead of `ValueError` for a
  `history_limit` that is a Boolean or is neither an integer nor `None`. A negative limit still raises
  `ValueError`. They now accept a NumPy integer limit and store it as a built-in `int`.
- Behavior change: `extract_affine_coefficients`, `extract_quadratic_coefficients`, and
  `extract_program_coefficients` raise `TypeError` instead of `ValueError` for an `n_dimension` of the wrong type.
  `CoefficientProbeOptions` does the same for `batch_size`. NumPy integers are now accepted; `batch_size` is
  stored as a built-in `int`. Fix: an invalid `batch_size` now names `batch_size` in the error; before, the
  message named `n_dimension`.
- Typing: array inputs that were annotated `object` are annotated `numpy.typing.ArrayLike` in
  `solve_quadratic_program`, `simplex`, `mma_subproblem`, `absolute_move_limits`, `relative_move_limits`,
  `nondominated_mask`, `normalized_fitness`, `inverse_fitness`, `expected_improvement`,
  `probability_of_improvement`, `GaussianProcess.fit`, `GaussianProcess.predict`,
  `LeastSquaresProblem.evaluate_residuals`, `OptimizationResult.merit_function`, and `FunctionEvaluation.values`.
  The `simplex` documentation now states that `None` or an empty array is a valid `lower` or `upper` bound, as the
  code already accepted. The first argument of an `AcquisitionFunction` callback is typed `FloatArray`, the array
  that the Bayesian optimizer passes. Calls are unchanged.
- Interface change (no alias): the package root `designopt.point` imports every listed name when it is imported.
  This is an eager import. The lazy-loading hooks (the module-level `__getattr__` and `__dir__` and the
  `_EXPORT_MODULES` map) are removed. One literal `__all__` lists the root names; strict type checking reads it.
  The plot functions and plot option records (`plot_results`, `plot_population_progress`, `PlotOptions`,
  `AnimationOptions`, `AnimationController`, `PlotResult`, `ProgressStyleOptions`, `SliderOptions`, and the other
  `plot_*` functions and `animate_population`) are no longer root names. Import them from `designopt.point.plotting`.
  Importing the root does not import Matplotlib.
- Interface change (no alias): public types no longer live in underscore modules. `EvaluationBudgetExceededError` is
  defined in `designopt.point.results`. `methods/_constrained.py` is renamed `methods/constrained.py`
  (`StationarityOptions`), and `methods/_population.py` is renamed `methods/population.py` (`PopulationState`,
  `population_objective_range`, `best_objective_change`). The root still lists these names.
  `designopt.point.problem` no longer re-exports `FloatArray`, `BoolArray`, and `IntArray`; import them from
  `designopt.core.arrays`, their only import path.
- Import time (fresh processes, median of 9 paired runs on the development machine, where
  `import numpy, scipy.optimize` takes 0.84 s). The comparison root is a lazy (PEP 562) root rebuilt over the current
  modules, so only the root design differs; it is not the exact earlier root. `import designopt.point` takes 1.04 s,
  against 0.005 s for the lazy root, because it now imports every bundled solver. The typical import
  `from designopt.point import OptimizationProblem, solve` takes 1.01 s, against 1.03 s. Requesting every root name
  takes 1.03 s, against 1.54 s, because the root no longer loads Matplotlib. Medians of cases that do the same work
  differ by up to about 0.07 s between runs.
- Interface change: the random-generator field of every options record is named `rng`, the name of all DesignOpt
  packages. It replaces `generator` in `PopulationOptions` (differential evolution, genetic algorithm, particle
  swarm), `CovarianceMatrixAdaptationOptions`, `BayesianOptions`, `ParetoSearchOptions`, `PatternSearchOptions`,
  `SamplingOptions`, `ScipyDifferentialEvolutionOptions`, and `FeasibleStartOptions`; there is no alias. The genetic
  operators `roulette_wheel_selection`, `heuristic_crossover`, `arithmetic_crossover`,
  `variable_exchange_crossover`, `uniform_mutation`, and `boundary_mutation` name their Generator parameter `rng`.
  New option: `rng` accepts a nonnegative integer seed or `None` as well as a `Generator`; the solver converts it with
  `numpy.random.default_rng`. An integer seed creates a new generator at each solve, so repeated solves with one
  options record give the same result. A supplied Generator gives the same draws as before. Booleans and negative
  seeds raise.
- New diagnostic: every stochastic result records `initial_rng_state`, the bit-generator state of its generator
  before the first draw, in `OptimizationResult` and `MultiobjectiveOptimizationResult`. Restoring that state into a
  new generator replays the run, also a run with `rng=None`. The replay is exact only when every draw comes from the
  bit state; SciPy quasi-Monte Carlo samplers (Latin hypercube, and the `"sobol"` and `"halton"` initial populations
  of SciPy differential evolution) spawn child generators from the seed sequence, so their replay needs a full
  copy of the generator, made with `designopt.core.sampling.copy_generator`, or an integer seed. Deterministic
  methods record `None`; pattern search records a state only with `randomize_poll=True`, and sampling optimization
  only for generated points.
- Behavior change: a `solve` workflow (feasible-start recovery, best-feasible selection, logging, or refinement)
  converts the `rng` of the solver options into one Generator before the run and passes it to the recovery. The
  recovery and the solver therefore advance one generator in sequence, as `FeasibleStartOptions` documents, also for
  an integer seed. Results with a supplied Generator do not change.
- Fix and interface change: `solve(..., log_evaluations=True)` keeps the constraint callback layout, so the counts
  report the rows that the user callbacks received. `ConstraintLogger` now replaces each user callback with a
  recorder in the new attribute `ConstraintLogger.logged_constraints`: a `combined` callback stays combined, and
  separate `inequality` and `equality` callbacks stay separate. Before, the logger acted as one combined callback
  that ran every nonlinear callback. With separate callbacks, a single scalar solve without `refinement`,
  `feasible_start`, and `return_best_feasible` then counted logger rows instead of user-callback rows (SciPy SLSQP:
  34 counted rows for 68 user rows; SQP: 45 for 90), and the `constraints` evaluation budget applied to logger
  rows. A solver that requests one group at a time, such as the SciPy adapters, also ran both callbacks for each
  request, so logging added user rows (SLSQP with `return_best_feasible=True`: 80 user rows with logging against 48
  without) and a budget could stop a logged run earlier. Now each user callback runs as often with logging as without it,
  and the counts equal the user-callback rows (SLSQP 36, SQP 90, with and without logging). Designs do not change
  for deterministic callbacks. `ConstraintLog` records one entry per user-callback call: `values` holds
  `(inequality, equality)` residual pairs, with `None` for a group that the call did not evaluate, instead of
  `ConstraintValues` records. The new properties `inequality_samples` and `equality_samples` give the design rows
  aligned with `inequality` and `equality`; a group that no retained call returned stacks to a `(0, 0)` matrix
  (before, an absent separate group gave one zero-column row per call). With separate callbacks, `samples` lists a design once for each
  callback call, and `number_of_evaluations` counts the rows of each user callback, as `counts.constraints` does.
  Calling a `ConstraintLogger` directly still evaluates both groups and returns `(inequality, equality)`; with
  separate callbacks it now records two entries, one for each callback.
- Fix: the results that a `solve` workflow retains (`search_result`, `refinement_result`, and each recovery
  `feasibility_result`) kept the counted callbacks of the run. Their `merit_function` charged the finished run and
  raised `EvaluationBudgetExceededError` after the run used its whole evaluation budget, and the workflow result
  could not be saved with `pickle`. The recovery objective was also a local function. When a workflow returns,
  `solve` now gives these retained results the caller's callbacks; a recovery result gets the violation of the
  caller's constraints as its objective, now a module-level callable record. The rebuild is recursive, so it also
  reaches the phases of a nested workflow result that a custom `SolverSpec` solver returns. Thus their merit adds no row to the
  finished run, and a workflow result with module-level callbacks pickles. The counted evaluation during the run,
  the designs, the statuses, and the counts do not change. The `inner_result` records of the augmented Lagrangian
  and penalty methods still keep the counted callbacks of their run.
- Interface change: `OptimizationProblem` keeps its two constraint sources as supplied. `constraints` holds only the
  nonlinear callbacks and `linear_constraints` only the coefficient rows; before, construction silently replaced
  `constraints` with a hidden composite that also evaluated the linear rows. New members evaluate both sources:
  `problem.evaluate_constraints(points)` returns the linear residual columns first, then the nonlinear columns, each
  with its source tolerance; `problem.evaluate_constraint_group(points, group)` returns one group and runs only the
  callbacks of that group; `problem.has_constraints` tells whether either source exists; and
  `problem.constraint_tolerance` is the smallest source tolerance (the value that the composite used to report).
  Replace `problem.constraints.evaluate(points)` with `problem.evaluate_constraints(points)` wherever linear rows must
  count. For a problem with only linear constraints, `problem.constraints` is now `None`. A copy made with
  `dataclasses.replace` keeps both sources without special handling. Solver results do not change. `nelder_mead` and
  `covariance_matrix_adaptation` still reject every constraint source; their message now says "does not support
  constraints". The constrained local methods report "this optimizer requires constraints." for a problem without a
  source.
- Interface change: `BayesianOptimizationResult` moved from `designopt.point.methods.bayesian_optimization` to
  `designopt.point.results`; `from designopt.point import BayesianOptimizationResult` still works. The accounting
  boundary checks every result against this type, so a solve with any other method no longer imports the Bayesian
  module and `scipy.stats` (audit probe: a first steepest-descent solve took 1.56 s with that import and 0.99 s
  without it). Expected and probability of improvement now use `scipy.special.ndtr` for the standard normal
  distribution function and the closed-form density `exp(-z**2 / 2) / sqrt(2 * pi)`, in two documented helpers. The
  values equal those of `scipy.stats.norm`, which uses the same formulas.
- Interface change: `bayesian_optimization` no longer has `use_probability_of_improvement`. Pass
  `acquisition_function=probability_of_improvement`, as for any other acquisition.
- Interface change: one gradient-callback contract for every local point method. `gradient_function(scalar, point)`
  now also applies to steepest descent, conjugate gradient, quasi-Newton, modified Newton, trust region, and L-BFGS;
  before, these methods passed a third argument `relative_step`. A callback that needs a finite-difference step
  captures it from its own scope. The constrained local methods (SLP, SQP, MMA, penalty) type their
  `line_search_function` with the shared `LineSearch` contract and check their single start with the shared rule, so
  their error messages for an integer, unbounded, or multi-row start now say "local optimization".
- Interface change: the module `designopt.point.workflow_contracts` is removed. `MappedOptimizationResult` and
  `ResponseRecord` live in `designopt.point.workflow_mapping`, and the solver type aliases in
  `designopt.point.workflow_dispatch`. `from designopt.point import MappedOptimizationResult` still works.
- Interface change: `SamplingOptions` no longer has `sampling_function` and `sampling_options`. Pass them as keyword
  arguments of `sampling_optimization`, as for the genetic algorithm and differential evolution. Before, the two routes
  could disagree, and the keyword argument silently won.
- Interface change: `TrustRegionIteration.trial_step` is removed; it always equaled `search_direction`.
- Interface change: the result fields `objective_log`, `constraint_log`, `feasibility_options`, and `backend_result`
  carry their real types (`ObjectiveLog`, `ConstraintLog`, `FeasibleStartOptions`, and SciPy `OptimizeResult`,
  each or `None`) instead of `object`. The callback protocols `ObjectiveFunction`, `ConstraintFunction`, and
  `CombinedConstraintFunction` are no longer `runtime_checkable`; they document the call contract for type checkers.
- New: every callback-accounted point result reports `elapsed_seconds`, the wall-clock time of the whole solver call
  measured with `time.perf_counter`, including the final feasibility check. A nested solver result keeps its own time.
  Gauss-Newton and Levenberg-Marquardt measure their own loop. `None` means that the route did not measure the time,
  for example the coefficient-based linear and quadratic program solvers.
- New: `GradientIteration.descent_fallback` records when steepest descent, conjugate gradient, quasi-Newton, or modified
  Newton replaced a projected method direction that was not a descent direction by the projected negative gradient.
  Before, only the modified-Newton Hessian check and linear-solve fallback were recorded (`used_gradient_fallback`).
- New: `history_limit` on `TrustRegionOptions`, `LimitedMemoryBFGSOptions`, `NelderMeadOptions`,
  `CovarianceMatrixAdaptationOptions`, `AugmentedLagrangianOptions`, and `LeastSquaresOptions` (Gauss-Newton and
  Levenberg-Marquardt), with the rule of the other solver options: `None` or a positive cap. Every options class with
  `history_stride` now has it.
- Behavior change: `ObjectiveLogger`, `ConstraintLogger`, and `solve(..., log_history_limit=...)` accept a zero
  cap, which retains no call while the row counters continue. This is the history rule of the SciPy adapters: `None`
  or a nonnegative integer.
- Behavior change: the local methods reuse the objective value that they already hold. Steepest descent, conjugate
  gradient, quasi-Newton, modified Newton, trust region, L-BFGS, SLP, SQP, and MMA pass the current value to the
  finite-difference gradient, and the four line-search methods pass it to the golden-section search. Each saves one
  objective row per gradient and one per line search (about two rows per iteration). For a deterministic objective the
  iterates do not change; `counts.objective` decreases. For a noisy objective the stencil and the line search use the
  earlier observation at the current design instead of a fresh one. `finite_difference_gradient` has the new
  parameter `value_at_point`, and `golden_section_search` the new parameter `starting_value`.
- Behavior change: `trust_region` keeps the Hessian after a rejected trial, because the design and its gradient do not
  change; it computes a new Hessian only after an accepted step. `counts.hessian` decreases (for example 2 instead of 3
  Hessians for three trials with one rejection), and `counts.subproblems` now counts the conjugate-gradient solves, one
  per trial. Iterates do not change for a deterministic Hessian.
- Behavior change: SQP with BFGS updates and the Lagrangian formulation stores the objective gradient and the
  constraint Jacobians of the previous design and combines them with the current multipliers. Before, it
  differentiated the previous design again in every iteration. `counts.gradient` and the constraint rows decrease;
  iterates do not change for deterministic callbacks.
- Fix: `_normalize_real_fields`, which checks the scalar float fields of the option records, accepts `float` and
  `float | None` both as text and as type objects, and raises `TypeError` for another spelling such as
  `Optional[float]`. Before, an unrecognized spelling skipped the real-value check silently.
- Cleanup without a change of results: the linear and quadratic program models and the simplex use the coefficient
  validators of `LinearConstraints`, so their messages name the field (for example "inequality_matrix must have one
  column per design variable."). The point modules import `as_float_array` from `designopt.core.arrays` directly.
  `DEFAULT_CONSTRAINT_TOLERANCE` (`1e-6`) in `designopt.point.problem` names the default residual tolerance.
  Feasible-start recovery and `nonlinear_constraint_violation` share one violation measure, and one function merges
  the objective and constraint logs of a refinement workflow. The refinement workflow no longer sums the row counts
  that its accounting boundary replaces; `EvaluationCounts` documents that the boundary owns the row and batch
  counts. Dead status-message branches and unused genetic-algorithm and pattern-search state are removed.
- Documentation: Gauss-Newton and Levenberg-Marquardt state that they have no design bounds and no
  `evaluation_budget`. `ParticleSwarmOptions.randomize_coefficients` states that the signed draws can repel a particle
  from its remembered design, unlike the textbook draws on `[0, c]`.
- Interface change: the SciPy adapters take one typed options record, like every other point solver.
  `scipy_minimize(problem, options=ScipyMinimizeOptions(...))` replaces the keyword parameters `method`, `options`
  (the SciPy mapping), `gradient`, `hessian`, `history_limit`, and `retain_backend_result`; the SciPy mapping is now
  `ScipyMinimizeOptions.scipy_options`. `scipy_differential_evolution(problem,
  options=ScipyDifferentialEvolutionOptions(...))` replaces `seed`, `options`, `history_limit`, and
  `retain_backend_result`; the random-generator field is `rng` and takes a NumPy `Generator`, an integer seed, or
  `None` (see the `rng` entry above). `solve(problem, "scipy-minimize", ...)` and
  `solve(problem, "scipy-differential-evolution", ...)` require these records and reject a mapping with `TypeError`.
  Before, `solve` could not select the SciPy method (`{"method": "Powell"}` gave the SciPy warning "Unknown solver
  options: method" and SLSQP ran) and could not seed differential evolution (`{"seed": 1}` raised `TypeError`).
  The differential-evolution generator now also seeds integer feasible-start recovery in `solve`, as the population
  solver generators do. The records reject the keys that the adapters set themselves (`method` for minimize;
  `x0`, `seed`, `rng`, `callback`, `constraints`, `integrality`, `bounds`, `func`, `args` for differential evolution),
  and the differential-evolution record rejects `vectorized=True` and `workers != 1` at construction.
  A `SolverSpec` without `options_type` now passes the options value unchanged instead of copying a required mapping.
- Interface change: `solve` no longer has `call_style`, `solver_arguments`, and `solver_keyword_arguments`, and
  `SolverCallStyle` is removed. A custom solver is called as `solver(problem)`, or `solver(problem, options=options)`
  when `options` is not `None`. Adapt another parameter list with a closure or `functools.partial`. The solver always
  receives the counted problem, so `counts` report the user rows that it caused. Before, the `"custom"`,
  `"unconstrained"`, and `"constrained"` styles passed unwrapped callbacks, and `counts.objective` could report 0 for
  real model rows.
- Interface change: `OptimizationResult.merit_function` is a method, `merit_function(points)`, instead of a stored
  function field. It builds an `ObjectiveEvaluator` from `problem` and `evaluation_options` and returns one merit
  value per design row. `evaluation_options` is typed `EvaluationOptions | None`; the method raises `ValueError` when
  it is `None`. To change the merit of a result, replace `evaluation_options` (or the problem objective).
  The merit no longer adds a local function to a result, so a solver result whose callbacks are module-level
  functions can be saved with `pickle`. With the retained-results fix below, this also holds for a workflow result
  that retains a phase result (`search_result`, `refinement_result`) or a recovery `feasibility_result`.
  Plots use the method when `evaluation_options` is set and the problem objective otherwise, as before.
- Fix: a refinement workflow (`solve(..., refinement=...)`) saved the default evaluation policy on its
  `SequentialOptimizationResult`, so its merit disagreed with its `objective_value` under a nondefault scalarizer
  (for example `merit(point) = 0.52` against `objective_value = 1.96`). The result now carries the
  `evaluation_options` of the refinement phase.
- Fix: `return_best_feasible=True` kept a final design outside the problem domain when no feasible candidate had a
  lower objective. The early return checked only the residuals. For example, a sampling sweep of `x = 0.5` and
  `x = 3` on the bounds `[0, 1]` returned `x = 3` with `feasible=False`. A candidate now must also satisfy
  `problem.domain_contains` (bounds and integer variables), so the sweep returns `x = 0.5` with
  `BEST_FEASIBLE_SELECTED`.
- Fix: `scipy_minimize` reports SciPy work limits as budget statuses. Before, the Nelder-Mead, Powell, and TNC limits
  gave `STOPPED` with `budget_exhausted=False`, and the L-BFGS-B `maxfun` limit gave `MAX_ITERATIONS`. Now Nelder-Mead
  and Powell `maxfev` give `MAX_EVALUATIONS` and `maxiter` gives `MAX_ITERATIONS`; TNC `maxfun` gives
  `MAX_EVALUATIONS`; L-BFGS-B uses the SciPy precedence (`nit >= maxiter` gives `MAX_ITERATIONS`, otherwise
  `MAX_EVALUATIONS`); COBYQA `maxfev` gives `MAX_EVALUATIONS` and `maxiter` gives `MAX_ITERATIONS` (its
  initialization reports the `maxiter` code with `nit = 0` also when `maxfev` stops it, so `nfev >= maxfev` decides
  there); COBYLA gives
  `MAX_EVALUATIONS` for its limit code (2 before SciPy 1.16, 3 from SciPy 1.16) only when `nfev` reached `maxiter`,
  because each of these codes has another meaning in the other SciPy version; a Powell NaN result gives
  `NUMERICAL_ERROR`. Unknown codes still give `STOPPED`.
- Behavior change: the SciPy adapters run only the callbacks of the requested constraint group. SciPy requests the
  inequality and the equality group in separate calls. Before, each request evaluated both separate callbacks, so
  each callback ran twice per design (SLSQP probe: 34 rows for each callback, now 18). The new method
  `NonlinearConstraints.evaluate_group(points, group)` returns one group. A `combined` callback still runs once per
  group request. Iterates do not change for deterministic callbacks; `counts.constraints` decreases.
  With `log_evaluations=True`, the loggers keep this callback layout (see the logging entry above).
- Behavior change: the SciPy adapters record history from the SciPy observation (x, fun) instead of evaluating the
  objective again for each record. The objective rows now equal SciPy `nfev` plus the one initial-value row
  (SLSQP probe: 17 rows instead of 22; Nelder-Mead: 73 instead of 110). TNC passes only x, as SLSQP and COBYLA do in
  older SciPy versions; then each retained record still evaluates the objective once. `history_limit=0` now records
  nothing and makes no history evaluation. A differential-evolution record of a generation whose best member is
  infeasible keeps the SciPy value positive infinity; before, the adapter evaluated the objective there. Iterates do
  not change. For a non-repeatable objective, history values are now the values that SciPy observed.
  When SciPy reports no `nit` (COBYLA in recent SciPy), `n_iterations` counts the callback iterations instead of the
  retained records.
- Fix: when a problem combines linear and nonlinear constraint sources, the constrained first-order check (SLP, SQP,
  MMA, penalty) uses the smaller source tolerance, `problem.constraint_tolerance`, instead of the larger one for its
  active set and its acceptance. Before, a loose nonlinear tolerance could make a strict
  linear row active and certify `CONVERGED` at a design that the strict row does not support (example: `x = 1e-4`
  for `min x` subject to `-x <= 0` with tolerance `1e-8` and an inactive nonlinear row with tolerance `1e-2`; now
  `NO_FEASIBLE_STEP`). Tradeoff: a row of the looser source that lies inside its bound by more than the stricter
  tolerance counts as inactive, so the check can reject a design that the looser tolerance alone would accept.
  Evaluated residuals still keep one tolerance per source column.

- Behavior change: steepest descent, conjugate gradient, quasi-Newton, and modified Newton report `CONVERGED` and
  `success=True` only at a first-order stationary design. When the objective-change stop rule fires (or a supplied
  `convergence_function` requests a stop), the solver computes one more gradient `g` at the accepted design `x`.
  It reports `CONVERGED` when the projected gradient norm `max|x - clip(x - g, lower, upper)|` is at most the new
  `LocalOptions.gradient_tolerance` (default `1e-6`, the tolerance that `trust_region` and `limited_memory_bfgs`
  already use). Otherwise it reports the new non-success status `OptimizationStatus.STALLED`.
  Before, a small objective change alone gave success; for example, conjugate gradient on the Rosenbrock function
  with default options reported success at a projected gradient of `1.35e-2`.
  Tradeoff: iterates and iteration counts do not change, but each such stop costs one extra gradient (with finite
  differences, up to `2 * n_variables + 1` objective rows), and many runs that reported success now report
  `STALLED`. To certify these runs, tighten `objective_tolerance`, raise `max_iterations`, or use `trust_region` or
  `limited_memory_bfgs`. `counts.gradient` includes the extra gradient. Modified Newton reports `counts.hessian`
  separately; the check computes no Hessian. The augmented Lagrangian default inner quasi-Newton solve pays the same
  extra gradient per inner stop; its outer iterates and statuses do not change.
- Fix: steepest descent, conjugate gradient, and modified Newton report `NO_REPRESENTABLE_PROGRESS` instead of
  `CONVERGED` when an accepted step cannot change the stored coordinates. Quasi-Newton already did. Before, for
  example, `1e16 * x**2` started at `x = 1` with lower bound `1 - 16 * eps` reported success at the unchanged design,
  where the gradient is about `2e16`.
- Fix: conjugate gradient with `normalize_direction=True` fed the normalized direction into the Fletcher-Reeves
  recurrence, which breaks conjugacy. The recurrence now keeps the unnormalized projected direction, and only the
  line-search copy is normalized. On a two-dimensional quadratic with exact line searches, two iterations now reach the
  minimum for both settings (before, `|x_2|` was `9.1e-2` with normalization). Iterates with `normalize_direction=True`
  change. The retained `search_direction` stays the normalized line-search direction.
- Fix: `BayesianOptimizationResult.solver_status` was always `None`, because the record skipped the common result
  initialization. It now equals `status`, as on every other result without best-feasible selection.
- Fix: `mma_subproblem` raises `ValueError` for negative positive or negative coefficients, which make the reciprocal
  subproblem nonconvex, and for a candidate whose size differs from the design size. A candidate outside
  `[lower_bound, upper_bound]`, for example from a custom `subproblem_solver`, gives `success=False` and
  `objective_value` NaN.
- Behavior change: `solve_linear_program` returns `phase_one_status=None` and `phase_two_status=None`. HiGHS reports one
  status for the whole solve, so the earlier phase values were invented. `simplex` now returns `slack_values` in the
  layout of the HiGHS adapter: `b - A @ x` for each inequality row, then `x - lower` and `upper - x` for each
  variable. Before, it returned the inequality rows followed by `upper - x` only for finite upper bounds.
  `LinearProgrammingResult` documents the layout.
- Behavior change: an iteration or evaluation budget stop is never a success. `sampling_optimization` reports
  `success=True` only for `OBJECTIVE_THRESHOLD`; a completed sample set, including an explicit `points` sweep, reports
  `MAX_EVALUATIONS` with `success=False`. `pareto_search` reports `success=True` only for the archive-stall
  `CONVERGED` stop with a nonempty archive; an iteration-budget stop reports `MAX_ITERATIONS` with `success=False`.
  `feasible` still tells whether the returned design or archive is usable. Bayesian `useful_completion` is unchanged.
- Documentation: the README lists every use of `NO_FEASIBLE_STEP`, and the internal constrained-result finalizer
  states that the accounting decorator, not the finalizer, replaces `CONVERGED` with `INFEASIBLE`.
- Interface change: `DerivativePolicy` moved from `designopt.core` to `designopt.point.differentiation`, next to the
  bounded stencils that use its relative steps. Import it from `designopt.point`. Its fields, defaults, and
  validation are unchanged.
- Behavior change: the package requires SciPy 1.12 or later (`scipy>=1.12,<2`) instead of 1.11.4. SciPy 1.12 also passes
  the `intermediate_result` record to `differential_evolution` callbacks, so the point SciPy adapters can record
  backend observations without extra objective calls.
- Packaging: the wheel and sdist builds ignore `.gitignore` (`[tool.hatch.build] ignore-vcs = true`). The explicit
  package list defines the build inputs, so a subpackage named like an ignored folder (for example `lib/`) can no
  longer drop out of the archives silently.
- Behavior change: `designopt-point` requires Matplotlib 3.11 or later (`matplotlib>=3.11,<4`) instead of 3.8.
  Matplotlib before 3.11 cannot draw a three-dimensional polygon collection, such as a surface, with
  `facecolor="none"`.
- Behavior change: `solve(..., return_best_feasible=True)` now gives the returned design a status that describes it.
  When selection returns an earlier design, `status` is the new `OptimizationStatus.BEST_FEASIBLE_SELECTED` and
  `success` is `False`. The solver did not stop at that design, so its termination is not a convergence
  certificate for it. The new result field `solver_status` keeps the termination of the solver run, after the final
  feasibility check. It equals `status` on every result without selection, including the phases of a refinement
  workflow. Before, a solver that converged to an infeasible design returned the selected feasible start with
  status `INFEASIBLE` and `feasible=True`, so the status and the design disagreed. A run whose converged feasible
  design had a better feasible earlier design returned that earlier design with `CONVERGED` and `success=True`.
- Behavior change: Numerical derivatives make fewer callback evaluations. Returned designs do not change.
  - SQP, MMA, SLP and the final stationarity check, which penalty also uses, estimate the inequality and equality
    Jacobians in one finite-difference sweep. Each probe design evaluates the constraints once, and the rows split
    into the two families. Before, each Jacobian evaluated the current design up to four times and ran one sweep for
    each family. Each sweep called both constraint callbacks at every probe.
  - `finite_difference_jacobian` and `finite_difference_gradient` no longer evaluate the callback a second time at
    the point. A one-sided stencil near a bound has a probe at the point, and it now reuses the value there.
    A central stencil whose solved center weight is a rounding residue instead of exactly zero also did this.
    That term multiplies a zero difference, so the derivatives do not change. The Hessian already skipped it.
  - `finite_difference_jacobian` takes `value_at_point`, a known callback value at the point. It then makes no
    callback at the point.
  With deterministic callbacks, 45 runs of SQP, MMA, SLP, augmented Lagrangian, penalty with differential evolution
  (seeded), quasi-Newton and steepest-descent bases, quasi-Newton, steepest descent, Gauss-Newton and
  Levenberg-Marquardt return bit-identical points, objectives, statuses, iteration counts and histories.
  Gradient, Hessian and subproblem counts are unchanged. Reported objective and constraint counts drop, so an
  `EvaluationBudget` runs out later, and a budget-limited run can stop at a later design.
  Reported constraint rows before and after with default options:
  module docstring examples SQP 39 and 33, MMA 31 and 21, SLP 20 and 14;
  `(x0 - 0.3)**2 + (x1 - 0.7)**2` with `x0 <= 0.8`, `x1 <= 0.9` and `x0 + x1 = 0.8` from `(0.5, 0.5)`
  SQP 166 and 124, MMA 288 and 134, SLP 116 and 56, penalty with quasi-Newton 1,902 and 1,888;
  constrained Rosenbrock (`make_problem("rosenbrock_constrained")` in
  `examples/simple_examples/point_optimization.py`) SQP 127 and 115, MMA 1,025 and 763, SLP 902 and 702.
  Objective rows on constrained Rosenbrock are SQP 127 and 125, MMA 770 and 762; quasi-Newton from a start at a
  bound uses 55 and 52, and the Gauss-Newton docstring example 13 and 12 residual evaluations.
- Point plotting has one module for each kind of view. `gradient` holds every derivative and line-search view,
  including `plot_gradients` and `plot_line_search`, which moved from `results`. `animation` holds `AnimationOptions`,
  `SliderOptions`, `AnimationController`, and `plot_create_gif_video_slider`, which moved from `base`.
  `plot_population_progress` builds its generic or stage panels and then shares one animate-or-draw step.
  Constraint boundaries, recorded-step arrows, and stage legends each have one drawing step instead of two or three
  copies. Unused private code is gone. The plotting modules have 5,229 lines instead of 5,943.
  A probe of 78 plotting routes compared the figures before and after this change. The routes cover every public
  function, static and animated, with saved images and animations. Plotted arrays, styles, labels, legends, axis
  limits, every animation frame, and saved file bytes are bit-identical. The only difference is the default filename
  given below for the former `plot_objective_value_progress_2d`.
- Behavior change: Point plotting has one function for each view.
  `plot_objective_value_progress_2d` is removed. `plot_objective_value_progress_nd` draws the same figure for a
  two-variable result. With a folder `save_path`, that figure is now saved as `objective_progress.png` instead of
  `objective_progress_2d.png`. The `default_filename` parameter of `plot_objective_value_progress_nd` is removed.
  `plot_differential_evolution_progress`, `plot_genetic_algorithm_progress`, and `plot_particle_swarm_progress` are
  removed. Call `plot_population_progress(result, stage="differential_evolution")`, `stage="genetic_algorithm"`, or
  `stage="particle_swarm"`; these calls draw identical figures and keep the default filenames.
  The four names are also gone from the `designopt.point` exports.
- Behavior change: `AnimationOptions` is the only channel for animation settings.
  `plot_create_gif_video_slider` no longer accepts `frames_per_second`, `interactive_slider`, `save_path`,
  `save_individual_frames`, `dpi`, `slider_options`, `selected_frames`, `frame_filename`, `frame_save_options`,
  `writer`, `writer_options`, or `pause_between_frames`. Set the matching `AnimationOptions` field instead:
  `interactive_slider=False` is `AnimationOptions(slider=SliderOptions(enabled=False))`, and
  `save_individual_frames` is `individual_frames_path`.
  The animated plots no longer accept `slider_options`; pass `AnimationOptions(slider=SliderOptions(...))`.
  `plot_population_progress` no longer accepts `frames_per_second` or `save_path`.
  `plot_point_line_search_progress` keeps `pause_between_frames` with its default `True`.
  An out-of-range `SliderOptions.initial_frame` still raises `IndexError`, now before the slider axes is added to the
  caller's figure.
- Behavior change: `plot_point_optimization_contour_2d` takes `ax=` instead of `figure=` and draws into that axes.
  Before, it searched the supplied figure for its first two-dimensional axes and created one if none existed.
  `plot_line_search`, `plot_point_line_search_progress`, and `plot_bayesian` now also accept `ax=`.
  With `ax=None`, each function creates the same figure as before.
- The README now holds the point method explanations from the removed `docs/point-optimization.md` and
  `docs/api/point.md`: the problem statement with a worked constrained example, the solver capability table, the
  custom-solver `call_style` contract, the collaborator call layouts, the workflow options, mapped-workflow infinity
  handling, LP and QP conventions, and the result signals. The README states that `INFEASIBLE` means that the run
  returned no feasible design; only the LP and QP solvers certify infeasibility. The `resource_policy` options that
  the removed pages described for plots, animations, and coefficient recovery no longer exist and are not documented.
- Behavior change: Point finite differences (`finite_difference_gradient`, `finite_difference_jacobian`,
  `finite_difference_hessian` and the native methods that use them) now have one stated numeric domain:
  ordinary engineering magnitudes in double precision. The point README section "Finite-difference derivatives"
  states the step rule and this domain. Outside the domain, a local check raises `ValueError`:
  - A step `h` whose square is not a normal float64 number raises `ValueError` that names `relative_step` and the
    design variable. With the default steps, this occurs for `|x|` above about 2e159 in Hessians and 9e161 in
    gradients and Jacobians, and for a bounded span below about 3e-154. Before, gradients and Jacobians returned
    values there. Large coordinates gave Hessian weights that were subnormal, with reduced precision, or zero, so
    the curvature was inaccurate or silently zero. Small bounded spans gave infinite Hessian weights.
    A subnormal number is smaller than about 2.2e-308 and has fewer significant bits.
  - A derivative that is not finite raises `ValueError` that names its entry. Before, it returned infinity or NaN.
  - A box narrower than the stencil, for example one floating-point spacing wide, still raises `ValueError`.
    The message now names `relative_step`, the design variable and its value. SLP and SQP raise it for such a box.
  In-domain results are unchanged. 45 runs of 13 native methods on docstring and analytic problems return
  bit-identical points, objectives, statuses and counts. Gradients, Jacobians and Hessians at 1,000 random points
  with `|x|` from 1e-6 to 1e6, with and without bounds, are bit-identical.
- Behavior change: Remove the wrappers `optimization_constrained_local_wrapper`, `optimization_genetic_algorithm_wrapper`,
  `optimization_pattern_search_wrapper`, `optimization_pattern_search_local_wrapper` and
  `optimization_pareto_search_wrapper` from `designopt.point.workflow_wrappers` and from the `designopt.point` exports.
  Their behavior is now in workflow options of `solve`: `log_evaluations` and `log_history_limit` record the callback
  calls, `feasible_start` recovers a feasible start, `return_best_feasible` selects the best retained feasible design,
  and `refinement` with `refinement_options` runs a second scalar solver from the returned design.
  Each option is off by default, so a `solve` call without them is unchanged.
  For example, `optimization_constrained_local_wrapper(problem, options=o)` is now
  `solve(problem, "scipy-minimize", options=o, feasible_start=FeasibleStartOptions(), return_best_feasible=True)`.
  `find_feasible_initial_point` is gone: `feasible_start=None` skips recovery.
  The wrapper keywords `inequality_matrix`, `inequality_rhs`, `equality_matrix`, `equality_rhs` and `integer_variables`
  are gone: put linear constraints and integer variables on `OptimizationProblem`.
  The workflow options apply to named scalar and Pareto solvers. Custom and residual solvers raise `ValueError`.
  With the former wrapper defaults passed explicitly, 14 recorded wrapper routes return bit-identical designs,
  objectives, statuses, counts, histories, logs and recovery results.
  With both recovery and best-feasible selection off, a run is now the plain solver call. It no longer spends one
  redundant final constraint row for each phase. Thus logging alone gives the same counts as a plain run.
  The design, objective and status are unchanged. On the constrained Rosenbrock example problem with `maxiter` 30,
  the constraint rows drop from 66 to 65. On a two-phase pattern-search and SLSQP run of a one-variable quadratic,
  they drop from 19 to 17.
- Behavior change: `solve` and `describe_solver` accept one name for each solver. The names
  `optimization-constrained-local-wrapper`, `optimization-genetic-algorithm-wrapper`, `optimization-pattern-search-wrapper` and
  `optimization-pareto-search-wrapper`, and the alias `cma-es` raise `ValueError` ("unknown solver"). Use
  `scipy-minimize`, `genetic-algorithm`, `pattern-search`, `pareto-search` and `covariance-matrix-adaptation`.
  `SolverSpec` no longer has the `aliases` field.
- Behavior change: Rename the population convergence criteria to what they compute.
  `convergence_criterion_max_population_variance` is now `population_objective_range`: it compares the largest and
  smallest current population objectives, not a variance. `convergence_criterion_optimum_candidate_variance` is now
  `best_objective_change`: it compares the best objectives of successive generations, not a design variance.
  Seeded differential evolution, genetic algorithm and particle swarm runs with either criterion are bit-identical.
- Behavior change: `GoldenSectionOptions` has one sectioning tolerance, `sectioning_relative_tolerance`, with the
  former effective default 0.1. The duplicate field `tolerance` and the property `effective_sectioning_tolerance`
  are gone. `sectioning_relative_tolerance` is now the second field, where `tolerance` was.
  Golden-section, SLP, SQP and steepest-descent results are bit-identical for the same tolerance.
- Behavior change: Point plot options have one spelling for each value. `line_type="plot"` (use `"line"`),
  `subplot_structure="separate"` (use `"grid"`) and `show_grid="on"` or `"off"` (use `True` or `False`) raise
  `ValueError`. `SliderOptions(initial_frame="first")` or `"last"` raises `TypeError`; use `0` or `-1`.
  The `initial_frame` default is now `-1`, the same last frame as the former `"last"`.
- Differential evolution, particle swarm, CMA-ES and Nelder-Mead evaluate merits without building per-row
  decomposition records that they discard. Results and counts are identical; differential evolution on a 10-D sphere
  spends about 60% less time.
- `mma_subproblem` now uses the subproblem solver of `method_of_moving_asymptotes`, so one function builds and solves
  the reciprocal subproblem for both. The method results are bit-identical. On three hand-derivable subproblems
  (one-dimensional without constraints, one-dimensional with an active reciprocal inequality, and two-dimensional
  with a linearized equality), the new path returns the same point and objective as the former `scipy_minimize` path.
- Behavior change: `mma_subproblem` takes `options` (`MmaOptions`; it reads `tolerance` and
  `subproblem_max_iterations`, by default 1e-6 and 200) and `subproblem_solver` (the callback of
  `method_of_moving_asymptotes`) instead of `optimization_function` and `optimization_options`.
  It returns the new `MmaSubproblemResult` (`point`, `objective_value`, `success`, `message`) instead of
  `OptimizationResult`. Before, SciPy defaults applied (`ftol` 1e-6, 100 iterations).
  A `subproblem_solver` that returns a non-finite design raises `ValueError`.
- Behavior change: Coefficient extraction (`extract_affine_coefficients`, `extract_quadratic_coefficients`, and
  `extract_program_coefficients`) and the callback probes of `optimization_linear_programming` and
  `optimization_quadratic_programming` read each callback output with the core output-group rule
  `designopt.core.arrays.as_output_group`, as constraint residuals already did. For one point, a vector is one
  output row and a scalar is one value. An empty vector is a group without columns. Before, coefficient
  extraction read every vector as one column, so these outputs raised `ValueError`, also when a probe batch held
  one point. Results for previously accepted outputs are unchanged.
- Invalid constraint residuals from `normalize_constraint_matrix` and constraint callbacks raise the `ValueError`
  messages of the core output-group rule. The accepted shapes and the results are unchanged.
- Behavior change: Population convergence criteria have one call, `criterion(state, **convergence_options)`.
  `state` is the new frozen record `PopulationState`, exported from `designopt.point`. It holds the one-based
  `iteration` and the eight states `optimum_candidate`, `optimum_candidate_previous`, `optimum_objective_value`,
  `optimum_objective_value_previous`, `population`, `population_previous`, `objective_value_population`,
  and `objective_value_population_previous`. Its arrays are read-only copies.
  `differential_evolution`, `genetic_algorithm`, and `particle_swarm` no longer inspect the criterion's parameter list.
  Before, a criterion with eight positional parameters or an `optimum_candidate` parameter received eight positional
  arguments, and any other criterion received `(values, tolerance, iteration, convergence_options)`.
  Rewrite a compact criterion to read `state.objective_value_population` and `state.iteration`.
  It no longer receives `population_tolerance`, which only the default criterion uses; bind a tolerance with
  `functools.partial` or pass it in `convergence_options`.
  The built-in criteria, now named `population_objective_range` and `best_objective_change`,
  take `state` and the keyword `tolerance`. Results of the default and built-in criteria are unchanged.
- Behavior change: `genetic_algorithm` always calls the crossover callback as
  `crossover_function(parent_one, parent_two, generator, fitness_one=..., fitness_two=..., **crossover_options)`.
  Before, it passed the fitness keywords only when parameter inspection found them.
  A callback that ignores parent fitness must accept the two keywords, for example with `**_`.
  `crossover_options` that contain `fitness_one` or `fitness_two` now raise `ValueError` before any model evaluation.
  Before, the error came at the first crossover. Results of the built-in crossover operators are unchanged.
- Behavior change: `penalty_barrier(..., barrier=True)` reads only `base_optimizer.supports_infinite_objective`.
  `differential_evolution` now sets this attribute to `True`. Before, the method also accepted
  `differential_evolution` and every `functools.partial` of it by identity after unwrapping the partial.
  A wrapper, such as `functools.partial(differential_evolution, ...)`, must now set the attribute itself:
  `solver.supports_infinite_objective = True`. Without it, barrier mode raises `ValueError` before model evaluation.
  Results of accepted barrier runs are unchanged.
- Behavior change: `solve` no longer accepts `call_style="auto"`, and `SolverCallStyle` no longer contains `"auto"`.
  Before, `"auto"` chose a custom-solver call style from the solver's parameter names and count.
  Pass `"problem"` (the default), `"unconstrained"`, `"constrained"`, or `"custom"` explicitly.
- Behavior change: Mapped workflows convert results with the core contract, `designopt.core.coerce_mapping_result`
  and `designopt.core.coerce_evaluation`. See the core README section "Evaluator and mapping results".
  `optimize_quantities_of_interest` now also accepts a bare performance array from `response`.
  A `response` result object other than `MappingResult` raises `TypeError`. Before, an object with `performance_measure`,
  `physical_feasibility_measure`, and `metadata` fields, or with deficit fields such as a `DesignEvaluation`, was accepted.
  `optimize_performance_score` keeps the rejection of measure results. The `TypeError` now names the accepted forms.
  Results for other accepted responses are unchanged.
- Behavior change: Remove the protocols `DeficitEvaluator` and `ResponseMapping` from `designopt.point.workflow_contracts`.
  Use `designopt.core.DesignEvaluator` and `designopt.core.BottomUpMapping`.
  Remove the unused `designopt.point.problem.as_float_array`. `designopt.core.arrays.as_float_array` converts values
  without the finite-value check.
- Behavior change: remove algorithm and plotting resource limits that had no documented need.
  `CoefficientProbeOptions`, `PlotOptions` and `AnimationOptions` no longer accept `resource_policy`.
  `plot_bayesian_progress_1d` no longer accepts `resource_policy`.
  Coefficient recovery no longer rejects more than 128 variables, although it needs only `n + 1` affine probe rows.
  It also no longer rejects callback rows or memory estimates before it calls the model.
  Plots no longer run the shared preflight that raised `OverflowError` for sample, query, pair, panel, figure or memory estimates.
  For progress plots it assumed 1800 x 1500 pixels per panel and rejected 11 variables. A panel has about 500 x 400 pixels.
  Animations and figure saving no longer estimate frame-buffer memory.
  Results for inputs that were accepted before are unchanged.
  Scientific budgets, such as iteration and evaluation budgets, `EvaluationBudget` and `panel_budget`, remain.

- Document the cost and precision of the default `penalty_barrier` subproblem solver, differential evolution,
  and recommend a gradient-based base optimizer for smooth problems. The default is unchanged.
- Fix crashes in linear programs, quadratic programs, SLP and SQP when HiGHS returns a point outside a variable bound by roundoff.
  Snap each coordinate whose violation is within the HiGHS primal feasibility tolerance onto its bound.
  Report the objective, slack and starting point at the snapped point. A larger violation still raises.
- Behavior change: `optimize_performance_score` raises TypeError when the evaluator returns only measure fields.
  Before, it scored those measures as deficits and ranked designs by the wrong quantity.
- Behavior change: steepest descent, conjugate gradient and modified Newton stop as converged after zero iterations
  when the projected descent direction is zero, as quasi-Newton does. Before, they took one zero step first.
  They report `NO_FEASIBLE_STEP` when the line search fails with a zero step. Before, they compared a gradient
  norm with `objective_tolerance`, which has different units. Gradient counts now include every computed gradient.
- Behavior change: `INFEASIBLE` now replaces only a converged status, for every point method.
  A run that stops at its iteration or evaluation budget with an infeasible design keeps that budget status and
  reports `feasible=False`. Before, Bayesian optimization, sampling, pattern search, the SciPy adapters and an
  empty Pareto archive reported `INFEASIBLE`. The accounting layer now makes this verdict once. The duplicate
  final checks in nine methods are gone, so most constrained runs report one constraint evaluation fewer.
- Behavior change: SQP, MMA and SLP evaluate only the objective where they discarded the constraint values.
  Objective-gradient probes, SLP line-search probes and SQP Hessian probes with all multipliers zero
  no longer call the constraint callbacks. The default evaluation options gave those constraint terms
  zero weight, and with zero multipliers the SQP Lagrangian equals the objective. Thus the values are unchanged.
  The SQP merit search and the Lagrangian Hessian with nonzero multipliers still use the residuals.
  Without an evaluation budget, iteration histories, returned points, objectives and statuses are unchanged.
  Reported constraint counts drop, and an `EvaluationBudget` with a constraint limit runs out later.
  Such a run therefore stops at a later design, and its budget incumbent can differ.
  With `EvaluationBudget(constraints=25)` on the module docstring example, SQP now stops with the incumbent
  `x = 0.5` instead of `x = 0.04`, and SLP converges instead of stopping.
  Measured on `(x0 - 0.3)**2 + (x1 - 0.7)**2` with `x0 <= 0.8`, `x1 <= 0.9` and `x0 + x1 = 0.8`
  from `(0.5, 0.5)`, each constraint callback received these design rows before and after:
  SQP 172 and 83, MMA 210 and 144, SLP 145 and 58.
  The reported constraint counts, with two callbacks per design, are 344 and 166, 420 and 288, 290 and 116.
  On the module docstring examples, the counts are SQP 77 and 39, MMA 51 and 31, SLP 49 and 20.
  The one-sweep constraint Jacobian at the top of this section lowers these counts further.
- Behavior change: `log_evaluations=True` no longer changes the result of best-feasible selection, now
  `solve(..., return_best_feasible=True)` and formerly part of the SciPy constrained local and pattern-search wrappers.
  Best-feasible selection compares the start, the retained history and the final design, with or without logs.
  Before, every logged objective sample was also a candidate, and its constraints were evaluated again.
  A finite-difference probe could then replace the result. On the constrained Rosenbrock example problem
  (`make_problem("rosenbrock_constrained")` in `examples/simple_examples/point_optimization.py`), the logged SciPy constrained local wrapper
  returned `x0 = 0.5000000149` instead of `0.5` and used 143 instead of 84 constraint rows.
  Selection now evaluates the candidate constraints in one batch. It reuses these residuals for the final-design
  check and for the residual record of a selected design. Unlogged runs use one constraint row fewer,
  or two when a retained design replaces the result. That problem now uses 83 rows with or without logs.

- Explain Gaussian-process scale, mapped bounds, solver starting points, merit contours, and reference-arrow geometry.
  Remove an ignored private convergence input. Preserve constraint-source feasibility tolerances.
- Apply caller population styles through sparse-history plots. Compare displayed populations without fixing scatter order or grouping.
  Name the genetic survivor regression after bounded populations and paired objective values.

- Document exact callback layouts, output-major coefficient shapes, derivative scales, search assumptions, and phase budgets.
  Correct Pareto dominance, mapper outputs, scalarization selection, and recovered-program result meanings.
- Show recorded line-search stages, including Armijo backtracking. Distinguish a failed no-motion fallback from criterion satisfaction.
  Preserve the returned zero-step contract. Use saved iteration identifiers in sparse teaching animations.
- Clarify controlled numerical test expectations and use stable validation tokens. Preserve public plot and history contracts.

- Show default line search and constraint-source tolerances directly in method decisions. Remove private forwarding layers.
  Clarify callbacks, validation, histories, and method theory. Compute plot merits without unused decomposition records.
  Replace incidental sampling and formatting expectations with numerical, feasibility, and ownership checks.

- Validate recovered objective variation independently of a large constant offset.
  Honor callback batch limits during recovery and validation.
- Normalize line interpolation coordinates without changing the physical search.
  Evaluate transformed batch merits without allocating decomposition records that callers discard.
- Preserve the best qualified pattern-search candidate and truthful partial-poll completion signals.
  Stabilize roulette selection, Pareto crowding, and Gaussian-process arithmetic on extreme finite values.
  Calculate exact Pareto ranks without retaining the quadratic dominance graph.
- Replace broadcast mapping-cache comparisons with row indexing. Preserve batch output order and avoid repeated model rows.
  Count completed sequence stages separately from caller-supplied identifiers.
- Expose read-only solver discovery.
  Preserve teaching panels, renderer layouts, and scientific defaults.

- Preserve explicit positive-infinity barrier rejection through nested objective evaluation and native differential evolution.
  Raw objective callbacks still require finite output.
- Add independent logger ownership and scaled quadratic-programming constraint regressions.
  Check objective and constraint plotting context for recovered linear and quadratic problems.
- Use response uncertainty by default for public point Gaussian process (GP) predictions.
  Name latent acquisition uncertainty explicitly.
  Latent uncertainty concerns the modeled function without added observation noise. Acquisition scores select the next evaluation.
  Retain Bayesian design of experiments (DOE) and pre-step evidence when histories omit iterations.
  DOE supplies initial trial designs. Pre-step evidence records the state used to choose a step.
  Validate genetic extension outputs and accepted line multipliers.
  Preserve penalty and Pareto stop reasons and structured quadratic program (QP) infeasibility.
- Keep numerical derivative providers and final stationarity settings consistent within each solve.
  Recover physical-domain coefficients in original coordinates using probe batches.
  Copy nested plotting configuration and preserve unavailable derivative evidence.
  Use literal public traces as controlled drawing test data and retain selected solver integration checks.

- Validate empty constraint matrices while preserving declared output groups.
  Preserve each combined source feasibility tolerance and reject missing objective columns.
  Keep real-valued callback validation in loggers.
  Retain inactive physical deficits in mapping records and supply finite satisfied residuals to the solver.
- Retain affine constraints in linear program (LP) and QP result problems.
  Affine constraints use linear terms plus a constant.
  Recover callback coefficients within declared bounds and preserve fixed coordinates.
  Count coefficient recovery and independent validation work.
  Keep HiGHS solver options separate from Python simplex options.
- Add optional callback row limits covering the full solve, with structured row-limit termination and captured best-design evidence.
  Add initial feasibility recovery from a supplied random seed and accurate SciPy derivative counts.
  Add read-only solver descriptions that import implementations only when selected.
  Importing only on request is lazy loading; the protected description fields are immutable.
  Reject unsupported SciPy differential evolution parallel-worker and combined-batch evaluation modes before model evaluation.
  Use explicit exact equality for value records that contain arrays.
- Require positive violation normalization divisors and ordered output targets.
  Explain inverse penalty factor scaling and scalarizer behavior for one objective column.
  A scalarizer combines objective columns into one minimization score.

- Add Python trust-region Newton and projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) methods.
  Add Nelder-Mead, covariance matrix adaptation evolution strategy (CMA-ES), and augmented Lagrangian methods.
  Add Gauss-Newton and Levenberg-Marquardt methods for residual least-squares problems.
  Each method has its own options, retained decisions, executable explanations, and numerical tests with formula-based references.
  Solver selection checks that the problem belongs to the required family. This selection is dispatch.

- Place each optimizer in its own `methods` module with options, iteration records, mathematical explanations, and executable examples.
  Remove old forwarding modules. Update workspace imports, examples, and application programming interface (API) references.
- Use descriptive result fields: `point`, `objective_value`, `initial_point`, and `initial_objective_value`.
  Require `starting_point` in gradient records.
  Name conjugate gradient coefficients and Armijo controls by their roles. Keep numerical defaults unchanged.
- Record starting coordinates, explicit conjugate gradient restarts, and BFGS update and reset decisions in gradient histories.
  Keep this evidence when histories omit intermediate steps.
- Explain history timing, objective meaning, and the implemented Newton, differential evolution, simplex, and active-set variants.

- Restore independent distribution with the current implementation and tests.

- Make `designopt.point` an independently installable point optimization package.
- Split `designopt.point.plotting` into modules for each plotting domain.
  Limit the package root to entry points, options, and results.
