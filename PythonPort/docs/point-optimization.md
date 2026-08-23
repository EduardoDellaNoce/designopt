# Point optimization API

The `designopt.point` namespace provides typed, inspectable solver
implementations and one common `OptimizationResult` contract.

## Problem definition

`OptimizationProblem` accepts:

- sample-major scalar or vector objectives;
- closed variable bounds;
- nonlinear inequality and equality residuals;
- coefficient-form linear inequalities and equalities through
  `LinearConstraints`;
- zero-based integer-variable indices.

Linear and nonlinear residuals are combined automatically. Native GA, DE,
PSO, sampling, and SciPy differential evolution project integer variables on
every evaluation. Continuous-only solvers reject integer metadata explicitly.

Affine, quadratic, and standard-form program coefficient extraction retains
its structured probe points, normalized callback outputs, and adapter metadata
on the returned coefficient records. Program extraction accepts independent
objective and constraint evaluation adapters while preserving the historical
shared `evaluation_adapter` shortcut.

## Normalized dispatch

Use `solve(problem, solver, options=...)`. Supported names are:

- `steepest-descent`, `conjugate-gradient`, `quasi-newton`, and
  `modified-newton`;
- `genetic-algorithm`, `differential-evolution`, and `particle-swarm`;
- `sampling` and `bayesian`;
- `slp`, `sqp`, and `mma`;
- `pattern-search`, an adaptive bounded coordinate-poll method;
- `pareto-search`, an elitist nondominated population method;
- `scipy-minimize` and `scipy-differential-evolution`.

The `optimization_*_wrapper` dispatch names resolve to the corresponding SciPy
or native Python implementation.

A custom solver callable may also be supplied. The default native contract is
`solver(problem, *, options=...) -> OptimizationResult`. `call_style="auto"`
can infer the native contract or the function-based unconstrained/constrained
forms; `"problem"`, `"unconstrained"`, `"constrained"`, and `"custom"` select
them explicitly. `solver_arguments` and `solver_keyword_arguments` forward
backend-specific options without weakening the normalized result contract.
The unconstrained form refuses to discard constraints from a constrained
problem.

## Extension points

Local methods accept injected gradient, Hessian, line-search, beta-update, and
convergence functions where applicable. Population methods accept injected
population samplers and convergence criteria, with an optional mapping payload.
SLP/SQP accept derivative, line-search and LP/QP subproblem solvers. MMA accepts
derivative, convergence and reciprocal-subproblem solvers. Bayesian optimization
accepts injected samplers, acquisition functions, acquisition optimizers,
exploration updates and model trainers.

Python closures and `functools.partial` are preferred when a callback needs
configuration. Mapping payloads are retained for population callbacks where
sharing one callback with multiple option sets is useful.

## Workflow wrappers

- `ObjectiveLogger` and `ConstraintLogger` replace persistent global logger
  functions with independent, resettable instances and exact call history.
- All scalar wrappers expose evaluation logging and feasible-start recovery.
  The local and pattern wrappers can return the best feasible logged point;
  linear-constraint matrices and integer-variable metadata are accepted by the
  wrappers that support them.
- `optimization_pattern_search_local_wrapper` is a genuine two-phase
  orchestration: the native pattern result seeds SLSQP, and both phase results,
  their histories, and merged evaluation logs remain available on the returned
  `SequentialOptimizationResult`.
- `nonlinear_constraint_violation` implements the positive
  inequality plus weighted squared-equality convention.
- `optimize_quantities_of_interest` shares a cached bottom-up response between
  objectives and constraints and reconstructs fixed variables.
- `optimize_performance_score` minimizes the deficit score
  while treating physical deficits as inequalities.

Sampling accepts an injected sampler and sampler option mapping, preserves the
feasibility-first/best-infeasible selection rule, and supports both
threshold batching and the original unthresholded single-batch behavior. The
native pattern solver retains every poll, mesh size, objective, violation, and
accepted candidate. Pareto search returns a dedicated
`MultiobjectiveOptimizationResult` with its feasible nondominated archive,
population, constraints, evaluation counts, and generation histories.

## Visualization results

The package exports ten visualization functions:

- `plot_point_optimization_results` provides design, objective, normalization,
  and optional two-dimensional contour views.
- `plot_population_progress` provides static initial/final views or recorded
  population animation.
- `plot_point_optimization_contour_2d` evaluates and plots a bounded scalar
  objective grid.
- `plot_point_multiobjective_optimization_results` plots the Pareto archive in
  objective and design space.
- `plot_point_line_search_progress` and `plot_point_gradient_progress` consume
  retained local-solver traces.
- `plot_objective_value_progress_2d` and `plot_objective_value_progress_nd`
  display path or scalar convergence histories.
- `plot_constraint_optimization_progress` plots objective and aggregate
  violation histories.
- `plot_create_gif_video_slider` creates an `AnimationController` with
  zero-based frame scrubbing, optional interactive slider, individual PNG
  frames, and Matplotlib GIF/video writer export.

These functions use Python keyword options and return `PlotResult` or
`AnimationController` and do not mutate global figure state. A reusable
`PlotOptions` object separates figure, line, axes, legend, grid, export, and
close-after-save policies. N-dimensional objective progress includes every
pairwise design projection plus objective history.
