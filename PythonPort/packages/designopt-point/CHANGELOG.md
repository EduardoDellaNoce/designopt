# Changelog

## Unreleased

First-release summary. No version of `designopt-point` has been released yet.
This distribution provides point optimization: the search for one best design. Import it through `designopt.point`.

- The dashboard's constraint callback is named `constraint_function` instead of `constraints`.
  `EvaluationBudgetExceededError.callback_kind` names the denied callback, replacing `channel`.
  Point-optimization help defines feasible as satisfying the configured optimization constraints.
  Physical feasibility requires the corresponding requirements to be included in those constraints.
- Benchmark definitions hold their classification `regime`, `output_names`, and `output_units`.
  Levy-2 states its all-good regime beside its finite limit; micro-actuator entries state their physical output units.
- `plot_constraint_boundaries_2d` draws sampled zero-level inequality and equality boundaries in given axes.
  It returns separate contour-handle tuples and labels each constraint by kind and number.
  Result dashboards and constraint-progress plots share this public helper and retain their style controls.

- Problem records: `OptimizationProblem` holds a scalar or multi-column objective, bounds, `LinearConstraints`,
  `NonlinearConstraints`, integer variables, and an optional `EvaluationBudget`.
  `LeastSquaresProblem` holds a residual problem. Callbacks receive sample-major design matrices.
- One entry point: `solve(problem, solver, options=...)` selects a bundled solver by name.
  `list_solvers` and `describe_solver` describe the solvers without running them. A `SolverSpec` or a custom callable extends the set.
- Bundled solvers: gradient methods (steepest descent, conjugate gradient, quasi-Newton, modified Newton),
  trust region, limited-memory BFGS, Nelder-Mead, CMA-ES, augmented Lagrangian, penalty and barrier methods,
  SLP, SQP, MMA, Gauss-Newton, Levenberg-Marquardt, genetic algorithm, differential evolution, particle swarm,
  pattern search, sampling, Pareto search, and Bayesian optimization.
  Each method has its own options record, iteration records, and explanation.
- SciPy adapters: `scipy-minimize` and `scipy-differential-evolution`.
- Linear and quadratic programs: HiGHS and two-phase simplex LP solvers, an active-set convex QP solver,
  callback LP and QP wrappers, and coefficient recovery from callbacks.
- Workflow options of `solve`: evaluation logging, feasible-start recovery, best-feasible selection, and a refinement phase.
- Mapped workflows: `optimize_quantities_of_interest`, `optimize_performance_score`, and
  `optimize_quantities_of_interest_pareto` optimize quantities from a bottom-up mapping.
- Result signals: `status`, `success`, `converged`, `feasible`, and `budget_exhausted` state why a run stopped.
  Results count the actual callback rows and batches. An evaluation budget is a hard cap on callback rows.
- Retained history: `history_stride` and `history_limit` limit saved records. They do not reduce the model work.
  Plots of histories and populations are in `designopt.point.plotting`. Benchmark functions are in `designopt.point.benchmarks`.
- Optional extras: `symbolic` (SymPy, for exact symbolic coefficient extraction) and `all`.
- Requirements: Python 3.12 to 3.14, `designopt-core`, NumPy, SciPy 1.12 or later, and Matplotlib 3.11 or later.
- Limits: only the LP and QP solvers certify infeasibility.

The [README](README.md) states the problem, the solver choices, and the result signals.
