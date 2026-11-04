# Changelog

## Unreleased

First-release summary. No version of `designoptpy-point` has been released yet.
This distribution provides point optimization: the search for one best design. Import it through `designoptpy.point`.

- **Breaking:** the distribution is `designoptpy-point` and the import namespace is `designoptpy.point`. Before, they were
  `designopt-point` and `designopt.point`. No alias keeps the old names.
- `simplex` reports `INFEASIBLE` only with a separating certificate that holds on the supplied rows. Compensated sums evaluate the certificate, and each sum has a cancellation error bound.
  A positive Phase I objective without this proof gives `NUMERICAL_ERROR`, because it can be cancellation noise on a feasible problem. `solve_quadratic_program` start repair reports the same status.
- `simplex` forms the lower-bound shift with one compensated sum, so a small product survives when large products cancel. Fixed coordinates `[1, 1e16, -1e16]` on `x1 + x2 + x3 = 1` no longer report a false `INFEASIBLE`.
  Tradeoff: the shift can change a right-hand side in its last digits, and that can move a pivot path that rounding decides.
- `simplex` proves `INFEASIBLE` only with an exact coefficient sign on each coordinate without a bound in the descending direction, so a small remainder cannot hide a distant feasible point. An unsafe product rejects the proof.
  The proof has one multiplier per supplied row and none per bound, because it already minimizes the combined row over the box.
  Tradeoff: a truly infeasible problem with general real rows and a free coordinate in the Phase I basis can report `NUMERICAL_ERROR`.
- `simplex` reports `UNBOUNDED` only after a check on the supplied model: an origin feasible within rounding and an improving recession direction. A failed check or a Phase I ray gives `NUMERICAL_ERROR`.
  The row slopes of the direction use exact signs, because a rounding-level slope grows without limit along a ray. A sum beyond the float64 range also fails the check.
  Tradeoff: a truly unbounded problem with a binding row of general real coefficients can report `NUMERICAL_ERROR`. On two random problem sets of 2700 problems each, 41% to 44% of true `UNBOUNDED` results became refusals, including every result of the family with general real equality rows.
  Limit: the origin check stays relative, so rows that are inconsistent only at a rounding level, such as `3*x1=1`, `3*x1=1+2^-51`, can still report `UNBOUNDED`.
- `simplex` keeps the sum correction of a shift product when splitting overflows, so fixed coordinates `[1, 1e308, -1e308]` on `x1 + x2 + x3 = 1` no longer fail.
- Differential evolution, particle swarm, the genetic algorithm, and CMA-ES select feasible first by default, through `constraint_selection`.
  A feasible design beats an infeasible one, feasible pairs compare the objective, and infeasible pairs compare the largest tolerance-adjusted excess, then the objective.
  Objective agreement cannot stop a population with an infeasible member.
  `constraint_selection="scalar-merit"` keeps the scalar comparison. A merit term in `EvaluationOptions` has an effect only there, and setting one with `"feasible-first"` raises `ValueError`.
  Tradeoff: directly constrained population results move, and a run can use more evaluations. Problems without constraints do not change.
- Population iteration records keep `population_constraint_excess`, the excess that selection used.
- A population method on a fixed box stops at initialization with `CONVERGED` and zero generations.
- Differential evolution takes a donor coordinate when its draw is below `CR`, so `CR=0` takes only the forced coordinate.
- `PenaltyOptions.rng` (default seed `0`) makes the default inner differential evolution of `penalty_barrier` repeatable: one generator per outer invocation advances across the inner solves.
- Pattern search reports `NO_REPRESENTABLE_PROGRESS` without a poll direction unless every coordinate is fixed. Mesh convergence needs an unsuccessful complete poll at the mesh tolerance.
- SQP passes the design bounds and the known merit to its default line search. Each search spends one row fewer per callback, and rounding cannot leave the box.
- MMA reports `NO_REPRESENTABLE_PROGRESS` for a rounded pole or move-bound collision, checked before the reciprocal divisions.
- Active-set stationarity allows a rounding floor of `8*n*eps` of the largest scale for the residual and the Newton correction.
- The score names of `score_good` and `score_bad` are `geometric-mean`, `euclidean-norm`, and `worst-case`, compared exactly. `max` is removed.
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
  Plots of histories and populations are in `designoptpy.point.plotting`. Benchmark functions are in `designoptpy.point.benchmarks`.
- Optional extras: `symbolic` (SymPy, for exact symbolic coefficient extraction) and `all`.
- Requirements: Python 3.12 to 3.14, `designoptpy-core`, NumPy, SciPy 1.12 or later, and Matplotlib 3.11 or later.
- Limits: only the LP and QP solvers certify infeasibility.

The [README](README.md) states the problem, the solver choices, the result signals, and the solver option defaults.
