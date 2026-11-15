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
- Result-signal change, superseding the earlier `STALLED` entry of this release: the archive-stall stop of `pareto_search` is its convergence test again.
  It reports `CONVERGED` with `success` True when rows pass the final archive check, and `INFEASIBLE` when none does. A stall before a hypervolume target also reports `CONVERGED`.
  Rule: each solver reports its own convergence test as `CONVERGED`, also a stall-type test, and its documentation states what the test checks.
  The archive stall checks only that the archive stopped changing; it proves neither a complete front nor Pareto stationarity.
- Result-signal change: a SciPy failure after the population-spread test of `scipy_differential_evolution`, because the exact SciPy check finds a constraint violation above zero, reports `CONVERGED` instead of `STOPPED`.
  The final check then decides feasibility with the problem tolerances, so an infeasible design reports `INFEASIBLE`. A SciPy success keeps `CONVERGED`.
  The spread test checks only that the population objectives agree; it proves neither a global minimum nor stationarity.
- Result-signal change: `scipy_minimize` and `scipy_differential_evolution` return a `MAX_EVALUATIONS` result with `success` False when `problem.evaluation_budget` denies a callback batch.
  Before, the `EvaluationBudgetExceededError` escaped. The result keeps the last iterate or generation best that SciPy reported with its value, or else the start design.
  A denial before SciPy starts gives the start design with a `NaN` objective and `feasible=None`.
  A feasible-start recovery that exhausts its budget therefore reports `MAX_EVALUATIONS` in `feasibility_result`, and `solve` continues from the kept design instead of raising.
- Result-signal change: under `constraint_selection="feasible-first"`, a supplied `convergence_function` of differential evolution, the genetic algorithm, or particle swarm counts only when every member is feasible, as the default test already did.
  Before, a supplied criterion could stop a population with an infeasible member, and the run then reported `INFEASIBLE`. Such a run now continues, and it can end with `MAX_ITERATIONS` and `feasible` False.
  `"scalar-merit"` and problems without constraints do not change.
- `pareto_hypervolume` computes the exact hypervolume of objective rows up to a reference point:
  a rectangle sweep for two objectives and hypervolume by slicing objectives (HSO) for more.
  Exact power-of-two scaling prevents intermediate underflow and overflow. A measure beyond the float64 range is unavailable (`None`),
  and so is a measure whose scaled distances or slice products fall below the normal float64 range, where measure can be lost.
- `ParetoSearchOptions.hypervolume_reference_point` and `hypervolume_target` (default `None`) give Pareto search a checkable success criterion.
  A reached target stops the run with `OBJECTIVE_THRESHOLD`. The final archive check recomputes the hypervolume and reports
  `FINAL_OBJECTIVE_THRESHOLD_FAILED` when removed rows lower it below the target.
  Noisy `optimize_quantities_of_interest_pareto` rechecks the target with the fresh objective rows.
  Results add `final_hypervolume`, `hypervolume_reference_point`, and `objective_threshold`; `ParetoIteration` adds `hypervolume`.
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
- Benchmark `MicroActuator3D-Log10Voltage` and its model `electrostatic_parallel_plate_micro_actuator_log10_voltage_model`:
  the three-variable micro-actuator with the pull-in voltage on a base-10 log scale and the upper limit 2.
  The domain, the compensation mask, and the good designs are those of `MicroActuator3D`.
  The log scale gives a regression surrogate a target that spans a few units instead of several decades.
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
  Result-signal change: after a SciPy success of SLSQP, L-BFGS-B, TNC, trust-constr, BFGS, CG, Newton-CG, Powell, dogleg, or a trust-region Newton method,
  `scipy_minimize` checks first-order stationarity with `ScipyMinimizeOptions.stationarity` (default on). A failed check reports `STALLED` with `success` False instead of `CONVERGED`.
  SciPy success also covers stops on a small objective or step change, which test no optimality condition.
  The check adds one constraint row, two objective gradients, and one constraint Jacobian, so evaluation counts change.
  Nelder-Mead, COBYLA, COBYQA, and differential evolution keep `CONVERGED` for a SciPy success.
  The check stays: SciPy reports a small-change stop and an optimality stop with the same success flag, so the adapter separates them, as the native gradient methods do.
- Linear and quadratic programs: HiGHS and two-phase simplex LP solvers, an active-set convex QP solver,
  callback LP and QP wrappers, and coefficient recovery from callbacks.
- Workflow options of `solve`: evaluation logging, feasible-start recovery, best-feasible selection, and a refinement phase.
  Result-signal change: a refinement workflow returns the refinement design only when it passes its final check and costs no more
  than a qualified search design. Otherwise the top-level design, objective, status, and `success` come from the search phase.
  A phase whose custom solver leaves `feasible` unset is checked at its design before the selection (one counted row per nonlinear
  constraint callback; linear rows cost none). A custom solver result without a recorded merit policy records the `evaluation`
  policy of its options, so the phases are compared on their configured policies.
  `SequentialOptimizationResult.returned_phase` names the returned phase. Before, the refinement design was always returned.
- Mapped workflows: `optimize_quantities_of_interest`, `optimize_performance_score`, and
  `optimize_quantities_of_interest_pareto` optimize quantities from a bottom-up mapping.
  Result-signal change: with the default gradient solver, `optimize_performance_score` omits the rejection inequality when it is the only
  constraint and constant near the start (no physical feasibility requirement, deterministic mode, accepted start strictly inside the free bounds).
  Finite differences of that constant column cost model rows at every iterate; in a three-variable run the model rows fell from 32 to 15.
  The solver then follows another path, so evaluation counts and returned designs can change. Final qualification still reports `REJECTED_DESIGN`.
- Result signals: `status`, `success`, `converged`, `feasible`, and `budget_exhausted` state why a run stopped.
  Results count the actual callback rows and batches. An evaluation budget is a hard cap on callback rows.
- Retained history: `history_stride` and `history_limit` limit saved records. They do not reduce the model work.
  Plots of histories and populations are in `designoptpy.point.plotting`. Benchmark functions are in `designoptpy.point.benchmarks`.
- Optional extras: `symbolic` (SymPy, for exact symbolic coefficient extraction) and `all`.
- Requirements: Python 3.12 to 3.14, `designoptpy-core`, NumPy, SciPy 1.12 or later, and Matplotlib 3.11 or later.
- Limits: only the LP and QP solvers certify infeasibility.

The [README](README.md) states the problem, the solver choices, the result signals, and the solver option defaults.

### Performance work from the audit of 2026-11-11

These entries come from the performance audit of 2026-11-11 and its update of 2026-11-13.

- `MmaOptions.newton_system` (default `'full'`, the present system) selects the linear system of each interior-point Newton step of the MMA subproblem.
  Before, every step assembled and LU-solved the dense (n + m)-square reduced system.
  `'schur'` eliminates the larger diagonal block and solves the positive definite `min(n, m)`-square Schur complement with a Cholesky factorization, as Svanberg's `subsolv` does.
  The work per step falls from `O((n + m)**3)` to `O(min(n, m)**2 * max(n, m))`, for n free variables and m subproblem rows.
  With one BLAS thread, one `mma_subproblem` solve with 300 variables and 20 rows took 0.021 s instead of 0.093 s, and one with 20 variables and 300 rows took 0.047 s instead of 0.248 s.
  Systems with only a few variables and rows gain nothing.
  Tradeoff: the Newton direction is the same in exact arithmetic, but the rounding differs.
  Subproblem iterates, Newton step counts, `residual_norm`, and the outer designs can change in the last digits, and a subproblem `success` can change in a borderline case.
  The default path now writes the two diagonal blocks by index instead of through `np.diag` temporaries; its results are bit-identical. 
- `SqpOptions.reuse_observations` (default True) answers two requests from observations at exactly the same design.
  Before, SQP evaluated the accepted line-search endpoint again after the merit search had evaluated it as its last trial, and the numerical Hessian stencil evaluated its center, the current design, again.
  Now the endpoint takes the objective value and residuals of the last merit trial when that trial equals it, and the Hessian stencil starts from the held objective, or the Lagrangian formed from the held objective and residuals.
  Iterates and statuses are unchanged for a deterministic model. False restores the fresh evaluations for a model that can change between calls.
  Result-signal change: `counts.objective`, `counts.constraints`, and the batch counts drop by up to two objective rows and two rows per constraint callback per iteration, so a run under an evaluation budget reaches the budget later.
  In a run with 3 variables, the objective rows fell from 77 to 73 and the constraint rows from 118 to 112.
- `SimplexOptions.save_tableau` (default True, the present behavior) selects whether `simplex` retains one `SimplexIteration`, with its full tableau, per pivot.
  Before, every pivot tableau was always retained, so one solve kept about `pivots * rows * columns` numbers.
  False retains no pivot records: `history` is empty, while `n_iterations` and the shared pivot budget still count every pivot. The pivots, the result, and every status do not change.
  With False, 10 programs with 30 variables and 20 rows took 0.140 s instead of 0.219 s, and 4 programs with 60 variables and 40 rows took 0.069 s instead of 0.184 s.
  The final stationarity check of the constrained methods exposes no pivot history, so it now always solves its LP with `save_tableau=False`; its statuses and values do not change.
  Each pivot also no longer copies the tableau once more for its internal snapshot.
- `PatternSearchOptions.batch_poll` (default False) evaluates each complete poll in one callback batch. It requires `complete_poll=True`.
  Before, every poll row was one callback call, also when the complete poll evaluated all rows anyway.
  A deterministic row-wise model gives the same values, accepted rows, and row counts; in a run with 12 variables the objective calls fell from 4801 to 201 and the time from 1.50 s to 0.83 s.
  Tradeoff: the batch counts drop, and a problem `evaluation_budget` denies the whole poll batch instead of the first row beyond the budget, so the rows evaluated before a budget stop can differ.
  The poll now also reads the merit and the constraint values without building evaluation records, and it computes the feasibility and violation of each design once; results are bit-identical.
- `NelderMeadOptions.rank_check_interval` (default 1, the present test before every update) sets how often Nelder-Mead tests its simplex for rank loss.
  The test is one singular value decomposition, `O(d**3)` work for d free coordinates, while an ordinary update costs `O(d**2)`.
  With k > 1 the test runs at the first update, every k updates, and after every shrink or rebuild. A run with 30 variables and 500 updates took 0.308 s with k = 10 instead of 0.393 s.
  Tradeoff: a degenerate simplex can be detected up to k - 1 updates later, so the trajectory and the operation history can differ. The statuses keep their meaning.
