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

- Mapped workflows: `optimize_quantities_of_interest`, `optimize_quantities_of_interest_pareto`, and `optimize_performance_score`
  accept `response_cache_size` (default 1). Before, the response cache kept only the latest free-coordinate request matrix.
  Now it keeps the latest `response_cache_size` distinct request matrices and evicts the least recently used one. Only an identical matrix reuses a response.
  Reason: a gradient solver differentiates the objective and then the constraints over the same probe designs, so each constraint probe missed the latest-only cache.
  In a four-variable run with one constraint, size 9 (`2 * n_free + 1`) lowered the model rows from 53 to 28 (`scipy-minimize`),
  from 134 to 106 (`sqp`), and from 279 to 150 (`slp`). The designs, objectives, and statuses stayed the same.
  The default keeps the present behavior. A larger size assumes a deterministic mapping. It lowers `number_of_evaluations`,
  keeps fewer records in `evaluations`, and can make `final_evaluation` an earlier record of the same design.
- Animations: `AnimationOptions.pause_between_frames` now pauses only the interactive step, `AnimationController.set_frame`,
  which slider changes and explicit calls use. Before, every frame update paused, also in still-image export, animation export,
  and timer playback. An export with the option on (the default of `plot_point_line_search_progress`) then waited
  `1 / frames_per_second` seconds per frame, and timer playback ran at about half the requested rate. Playback now runs at the requested rate.
  Playback and exports also no longer request an extra canvas redraw per frame, and the slider synchronization no longer requests its own redraw.
  On the Agg canvas, an eight-frame six-panel animation rendered 11 instead of 27 times for the still images and 19 instead of 36 times for the GIF.
  The exported files were byte-identical. With the pause on, the GIF export took 2.9 s instead of 8.1 s.
- Plots: `plot_results`, `plot_point_optimization_results` (without `constraint_function`), and `plot_constraint_optimization_progress`
  draw the constraint boundaries from the constraint values of the merit batch of the contour grid. Before, the merit evaluated the
  constraint callbacks on the grid, and the boundaries evaluated them again on the same rows. Each constraint callback now runs once
  per grid row: 10,000 instead of 20,000 rows at the default resolution of 100. The figures are identical for deterministic callbacks.
  A noisy or stateful constraint callback now shows the observation that entered the merit. Solver counts do not change.
- Plots: `plot_population_progress` with the generic panels evaluates the objective contour grid of a two-variable problem once.
  The second panel swaps the axes and shows the transposed grid. Before, each panel evaluated its own grid:
  the background now costs 10,000 instead of 20,000 objective rows at the default resolution of 100.
  The figure is identical for a deterministic objective that evaluates each row independently.
- `FeasibleStartOptions.stationarity` (default `StationarityOptions()`, the present check) sets the first-order check
  of the continuous SLSQP recovery. Before, the recovery always ran the default check of `scipy_minimize`.
  Its verdict only labels `feasibility_result`; the recovered design and the main solve do not depend on it.
  `StationarityOptions(verify=False)` skips two gradient estimates of the recovery objective: in a three-variable run,
  the constraint rows of the workflow fell from 47 to 35. Tradeoff: every SLSQP success then reports CONVERGED in `feasibility_result`,
  so a stall can pass as convergence in that record, and a budget stop can occur later.
