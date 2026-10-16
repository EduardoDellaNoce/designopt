# Changelog

## Unreleased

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
