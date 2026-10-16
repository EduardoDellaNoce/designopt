# designopt-point

Install and version the DesignOpt `point` component independently. Import it through `designopt.point`.

After publication, install with `python -m pip install designopt-point`.
From the source workspace, use `uv sync --package designopt-point`.
For the complete package family, including X-Ray and optional workbook and palette support, install `designopt`.
See the [workspace documentation](../../README.md) for development and release procedures.

Use real numerical inputs and callback outputs. This requirement includes residuals, derivatives, scalarizers, and policy controls.
A scalarizer combines objective columns into one score for minimization.
A callback is a supplied function that the solver invokes to evaluate a model or observe a step.
The validators reject complex arrays before conversion, including complex values inside object arrays and values with zero imaginary parts.
They accept real numeric object arrays.
Design bounds can use outward infinite limits. Missing targets and barrier values keep their documented NaN and infinity rules.
Validation occurs before conversion because a numeric cast can otherwise discard an invalid imaginary component.
Converting values to the required numeric type is coercion.

## Read the algorithms

Each optimizer belongs to one module in [`src/designopt/point/methods`](src/designopt/point/methods).
Open its module to read its behavior, mathematical mechanism, executable example, options, records, and implementation.
Explicit iteration loops make the methods easy to compare.

| Method | Implementation |
| --- | --- |
| Steepest descent | [steepest_descent.py](src/designopt/point/methods/steepest_descent.py) |
| Fletcher-Reeves conjugate gradient | [conjugate_gradient.py](src/designopt/point/methods/conjugate_gradient.py) |
| Inverse BFGS | [quasi_newton.py](src/designopt/point/methods/quasi_newton.py) |
| Newton with gradient fallback | [modified_newton.py](src/designopt/point/methods/modified_newton.py) |
| Newton trust regions with truncated conjugate gradients | [trust_region.py](src/designopt/point/methods/trust_region.py) |
| Projected limited-memory BFGS | [limited_memory_bfgs.py](src/designopt/point/methods/limited_memory_bfgs.py) |
| Nelder-Mead | [nelder_mead.py](src/designopt/point/methods/nelder_mead.py) |
| Covariance matrix adaptation evolution strategy (CMA-ES) | [covariance_matrix_adaptation.py](src/designopt/point/methods/covariance_matrix_adaptation.py) |
| Augmented Lagrangian | [augmented_lagrangian.py](src/designopt/point/methods/augmented_lagrangian.py) |
| Gauss-Newton for residual problems | [gauss_newton.py](src/designopt/point/methods/gauss_newton.py) |
| Levenberg-Marquardt for residual problems | [levenberg_marquardt.py](src/designopt/point/methods/levenberg_marquardt.py) |
| Genetic algorithm and its operators | [genetic_algorithm.py](src/designopt/point/methods/genetic_algorithm.py) |
| Differential evolution | [differential_evolution.py](src/designopt/point/methods/differential_evolution.py) |
| Particle swarm | [particle_swarm.py](src/designopt/point/methods/particle_swarm.py) |
| Pattern search | [pattern_search.py](src/designopt/point/methods/pattern_search.py) |
| Direct sampling | [sampling_optimization.py](src/designopt/point/methods/sampling_optimization.py) |
| Pareto search | [pareto_search.py](src/designopt/point/methods/pareto_search.py) |
| Bayesian optimization and its Gaussian process | [bayesian_optimization.py](src/designopt/point/methods/bayesian_optimization.py) |
| Sequential linear programming | [sequential_linear_programming.py](src/designopt/point/methods/sequential_linear_programming.py) |
| Sequential quadratic programming | [sequential_quadratic_programming.py](src/designopt/point/methods/sequential_quadratic_programming.py) |
| Method of moving asymptotes | [method_of_moving_asymptotes.py](src/designopt/point/methods/method_of_moving_asymptotes.py) |
| Penalty/barrier outer iteration | [penalty_barrier.py](src/designopt/point/methods/penalty_barrier.py) |
| Python two-phase simplex | [simplex.py](src/designopt/point/methods/simplex.py) |
| Active-set quadratic programming | [active_set.py](src/designopt/point/methods/active_set.py) |
| SciPy HiGHS linear-program adapter | [linear_program.py](src/designopt/point/methods/linear_program.py) |

Start with steepest descent. Compare its direction calculation with conjugate gradient, inverse BFGS, and Newton.
BFGS means Broyden-Fletcher-Goldfarb-Shanno, a Hessian approximation update based on successive design and gradient changes.
Each overview explains the implemented variant, bounds, safeguards, and stopping rule.
[test_method_steps.py](tests/test_method_steps.py) checks quadratic steps against manually calculated endpoints.
It also checks restart and curvature update decisions.

Compare a line search with `trust_region`.
The trust-region method can reject a trial and shrink its radius when predicted quadratic improvement is inaccurate.
`limited_memory_bfgs` stores a short history of displacement and gradient-change pairs instead of a dense inverse Hessian.
Its two-loop recursion computes a direction from those pairs.
This implementation uses projected limited-memory BFGS (L-BFGS). It differs from the distinct L-BFGS-B algorithm.

For derivative-free optimization, inspect the reflection, expansion, and contraction decisions in `nelder_mead`.
Then inspect the sampling distribution and evolution paths in `covariance_matrix_adaptation`.
An evolution path accumulates successive mean movements to guide later sampling.
Both methods require finite box bounds, remove fixed coordinates from the search, and reject general constraints.
Nelder-Mead uses a geometric simplex of trial designs.
The linear programming (LP) method named `simplex` instead pivots a coefficient model between feasible bases.
A basis selects variables determined by the constraint equations. A pivot exchanges one selected variable.

Compare `augmented_lagrangian` with `penalty_barrier` to inspect the effect of multiplier updates.
`penalty_barrier` uses differential evolution for its subproblems by default. It is robust but costly; for smooth problems, pass `base_optimizer=quasi_newton`.
The augmented Lagrangian outer records retain the inner solve, original objective, multiplier changes, and three residual checks.
These checks measure feasibility, stationarity, and complementarity. All three must pass for success.
Projected stationarity uses the updated Lagrangian gradient to test descent directions allowed by the box.
This first-order check does not prove a local minimum.
Complementarity requires each inequality residual times its multiplier to vanish.

`gauss_newton` and `levenberg_marquardt` require [`LeastSquaresProblem`](src/designopt/point/least_squares.py).
Supply residual samples in matrix rows, one initial design, and an optional Jacobian for one design.
A Jacobian stores residual derivatives in rows and design variables in columns.
Both methods minimize half the sum of squared residuals and support unconstrained continuous variables.
Compare the Gauss-Newton step with the damped Levenberg-Marquardt (LM) step and inspect rejected trials.
A small objective gradient can occur with nonzero residuals; stationary least squares does not require an exact residual solution.

The [decision-history example](../../examples/simple_examples/inspect_optimization_decisions.py) runs these seven methods on known problems.
It prints selected decisions for comparison.

Use `from designopt.point import conjugate_gradient` in short examples.
Internal code imports definitions from their owning module, such as `designopt.point.methods.conjugate_gradient`.
The previous organization has no forwarding modules.
Method-specific options and records stay beside their solver. `options` and `results` contain shared definitions only.
The `solve` workflow selects and invokes a solver from its name or a supplied function. This selection is dispatch.

Use `list_solvers(problem_family="scalar")` to discover bundled methods without running a solver.
Use `describe_solver("genetic-algorithm")` to read the description of one solver.
Each immutable `SolverSpec` contains the solver name, options import reference, integer support, and problem family.
Each solver has one name. Case and underscore/hyphen forms of that name are equal.
Implementations remain unloaded until selection. Constraint support remains specific to each method.
See [`workflow_dispatch.py`](src/designopt/point/workflow_dispatch.py) for these discovery operations.

Mapped workflows require exactly one initial design, as a vector or one-row matrix.
Population solvers generate candidate batches from this design and the supplied bounds.
Fixed coordinates retain their initial values. See [`workflow_mapping.py`](src/designopt/point/workflow_mapping.py).
The latest response uses an exact coordinate index to reuse uniquely identified observations.
Equal signed zeros identify the same coordinate. Duplicate cached rows require reevaluation when their observation is ambiguous.
Quantity mappers receive performance and physical-feasibility matrices, rather than design coordinates.
Both matrices contain the same usable sample rows. Rejected model rows are omitted before mapping.
Mapping responses and evaluator results follow the [core result contract](../designopt-core/README.md#evaluator-and-mapping-results).
`optimize_performance_score` requires deficits, so a measure result raises `TypeError`.

Plots draw every requested view. A progress plot of `n` variables shows `n(n-1)/2` coordinate pairs and one objective-history panel by default.
Use `selected_pairs` or `panel_budget` to show fewer views; `panel_budget` keeps the objective history.
Each objective or constraint background evaluates the model at `contour_resolution**2` grid points for each displayed pair. Disabling both backgrounds avoids model work.
Plots reject complex callback values before numeric conversion, including complex values with zero imaginary parts.

Combined search/refinement histories use completed search iterations to offset refinement identifiers.
Each retained phase result keeps its original identifiers. Capped histories therefore preserve the combined time coordinate.
Constraint plots align each objective and violation with its complete record's iteration identifier in every dimension.
Animated captions also use those recorded identifiers. Slider frame indices still select retained states.
The violation curve sums positive inequalities and absolute equalities without a tolerance allowance.
Small positive values can therefore coexist with accepted feasibility under source tolerances.
Residual scaling affects this raw sum; it is not necessarily the solver merit or recovery objective.

## Workflow options of solve

`solve` has workflow options. Each option is off by default.
`log_evaluations=True` records the callback calls. `feasible_start=FeasibleStartOptions()` recovers a feasible start.
`return_best_feasible=True` returns the best retained feasible design.
`refinement` runs a second scalar solver from the returned design.
See [`solve`](src/designopt/point/workflow_dispatch.py) for the option contract.

## Read iteration records

For a gradient method, each record describes this transition:

```text
starting_point → gradient → search_direction → step_size → point, objective_value
```

The gradient and curvature belong to `starting_point`.
`point`, `objective_value`, and `evaluation` describe the retained endpoint.
For a rejected trust-region trial, that endpoint remains the starting point.
Separate trial fields preserve the rejected proposal and its model agreement.
Python gradient records require `starting_point`, including when `history_stride` omits intermediate steps.
These two states make each retained transition understandable without the omitted records.

Scalar results expose `point`, `objective_value`, `initial_point`, and `initial_objective_value`.
A gradient method records an accepted endpoint. A population method selects an incumbent, its current best candidate.
A selected candidate does not prove global optimality.
Generic point and objective histories stack retained selected records; they do not calculate a best-so-far envelope.
Pareto results expose `pareto_designs` and `pareto_objectives` because multiple objective tradeoffs do not define one best design.

Conjugate gradient records contain `conjugacy_coefficient` and `restarted` for the recurrence and explicit non-descent restart.
BFGS records contain `update_applied`: `None` before an update attempt, `False` when skipped, and `True` when applied.
They also contain `reset_to_identity` for the subsequent descent safeguard.
Newton records contain `used_gradient_fallback`.
Each gradient method describes bound projection separately because projection and method-specific restart decisions have different causes.

Population records combine the generation operators with the population after selection or movement.
Read the owning module to identify the timing of each field.
Genetic fitness belongs to the parent population; the stored population follows survivor selection.
Bayesian acquisition scores use the model before candidate evaluation; the stored surrogate is the refitted model.
A surrogate predicts objectives from observations. An acquisition score uses predicted improvement and uncertainty to choose another evaluation.
Retained history can be shorter than the completed iteration count.
Line-search plots retain bracketing, sectioning, and sufficient-decrease backtracking as distinct mechanisms.
Armijo trials use the backtracking category. A failed search still returns the accepted zero update.
The plot qualifies that selected point as a no-motion fallback, rather than criterion satisfaction.
Records prevent field reassignment and retain independent, read-only numerical copies.
These protected values are immutable snapshots. Unsupported supplied objects can remain shared.

## Shared definitions

- [`problem.py`](src/designopt/point/problem.py) defines design bounds, objectives, and `c(x) <= 0`, `h(x) = 0` constraints.
  Design batches use rows for samples and columns for variables. This layout is sample-major.
  Evaluating several design rows in one call is vectorization.
- [`least_squares.py`](src/designopt/point/least_squares.py) defines residual problems, common residual evaluation, and least-squares results.
- [`evaluation.py`](src/designopt/point/evaluation.py) defines scalarization and constraint merit terms.
  Methods using `ObjectiveEvaluator` differentiate and report its configured scalar, which can differ from the raw objective.
  Scalarizers select limit violation before nominal deviation before raw value, separately for each objective column.
  Paired limit violations are added. Derived divisors use target width, upper magnitude, lower magnitude, then nominal magnitude.
  The first positive finite candidate is used; otherwise the divisor is one. Only limit violations use these divisors.
  NaN omits a target term. Outward infinite limits yield zero violation but still select the limit term.
- [`differentiation.py`](src/designopt/point/differentiation.py) and [`line_search.py`](src/designopt/point/line_search.py) contain shared numerical routines.
  Optimizers reuse these routines instead of maintaining copies.
- [`options.py`](src/designopt/point/options.py) and [`results.py`](src/designopt/point/results.py) define common input and result rules.
  These include `LocalOptions`, `PopulationOptions`, `GradientIteration`, and `OptimizationResult`.
- [`program_models.py`](src/designopt/point/program_models.py) defines coefficient models for LP and quadratic programming (QP).
  A QP uses `x.T @ Q @ x + c.T @ x + constant`, so its Hessian is `Q + Q.T`.
- The private `_gradient`, `_population`, and `_constrained` modules contain support shared within each method family.
  Plotting uses its own package.

A small objective change, collapsed population, or small polling mesh can satisfy a stopping rule without proving global optimality.
Read the method termination rules. Inspect its status, feasibility, and trace together.

## Finite-difference derivatives

Native derivative-based methods estimate each missing derivative with [`differentiation.py`](src/designopt/point/differentiation.py).
Each derivative uses three probes per design variable.
Variable `i` uses the step `h = relative_step * max(1, |x_i|)`.
The functions default to `relative_step = sqrt(eps)`, about 1.5e-8, for gradients and Jacobians, and `cbrt(eps)`, about 6.1e-6, for Hessians.
Here `eps` is the float64 machine epsilon. `DerivativePolicy` and method options can set other steps.
For example, the augmented Lagrangian `gradient_step` defaults to 1e-6.
An interior variable uses central differences:

```text
f'(x)  ~ (f(x + h) - f(x - h)) / (2 h)
f''(x) ~ (f(x + h) - 2 f(x) + f(x - h)) / h**2
```

Near a bound, the probes `(x, x + h, x + 2 h)` or `(x - 2 h, x - h, x)` stay inside the box, and `h` shrinks to half the available span.
A fixed variable has zero derivatives. Mixed Hessian entries multiply the first-derivative weights of two variables.
The weights use the offsets of the rounded probe coordinates, so they match the points that the callback evaluates.
A smaller step reduces the truncation error but increases the rounding error from the callback values.

The supported numeric domain is ordinary engineering magnitudes in double precision.
The formulas use their plain form. They do not rescale steps or sums that leave the float64 range.
A stencil raises `ValueError` that names `relative_step` and the design variable in two cases.
In the first case, three distinct finite probes do not fit inside the bounds. A box one floating-point spacing wide is an example.
In the second case, `h**2` is not a normal float64 number, which is finite and at least about 2.2e-308.
A derivative that is not finite raises `ValueError` that names its entry.

## Local verification

From `PythonPort`, run the behavioral tests and executable method examples:

```powershell
python run_all_tests.py packages/designopt-point/tests --fail-on-skips --junit-file artifacts/point-tests.xml
python -m pytest --doctest-modules packages/designopt-point/src/designopt/point/methods -p no:cacheprovider
```

Run workspace qualification with `run_local_quality_checks.py` and the existing specialized local test groups.
Store generated check reports below `artifacts`.

## Solver evidence and retention

Callback-accounted results retain configured bound and constraint feasibility, actual callback row and batch counts, and completed iteration identifiers.
Row limits cap evaluated designs; batch counts measure callback invocations.
Inspect `feasible`, `converged`, `budget_exhausted`, and the method-specific meaning of `success` together.
Sampling and Pareto methods can return useful feasible results at a budget limit without certifying convergence.
Bayesian `success` and `converged` require a feasible objective threshold.
`useful_completion` separately identifies a finite feasible incumbent after threshold, budget, or no-new-design termination.
`selected_observation_index` associates the returned objective with its original
constraint evidence, available through `selected_constraints`.
Repeated noisy coordinates remain distinct observations. Final qualification
uses this selected row with the effective `constraint_tolerance`.
It does not perform a constraint-only fresh measurement.
The retained `objective_threshold` records the target used for success.

Population methods preserve supplied initial designs, including when callers supply a sampler or request zero generations.
Integer starts are projected before callbacks. Refinement phase and log copies retain structured metadata.

Set `history_limit` to cap selected iteration records after stride thinning.
This applies to Python local, population, constrained, Bayesian, pattern, sampling, and Pareto methods.
Local options separately control endpoint decompositions, line search traces, and derivatives.
Bayesian options separately control per-iteration surrogate and candidate records.
With Bayesian `history_limit=0`, retain no acquisition records while preserving completed iteration counts.
Stop callbacks still receive each current record.

The `log_history_limit` option of `solve` caps retained callback calls while complete counters remain available.
Saved merit policies and pre-step states explain retained plots.
`SamplingResult` retains the complete evaluated sweep separately from iteration history.

By default, sampling rejects supplied points outside the bounds.
For a continuous evaluation sweep, set `outside_points="sweep"` explicitly.
Batch sizes work independently of objective thresholds.
Bayesian methods evaluate each design once by default.
For noisy repeated evaluations, set `allow_repeated_evaluations=True` explicitly.
Normalized constraint output groups use an equality violation weight of 1 by default.
Armijo search accepts equality at the sufficient decrease threshold.
If backtracking fails, the accepted step is zero and the last rejected trial remains separately available.
The unchanged design is the no-motion fallback; it does not satisfy the failed search criterion.

Feasible-start recovery, `solve(..., feasible_start=FeasibleStartOptions())`, attempts to minimize positive inequalities plus squared equalities.
The main solver continues from the returned candidate even if recovery does not reach original constraint feasibility.
The retained auxiliary result evaluates violation as its objective. Its domain feasibility does not certify original residual constraints.
See [`workflow_wrappers.py`](src/designopt/point/workflow_wrappers.py) and [`options.py`](src/designopt/point/options.py) for recovery budgets and evidence.

Bayesian progress views require saved prediction models. Keep `BayesianOptions(retain_surrogates=True)` and suitable iteration history.
Solver history stride and caps limit available states. Plot figure retention controls rendered figures independently.
See [`plotting/bayesian.py`](src/designopt/point/plotting/bayesian.py) for the saved-model learning views.

The Python simplex method scales design movement ranges and constraint rows.
It maintains an explicit constraint basis and one total pivot limit across both phases and cleanup.
Phase I finds a feasible basis. Phase II minimizes the original objective.
It also checks an independent dual lower bound, including residual costs over the movement ranges.
A dual bound gives an independently calculated lower limit on the minimized objective.

The active-set QP solver scales Karush-Kuhn-Tucker (KKT) coordinates and uses a convex dual lower bound.
KKT conditions combine stationarity, feasibility, and multiplier complementarity for constrained optimality.
The solver retains every positive tangent eigenvalue.
Tangent directions preserve active constraint equalities; their eigenvalues measure curvature along independent directions.
Positive curvature bounds residual effects on unbounded coordinates.
A null-space direction has zero quadratic curvature.
A nonzero slope in that direction needs a feasible design bound or produces an unbounded result.

Convexity validation preserves representable subnormal coefficients when forming the symmetric matrix part.
Subnormal coefficients are floating-point values smaller than the smallest normal positive value.
The validator balances diagonal units before checking positive semidefiniteness (PSD).
A PSD matrix has nonnegative quadratic curvature in every direction.
The stored model uses symmetric coefficients so canceling antisymmetric terms cannot corrupt objective evaluations or adapter records.
These effective coefficients can differ from the supplied raw matrix; all solver paths use the stored symmetric model.
Callback-based LP and QP workflows return the recovered coefficient problem, with callback recovery and validation counts.
With `m` movable variables, affine recovery evaluates `m + 1` probe rows and quadratic recovery evaluates `(m + 1)(m + 2)/2` rows.
Read termination evidence before claiming an optimum. Finite sampled callback agreement cannot certify the model globally.
A Pareto archive projected onto two objectives can contain dominated projections when the full problem has more objectives.
Connecting archive points does not certify a continuous frontier or feasible intermediate designs.

The method of moving asymptotes (MMA) supports fixed coordinates.
Sequential quadratic programming (SQP) safeguards indefinite Hessians before passing them to its convex QP subsolver.
Numerical coefficient validation checks finite samples and cannot prove polynomial degree.
See the [point guide](../../docs/point-optimization.md) for effective solver controls, finite-box restrictions, and Python method differences.
