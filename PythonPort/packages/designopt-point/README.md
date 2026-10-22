# designopt-point

`designopt-point` searches for one best design: the variable values that minimize an objective.
This search is point optimization. Install and version this component independently. Import it through `designopt.point`.

After publication, install with `python -m pip install designopt-point`.
From the source workspace, use `uv sync --package designopt-point`.
For the complete package family, including X-Ray and optional workbook and palette support, install `designopt`.
See the [workspace documentation](../../README.md) for development and release procedures.

## The optimization problem

A point optimizer solves this problem:

```text
minimize    f(x)
subject to  c(x) <= 0,   h(x) = 0,   lower <= x <= upper
```

Here `x` is one design vector, `f` is the objective, `c` holds inequality residuals, and `h` holds equality residuals.
A residual is a constraint value. An inequality residual at or below zero satisfies its constraint.
[`OptimizationProblem`](src/designopt/point/problem.py) stores these parts:

- an objective with one scalar column or several objective columns;
- closed variable bounds, which can use outward infinite limits;
- `NonlinearConstraints` for inequality and equality residual callbacks, with acceptance `tolerance` (default `1e-6`);
- `LinearConstraints` for coefficient-form linear inequalities and equalities;
- zero-based `integer_variables` indices, where the first index is 0;
- an optional `EvaluationBudget`, described in [Result signals](#result-signals).

A callback is a supplied function that the solver invokes to evaluate a model or observe a step.
Objective and constraint callbacks receive sample-major design matrices: one design per row and one variable per column.
They return one result row per design. Evaluating several design rows in one call is vectorization.
A constraint callback that returns `None` or `[]` declares that its residual group is absent.
A nonempty objective result needs at least one column, so a constant zero objective returns a real zero explicitly.
The problem keeps the two sources in two fields, `linear_constraints` and `constraints`, exactly as supplied.
`problem.evaluate_constraints(points)` evaluates both: the linear residual columns first, then the nonlinear
columns, each column with the acceptance tolerance of its source. `problem.has_constraints` tells whether either
source exists, and `problem.constraint_tolerance` is the smallest source tolerance. The default tolerance of both
sources is `DEFAULT_CONSTRAINT_TOLERANCE` (`1e-6`) in `designopt.point.problem`.

Several objective columns become one merit value through scalarization.
The selected weights or `EvaluationOptions.scalarizer` define how the objectives compete.
A custom scalarizer applies only to objectives with more than one column.

### Worked example

Minimize the squared distance to `[1, -2]` while keeping `x0 + x1 >= 0`.
Write the constraint in residual form as `c(x) = -(x0 + x1) <= 0`.

```python
import numpy as np
from designopt.point import Bounds, NonlinearConstraints, OptimizationProblem, solve

problem = OptimizationProblem(
    objective=lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] + 2.0) ** 2,
    initial_design=np.array([[0.0, 0.0]]),
    bounds=Bounds([-3.0, -3.0], [3.0, 3.0]),
    constraints=NonlinearConstraints(inequality=lambda x: -(x[:, 0] + x[:, 1])),
)
result = solve(problem, "scipy-minimize")
print(result.converged, result.feasible)  # True True
print(np.round(result.point, 4), round(result.objective_value, 6))  # [ 1.5 -1.5] 0.5
```

The unconstrained minimum `[1, -2]` violates the constraint, so the optimum lies on the line `x0 + x1 = 0`.
The nearest point of that line is `[1.5, -1.5]`, with objective `0.25 + 0.25 = 0.5`.
This analytic answer is a stronger check than the termination status alone.
The `scipy-minimize` solver, also the default of `solve`, runs Sequential Least Squares Programming (SLSQP) here.

### Real input values

Use real numerical inputs and callback outputs. This requirement includes residuals, derivatives, scalarizers, and policy controls.
The validators reject complex arrays before conversion, including complex values inside object arrays and values with zero imaginary parts.
They accept real numeric object arrays.
Validation occurs before conversion because a numeric cast can otherwise discard an invalid imaginary component.
Converting values to the required numeric type is coercion.
Finiteness depends on the boundary. Bounds allow infinite endpoints. Scalarization targets use NaN to omit a term.
A barrier can return positive infinity to exclude a design. NaN is invalid at every response boundary.

## Choose a solver

Call `solve(problem, solver, options=...)`. It selects the implementation named by `solver` and calls it.
This selection is dispatch. Each bundled solver has one name. Case and underscore/hyphen forms of that name are equal.

| Solver names | Bounds | General constraints | Integers | Objective | Retained trace |
| --- | --- | --- | --- | --- | --- |
| `steepest-descent`, `conjugate-gradient`, `quasi-newton`, `modified-newton` | Finite box, projected directions | Merit or penalty terms; final feasibility checked | No | Scalar or scalarized | Accepted iterations and line searches |
| `trust-region`, `limited-memory-bfgs` | Finite box | Merit or penalty terms; final feasibility checked | No | Scalar or scalarized | Model agreement or memory pairs |
| `nelder-mead`, `covariance-matrix-adaptation` | Finite box; fixed variables removed | Rejected | No | Scalar or scalarized | Simplex operations or sampling distribution |
| `augmented-lagrangian` | Finite box | Linear and nonlinear | No | Scalar or sum of objective columns | Inner solves, multipliers, penalty, optimality residuals |
| `slp`, `sqp`, `mma` | Finite box | Linear and nonlinear | No | Scalar or scalarized | Subproblems and constraint linearizations |
| `gauss-newton`, `levenberg-marquardt` | Unbounded | Rejected by the problem type | No | Half sum of squared residuals | Linearizations, trials, damping |
| `genetic-algorithm`, `differential-evolution`, `particle-swarm` | Finite box | Merit or penalty terms; final feasibility checked | Yes | Scalar or scalarized | Population per iteration |
| `pattern-search` | Finite box | Feasibility-aware polling | No | Scalar | Polls and accepted iterations |
| `sampling` with generated points | Finite box | Best feasible sample | Yes | Scalar or scalarized | Batches and evaluated rows |
| `sampling` with explicit `points` | In-box by default; explicit outside sweep | Best feasible sample | Yes, projected | Scalar or scalarized | Every evaluated row |
| `pareto-search` | Finite box | Feasible archive | Yes | Vector | Population and archive |
| `bayesian` | Finite box | Feasibility-aware acquisition and selection | No | Scalar | Fitted surrogate and evaluated points |
| `scipy-minimize` | Method-dependent | Method-dependent | No | Scalar | Callback iterations |
| `scipy-differential-evolution` | Finite box | Supported SciPy constraints | Yes | Scalar | Callback iterations |

Integer-capable solvers project integer variables before every evaluation. Continuous-only solvers reject integer metadata.
For infinite bounds, choose a compatible SciPy local method.
Dispatch rejects unsupported bound or constraint capabilities before objective evaluation.

Every bundled solver takes one options record. The two SciPy adapters use these records from [`adapters.py`](src/designopt/point/adapters.py):

- `ScipyMinimizeOptions(method="SLSQP", scipy_options={...}, gradient=..., hessian=..., history_limit=..., retain_backend_result=True)`.
  `method` selects the `scipy.optimize.minimize` method. `scipy_options` is its method-specific `options` mapping, for example `{"maxiter": 50, "ftol": 1e-10}`.
- `ScipyDifferentialEvolutionOptions(rng=..., scipy_options={...}, history_limit=..., retain_backend_result=True)`.
  `rng` is the random generator of the population draws: a NumPy `Generator`, an integer seed, or `None`. `scipy_options` holds the keyword arguments of `scipy.optimize.differential_evolution`, for example `{"maxiter": 50, "popsize": 15}`.

For example, `solve(problem, "scipy-minimize", options=ScipyMinimizeOptions(method="Powell"))` runs Powell's method.
Two runs with equal seeds, such as `ScipyDifferentialEvolutionOptions(rng=5)`, return the same design.

Use `list_solvers(problem_family="scalar")` to discover bundled methods without running a solver.
Use `describe_solver("genetic-algorithm")` to read the description of one solver.
Each immutable `SolverSpec` contains the solver name, options import reference, integer support, and problem family.
`solve` imports the implementation module of a `SolverSpec` only when it selects that spec, so a custom spec can name a module that nothing has imported yet.
Importing the package root `designopt.point` already imports every bundled solver.
A caller can pass a `SolverSpec` directly to `solve` for a small extension without changing a shared solver list.
See [`workflow_dispatch.py`](src/designopt/point/workflow_dispatch.py) for these discovery operations.

A custom solver callable is also accepted. `solve` calls it as `solver(problem)`, or as `solver(problem, options=options)` when `options` is not `None`.
The solver must return a normalized result. It receives the problem with counted callbacks, so the result reports the objective and constraint rows that the solver caused.
To use a solver with another parameter list, pass a closure or a `functools.partial` object that receives the problem and calls the solver.
Dispatch never inspects the solver's parameter list, so a wrapped solver receives the same arguments.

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
[test_point_gradient_methods.py](tests/test_point_gradient_methods.py) checks quadratic steps against manually calculated endpoints.
It also checks restart and curvature update decisions.

Steepest descent, conjugate gradient, quasi-Newton, and modified Newton stop when the objective changes by at most `LocalOptions.objective_tolerance` (default `1e-6`).
A small change measures progress only, so the solver then computes one more gradient `g` at the accepted design `x`.
It reports `CONVERGED` only when the projected gradient norm `max|x - clip(x - g, lower, upper)|` is at most `gradient_tolerance` (default `1e-6`).
Otherwise it reports `STALLED`, which is not a success.
The projected gradient is zero exactly when the bounds permit no first-order descent, which is first-order stationarity for a box.
`trust_region` and `limited_memory_bfgs` use the same measure and tolerance.
The tolerance is absolute. Finite-difference gradients carry rounding noise of about `eps * |f| / h`, where `h` is the probe step.
For a large objective magnitude, raise `gradient_tolerance` or supply `gradient_function`.
Conjugate gradient keeps the unnormalized projected direction for its Fletcher-Reeves recurrence.
`normalize_direction=True` rescales only the copy passed to the line search.
With the default golden-section search or an exact search, the iterates are then the same in exact arithmetic.

Each `GradientIteration` of these four methods records `descent_fallback`. It is `True` when the bound-projected
method direction was not a descent direction, so the step used the projected negative gradient instead. For example,
modified Newton with `check_positive_definite=False` on a concave objective gives an uphill Newton direction.
The four methods reuse the current objective value: the finite-difference gradient and the golden-section search
make no extra call at the current design.

Compare a line search with `trust_region`.
The trust-region method can reject a trial and shrink its radius when predicted quadratic improvement is inaccurate.
A rejected trial keeps the design, so the next trial reuses its Hessian. A new Hessian is computed only after an
accepted step.
`limited_memory_bfgs` stores a short history of displacement and gradient-change pairs instead of a dense inverse Hessian.
Its two-loop recursion computes a direction from those pairs.
This implementation uses projected limited-memory BFGS (L-BFGS). It differs from the distinct L-BFGS-B algorithm.
Direction normalization scales components before it computes their norm.
This prevents finite tiny or large gradients from disappearing through norm arithmetic.
If an accepted step cannot change the represented coordinates, steepest descent, conjugate gradient, quasi-Newton, and modified Newton return `NO_REPRESENTABLE_PROGRESS`.
A zero projected direction at an exact stationary or bounded minimum remains a successful stop.

For derivative-free optimization, inspect the reflection, expansion, and contraction decisions in `nelder_mead`.
Then inspect the sampling distribution and evolution paths in `covariance_matrix_adaptation`.
An evolution path accumulates successive mean movements to guide later sampling.
Both methods require finite box bounds, remove fixed coordinates from the search, and reject general constraints.
Nelder-Mead uses a geometric simplex of trial designs.
The linear programming (LP) method named `simplex` instead pivots a coefficient model between feasible bases.
A basis selects variables determined by the constraint equations. A pivot exchanges one selected variable.
Pattern search polls coordinate directions on an adaptive mesh. It retains every poll, mesh size, objective, and violation.

Compare `augmented_lagrangian` with `penalty_barrier` to inspect the effect of multiplier updates.
The augmented Lagrangian outer records retain the inner solve, original objective, multiplier changes, and three residual checks.
These checks measure feasibility, stationarity, and complementarity. All three must pass for success.
Stationarity means that no feasible first-order direction can decrease the objective.
Projected stationarity uses the updated Lagrangian gradient to test descent directions allowed by the box.
Complementarity requires each inequality residual times its multiplier to vanish, so an inactive inequality has a zero multiplier.
Feasibility, stationarity, and complementarity together are the Karush-Kuhn-Tucker (KKT) conditions.
This first-order check does not prove a local minimum.

`penalty_barrier` uses differential evolution for its subproblems by default.
It is robust but costly; for smooth problems, pass `base_optimizer=quasi_newton`.
With penalty factor `c > 0`, the merit adds `c * barrier + penalty / c`.
Increasing `c` strengthens barriers and weakens penalties; zero disables both additions.
Barrier mode (`barrier=True`) requires a base optimizer with `supports_infinite_objective = True`.
`differential_evolution` sets this attribute. A wrapper, such as `functools.partial`, must set it itself.
Custom penalties return finite arrays that match the residual shapes; barriers can also return positive infinity.
The merit rejects NaN and negative infinity. Vector objectives are scalarized per row before the penalty is added.
Each penalty iteration retains `inner_result`. Inner stops and numerical failures propagate to the outer status.

Sequential linear programming (SLP) and sequential quadratic programming (SQP) solve a sequence of local models.
Each model is a linear program or a quadratic program (QP) of the linearized problem.
SQP shifts indefinite Hessians before passing them to its convex QP subsolver.
SQP reports an infeasible linearized subproblem as `NO_FEASIBLE_STEP`. This status does not prove nonlinear infeasibility.
The method of moving asymptotes (MMA) keeps fixed coordinates fixed with finite reciprocal denominators.
Actual objective and residual evaluations and the final stationarity check decide the returned convergence signal.

Direct sampling evaluates generated or supplied designs and keeps the best feasible sample.
By default, it rejects supplied points outside the bounds.
Set `SamplingOptions(outside_points="sweep")` to evaluate continuous outside points without clipping.
Supplied `points` override `max_evaluations`; integer points are projected to the integer lattice.
`batch_size` controls callback batches independently of the objective threshold.
Bayesian optimization fits a Gaussian process (GP) surrogate and evaluates each design once by default.
For noisy repeated evaluations, set `allow_repeated_evaluations=True` explicitly.
The compact point GP keeps hyperparameter fitting off by default (`fit_hyperparameters=False`).
Its public predictions default to response uncertainty, which includes observation noise.
Request `uncertainty_kind="latent"` for noise-free process uncertainty.
Expected improvement and probability of improvement request latent uncertainty explicitly.
Expected improvement is the default acquisition; pass `acquisition_function=probability_of_improvement` for
probability of improvement. Both use the standard normal distribution function and density in closed form
(`scipy.special.ndtr` and `exp(-z**2 / 2) / sqrt(2 * pi)`).
The GP measures distances in raw design units with one length scale (default 1). Choose design units, or set
`kernel_length_scale`, so that one unit is a meaningful feature size of the objective.
Surrogate constraints use predicted means during acquisition; actual residuals decide final feasibility.
This mean policy supplies no probabilistic feasibility certificate.

The [decision-history example](../../examples/simple_examples/inspect_optimization_decisions.py) runs seven of these methods on known problems.
It prints selected decisions for comparison.

Use `from designopt.point import conjugate_gradient` in short examples.
Internal code imports definitions from their owning module, such as `designopt.point.methods.conjugate_gradient`.
The previous organization has no forwarding modules.
Method-specific options and records stay beside their solver. `options` and `results` contain shared definitions only.
Importing `designopt.point` imports every listed name directly. This is an eager import, and it does not import Matplotlib.
Python imports a package before its submodules, so an import of any `designopt.point` submodule also runs this eager import.
Plot functions and plot options are available only from [`designopt.point.plotting`](src/designopt/point/plotting), so a numerical import never pays for the plotting library.
`BayesianOptimizationResult` lives in `designopt.point.results`, because the accounting boundary checks every
result against it. The accounting module therefore does not depend on the Bayesian method module, and the two modules form no import cycle.
`MappedOptimizationResult` and `ResponseRecord` live in `designopt.point.workflow_mapping`.

## Least-squares problems

`gauss_newton` and `levenberg_marquardt` require [`LeastSquaresProblem`](src/designopt/point/least_squares.py).
They exploit the residual vector instead of differentiating a precomputed scalar sum of squares.
Define `LeastSquaresProblem(residual=..., initial_design=..., jacobian=...)`.
The residual callback maps `(n_samples, n_variables)` to `(n_samples, n_residuals)`.
The optional Jacobian takes one design vector and returns `(n_residuals, n_variables)`.
A Jacobian stores residual derivatives in rows and design variables in columns.
Both methods minimize `0.5 * sum(residuals**2)` over unconstrained continuous variables.
They have no design bounds and no `evaluation_budget`: `LeastSquaresProblem` holds neither, and no accounting
boundary wraps them. `max_iterations` limits their work. Their results report `elapsed_seconds` for their own loop.

Call `solve(problem, "gauss-newton")` or `solve(problem, "levenberg-marquardt")`, or call either method directly.
`solve` rejects an ordinary `OptimizationProblem` for a residual solver; objective columns are never reinterpreted as residuals.
Call custom residual solvers directly. `to_optimization_problem()` exposes the scalar cost with unbounded variables.

Compare the Gauss-Newton step with the damped Levenberg-Marquardt (LM) step and inspect rejected trials.
Each record identifies the retained endpoint and the last trial separately. `final_residuals` belongs to the final design.
These separate states explain the local model even when a trial is rejected.
Success means that a stopping criterion was met.
A small objective gradient can occur with nonzero residuals; stationary least squares does not require an exact residual solution.

## Workflow options of solve

Four independent workflow options add a policy around a named scalar or Pareto solver. Each option is off by default.
The solver itself runs unchanged. Custom and residual solvers reject these options.

- `log_evaluations=True` records every objective and nonlinear constraint call in `objective_log` and `constraint_log`.
  `ObjectiveLogger` and `ConstraintLogger` retain the exact call history. For a direct solver call, pass the logger as the objective and `ConstraintLogger.logged_constraints` as the nonlinear constraints.
  `log_history_limit` caps the retained calls of both logs; the full row counters remain.
  It is `None` (keep every call) or a nonnegative integer; zero keeps no call, as `history_limit=0` does in the
  SciPy adapters.
  The loggers keep the callback layout: a `combined` callback stays one combined callback, and separate `inequality` and `equality` callbacks stay separate.
  Each user callback therefore runs as often as without logging, so logging changes neither the returned design nor the counts, and `counts.constraints` reports the user-callback rows.
  `constraint_log` has one entry per user-callback call. An entry of a separate callback holds only the residuals of its own group and `None` for the other group.
  `constraint_log.inequality` aligns with `constraint_log.inequality_samples`, and `constraint_log.equality` with `constraint_log.equality_samples`.
- `feasible_start=FeasibleStartOptions()` replaces an infeasible start before the solver runs.
  A scalar solver starts from the first feasible initial row.
  Otherwise recovery minimizes positive inequalities plus squared equalities from the least violated row.
  Continuous problems use SLSQP. Integer problems use SciPy differential evolution.
  The recovery uses the `rng` of the solver options when `FeasibleStartOptions` has no `rng`.
  `solve` converts that `rng` into one Generator before the run, so the recovery and the solver advance the same generator and one integer seed reproduces both phases.
  A Pareto solver keeps its initial population only when every row is feasible.
- `return_best_feasible=True` returns the best feasible design among the start, the retained history, and the final design.
  A candidate is feasible when its residuals meet their tolerances and it lies in the domain: inside the bounds, with integer values for integer variables.
  It applies when that design improves the result or replaces an infeasible final design, for example a sampling sweep point outside the bounds. It applies to scalar solvers.
  A returned earlier design has status `BEST_FEASIBLE_SELECTED`; `solver_status` keeps the solver termination.
  See [Result signals](#result-signals).
- `refinement="scipy-minimize"` runs a second scalar solver from the design that the first solver returns.
  For example, `solve(problem, "pattern-search", refinement="scipy-minimize")` seeds SLSQP with the pattern-search result.
  `refinement_options` sets the options of the second solver, for example `ScipyMinimizeOptions(scipy_options={"maxiter": 50})`. The other workflow options apply to both phases.
  The returned `SequentialOptimizationResult` retains both phase results, their histories, and merged logs.
  Its `evaluation_options` are those of the refinement phase, so its `merit_function` matches its `objective_value`.
  `log_history_limit` also caps the merged logs.

Recovery is an attempt, not a feasibility certificate.
The main solver continues from the recovered design even when recovery does not reach constraint feasibility.
The retained `feasibility_result` evaluates violation as its objective.
Its domain feasibility does not certify the original residual constraints.
With recovery or best-feasible selection, the counts include recovery work, selection checks, and one final constraint check.
`FeasibleStartOptions.evaluation_budget` limits recovery separately from the problem budget.
See [`workflow_wrappers.py`](src/designopt/point/workflow_wrappers.py) and [`options.py`](src/designopt/point/options.py) for recovery budgets and evidence.

`nonlinear_constraint_violation` computes the positive inequality violation plus the squared equality violation.
Its `equality_penalty_factor` defaults to 1, applied after the caller normalizes each constraint group.
Explicit nonnegative factors, including zero, remain supported.

## Mapped workflows

`optimize_quantities_of_interest` optimizes quantities derived from a bottom-up mapping. It shares one cached response between objectives and constraints.
`optimize_performance_score` minimizes the deficit score of the performance requirements and treats physical deficits as inequalities.
Mapping responses and evaluator results follow the [core result contract](../designopt-core/README.md#evaluator-and-mapping-results).
`optimize_performance_score` requires deficits, so a measure result raises `TypeError`.

Mapped workflows require exactly one initial design, as a vector or one-row matrix.
Population solvers generate candidate batches from this design and the supplied bounds.
Fixed coordinates retain their initial values. See [`workflow_mapping.py`](src/designopt/point/workflow_mapping.py).

Mapped responses keep inactive `-inf` and rejected `+inf` values as raw evidence.
The solver receives finite values instead: `finite_solver_residuals` replaces `-inf` with -1 and `+inf` with +1, then applies the positive physical weight.
For example, a physical weight of two turns an inactive `-inf` deficit into -2.
A rejected row uses the objective placeholder one.
A separate unweighted inequality, +1 for a rejected row and -1 otherwise, preserves rejection even when a custom mapper omits that response.
Final qualification always rejects a raw `+inf` row.
These finite placeholders keep the solver arithmetic defined; the raw response stays authoritative.

Quantity mappers receive performance and physical-feasibility matrices, rather than design coordinates.
Both matrices contain the same usable sample rows. Rejected model rows are omitted before mapping.
Multiple objective columns keep the scalarization of the selected solver.
Mappers must accept `(0, k)` response batches, so that an entirely rejected first batch can discover the output width.
Once a width is known, an entirely rejected batch does not invoke that mapper.
The performance score has a known width of one, so it needs no empty query.
The latest response uses an exact coordinate index to reuse uniquely identified observations without new model work.
Equal signed zeros identify the same coordinate. Duplicate cached rows require reevaluation when their observation is ambiguous.

## Linear and quadratic programs

[`program_models.py`](src/designopt/point/program_models.py) defines coefficient models for LP and QP.
`QuadraticProgram` and `QuadraticCoefficients` use `x.T @ Q @ x + c.T @ x + constant`, so the Hessian is `Q + Q.T`.
The standard `ProgramCoefficients` objective instead uses `0.5 * x.T @ Q @ x`.
`QuadraticProgram.from_coefficients(coefficients, bounds)` converts between the two conventions; `LinearProgram.from_coefficients` handles affine records.
An affine function is a weighted sum of variables plus a constant.

| Solver | Entry point | Bounds | Retained evidence |
| --- | --- | --- | --- |
| SciPy HiGHS LP | `solve_linear_program` | Finite or infinite | Backend status; no pivot tableaux |
| Python two-phase simplex | `simplex` | Finite lower bounds | Every pivot as a `SimplexIteration` |
| Active-set convex QP | `solve_quadratic_program` | Box | Active set, multipliers, optional iteration records |

`LPBackendOptions` configures HiGHS: `method` (`"highs"`, `"highs-ds"`, or `"highs-ipm"`), `max_iterations` (default 100), and validated `backend_options`.
SLP forwards this same policy. `SimplexOptions` belongs to the Python simplex: `max_iterations` (default 100) and `tolerance` (default `1e-10`).

Both LP solvers return `slack_values` in one layout: `b - A @ x` for each inequality row, then `x - lower` and `upper - x` for each variable.
A nonnegative entry means that its row or bound holds; an infinite bound gives an infinite entry.
`phase_one_status` and `phase_two_status` come only from the Python simplex.
HiGHS reports one status for the whole solve, so its phase statuses are `None`, which means unavailable.

The Python simplex stores the problem in a tableau, the table of constraint and objective coefficients.
Phase I finds a feasible basis. Phase II minimizes the original objective. One pivot budget covers both phases and the artificial-basis cleanup.
It scales each design coordinate by a finite movement range and scales the constraint rows.
Small slopes across wide coordinates therefore keep their full objective contribution.
Every positive nonbasic reduced cost leads to a pivot or a budget or unbounded outcome; no fixed cutoff suppresses it.
Before it reports `OPTIMAL`, it checks an independent dual lower bound, including residual costs over the movement ranges.
A dual bound is an independently calculated lower limit on the minimized objective. Pivot designs and objectives remain in caller units.

The active-set QP solver scales KKT coordinates and uses a convex dual lower bound.
It reports mathematical QP infeasibility as `INFEASIBLE`.
The solver retains every positive tangent eigenvalue.
Tangent directions preserve active constraint equalities; their eigenvalues measure curvature along independent directions.
Positive curvature bounds residual effects on unbounded coordinates.
A null-space direction has zero quadratic curvature.
A nonzero slope in that direction needs a feasible design bound or produces an unbounded result.
`save_tableau` retains accepted iterates, and `print_tableau` prints active-set diagnostics. Neither is a simplex tableau.

Convexity validation preserves representable subnormal coefficients when forming the symmetric matrix part.
Subnormal coefficients are floating-point values smaller than the smallest normal positive value.
The validator balances diagonal units before checking positive semidefiniteness (PSD).
A PSD matrix has nonnegative quadratic curvature in every direction.
The stored model uses symmetric coefficients so canceling antisymmetric terms cannot corrupt objective evaluations or adapter records.
These effective coefficients can differ from the supplied raw matrix; all solver paths use the stored symmetric model.

### Recover coefficients from callbacks

[`coefficients.py`](src/designopt/point/coefficients.py) recovers affine, quadratic, and standard-form program coefficients from callbacks.
Callbacks receive sample-major designs `(n_samples, n_variables)` and return `(n_samples, n_outputs)`, including one column for a scalar output.
The returned coefficients are output-major:

| Record field | Shape |
| --- | --- |
| `AffineCoefficients.linear` | `(n_outputs, n_variables)` |
| `AffineCoefficients.constant` | `(n_outputs,)` |
| `QuadraticCoefficients.quadratic` | `(n_outputs, n_variables, n_variables)` |

For output `j`, the quadratic model is `x.T @ quadratic[j] @ x + linear[j] @ x + constant[j]`.
The quadratic matrix is symmetric. Its two off-diagonal terms together define each cross term.
With `m` movable variables, affine recovery evaluates `m + 1` probe rows and quadratic recovery evaluates `(m + 1)(m + 2)/2` rows.

`CoefficientProbeOptions(bounds=..., center=..., scale=...)` declares a physical callback domain.
Finite intervals use midpoint and half-width probes. Recovered coefficients remain in original coordinates.
Fixed coordinates stay fixed and receive zero coefficients, because the domain cannot resolve them.
Without a domain, low-level extraction keeps origin and unit probes.
`batch_size` (default 256) limits rows per callback call, and `retain_probes=False` omits the probe evidence.
Batching does not change coefficient axis meanings.
Program extraction accepts separate objective and constraint evaluation adapters; `evaluation_adapter` is the shared default.
The callback-based `optimization_linear_programming` and `optimization_quadratic_programming` return the recovered coefficient problem with recovery and validation counts.
Numerical validation checks agreement at finite sample points. It cannot certify the polynomial degree of an arbitrary callback.
Use coefficient-form LP and QP models when the coefficients are already known.

## Supply collaborators

Local methods accept caller-supplied gradient, Hessian, line-search, conjugacy-coefficient, and convergence functions where they apply.
SLP and SQP accept derivative, line-search, and LP or QP subproblem solvers. MMA accepts derivative, convergence, and reciprocal-subproblem solvers.
Population methods accept population samplers and convergence criteria, with an optional mapping of options.
Bayesian optimization accepts samplers, acquisition functions, acquisition optimizers, exploration updates, and model trainers.
The model trainer returns the compact point `GaussianProcess`. Plotting accepts any object with the smaller prediction interface.
`ScipyMinimizeOptions` accepts single-point `gradient` and `hessian` functions, and `scipy_minimize` forwards them to supporting SciPy methods.
Iterative methods accept `stop_callback`. It receives each completed iteration record and returns `True` to stop.
It sees every iteration, independently of history retention.

The call layouts differ by method family. Keep the selected method's layout when you supply a collaborator.

| Collaborator | Call and returned value |
| --- | --- |
| Local `gradient_function` (steepest descent, conjugate gradient, quasi-Newton, modified Newton, trust region, L-BFGS, SLP, SQP, MMA, penalty) | `gradient_function(scalar, point)` returns a finite vector of length `n_variables`. A callback that needs a finite-difference step captures it from its own scope. |
| SLP, SQP, or MMA `jacobian_function` | `jacobian_function(problem, point)` returns `(inequality_jacobian, equality_jacobian)`. |
| Population `convergence_function` | `convergence_function(state, **convergence_options)` returns a Boolean stopping decision. |
| Genetic-algorithm `crossover_function` | `crossover_function(parent_one, parent_two, rng, fitness_one=..., fitness_two=..., **options)` returns two child matrices. `rng` is the Generator of the run. |
| Bayesian `sampling_function` | `sampling_function(bounds, count, rng, phase)` returns a sample-major design matrix. `phase` is `"initial"` or `"trial"`. |
| Sampling `sampling_function` | `sampling_optimization(problem, sampling_function=..., sampling_options=...)` calls `sampling_function(problem, remaining_count, rng, sampling_options)`, which returns `remaining_count` design rows. `SamplingOptions` holds no sampler. |

`point` is an independent copy of one design vector.
A local gradient differentiates the evaluator scalar, including scalarization and constraint terms.
A constrained-method gradient differentiates the scalarized objective; constraint derivatives use the separate Jacobian.
Jacobian arrays have shapes `(n_inequalities, n_variables)` and `(n_equalities, n_variables)`.
An absent constraint group returns shape `(0, n_variables)`.
These separate groups let constrained methods construct their linearized constraints explicitly.
Crossover operators receive paired `(n_pairs, n_variables)` parent matrices and `(n_pairs,)` fitness vectors.
They return finite child matrices of the same shape.

A population convergence criterion receives one read-only `PopulationState` record per generation.
It holds the one-based `iteration` and the current and previous best candidate, best objective, population, and population objectives.
A previous state is `None` when it is unavailable.
`population_objective_range` compares the largest and smallest current objectives.
`best_objective_change` compares the best objectives of successive generations.
A supplied criterion replaces the default objective-range test, so `population_tolerance` is not used.

A custom line search must return a finite accepted step within the admissible segment, with a 32-epsilon roundoff allowance.
An incomplete search can still provide a usable accepted point; rejected trials remain separate.
Use Python closures and `functools.partial` when a callback needs configuration.
A closure retains surrounding variables. `functools.partial` fixes selected arguments in a reusable function.

## Finite-difference derivatives

Native derivative-based methods estimate each missing derivative with [`differentiation.py`](src/designopt/point/differentiation.py).
Each derivative uses three probes per design variable.
Variable `i` uses the step `h = relative_step * max(1, |x_i|)`.
The functions default to `relative_step = sqrt(eps)`, about 1.5e-8, for gradients and Jacobians, and `cbrt(eps)`, about 6.1e-6, for Hessians.
Here `eps` is the float64 machine epsilon. An interior variable uses central differences:

```text
f'(x)  ~ (f(x + h) - f(x - h)) / (2 h)
f''(x) ~ (f(x + h) - 2 f(x) + f(x - h)) / h**2
```

Near a bound, the probes `(x, x + h, x + 2 h)` or `(x - 2 h, x - h, x)` stay inside the box, and `h` shrinks to half the available span.
A fixed variable has zero derivatives. Mixed Hessian entries multiply the first-derivative weights of two variables.
The weights use the offsets of the rounded probe coordinates, so they match the points that the callback evaluates.
A gradient or Jacobian evaluates the callback once at `x` and twice for each variable that is not fixed.
A one-sided stencil reuses the value at `x` for its probe at `x`.
`finite_difference_jacobian(..., value_at_point=...)` takes a known value at `x` and then makes no callback there.
SLP, SQP, MMA, and the final stationarity check estimate the inequality and equality Jacobians in one sweep.
Each probe design calls each constraint callback once.
A smaller step reduces the truncation error but increases the rounding error from the callback values.

Method options set other steps. SLP, SQP, MMA, and penalty options take one `designopt.point.DerivativePolicy` for gradient, Jacobian, and Hessian relative steps.
The policy is defined in `designopt.point.differentiation`, next to the bounded stencils that use its steps.
`LocalOptions` and `TrustRegionOptions` expose `hessian_step` for the modified Newton and trust-region methods.
The augmented Lagrangian `gradient_step` defaults to 1e-6.
Quasi-Newton and SQP expose the BFGS `curvature_tolerance`, default 1e-12; it rejects an update with too little curvature.

SLP, SQP, MMA, and penalty options also take `StationarityOptions` for the final first-order check.
This check solves a small LP over the linearized feasible directions, each coordinate bounded by `radius` (default 1).
Omitted tolerances use `max(sqrt(constraint_tolerance), 1e-6)` for acceptance and `max(constraint_tolerance, 1e-8)` for active inequalities.
When a problem combines linear and nonlinear sources, `constraint_tolerance` is the smaller source tolerance.
A looser source therefore cannot make a row of a stricter source active or relax the acceptance.
The cost: a row of the looser source that lies inside its bound by more than the stricter tolerance counts as inactive, so the check can reject a design that the looser tolerance alone would accept.
`linear_program_options` configures the HiGHS solver of that LP. Final verification keeps the selected analytic derivative providers.
The check depends on derivative accuracy, so it does not certify a local minimum.

The supported numeric domain is ordinary engineering magnitudes in double precision.
The formulas use their plain form. They do not rescale steps or sums that leave the float64 range.
A stencil raises `ValueError` that names `relative_step` and the design variable in two cases.
In the first case, three distinct finite probes do not fit inside the bounds. A box one floating-point spacing wide is an example.
In the second case, `h**2` is not a normal float64 number, which is finite and at least about 2.2e-308.
A derivative that is not finite raises `ValueError` that names its entry.

## Read iteration records

Point results share `OptimizationResult` and immutable `IterationRecord` records.
Each method family adds meaningful fields instead of an untyped dictionary.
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
One design dominates another when no objective is worse and at least one is better.
The Pareto archive retains feasible designs that no other compared design dominates.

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

Line-search records keep bracketing, sectioning, and sufficient-decrease backtracking as distinct mechanisms.
Armijo backtracking accepts a step at exact equality with the sufficient-decrease threshold.
If backtracking fails, it returns the accepted step zero with `converged=False`.
`last_rejected_trial` separately keeps the last evaluated rejected design and value.
The unchanged design is a no-motion fallback; it does not satisfy the failed search criterion.
Plots label that point as a fallback without changing the zero step.
Records prevent field reassignment and retain independent, read-only numerical copies.
These protected values are immutable snapshots. Unsupported supplied objects can remain shared.

## Random generators and replay

Every stochastic method has the options field `rng`: a NumPy `Generator`, a nonnegative integer seed, or `None`.
These methods are differential evolution, the genetic algorithm, particle swarm, covariance matrix adaptation, Bayesian optimization, Pareto search, pattern search with `randomize_poll=True`, sampling optimization with generated points, and SciPy differential evolution.
The solver converts `rng` with `numpy.random.default_rng`. A Generator is used directly and advances with each solve.
An integer seed creates a new generator at each solve, so repeated solves with the same options give the same result. `None` draws fresh operating-system entropy.
A seed is an integer that sets the initial state of a new generator.

Each stochastic result records `initial_rng_state`: the `bit_generator.state` of its generator before the first draw.
A bit generator is the NumPy object that produces the raw random bits of a `Generator`.
The record lets you replay an unseeded run:

```python
bit_generator = getattr(np.random, result.initial_rng_state["bit_generator"])()
bit_generator.state = dict(result.initial_rng_state)
replay = differential_evolution(
    problem, options=dataclasses.replace(options, rng=np.random.Generator(bit_generator))
)
```

This replay is exact only when every draw comes from that bit state.
A step that spawns a child generator draws from the seed sequence of the generator, which the bit state does not record.
SciPy quasi-Monte Carlo samplers spawn children: Latin-hypercube sampling, and the `"sobol"` and `"halton"` initial populations of SciPy differential evolution (`scipy_options["init"]`).
Replay such a run with a full copy of the generator made before the solve, `designopt.core.sampling.copy_generator(rng)`, or with the same integer seed.
`copy_generator` copies both the seed sequence and the bit state. `copy.deepcopy(rng)` keeps the seed sequence only with NumPy 2.0 and later.
A deterministic method records `None`. A nested result, such as `inner_result`, `search_result`, `refinement_result`, or `feasibility_result`, records its own state.

## Result signals

`status` states why a run stopped. Read it together with `success`, `converged`, `feasible`, and `budget_exhausted`.

| Signal | Meaning |
| --- | --- |
| `CONVERGED`, `OPTIMAL` | The method's convergence criterion or optimality certificate holds; `converged` is `True`. |
| `OBJECTIVE_THRESHOLD` | A feasible objective reached the requested threshold. |
| `MAX_ITERATIONS`, `MAX_EVALUATIONS` | An iteration or evaluation budget ended the run; `budget_exhausted` is `True`. |
| `INFEASIBLE` | The run returned no feasible design. Only the LP and QP solvers certify mathematical infeasibility. |
| `UNBOUNDED` | The objective decreases without bound. |
| `NO_FEASIBLE_STEP` | The method found no acceptable step before stationarity. Nonlinear infeasibility is not proved. The uses are listed below. |
| `NO_REPRESENTABLE_PROGRESS` | An accepted step could not change the represented coordinates. |
| `STALLED` | Steepest descent, conjugate gradient, quasi-Newton, or modified Newton met its stop rule (the objective-change rule or a supplied `convergence_function`), but the projected gradient exceeded `gradient_tolerance`. The design is not certified stationary. |
| `NUMERICAL_ERROR` | A numerical operation failed. |
| `STOPPED` | A stop callback requested termination. |
| `BEST_FEASIBLE_SELECTED` | `return_best_feasible=True` returned an earlier feasible design instead of the final solver design. `success` is `False`, because the solver did not stop at that design. |

`NO_FEASIBLE_STEP` has these uses. In each case the method could not continue, and the design is not certified.

- Steepest descent, conjugate gradient, quasi-Newton, and modified Newton: the line search failed and returned a zero step.
- `limited_memory_bfgs`: the Armijo search found no improving feasible step.
- `trust_region`: the trust radius fell below `minimum_radius`, or only roundoff-sized bound motion remained.
- `gauss_newton` and `levenberg_marquardt`: the residual linearization gave no descent direction, backtracking found no sufficient decrease, or the step or damping stagnated at a nonstationary residual gradient.
- `sequential_linear_programming`: no feasible linearized step was found within the move-limit retries.
- `sequential_quadratic_programming`: the quadratic subproblem was infeasible.
- `method_of_moving_asymptotes`: the SciPy reciprocal subproblem solve did not converge.
- SLP, SQP, MMA, and `penalty_barrier`: the objective stagnated, but the final first-order check found a linearized feasible descent direction.
- `bayesian_optimization`: the acquisition returned no unevaluated design.
- `scipy_minimize` with SLSQP: SciPy exit mode 8, a positive directional derivative in its line search.

`scipy_minimize` translates the numeric SciPy status code of each method, not its message text.
A SciPy work limit gives `MAX_ITERATIONS` or `MAX_EVALUATIONS`, so `budget_exhausted` is `True`:

- Nelder-Mead and Powell: the `maxfev` limit gives `MAX_EVALUATIONS` and the `maxiter` limit gives `MAX_ITERATIONS`.
- TNC: the `maxfun` limit gives `MAX_EVALUATIONS`.
- L-BFGS-B: one SciPy code covers both limits. SciPy tests `maxiter` first, so `nit >= maxiter` gives `MAX_ITERATIONS`; otherwise the `maxfun` limit gives `MAX_EVALUATIONS`.
- COBYLA: `maxiter` limits the function evaluations. Its limit code is 2 before SciPy 1.16 and 3 from SciPy 1.16, and each code has another meaning in the other version. So code 2 or 3 gives `MAX_EVALUATIONS` only when `nfev` reached `maxiter`.
- COBYQA: the `maxfev` limit gives `MAX_EVALUATIONS` and the `maxiter` limit gives `MAX_ITERATIONS`.
  The COBYQA initialization reports the `maxiter` code, with `nit = 0`, also when `maxfev` stops it. So that code with `nit = 0` gives `MAX_EVALUATIONS` when `nfev` reached `maxfev`.
- SLSQP, trust-constr, and BFGS: the iteration limit gives `MAX_ITERATIONS`.

An unknown code gives `STOPPED`; `backend_result` keeps the SciPy status and message.
`scipy_differential_evolution` reports `MAX_ITERATIONS` when its `maxiter` generation limit ends the run.

`solver_status` keeps the termination of the solver run after the final feasibility check.
It equals `status` unless best-feasible selection returned an earlier design.
For example, a solver that converges to a design that violates the constraints has `solver_status` `INFEASIBLE`.
If selection then returns a feasible start, `status` is `BEST_FEASIBLE_SELECTED` and `feasible` is `True`.

`success` uses each method's documented criterion. `feasible` reports verified final bound and residual feasibility.
`None` means that the route did not verify feasibility.
A finite `point` alone does not certify convergence. A penalized `objective_value` is a merit value and can differ from the physical objective.
A small objective change, collapsed population, or small polling mesh can satisfy a stopping rule without proving global optimality.
Inspect the status, constraint residuals, and bounds before you use a design.

Steepest descent, conjugate gradient, quasi-Newton, and modified Newton stop on a small objective change.
They report success only when the projected gradient at the returned design is also within `gradient_tolerance`; otherwise they report `STALLED`.
Trust-region Newton and projected L-BFGS stop on the projected gradient directly.
Nelder-Mead and CMA-ES use point-spread and objective-spread criteria, the population methods use objective spread, and pattern search uses its mesh size.
All of these also require final feasibility.
An iteration or evaluation budget stop is never a success.
Sampling and Pareto search report `success` only for `OBJECTIVE_THRESHOLD` and archive-stall `CONVERGED`, respectively.
After a budget stop, `feasible` tells whether the returned design or archive is usable.
Bayesian `success` and `converged` require a feasible design that meets `objective_threshold`.
`useful_completion` separately marks a finite feasible incumbent after threshold, iteration-limit, or no-new-design termination.
`selected_observation_index` identifies the returned design, objective, and constraints as one evaluated observation.
`selected_constraints` returns its one-row residuals. Repeated noisy coordinates remain distinct observations.
Final qualification uses this row with the effective `constraint_tolerance`, or the source tolerances when it is `None`.
It performs no fresh constraint-only measurement.

`ConstraintValues.feasible()` applies the tolerance of each residual source, or `DEFAULT_CONSTRAINT_TOLERANCE`
(`1e-6`) when a column has none.
`feasible(tolerance=...)` applies one explicit global tolerance instead.

### Callback accounting and budgets

Callback-accounted results count actual objective and constraint rows and batches.
The accounting boundary owns these four row and batch fields of `EvaluationCounts`; it replaces any value that the
solver reported. The solver reports the derivative and subproblem counts.
The boundary also measures `elapsed_seconds`, the wall-clock time of the whole call with `time.perf_counter`,
including the final feasibility check. A nested solver result keeps its own time. The time includes the user
callbacks and depends on the machine load. `None` means that the route did not measure it, for example the
coefficient-based linear and quadratic program solvers, which have no accounting boundary.
Counts include derivatives, start recovery, nested solves, and final validation.
Separate inequality and equality callbacks count separately. Linear matrix arithmetic adds no callback work.
Integer starts are projected before any callback.
Row limits cap evaluated designs; batch counts measure callback invocations.

`OptimizationProblem.evaluation_budget` takes an `EvaluationBudget(objective=..., constraints=...)` of optional hard row caps.
A whole batch must fit before its callback runs. A batch that does not fit raises `EvaluationBudgetExceededError`.
The error has status `MAX_EVALUATIONS`, the completed row and batch counts, and the best feasible scalar incumbent when one was captured.
An incumbent is the best feasible design recorded so far. Unavailable incumbent evidence is `None`.
No verification calls are spent after exhaustion. Work inside callbacks and later plotting are outside the budget.

SciPy adapters count actual calls of supplied analytic derivatives.
Without supplied derivatives, they use SciPy's derivative counts, or `None` when SciPy reports none.
The SciPy differential-evolution adapter evaluates serial sample-major callbacks.
Its options record rejects `vectorized=True` and `workers != 1` before model evaluation.
Adapters retain the native `backend_result` for multipliers, derivatives, and population diagnostics.
Set `retain_backend_result=False` in the options record to omit that record; work counters and termination do not change.

The SciPy adapters evaluate the objective once at the start for `initial_objective_value`. SciPy makes the other objective calls.
Each history record stores the observation (x, fun) that SciPy passes to its iteration callback, so retained history adds no objective calls.
Then the objective rows equal SciPy `nfev` plus one.
TNC passes only x, as SLSQP and COBYLA do in older SciPy versions; the adapter then evaluates the objective at x for each retained record.
`history_limit=0` retains no record and makes no such call.
Differential evolution does not evaluate the objective of a member that violates the constraints. SciPy reports its value as positive infinity, and a record of such a generation keeps that value.

SciPy takes the inequality and equality residuals as two separate constraint groups and requests each group in its own call.
Each request runs only the callbacks of its group: a separate `inequality` or `equality` callback runs only for its own group.
A `combined` callback returns both groups, so it runs once for each group request; with both groups present it runs twice per design.
With `log_evaluations=True`, the loggers keep this layout, so logging adds no callback run.

## Retained history and plots

Retention options limit saved data. They do not reduce the model work that the solver performs.
`history_stride` retains the first, latest, and every stride-th iteration, while stop callbacks still see every iteration.
`history_limit` caps the retained records after stride thinning.
Every options class with `history_stride` also has `history_limit`: the `LocalOptions` and `PopulationOptions` methods,
trust region, L-BFGS, Nelder-Mead, CMA-ES, augmented Lagrangian, least squares, and the constrained, Bayesian,
pattern, sampling, and Pareto methods. Solver options take `None` or a positive cap, so the newest record stays;
the exception is `BayesianOptions`, which also accepts `0` (see below).
`n_iterations` and the counts still include every iteration.
`LocalOptions` separately controls endpoint decompositions (`retain_evaluations`), line searches (`retain_line_search`), and derivatives (`retain_derivatives`).
`BayesianOptions` separately controls surrogate and trial-point records (`retain_surrogates`, `retain_trial_points`).
With Bayesian `history_limit=0`, no acquisition records are retained; completed iteration counts and stop callbacks remain.
`SamplingResult` retains the complete evaluated sweep separately from iteration history.
Full retention is the default. Reduce budgets or use batch callbacks when full evaluated arrays would exceed available memory.

Population methods preserve supplied initial designs, including with a supplied sampler or zero generations.
Refinement phases and log copies retain linear and integer metadata.
Combined search and refinement histories use completed search iterations to offset refinement identifiers.
Each retained phase result keeps its original identifiers. Capped histories therefore preserve the combined time coordinate.

[`plotting`](src/designopt/point/plotting) draws retained evidence. Each function shows one view:

| View | Function | Retained evidence |
| --- | --- | --- |
| Design and objective histories with a contour and path | `plot_results` (summary) or `plot_point_optimization_results` (dashboard with surface, constraint, normalized, and per-variable panels) | Point and objective histories |
| Objective contour of a callback | `plot_point_optimization_contour_2d` | None; it evaluates the callback on the bounds |
| Pareto front and Pareto designs | `plot_point_multiobjective_optimization_results` | Pareto archive and final population |
| Path projections for each variable pair beside the objective history | `plot_objective_value_progress_nd` | Point and objective histories |
| Constrained path and aggregate violation | `plot_constraint_optimization_progress` | `ConstrainedIteration` records |
| Gradient norms and step sizes | `plot_gradients` | `GradientIteration` derivatives |
| Gradient and search-direction vectors | `plot_point_gradient_progress` | `GradientIteration` derivatives |
| One line search | `plot_line_search` (trial curve) or `plot_point_line_search_progress` (phases, selected step, fallback) | Line-search trace |
| Bayesian surrogate | `plot_bayesian` (final model) or `plot_bayesian_progress_1d` (each iteration's model and expected improvement) | Retained surrogates |
| Populations | `plot_population`, `animate_population`, or `plot_population_progress` | `PopulationIteration` records |

The plot functions return `PlotResult` or `AnimationController` objects instead of changing global figure state.
The single-view functions `plot_line_search`, `plot_point_line_search_progress`, `plot_bayesian`, and `plot_point_optimization_contour_2d` accept `ax=` to draw into an existing axes.
The other views create their own figure.
`plot_population_progress` shows the current and next populations by default.
`stage="differential_evolution"`, `"genetic_algorithm"`, or `"particle_swarm"` shows the recorded decisions of that algorithm, and `stage="auto"` selects them from the record type.
`PlotOptions` separates figure, line, axes, legend, grid, export, and close-after-save settings.
`AnimationOptions` holds every animation setting: frame rate, the `slider` (`SliderOptions`), writer, dots per inch (DPI), still-image and animation export, and `selected_frames` for still images.
`plot_create_gif_video_slider` animates any figure through one frame-update callback.
Plots draw every requested view. A progress plot of `n` variables shows `n(n-1)/2` coordinate pairs and one objective-history panel by default.
Use `selected_pairs` or `panel_budget` to show fewer views; `panel_budget` keeps the objective history.
`subplot_structure="grid"` arranges a two-column dashboard in one figure.
Each objective or constraint background evaluates the model at `contour_resolution**2` grid points for each displayed pair.
These evaluations are outside the completed solver counts. Disabling both backgrounds avoids model work.
For more than two dimensions, unplotted coordinates stay at `initial_point`.
With infinite bounds, contours use finite display extents from the recorded trajectory. The problem does not change.
Plots reject complex callback values before numeric conversion, including complex values with zero imaginary parts.

Plotters use retained iteration identifiers and each record's pre-step origin under sparse history.
Landscape contours use `result.merit_function(points)`. This method rebuilds the merit from `result.problem` and the saved `evaluation_options`, so the background always matches the policy of the method.
Without `evaluation_options`, for example in a result built by hand, contours use the problem objective.
The merit adds no local function to a result, so a solver result whose callbacks are module-level functions can be saved with `pickle`.
This also holds for a `solve` workflow result that retains phase results (`search_result`, `refinement_result`) or a recovery `feasibility_result`.
During the run, these phases call counted callbacks, which count rows and enforce the evaluation budget.
When the workflow returns, `solve` gives the retained results the caller's callbacks instead; a recovery result gets the violation of the caller's constraints as its objective.
This rebuild is recursive, so it also reaches the phases of a nested workflow result that a custom `SolverSpec` solver returns.
Their `merit_function` therefore calls the caller's model directly. It adds no row to the finished run and cannot raise `EvaluationBudgetExceededError`.
The `inner_result` records of the augmented Lagrangian and penalty methods are an exception: their subproblems keep the counted callbacks of the run.
Their merit can therefore raise `EvaluationBudgetExceededError` after the run used its whole budget, and these records cannot be saved with `pickle`.
Requesting omitted derivative, line-search, or acquisition evidence raises an explicit error.
Bayesian progress views require saved prediction models: keep `BayesianOptions(retain_surrogates=True)` and suitable history.
See [`plotting/bayesian.py`](src/designopt/point/plotting/bayesian.py) for the saved-model learning views.
Constraint plots align each objective and violation with its record's iteration identifier.
The violation curve sums positive inequalities and absolute equalities without a tolerance allowance.
Small positive values can therefore coexist with accepted feasibility under source tolerances.
Residual scaling affects this raw sum; it is not necessarily the solver merit or recovery objective.
A two-objective view of a higher-dimensional Pareto archive can contain dominated projections.
Connecting archive points does not certify a continuous frontier or feasible intermediate designs.

## Shared definitions

- [`problem.py`](src/designopt/point/problem.py) defines design bounds, objectives, constraints, and evaluation budgets.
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
- [`program_models.py`](src/designopt/point/program_models.py) and [`coefficients.py`](src/designopt/point/coefficients.py) define LP and QP models and coefficient recovery.
- [`methods/population.py`](src/designopt/point/methods/population.py) and [`methods/constrained.py`](src/designopt/point/methods/constrained.py) hold the public records of their method family and the support that the family shares.
  `population.py` defines `PopulationState` and the built-in criteria `population_objective_range` and `best_objective_change`; `constrained.py` defines `StationarityOptions`.
  The private `methods/_gradient.py` module contains support shared between the gradient methods.
  Plotting uses its own package.

## Local verification

From `PythonPort`, run the behavioral tests and executable method examples:

```powershell
python run_all_tests.py packages/designopt-point/tests --fail-on-skips --junit-file artifacts/point-tests.xml
python -m pytest --doctest-modules packages/designopt-point/src/designopt/point/methods -p no:cacheprovider
```

Run workspace qualification with `run_local_quality_checks.py` and the existing specialized local test groups.
Store generated check reports below `artifacts`.
