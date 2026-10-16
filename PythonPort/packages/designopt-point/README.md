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
The problem combines linear and nonlinear residuals automatically. Each source keeps its own acceptance tolerance.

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

Use `list_solvers(problem_family="scalar")` to discover bundled methods without running a solver.
Use `describe_solver("genetic-algorithm")` to read the description of one solver.
Each immutable `SolverSpec` contains the solver name, options import reference, integer support, and problem family.
Implementations remain unloaded until selection; this deferred import is lazy loading.
A caller can pass a `SolverSpec` directly to `solve` for a small extension without changing a shared solver list.
See [`workflow_dispatch.py`](src/designopt/point/workflow_dispatch.py) for these discovery operations.

A custom solver callable is also accepted. `call_style` states its positional inputs before `solver_arguments`:

| `call_style` | Positional inputs |
| --- | --- |
| `"problem"` (default) | `(problem, *solver_arguments)` |
| `"unconstrained"` | `(objective, initial_design, lower, upper, *solver_arguments)` |
| `"constrained"` | `(objective, initial_design, lower, upper, constraints, *solver_arguments)` |
| `"custom"` | `solver_arguments` only |

`options` and `solver_keyword_arguments` become keyword arguments. The solver must return a normalized result.
Dispatch never inspects the solver's parameter list, so a wrapped solver receives the same arguments.
The unconstrained style rejects a constrained problem, because discarding its constraints would change the problem.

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

Compare a line search with `trust_region`.
The trust-region method can reject a trial and shrink its radius when predicted quadratic improvement is inaccurate.
`limited_memory_bfgs` stores a short history of displacement and gradient-change pairs instead of a dense inverse Hessian.
Its two-loop recursion computes a direction from those pairs.
This implementation uses projected limited-memory BFGS (L-BFGS). It differs from the distinct L-BFGS-B algorithm.
Quasi-Newton direction normalization scales components before it computes their norm.
This prevents finite tiny or large gradients from disappearing through norm arithmetic.
If an accepted step cannot change the represented coordinates, the solver returns `NO_REPRESENTABLE_PROGRESS`.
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
Surrogate constraints use predicted means during acquisition; actual residuals decide final feasibility.
This mean policy supplies no probabilistic feasibility certificate.

The [decision-history example](../../examples/simple_examples/inspect_optimization_decisions.py) runs seven of these methods on known problems.
It prints selected decisions for comparison.

Use `from designopt.point import conjugate_gradient` in short examples.
Internal code imports definitions from their owning module, such as `designopt.point.methods.conjugate_gradient`.
The previous organization has no forwarding modules.
Method-specific options and records stay beside their solver. `options` and `results` contain shared definitions only.
Public point exports load on first use, so importing a numerical module does not import Matplotlib.

## Least-squares problems

`gauss_newton` and `levenberg_marquardt` require [`LeastSquaresProblem`](src/designopt/point/least_squares.py).
They exploit the residual vector instead of differentiating a precomputed scalar sum of squares.
Define `LeastSquaresProblem(residual=..., initial_design=..., jacobian=...)`.
The residual callback maps `(n_samples, n_variables)` to `(n_samples, n_residuals)`.
The optional Jacobian takes one design vector and returns `(n_residuals, n_variables)`.
A Jacobian stores residual derivatives in rows and design variables in columns.
Both methods minimize `0.5 * sum(residuals**2)` over unconstrained continuous variables.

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
  `ObjectiveLogger` and `ConstraintLogger` retain the exact call history.
  `log_history_limit` caps the retained calls of both logs; the full row counters remain.
  Logs observe calls only, so logging changes neither the returned design nor the counts.
- `feasible_start=FeasibleStartOptions()` replaces an infeasible start before the solver runs.
  A scalar solver starts from the first feasible initial row.
  Otherwise recovery minimizes positive inequalities plus squared equalities from the least violated row.
  Continuous problems use SLSQP. Integer problems use SciPy differential evolution.
  The recovery uses the generator of the solver options when `FeasibleStartOptions` has no generator.
  A Pareto solver keeps its initial population only when every row is feasible.
- `return_best_feasible=True` returns the best feasible design among the start, the retained history, and the final design.
  It applies when that design improves the result or replaces an infeasible final design. It applies to scalar solvers.
  A returned earlier design has status `BEST_FEASIBLE_SELECTED`; `solver_status` keeps the solver termination.
  See [Result signals](#result-signals).
- `refinement="scipy-minimize"` runs a second scalar solver from the design that the first solver returns.
  For example, `solve(problem, "pattern-search", refinement="scipy-minimize")` seeds SLSQP with the pattern-search result.
  `refinement_options` sets the options of the second solver. The other workflow options apply to both phases.
  The returned `SequentialOptimizationResult` retains both phase results, their histories, and merged logs.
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
`scipy_minimize` accepts single-point `gradient` and `hessian` functions and forwards them to supporting SciPy methods.
Iterative methods accept `stop_callback`. It receives each completed iteration record and returns `True` to stop.
It sees every iteration, independently of history retention.

The call layouts differ by method family. Keep the selected method's layout when you supply a collaborator.

| Collaborator | Call and returned value |
| --- | --- |
| Native local `gradient_function` | `gradient_function(scalar, point, relative_step)` returns a finite vector of length `n_variables`. |
| SLP, SQP, or MMA `gradient_function` | `gradient_function(scalar, point)` returns a finite vector of length `n_variables`. |
| SLP, SQP, or MMA `jacobian_function` | `jacobian_function(problem, point)` returns `(inequality_jacobian, equality_jacobian)`. |
| Population `convergence_function` | `convergence_function(state, **convergence_options)` returns a Boolean stopping decision. |
| Genetic-algorithm `crossover_function` | `crossover_function(parent_one, parent_two, generator, fitness_one=..., fitness_two=..., **options)` returns two child matrices. |
| Bayesian `sampling_function` | `sampling_function(bounds, count, generator, phase)` returns a sample-major design matrix. `phase` is `"initial"` or `"trial"`. |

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

Method options set other steps. SLP, SQP, MMA, and penalty options take one `DerivativePolicy` for gradient, Jacobian, and Hessian relative steps.
`LocalOptions` and `TrustRegionOptions` expose `hessian_step` for the modified Newton and trust-region methods.
The augmented Lagrangian `gradient_step` defaults to 1e-6.
Quasi-Newton and SQP expose the BFGS `curvature_tolerance`, default 1e-12; it rejects an update with too little curvature.

SLP, SQP, MMA, and penalty options also take `StationarityOptions` for the final first-order check.
This check solves a small LP over the linearized feasible directions, each coordinate bounded by `radius` (default 1).
Omitted tolerances use `max(sqrt(constraint_tolerance), 1e-6)` for acceptance and `max(constraint_tolerance, 1e-8)` for active inequalities.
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

## Result signals

`status` states why a run stopped. Read it together with `success`, `converged`, `feasible`, and `budget_exhausted`.

| Signal | Meaning |
| --- | --- |
| `CONVERGED`, `OPTIMAL` | The method's convergence criterion or optimality certificate holds; `converged` is `True`. |
| `OBJECTIVE_THRESHOLD` | A feasible objective reached the requested threshold. |
| `MAX_ITERATIONS`, `MAX_EVALUATIONS` | An iteration or evaluation budget ended the run; `budget_exhausted` is `True`. |
| `INFEASIBLE` | The run returned no feasible design. Only the LP and QP solvers certify mathematical infeasibility. |
| `UNBOUNDED` | The objective decreases without bound. |
| `NO_FEASIBLE_STEP` | A linearized subproblem had no feasible step. Nonlinear infeasibility is not proved. |
| `NO_REPRESENTABLE_PROGRESS` | An accepted step could not change the represented coordinates. |
| `NUMERICAL_ERROR` | A numerical operation failed. |
| `STOPPED` | A stop callback requested termination. |
| `BEST_FEASIBLE_SELECTED` | `return_best_feasible=True` returned an earlier feasible design instead of the final solver design. `success` is `False`, because the solver did not stop at that design. |

`solver_status` keeps the termination of the solver run after the final feasibility check.
It equals `status` unless best-feasible selection returned an earlier design.
For example, a solver that converges to a design that violates the constraints has `solver_status` `INFEASIBLE`.
If selection then returns a feasible start, `status` is `BEST_FEASIBLE_SELECTED` and `feasible` is `True`.

`success` uses each method's documented criterion. `feasible` reports verified final bound and residual feasibility.
`None` means that the route did not verify feasibility.
A finite `point` alone does not certify convergence. A penalized `objective_value` is a merit value and can differ from the physical objective.
A small objective change, collapsed population, or small polling mesh can satisfy a stopping rule without proving global optimality.
Inspect the status, constraint residuals, and bounds before you use a design.

Native local and population methods use objective-change or spread criteria and final feasibility.
Trust-region Newton and projected L-BFGS check projected stationarity instead.
Sampling and Pareto search can return a useful feasible result at a budget limit; `success` then does not certify convergence.
Bayesian `success` and `converged` require a feasible design that meets `objective_threshold`.
`useful_completion` separately marks a finite feasible incumbent after threshold, iteration-limit, or no-new-design termination.
`selected_observation_index` identifies the returned design, objective, and constraints as one evaluated observation.
`selected_constraints` returns its one-row residuals. Repeated noisy coordinates remain distinct observations.
Final qualification uses this row with the effective `constraint_tolerance`, or the source tolerances when it is `None`.
It performs no fresh constraint-only measurement.

`ConstraintValues.feasible()` applies the tolerance of each residual source, or `1e-6` when a column has none.
`feasible(tolerance=...)` applies one explicit global tolerance instead.

### Callback accounting and budgets

Callback-accounted results count actual objective and constraint rows and batches.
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
It rejects `vectorized=True` and `workers != 1` before model evaluation.
Adapters retain the native `backend_result` for multipliers, derivatives, and population diagnostics.
Set `retain_backend_result=False` to omit that record; work counters and termination do not change.

## Retained history and plots

Retention options limit saved data. They do not reduce the model work that the solver performs.
`history_stride` retains the first, latest, and every stride-th iteration, while stop callbacks still see every iteration.
`history_limit` caps the retained records after stride thinning.
It applies to `LocalOptions` and `PopulationOptions` methods and to constrained, Bayesian, pattern, sampling, and Pareto methods.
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
Landscape contours use the saved `merit_function`.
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
- The private `methods/_gradient.py`, `methods/_population.py`, and `methods/_constrained.py` modules contain support shared within each method family.
  Plotting uses its own package.

## Local verification

From `PythonPort`, run the behavioral tests and executable method examples:

```powershell
python run_all_tests.py packages/designopt-point/tests --fail-on-skips --junit-file artifacts/point-tests.xml
python -m pytest --doctest-modules packages/designopt-point/src/designopt/point/methods -p no:cacheprovider
```

Run workspace qualification with `run_local_quality_checks.py` and the existing specialized local test groups.
Store generated check reports below `artifacts`.
