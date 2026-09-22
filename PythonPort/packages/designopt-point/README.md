# designopt-point

Independently installable and versioned `point` component of DesignOpt.
Use the existing `designopt.point` Python imports.

After publication, install with `python -m pip install designopt-point`. From the source
workspace, use `uv sync --package designopt-point`. To install the complete family,
including X-Ray and optional workbook and palette support, use `designopt`.

See the [workspace documentation](../../README.md) for development and release workflows.

## Reading the algorithms

Each optimizer has an owning module in [`src/designopt/point/methods`](src/designopt/point/methods).
Open that file for a mathematical overview, an executable example, method-specific
options and history records, and the implementation. The iteration loops remain
explicit so you can compare methods directly.

| Method | Implementation |
| --- | --- |
| Steepest descent | [steepest_descent.py](src/designopt/point/methods/steepest_descent.py) |
| Fletcher–Reeves conjugate gradient | [conjugate_gradient.py](src/designopt/point/methods/conjugate_gradient.py) |
| Inverse BFGS | [quasi_newton.py](src/designopt/point/methods/quasi_newton.py) |
| Newton with gradient fallback | [modified_newton.py](src/designopt/point/methods/modified_newton.py) |
| Newton trust regions with truncated conjugate gradients | [trust_region.py](src/designopt/point/methods/trust_region.py) |
| Projected limited-memory BFGS | [limited_memory_bfgs.py](src/designopt/point/methods/limited_memory_bfgs.py) |
| Nelder–Mead | [nelder_mead.py](src/designopt/point/methods/nelder_mead.py) |
| Covariance matrix adaptation evolution strategy (CMA-ES) | [covariance_matrix_adaptation.py](src/designopt/point/methods/covariance_matrix_adaptation.py) |
| Augmented Lagrangian | [augmented_lagrangian.py](src/designopt/point/methods/augmented_lagrangian.py) |
| Gauss–Newton for residual problems | [gauss_newton.py](src/designopt/point/methods/gauss_newton.py) |
| Levenberg–Marquardt for residual problems | [levenberg_marquardt.py](src/designopt/point/methods/levenberg_marquardt.py) |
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
| Native two-phase simplex | [simplex.py](src/designopt/point/methods/simplex.py) |
| Active-set quadratic programming | [active_set.py](src/designopt/point/methods/active_set.py) |
| SciPy HiGHS linear-program adapter | [linear_program.py](src/designopt/point/methods/linear_program.py) |

Start with steepest descent, then compare its direction calculation with conjugate
gradient, inverse BFGS, and Newton. Each overview explains the implemented variant,
bound handling, safeguards, and stopping criterion. For a concrete calculation,
[test_method_steps.py](tests/test_method_steps.py) checks steps on a quadratic with
hand-computed endpoints and demonstrates restart and curvature-update decisions.

Next, compare a line search with `trust_region`: a trial can be rejected when
the local quadratic model predicts improvement poorly, causing the radius to
shrink. `limited_memory_bfgs` replaces the dense inverse Hessian with a short
history of displacement and gradient-change pairs and an explicit two-loop
recursion. It is projected L-BFGS, not the distinct L-BFGS-B algorithm.

For derivative-free methods, follow the simplex reflection/expansion/contraction
decisions in `nelder_mead`, then the changing sampling distribution and evolution
paths in `covariance_matrix_adaptation`. These methods use finite box bounds,
remove fixed coordinates from the search, and reject general constraints.
Nelder–Mead's geometric simplex is unrelated to the LP method named `simplex`.

Compare `augmented_lagrangian` with `penalty_barrier` to see why multiplier
updates matter. Its outer records retain the inner solve, original objective,
multiplier changes, and feasibility, stationarity, and complementarity residuals.
All three residual tests must pass before it reports success.

`gauss_newton` and `levenberg_marquardt` accept the explicit
[`LeastSquaresProblem`](src/designopt/point/least_squares.py) contract: a
sample-major residual matrix, one initial design, and an optional single-point
Jacobian. They minimize half the sum of squared residuals and currently support
unconstrained continuous variables. Compare the Gauss–Newton step with LM's
damped step and inspect rejected trials; a small gradient does not imply that
the residuals themselves are zero.

The [decision-history example](../../examples/simple_examples/inspect_optimization_decisions.py)
runs these seven methods on known problems and prints selected decisions.

The public API offers `from designopt.point import conjugate_gradient` for concise
examples. Internal code imports from the definition's owning module, such as
`designopt.point.methods.conjugate_gradient`. There are no forwarding modules for
the previous organization. Method-specific options and records live beside their
solver; `options` and `results` contain only genuinely shared definitions.

## Reading an iteration record

For gradient methods, a record describes this transition:

```text
starting_point → gradient → search_direction → step_size → point, objective_value
```

The gradient and curvature information belong to `starting_point`; `point`, `objective_value`,
and `evaluation` describe the accepted endpoint. Native gradient methods always
require `starting_point`, even when `history_stride` omits intervening steps.

Results expose `point`, `objective_value`, `initial_point`, and
`initial_objective_value`. The recorded `point` is the accepted endpoint for a
gradient method or the selected incumbent for a population method; it is not a
claim of global optimality. Pareto results expose `pareto_designs` and
`pareto_objectives` explicitly because there is no single selected optimum.

Conjugate-gradient records expose `conjugacy_coefficient` and `restarted` for the
recurrence and explicit non-descent restart.
BFGS records expose `update_applied` (`None` before an update can be attempted,
`False` when skipped, `True` when applied) and `reset_to_identity` for the later
descent safeguard. Newton records expose `used_gradient_fallback`. Bound projection
is a separate operation, described in each gradient method.

Population records combine the operators that produced a generation with the
population after selection or movement; their module overviews describe the timing.
For example, genetic fitness belongs to the parent population, while the stored
population is the one after survivor selection. Bayesian acquisition scores use
the model before candidate evaluation, while its stored surrogate is the refitted
model. History length can be smaller than the number of completed iterations.

## Shared building blocks

- [`problem.py`](src/designopt/point/problem.py) defines design bounds, objectives,
  and the `c(x) <= 0`, `h(x) = 0` constraint convention. Design batches use rows for
  samples and columns for variables.
- [`least_squares.py`](src/designopt/point/least_squares.py) owns the residual
  problem, shared residual evaluation, and least-squares result contract.
- [`evaluation.py`](src/designopt/point/evaluation.py) explains scalarization and
  constraint terms. A method using `ObjectiveEvaluator` differentiates and reports
  that configured scalar, which can differ from the raw objective callback.
- [`differentiation.py`](src/designopt/point/differentiation.py) and
  [`line_search.py`](src/designopt/point/line_search.py) contain reusable numerical
  algorithms. They are shared rather than copied into every optimizer.
- [`options.py`](src/designopt/point/options.py) and
  [`results.py`](src/designopt/point/results.py) retain common contracts, including
  `LocalOptions`, `PopulationOptions`, `GradientIteration`, and `OptimizationResult`.
- [`program_models.py`](src/designopt/point/program_models.py) defines coefficient-form
  LP/QP inputs. A QP uses `x.T @ Q @ x + c.T @ x + constant`, so its Hessian is `Q + Q.T`.
- The private `_gradient`, `_population`, and `_constrained` modules under `methods`
  contain shared family support. Plotting remains in its separate package.

Small objective change, a collapsed population, or a small polling mesh can be a
method's stopping condition without proving global optimality. Read the method's
termination description and inspect its status, feasibility, and trace together.

## Local verification

From `PythonPort`, run the package's behavioral tests and executable examples:

```powershell
python run_all_tests.py packages/designopt-point/tests --fail-on-skips --junit-file artifacts/point-tests.xml
python -m pytest --doctest-modules packages/designopt-point/src/designopt/point/methods -p no:cacheprovider
```

Workspace qualification uses `run_local_quality_checks.py` and the existing local
specialized lanes; evidence stays below `artifacts`.
