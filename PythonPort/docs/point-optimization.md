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
- `trust-region` and `limited-memory-bfgs`;
- `nelder-mead` and `covariance-matrix-adaptation` (alias `cma-es`);
- `augmented-lagrangian`;
- `gauss-newton` and `levenberg-marquardt`, for `LeastSquaresProblem`;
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

Local methods accept injected gradient, Hessian, line-search, conjugacy-coefficient, and
convergence functions where applicable. Population methods accept injected
population samplers and convergence criteria, with an optional mapping payload.
SLP/SQP accept derivative, line-search and LP/QP subproblem solvers. MMA accepts
derivative, convergence and reciprocal-subproblem solvers. Bayesian optimization
accepts injected samplers, acquisition functions, acquisition optimizers,
exploration updates and model trainers.

Python closures and `functools.partial` are preferred when a callback needs
configuration. Mapping payloads are retained for population callbacks where
sharing one callback with multiple option sets is useful.

## Least-squares problems

Gauss–Newton and Levenberg–Marquardt exploit the residual vector, rather than
numerically differentiating a precomputed scalar sum of squares. Define a
`LeastSquaresProblem(residual=..., initial_design=..., jacobian=...)`. The
residual callback takes `(n_samples, n_variables)` and returns
`(n_samples, n_residuals)`; the optional Jacobian takes one design vector and
returns `(n_residuals, n_variables)`. The minimized objective is
`0.5 * sum(residuals**2)`.

Call `solve(problem, "gauss-newton")` or
`solve(problem, "levenberg-marquardt")`, or call either method directly.
These methods support unconstrained continuous problems. Passing an ordinary
`OptimizationProblem` to a residual solver is an error: objective columns are
not silently reinterpreted as residuals. Custom residual solvers are called
directly. `to_optimization_problem()` explicitly exposes the scalar cost with
unbounded variables for consumers that need it.

Both methods record linearization data at the starting point and residuals at
the accepted endpoint. Their method modules explain rank handling and step
acceptance. Least-squares success means a stopping criterion was met; noisy or
inconsistent data can leave a nonzero residual at a valid optimum.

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

## Choosing a solver and interpreting results

All model callbacks consume sample-major arrays. Local analytic derivative and
line-search callbacks instead consume one design vector. Bounds-aware numerical
stencils use one-sided differences at endpoints and skip fixed coordinates.

| Solver family | Bounds | General constraints | Integers | Objective | Trace |
| --- | --- | --- | --- | --- | --- |
| Native local (descent/CG/BFGS/Newton) | Finite box, projected directions | Explicit merit/penalty policy; final feasibility checked | No | Scalar or scalarized | Accepted iterations and line searches |
| Trust-region Newton / projected L-BFGS | Finite box | Explicit merit/penalty policy; final feasibility checked | No | Scalar or scalarized | Model agreement / memory pairs and line search |
| Nelder–Mead / CMA-ES | Finite box; fixed variables removed | Rejected | No | Scalar or scalarized | Simplex operations / sampling distribution and population |
| Augmented Lagrangian | Finite box | Linear and nonlinear equalities/inequalities | No | Scalar or sum of objective columns | Inner solves, multipliers, penalty, KKT residuals |
| Gauss–Newton / Levenberg–Marquardt | Unbounded | Rejected by problem contract | No | Half sum of squared residuals | Linearizations, residuals, trial acceptance and damping |
| Native GA/DE/PSO | Finite box | Explicit merit/penalty policy; final feasibility checked | Yes | Scalar or scalarized | Full population per iteration |
| Pattern search | Finite box | Feasibility-aware | No | Scalar | Poll/accepted iterations |
| Generated sampling | Finite box | Best feasible sample | Yes | Scalar or scalarized | Batches and evaluated rows |
| Explicit sampling points | Caller-chosen continuous points; integer points projected | Best feasible sample | Yes | Scalar or scalarized | Every evaluated row |
| Pareto | Finite box | Feasible archive | Yes | Vector | Population/front archive |
| Bayesian | Finite box | Feasibility-aware acquisition/selection | No | Scalar | Fitted surrogate and evaluated points |
| HiGHS linear programming | Finite or infinite bounds | Affine | No | Linear | Backend status; no pivot tableaux |
| Native simplex | Finite lower bounds | Affine | No | Linear | Optional pivot diagnostics |
| Native active-set QP | Box | Affine | No | Convex quadratic, including semidefinite | Active set/multipliers and optional iteration records |
| SciPy minimize | Method-dependent | Method-dependent | No | Scalar | Callback iterations |
| SciPy differential evolution | Finite box | Supported SciPy constraints | Yes | Scalar | Callback iterations |

`status` describes why a run stopped; `success` uses the solver's documented
criterion. A finite `point` alone is not a convergence certificate. The original
local/population methods use objective-change/spread criteria and final feasibility;
trust-region Newton and projected L-BFGS instead check projected stationarity.
Augmented Lagrangian checks feasibility, stationarity and complementarity, while
sampling can return a usable feasible sample when its budget is exhausted.
`MAX_ITERATIONS`/`MAX_EVALUATIONS` indicate budgets, `STOPPED` a requested stop,
`INFEASIBLE` an unsuccessful feasibility outcome, and `NUMERICAL_ERROR` a failed
numerical operation. Inspect constraint residuals and bounds for application
acceptance; penalized `objective_value` is a merit, not necessarily the physical objective.

Explicit `SamplingOptions.points` retains its historical evaluation-sweep
contract: continuous points are not clipped, and the provided rows override
`max_evaluations`. Integer metadata requests projection to the feasible integer
lattice. The initial record is the first evaluated point and its own value.
Use generated sampling for a bounded budget-limited search.

`QuadraticProgram` and `QuadraticCoefficients` use `x.T @ Q @ x`; the standard
`ProgramCoefficients` representation uses `0.5 * x.T @ Q @ x`. Use `QuadraticProgram.from_coefficients(coefficients, bounds)` for the explicit
half-quadratic conversion; `LinearProgram.from_coefficients` handles affine
records. Models and option
arrays own read-only snapshots; explicitly supplied random generators remain
stateful collaborators.

## Plotting and scale

Least-squares results work with the common history, gradient, and result plots.
When bounds are infinite, result contours use finite display extents derived
from the recorded trajectory. These extents do not change the optimization
problem. Optional normalized-history panels use the observed range for an
unbounded coordinate and identify that convention in the legend. CMA-ES
returns a population result for the existing population plots; its initial
population is the single evaluated starting mean.

From `PythonPort`, run
`python examples/simple_examples/inspect_optimization_decisions.py` to compare
all seven additional methods on problems with known solutions.

Public point exports are loaded on first use, so importing numerical submodules
does not eagerly import Matplotlib. Contours are new objective evaluations, not
recorded optimization work. Disable backgrounds for expensive or side-effectful
models; reduce contour resolution for exploratory plots. For dimensions above
two, unplotted coordinates are held at `initial_point`. A two-coordinate view of a
higher-dimensional Pareto archive need not be a two-objective Pareto front.

`subplot_structure="grid"` means a two-column dashboard; historical `"separate"`
is its compatibility alias. It does not allocate independent figures.
Constraint boundary styles accept native contour keywords; violation-history
styles use `ProgressStyleOptions.violation_history` and native line keywords.
The constrained reference arrow is a geometric displacement, not a derivative.
Animation controller saves inherit configured frame rate/DPI/writer and restore
the selected frame; `selected_frames` selects still exports only.

Full population and surrogate histories deliberately favor inspection over
memory economy. Sampling selects its incumbent incrementally rather than
rebuilding all preceding constraint arrays at each batch. Fitted point Gaussian
processes cache their factorization across predictions. Set `history_stride` on native local, population, or sampling options to
retain first/latest and every selected iteration while callbacks still receive
every iteration. Reduce budgets and use batch callbacks when full evaluated
point arrays would exceed available memory. No timing
threshold is part of unit qualification; performance evidence belongs in the
local diagnostic lane below `artifacts`.
