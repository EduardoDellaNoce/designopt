# Point optimization application programming interface (API)

The `designopt.point` namespace provides typed solvers and a shared `OptimizationResult` contract.
A namespace is an import-name prefix. A contract specifies the accepted inputs and returned result fields.
A callback is a supplied function called during a solve; its backend is the selected calculation implementation.
Results expose the solver's decisions and retained evidence.

## Problem definition

`OptimizationProblem` accepts:

- sample-major scalar or vector objectives, with one design per row;
- closed variable bounds;
- nonlinear inequality and equality residuals;
- coefficient-form linear inequalities and equalities through
  `LinearConstraints`;
- zero-based integer-variable indices, where the first index is 0.

Combining objective columns into one merit value is scalarization.
The selected weights or callback define how the objectives compete.

Designs, bounds, coefficients, controls and numerical callback outputs must be
real. Validation inspects the original values before conversion to float, so
complex arrays and complex values in object arrays raise `ValueError` with the
owning parameter name, including zero-imaginary complex values. Real numeric
object arrays are accepted. Finiteness remains specific to each boundary:
bounds allow infinite endpoints, scalarization targets retain documented not-a-number (NaN)
sentinels, and barriers may signal an excluded point with positive infinity.

Linear and nonlinear residuals are combined automatically.
Native genetic algorithm (GA), differential evolution (DE), particle swarm optimization (PSO), sampling, and SciPy differential evolution project integer variables before every evaluation.
Continuous-only solvers reject integer metadata explicitly.

Affine functions are weighted sums of variables plus constants.
Coefficient-extraction callbacks receive sample-major design matrices with shape `(n_samples, n_variables)`.
Their normalized values have shape `(n_samples, n_outputs)`, including one column for a scalar output.
Returned coefficients use output-major arrays:

| Record field | Shape |
| --- | --- |
| `AffineCoefficients.linear` | `(n_outputs, n_variables)` |
| `AffineCoefficients.constant` | `(n_outputs,)` |
| `QuadraticCoefficients.quadratic` | `(n_outputs, n_variables, n_variables)` |

For output `j`, the quadratic model is `x.T @ quadratic[j] @ x + linear[j] @ x + constant[j]`.
The quadratic matrix is symmetric. Its two off-diagonal terms together define each cross term.
Batching limits designs per callback call. It does not change coefficient axis meanings.
Read the [coefficient reference](api/modules/designopt/point/coefficients.md) for adapters, batching, and retained probe evidence.

Affine, quadratic, and standard-form program coefficient extraction retains
its structured probe points, normalized callback outputs, and adapter metadata
on the returned coefficient records. Independent numeric validation checks affine
or quadratic consistency at finite sample points; it cannot certify polynomial
degree for an arbitrary callback. Use an explicitly certified model when exact
symbolic assurance is required. Program extraction accepts independent
objective and constraint evaluation adapters, with `evaluation_adapter` as
the shared policy when no channel-specific adapter is supplied.

Use `CoefficientProbeOptions(bounds=..., center=..., scale=...)` for a physical
callback domain. Finite domains use midpoint/half-width probes and independent
validation within the same box. Returned coefficients remain in original
coordinates. Fixed coordinates stay fixed and receive zero coefficients because
their individual coefficients are unavailable within that domain. Low-level
extraction without a domain retains origin/unit probes. `batch_size`,
`retain_probes=False`, and `resource_policy` control callback batches and owned
storage before allocation. Offset-independent difference checks reject recovery
that cannot resolve the callback at floating-point precision; coefficient-form
linear programming (LP) and quadratic programming (QP) models remain the precise route when coefficients are already known.

## Normalized dispatch

Use `solve(problem, solver, options=...)`.
Dispatch selects the implementation identified by the solver name and calls its accepted interface.
Each solver has one name:

- `steepest-descent`, `conjugate-gradient`, `quasi-newton`, and
  `modified-newton`;
- `trust-region` and `limited-memory-bfgs`;
- `nelder-mead` and `covariance-matrix-adaptation`;
- `augmented-lagrangian`;
- `gauss-newton` and `levenberg-marquardt`, for `LeastSquaresProblem`;
- `genetic-algorithm`, `differential-evolution`, and `particle-swarm`;
- `sampling` and `bayesian`;
- `slp`, `sqp`, and `mma`;
- `pattern-search`, an adaptive bounded coordinate-poll method;
- `pareto-search`, an elitist nondominated population method;
- `scipy-minimize` and `scipy-differential-evolution`.

The transparent local and SLP/SQP/MMA methods require finite box bounds. Choose a compatible SciPy
local backend for a problem with infinite bounds; unsupported backend bound or
constraint capabilities are rejected before objective evaluation.

A custom solver callable may also be supplied.
The default native contract is `solver(problem, *, options=...) -> OptimizationResult`.
Select another form explicitly with `call_style="unconstrained"`, `"constrained"`, or `"custom"`.
Dispatch never inspects the solver's parameter list, so a wrapped solver receives the same arguments.
`solver_arguments` and `solver_keyword_arguments` forward backend options while preserving the normalized result contract.
The unconstrained form rejects a constrained problem because discarding its constraints would change the problem.

## Extension points

Where supported, local methods accept caller-supplied gradient, Hessian, line-search, conjugacy-coefficient, and convergence functions. `scipy_minimize` also accepts single-point
`gradient` and `hessian` collaborators, forwarded to supporting SciPy methods.
Adapters retain the native `backend_result` for backend-specific multipliers,
derivatives and population diagnostics. Set `retain_backend_result=False` to omit
that potentially expensive record; it does not alter work counters or termination. Population methods accept injected
population samplers and convergence criteria, with an optional mapping payload.
Sequential linear programming (SLP) and sequential quadratic programming (SQP) accept derivative, line-search, and LP or QP subproblem solvers.
The method of moving asymptotes (MMA) accepts derivative, convergence, and reciprocal-subproblem solvers. Bayesian optimization
accepts injected samplers, acquisition functions, acquisition optimizers,
exploration updates and model trainers. SLP, SQP, MMA and penalty options accept
one `DerivativePolicy` for numerical gradient/Jacobian/Hessian steps and
`StationarityOptions` for final verification, active-set thresholds and the
verification LP. Final verification retains the selected analytic providers.
Stationarity tests whether a feasible first-order direction can improve the objective.
The Karush–Kuhn–Tucker (KKT) conditions combine feasibility, gradient balance, and inequality multiplier conditions.
Complementarity requires each inequality's multiplier times its residual to be zero at a KKT solution.
An inactive inequality therefore has zero multiplier. Numerical checks apply the declared tolerances.
Modified Newton and trust region expose `hessian_step`; quasi-Newton and SQP
expose the independent relative Broyden–Fletcher–Goldfarb–Shanno (BFGS) `curvature_tolerance`, defaulting to 1e-12.

The callback layouts differ by method family. Keep the selected method's layout when supplying a collaborator.

| Collaborator | Call and returned value |
| --- | --- |
| Native local gradient | `gradient(scalar, point, relative_step)` returns a finite vector of length `n_variables`. |
| SLP, SQP, or MMA gradient | `gradient(scalar, point)` returns a finite vector of length `n_variables`. |
| SLP, SQP, or MMA constraint Jacobian | `jacobian(problem, point)` returns `(inequality_jacobian, equality_jacobian)`. |
| Population convergence | `convergence(state, **convergence_options)` returns a Boolean stopping decision. |
| Genetic-algorithm crossover | `crossover(parent_one, parent_two, generator, fitness_one=..., fitness_two=..., **crossover_options)` returns two child matrices. |
| Bayesian sampler | `sampler(bounds, count, generator, phase)` returns a sample-major design matrix. `phase` is `"initial"` or `"trial"`. |

`point` is an independent copy of one design vector.
A local gradient differentiates the evaluator scalar, including configured scalarization and constraint terms.
A constrained-method gradient differentiates the scalarized objective; constraint derivatives use the separate Jacobian.
Jacobian arrays have shapes `(n_inequalities, n_variables)` and `(n_equalities, n_variables)`.
An absent constraint family returns shape `(0, n_variables)`.
These separate channels let constrained methods construct their linearized constraints explicitly.

A population convergence criterion receives one read-only `PopulationState` record per generation.
The record holds the one-based `iteration` and these current and previous states:
`optimum_candidate`, `optimum_candidate_previous`, `optimum_objective_value`,
`optimum_objective_value_previous`, `population`, `population_previous`,
`objective_value_population`, and `objective_value_population_previous`.
Array fields are read-only copies. A previous state can be `None` when it is unavailable.
The built-in criteria follow the same call. `population_objective_range` compares the largest and
smallest current objective values. `best_objective_change` compares the best objective values of
successive generations.
The method never inspects the criterion's parameter list, so a wrapped criterion receives the same call.
A supplied criterion replaces the default objective-range test, so `population_tolerance` is not used.
Read the [differential-evolution reference](api/modules/designopt/point/methods/differential_evolution.md) for population callback details.
Read the [steepest-descent](api/modules/designopt/point/methods/steepest_descent.md),
[SQP](api/modules/designopt/point/methods/sequential_quadratic_programming.md), and
[Bayesian](api/modules/designopt/point/methods/bayesian_optimization.md) references for their collaborator contracts.

Python closures and `functools.partial` are preferred when a callback needs configuration.
A closure retains surrounding variables. `functools.partial` fixes selected arguments in a reusable function. Mapping payloads are retained for population callbacks where
sharing one callback with multiple option sets is useful.

## Least-squares problems

Gauss–Newton and Levenberg–Marquardt exploit the residual vector, rather than
numerically differentiating a precomputed scalar sum of squares.
A residual is a model value minus its target value.
The Jacobian contains each residual's first derivatives with respect to the design variables. Define a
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

Both methods record residuals, Jacobians, and gradients at the starting point.
Each record identifies the retained endpoint and the last trial separately.
The result's `final_residuals` belongs to its final retained design.
These separate states explain the local model even when a trial is rejected.
Their method modules explain rank handling and step acceptance.
Least-squares success means a stopping criterion was met; noisy or
inconsistent data can leave a nonzero residual at a valid optimum.

## Workflow options

The workflow options of `solve` apply to each named scalar or Pareto solver.
The options are independent, and every default is off.

- `log_evaluations=True` records every objective and nonlinear constraint call in
  `objective_log` and `constraint_log`. `ObjectiveLogger` and `ConstraintLogger` replace
  persistent global logger functions with independent instances and exact call history.
  `log_history_limit` caps the retained calls of both loggers; full evaluation counters
  remain available after old records are discarded. Logs do not add candidates,
  so logging does not change the returned design or the counts.
- `feasible_start=FeasibleStartOptions()` replaces an infeasible start before the solver runs.
  A scalar solver starts from the first feasible initial row. Otherwise recovery minimizes
  positive inequalities plus squared equalities from the least violated row.
  Continuous problems use SLSQP. Integer problems use SciPy differential evolution with the
  population generator of the solver options when `FeasibleStartOptions` has no generator.
  A Pareto solver keeps its initial population only when every row is feasible.
- `return_best_feasible=True` returns the best feasible design among the start,
  the retained history, and the final design when it improves the result or replaces an
  infeasible final design. It applies to scalar solvers.
- `refinement="scipy-minimize"` runs a second scalar solver from the design that the first solver returns.
  For example, `solve(problem, "pattern-search", refinement="scipy-minimize")` seeds
  Sequential Least Squares Programming (SLSQP) with the native pattern-search result.
  `refinement_options` sets the options of the second solver, and the other workflow options apply to both phases.
  The returned `SequentialOptimizationResult` retains both phase results, their histories, and merged evaluation logs.

Linear constraints and integer variables belong to `OptimizationProblem`; `solve` has no separate keywords for them.
With recovery or best-feasible selection, the counts include the recovery work, the selection checks,
and one final constraint check of the returned design.

The package also provides these workflow helper functions:

- `nonlinear_constraint_violation` implements the positive
  inequality plus weighted squared-equality convention, with default equality
  weight 1 after the caller normalizes each constraint channel. Explicit
  nonnegative weights, including zero, remain supported.
- `optimize_quantities_of_interest` shares a cached bottom-up response between
  objectives and constraints and reconstructs fixed variables.
- `optimize_performance_score` minimizes the deficit score
  while treating physical deficits as inequalities.

Mapped workflows keep inactive `-inf` and rejected `+inf` responses as raw evidence.
They use finite solver values and append a separate inequality for raw rejection.
Physical placeholders are multiplied by the positive physical weight; the rejection
inequality remains unweighted. Final qualification always rejects a raw `+inf` row.
Quantity mappers receive only usable rows. Multiple objective columns retain solver scalarization.
Supplied quantity mappers must handle empty response batches to discover unknown
output widths. After discovery, an entirely rejected batch skips those mappers.
The performance score has a known width of one, so rejected batches skip its score callback immediately.
The latest response also supplies uniquely matched final batch rows without new model work.
Duplicate coordinates prevent ambiguous row-subset reuse.

Quasi-Newton direction normalization scales components before computing their norm.
This prevents finite tiny or large gradients from disappearing through norm arithmetic.
If an accepted step cannot change the represented coordinates, the solver returns
`NO_REPRESENTABLE_PROGRESS` with unsuccessful termination. A zero projected direction
at an exact stationary or bounded minimum remains a successful stopping condition.

Sampling accepts an injected sampler and sampler option mapping, preserves the
feasibility-first/best-infeasible selection rule, and supports both
threshold stopping and effective batch sizes independently of the threshold. The
native pattern solver retains every poll, mesh size, objective, violation, and
accepted candidate. Pareto search returns a dedicated
`MultiobjectiveOptimizationResult` with its feasible nondominated archive,
population, constraints, evaluation counts, and generation histories.
For minimization, one design dominates another if no objective is worse and at least one is better.
The archive retains feasible designs not dominated by other compared designs.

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
A stencil specifies nearby evaluation coordinates and weights used to estimate derivatives.
The [point README](../packages/designopt-point/README.md#finite-difference-derivatives)
states the step rule and the supported numeric domain of these stencils.

| Solver family | Bounds | General constraints | Integers | Objective | Trace |
| --- | --- | --- | --- | --- | --- |
| Native local (descent, conjugate gradient (CG), BFGS, Newton) | Finite box, projected directions | Explicit merit/penalty policy; final feasibility checked | No | Scalar or scalarized | Accepted iterations and line searches |
| Trust-region Newton / projected limited-memory BFGS (L-BFGS) | Finite box | Explicit merit/penalty policy; final feasibility checked | No | Scalar or scalarized | Model agreement / memory pairs and line search |
| Nelder–Mead / covariance matrix adaptation evolution strategy (CMA-ES) | Finite box; fixed variables removed | Rejected | No | Scalar or scalarized | Simplex operations / sampling distribution and population |
| Augmented Lagrangian | Finite box | Linear and nonlinear equalities/inequalities | No | Scalar or sum of objective columns | Inner solves, multipliers, penalty, Karush–Kuhn–Tucker (KKT) residuals |
| Gauss–Newton / Levenberg–Marquardt | Unbounded | Rejected by problem contract | No | Half sum of squared residuals | Linearizations, residuals, trial acceptance and damping |
| Native GA/DE/PSO | Finite box | Explicit merit/penalty policy; final feasibility checked | Yes | Scalar or scalarized | Full population per iteration |
| Pattern search | Finite box | Feasibility-aware | No | Scalar | Poll/accepted iterations |
| Generated sampling | Finite box | Best feasible sample | Yes | Scalar or scalarized | Batches and evaluated rows |
| Explicit sampling points | In-box by default; explicit outside sweep; integer points projected | Best feasible sample | Yes | Scalar or scalarized | Every evaluated row |
| Pareto | Finite box | Feasible archive | Yes | Vector | Population/front archive |
| Bayesian | Finite box | Feasibility-aware acquisition/selection | No | Scalar | Fitted surrogate and evaluated points |
| HiGHS linear programming | Finite or infinite bounds | Affine | No | Linear | Backend status; no pivot tableaux |
| Native simplex | Finite lower bounds | Affine | No | Linear | Complete pivot history |
| Native active-set QP | Box | Affine | No | Convex quadratic, including semidefinite | Active set/multipliers and optional iteration records |
| SciPy minimize | Method-dependent | Method-dependent | No | Scalar | Callback iterations |
| SciPy differential evolution | Finite box | Supported SciPy constraints | Yes | Scalar | Callback iterations |

`status` describes why a run stopped.
`success` uses the solver's documented criterion.
A finite `point` alone does not certify convergence. The original
local/population methods use objective-change/spread criteria and final feasibility;
trust-region Newton and projected L-BFGS instead check projected stationarity.
Augmented Lagrangian checks feasibility, stationarity and complementarity, while
sampling can return a usable feasible sample when its budget is exhausted.
`MAX_ITERATIONS`/`MAX_EVALUATIONS` indicate budgets, `STOPPED` a requested stop,
`INFEASIBLE` an unsuccessful feasibility outcome, and `NUMERICAL_ERROR` a failed
numerical operation. Inspect constraint residuals and bounds before accepting a design for the application.
A penalized `objective_value` is a merit value that can differ from the physical objective.

Explicit `SamplingOptions.points` must be inside bounds by default. Set
`outside_points="sweep"` to evaluate outside continuous points without clipping.
Supplied rows override `max_evaluations`; integer metadata requests projection to
the feasible integer lattice. The initial record is the first evaluated point and
its own value. `batch_size` controls callback batches even without an objective
threshold. Constraint tolerance defaults to 1e-6 and remains configurable on the
problem constraints. Use generated sampling for a bounded budget-limited search.

`QuadraticProgram` and `QuadraticCoefficients` use `x.T @ Q @ x`; the standard
`ProgramCoefficients` representation uses `0.5 * x.T @ Q @ x`. Use `QuadraticProgram.from_coefficients(coefficients, bounds)` for the explicit
half-quadratic conversion; `LinearProgram.from_coefficients` handles affine
records. Models and option
arrays own read-only snapshots, independent copies that cannot be changed.
Explicitly supplied random generators remain stateful objects controlled by the caller.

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
does not eagerly import Matplotlib. Contours require new objective evaluations beyond the recorded optimization work.
For expensive models or models with side effects, disable backgrounds.
For exploratory plots, reduce contour resolution. For dimensions above
two, unplotted coordinates are held at `initial_point`. A two-coordinate view of a
higher-dimensional Pareto archive need not be a two-objective Pareto front.

`subplot_structure="grid"` means a two-column dashboard. It does not allocate independent figures.
Constraint boundary styles accept native contour keywords; violation-history
styles use `ProgressStyleOptions.violation_history` and native line keywords.
The constrained reference arrow is a geometric displacement, not a derivative.
Animation saves inherit the configured frame rate, dots per inch (DPI), and writer.
Saving restores the selected frame.
`selected_frames` selects still-image exports only.

An incumbent is the best feasible design recorded so far. Retention limits bound saved data rather than performed model work.
Local and population `history_limit` caps retained iteration records after
`history_stride` thinning. Local `retain_evaluations`, `retain_line_search`, and
`retain_derivatives` independently control response decomposition, detailed line
searches, and derivative/curvature arrays. Bayesian options also cap/stride
histories and independently retain per-iteration surrogate and candidate data.
Full retention remains the default. Sampling selects its incumbent incrementally rather than
rebuilding all preceding constraint arrays at each batch. Fitted point Gaussian
processes cache their factorization across predictions. Set `history_stride` on native local, population, or sampling options to
retain first/latest and every selected iteration while callbacks still receive
every iteration. Reduce budgets and use batch callbacks when full evaluated
point arrays would exceed available memory. Component tests check explicit work limits and retained numerical results.
Qualification has no elapsed-time threshold because machine load can change it.


## Numerical certificates and completion

The transparent simplex uses coefficient-scaled rows, an explicit basis owned
only by constraint rows, and primal/dual checks before reporting `OPTIMAL`.
One total pivot budget covers phase I, artificial-basis cleanup and phase II.
The separate HiGHS adapter accepts `LPBackendOptions` for `method`,
`max_iterations` and validated native `backend_options` (presolve, time limit,
feasibility/optimality tolerances and dual-edge strategy). SLP forwards this same
policy. Native simplex keeps its own pivot controls. Backend status is returned
without native pivot history. Mathematical QP infeasibility returns `INFEASIBLE`;
SQP translates an infeasible linearized subproblem to `NO_FEASIBLE_STEP`, which
does not certify nonlinear infeasibility. Active-set `save_tableau` retains accepted
iterates, and `print_tableau` prints active-set diagnostics; neither is a simplex
tableau. Semidefinite QPs may move along Hessian-null-space descent directions.

MMA keeps fixed coordinates fixed with finite reciprocal denominators. SQP shifts
indefinite Hessians for its convex QP model and uses merit weights strictly above
the QP multiplier magnitudes for restoration. Actual objective/residual evaluations
and the final first-order stationarity check decide the returned convergence signal.

Armijo accepts exact equality with the sufficient-decrease threshold.
If backtracking fails, the returned accepted step is zero and `converged` is false.
This is a no-motion fallback. It does not mean a trial satisfied the sufficient-decrease condition.
Line-search progress plots distinguish recorded backtracking, bracketing, and sectioning trials.
Their failure annotation identifies an unsuccessful search without changing its zero-step return.
`last_rejected_trial` separately exposes the last evaluated rejected design and value. BFGS safeguards use relative
curvature, so changing objective units does not introduce a unit-floor rejection.
Custom line searches must return a finite accepted multiplier within the
admissible segment (with a 32-epsilon roundoff allowance). An incomplete search
may still provide a usable accepted point; rejected trials remain separate.
Genetic extensions require finite row-aligned fitness, integer in-range parent
pairs, and exact child/mutation matrix shapes. Public crossover operators accept
paired `(n_pairs, n_variables)` matrices and `(n_pairs,)` fitness vectors. Default
fitness uses scaled differences and preserves ranking under objective unit changes.
Penalty iterations retain `inner_result`; inner stops and numerical failures
propagate to the outer termination, and vector objectives are scalarized per row
before the penalty is added.
Barrier mode (`barrier=True`) requires a base optimizer with `supports_infinite_objective = True`.
`differential_evolution` sets this attribute. A wrapper, such as `functools.partial`, must set it itself.
Custom penalties must return finite arrays matching residual shapes; barriers may
also return positive infinity to represent infeasibility. NaN and negative infinity
are rejected before they enter a merit or history.

Callback-accounted routes count actual objective and independent constraint rows and batches.
Counts include derivatives, start recovery, nested solves, and final validation.
Separate inequality and equality callbacks are counted separately.
Affine matrix arithmetic adds no user callback work. Integer starts are projected before any
model callback, and logged problem copies preserve linear and integer metadata. Sequential
results pair the recovered search initial point with its own objective value.

`feasible` reports verified final domain/residual feasibility, `converged` identifies
an established method stopping criterion, and `budget_exhausted` identifies budget
termination. Sampling and Pareto retain their documented useful-result `success`
meaning. Bayesian `success` and `converged` require a feasible objective-threshold
certificate. Its separate `useful_completion` marks a finite feasible incumbent
from threshold, iteration-limit or no-new-design completion. Harmless constraints
do not change either classification. Final Bayesian qualification reads the
selected observation's actual residuals, preserving source tolerances or the
explicit `constraint_tolerance` override. `selected_observation_index` identifies
that complete design/objective/constraint record; `selected_constraints` returns
its one-row residual evidence. Equal coordinates can have different noisy
observations. No constraint-only final measurement replaces this record.
The result also retains its effective `objective_threshold`.
Default Bayesian training deduplicates designs and never reevaluates known
acquisition candidates; set
`allow_repeated_evaluations=True` for explicitly noisy repeats. Counts include
actual repeated rows. Predicted improvement records are finite nonnegative scores.
Public point Gaussian process (GP) predictions default to response uncertainty, including observation noise variance.
For noise-free process uncertainty, request `uncertainty_kind="latent"`.
Expected improvement (EI) and probability of improvement (PI) request latent uncertainty explicitly.
Their iteration evidence identifies that quantity. Surrogate constraints enforce predicted
means during acquisition and actual residuals decide final feasibility. This
mean policy supplies no probabilistic feasibility certificate.
Python's compact GP keeps hyperparameter fitting off by default, and its supplied
NumPy generator owns randomness; native fitting and stochastic trajectories remain
runtime-specific algorithm contracts.
The caller-supplied trainer currently returns the compact point `GaussianProcess`;
a generic training protocol is deferred until an additional maintained model
needs it. Plotting accepts the smaller structural prediction interface.

Plotters use retained iteration IDs and each record's pre-step origin under sparse
history. Landscape contours and line curves use saved `merit_function` context.
Requesting omitted derivative or line-search evidence raises an explicit error.
Zero-iteration population views display the static initial population.
Frames per second (FPS) controls encoded Graphics Interchange Format (GIF) and video timing. Later plotting evaluations are outside the completed
optimizer's evaluation counts. Bayesian design-of-experiments (DOE) points and pre-step models,
incumbents and evaluation offsets remain explicit under capped histories; missing
acquisition evidence raises an error. Frozen plot mappings own nested snapshots
while opaque Matplotlib collaborators remain borrowed. Native still-frame `dpi`
options override the typed animation DPI. `PlotOptions.resource_policy` and
`AnimationOptions.resource_policy` reject excessive sample/pair/panel/frame work
and owned-buffer estimates before allocation or callback work; explicitly larger
policies support trusted larger renders.

Pattern, sampling and Pareto options also accept `history_stride` and `history_limit`.
SamplingResult retains its complete evaluated sweep independently of this iteration
history cap. With `refinement`, `log_history_limit` caps the final merged logs as
well as each phase log, preserving their complete logged-row counters.

The transparent simplex scales each design coordinate by a finite movement range,
using box widths or nonnegative affine rows that imply a finite limit. Small slopes
across wide coordinates therefore keep their full objective contribution. Every
positive nonbasic reduced cost requires a pivot or a budget/unbounded outcome;
a fixed reduced-cost cutoff cannot suppress it. A separate dual lower-bound gap
includes residual costs over finite movement limits before an optimum is reported.
Public pivot designs and objectives remain in caller units.

The native convex active-set QP scales coordinate movement and affine row units
before solving KKT systems and feasibility repair. Its final lower-bound check
uses positive curvature for unrestricted coordinates and finite box support for
null-space residuals. This supports both bounded semidefinite descent and
unbounded-coordinate positive-definite optima.
Positive definite curvature is positive in every nonzero direction.
Positive semidefinite (PSD) curvature permits zero-curvature directions but no negative-curvature direction.
PSD validation balances positive diagonal units.
It rejects negative diagonal values or incompatible curvature in zero-diagonal rows.
Only matrix roundoff is tolerated. Symmetric averaging preserves representable
subnormal coefficients while avoiding overflow in large finite sums. Zero-diagonal
rows require raw symmetric cancellation; positive diagonal blocks are balanced
before averaging, so fractional-subnormal coupling cannot hide negative curvature.
Conversion from the half-quadratic convention rejects a nonzero coefficient that
would be lost to underflow. The model stores its validated symmetric coefficients,
so objective and derivative evaluations, histories and adapters use the same
mathematical function even when the input has large cancelling antisymmetric
terms. An unrepresentable subnormal symmetric midpoint raises an explicit
finite-precision error. Returned multipliers remain in caller units.

Bayesian `history_limit=0` disables retained acquisition history. Actual completed
cycles and evaluated callback rows remain available, and a stop callback still
receives the current iteration record. A user stop is reported separately from
useful completed threshold/budget/no-new-design outcomes.

The active-set tangent solve retains every strictly positive curvature eigenvalue.
It does not classify small positive curvature as a flat ray relative to a larger
eigenvalue. Only genuine flat projected slopes use null-space descent, so an
anisotropic positive-definite model keeps its finite minimizer even on unrestricted
coordinates. Step stopping is relative to transformed coordinate movement.
