# Point application programming interface (API)

## Public entry points

`designopt.point` provides concise public imports.
The implementation modules below own algorithms, options, and history records.
Here, ownership identifies the module that defines each public name.
A contract specifies input and result rules. A callback is a supplied function called during optimization.
Examples and internal callers can import those definitions directly.

::: designopt.point
    options:
      show_root_heading: true
      members_order: source

## Shared problem and result contracts

Gradient records describe a transition from `starting_point` to `point`.
`objective_value` belongs to the endpoint; gradients and curvature belong to
`starting_point`. Results use `initial_point` and `initial_objective_value` for
the initial state. Method overviews explain population and acquisition timing.

Every callback uses sample-major arrays: one design per row.
Constraint matrices have exactly one row per requested design, including empty requests.
`(0, k)` preserves the known width of an empty request.
`None` or `[]` denotes an absent constraint channel, a group of returned constraint columns.
Nonempty objective evaluations require at least one output column.
A constant zero objective must return a real zero value explicitly. Logging uses the same
real-valued validation boundary and preserves scalar and matrix layouts.

Linear and nonlinear constraints retain their own acceptance tolerances when
composed. `ConstraintValues.feasible()` uses each source's column limits;
`feasible(tolerance=...)` deliberately applies one explicit global override.
The fallback for unannotated residuals remains `1e-6`. Linear programming (LP) and quadratic programming (QP) result problems
retain their affine constraints, weighted sums of variables plus constants, and can be inspected or replayed by a generic
solver. Callback LP/QP recovery uses bounded centered/scaled probes by default,
holds fixed coordinates fixed, and counts recovery and validation callback work.
`LPBackendOptions` controls HiGHS; `SimplexOptions` belongs to the Python simplex implementation.
A backend is the selected calculation implementation. Recovery probes evaluate controlled points to infer and verify program coefficients.

Violation scalarization combines several response violations into one value.
It uses ordered output target intervals and positive finite
normalization divisors. For positive weights, increasing a positive target
violation increases its linear merit. Ordinary objective direction remains an
explicit weighting choice. A custom `EvaluationOptions.scalarizer` applies only
to multiple output columns. The full merit adds Lagrange and merit-weight terms;
with penalty factor `c > 0`, it adds `c * barrier + penalty / c`. Increasing `c`
strengthens barriers and weakens penalties, and zero disables both additions.

Mapped workflows retain raw `-inf` and `+inf` responses in their response records.
`optimize_performance_score` replaces inactive physical `-inf` deficits with `-1`
before applying the positive physical weight. A weight of two therefore gives `-2`.
Rejected `+inf` residuals use weighted finite placeholders. A separate, unweighted
positive inequality preserves rejection, even when a custom mapper omits that response.
Rejected objectives use the finite placeholder one. Final qualification keeps raw
rejection authoritative. Ordinary objective and nonlinear residual callbacks still
require finite values; `NaN` is invalid at every response boundary.

Quantity mappers receive only nonrejected rows. Multiple objective columns retain
the selected solver's scalarization. Mappers must support `(0, k)` response batches to discover unknown
output widths when the first batch is entirely rejected. Once a width is known,
an entirely rejected batch does not invoke that mapper. Exact latest batches and
uniquely matched subsets reuse their raw observation; duplicate coordinates prevent
ambiguous subset reuse.
The performance-score objective has a known width of one and needs no empty score query.

`EvaluationBudget` optionally limits actual objective and constraint callback
rows across initialization, numerical probes, nested work, preparation, and final
checks. Whole batches must fit before invocation. If the budget is exhausted, raise `EvaluationBudgetExceededError` with status `MAX_EVALUATIONS` and actual row and batch counts.
The error also retains a feasible scalar incumbent, the best feasible scalar-objective design recorded so far, when one was captured.
Unavailable incumbent evidence is `None`. No extra verification calls are spent after exhaustion. Callback
internals and later plotting work are outside the cap. Scoped
`FeasibleStartOptions` can also limit recovery independently, and reuse the main
population generator unless a recovery generator is explicitly supplied.

SciPy analytic derivative counts are actual boundary calls; without a caller-supplied derivative,
they use available SciPy implementation counts, or `None` for unavailable evidence.
The differential-evolution adapter supports serial sample-major callbacks and
rejects `vectorized=True` or `workers != 1` before model evaluation. `SolverSpec`
loads only the selected implementation and options type and can describe a small
caller-provided adapter without editing a process-wide stored list of solver implementations.
An adapter presents one implementation through the solver's expected interface.
Dispatch selects and invokes that implementation; lazy loading imports it only when selected.

::: designopt.point.problem
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.program_models
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.options
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.results
    options:
      show_root_heading: true
      members_order: source


::: designopt.point.least_squares
    options:
      show_root_heading: true
      members_order: source

## Methods

Each module starts with its mathematical interpretation and an executable example.

::: designopt.point.methods.trust_region
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.limited_memory_bfgs
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.nelder_mead
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.covariance_matrix_adaptation
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.augmented_lagrangian
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.gauss_newton
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.levenberg_marquardt
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.steepest_descent
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.conjugate_gradient
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.quasi_newton
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.modified_newton
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.genetic_algorithm
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.differential_evolution
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.particle_swarm
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.pattern_search
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.sampling_optimization
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.pareto_search
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.bayesian_optimization
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.sequential_linear_programming
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.sequential_quadratic_programming
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.method_of_moving_asymptotes
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.penalty_barrier
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.simplex
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.active_set
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.linear_program
    options:
      show_root_heading: true
      members_order: source

## Workflow contracts and logging

::: designopt.point.workflow_contracts
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.workflow_dispatch
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.programming
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.workflow_mapping
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.workflow_wrappers
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.workflow_logging
    options:
      show_root_heading: true
      members_order: source
