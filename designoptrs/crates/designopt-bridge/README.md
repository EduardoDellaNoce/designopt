# DesignOptRs native operation bridge

This safe Rust crate exposes native workflows through typed values and named operations.
The C++ and Julia interfaces use this crate through [designopt-capi](../designopt-capi/README.md).
Neither interface needs Python.
The numerical engines remain in their existing crates. This bridge implements no replacement numerical method.
The Python PyO3 adapter remains separate. Both paths use native scoring and SSO policy names,
constrained callback applicability, and named evaluation counters.
Host array conversion, object ownership, and exception transport remain in their respective adapters.
The C application programming interface (API) uses a stable application binary interface (ABI).

## Operations and objects

`Registry::standard()` registers the current native operations and classes.
`Registry::describe()` returns their names, parameters, defaults, methods, and documentation.
The `designopt-describe` executable prints this metadata without running a numerical method.
Descriptions are calculated from current registrations. No separate operation inventory needs maintenance.

Calls use a record with `positional` and `keywords` fields.
Positional arguments form a list. Keyword arguments form an ordered record.
Unknown options and incorrect types fail explicitly.
Factory-only classes have no invented public constructor.
Use qualified operations such as `CandidateRegion.fit_box` and `WorkflowClassifier.from_fitted`.
Solution space optimization (SSO) combines box and component workflows.

| Family | Native workflows |
| --- | --- |
| Core | Checked arrays, boxes, geometry, measures, distances, mappings, sampling, derivatives, filters, and integration. |
| Point | Local, population, constrained, Bayesian, linear/quadratic, least-squares, and multiobjective optimization; the `solve` workflow and the mapped quantity workflows. |
| Regions and SSO | Region lifecycles, custom providers, box/component search, evaluators, families, and numerical batch studies. |
| Surrogates | Regression, classification, uncertainty, validation, selection, acquisitions, sampling, and learning. |
| Truss | Sparse analysis, prepared geometry, parametric batches, and truss definitions. A rejected design has the error detail `truss_rejection`. |

C++ and Julia reach truss analysis through the generic call, in the `truss` family.
Python alone exposes plotting, X-Ray, and scientific file/table IO, because the host languages own those.
Foreign interfaces also exclude application models.
The native Rust and Python products keep their existing interfaces.
The excluded batch IO functions are `read_box_batch_cases`, `read_component_batch_cases`, and `write_batch_cases`.

## Values and numerical signals

`Value` contains records, lists, typed arrays, scalars, native objects, and callbacks.
A native object keeps Rust-owned state across calls. A callback is a function supplied by the caller.
Arrays use row-major storage. A sample occupies one row.
Inputs are copied. Native code never keeps a borrowed host array.
These copies prevent callback mutations from changing retained algorithm state. They add boundary cost.
Real values preserve NaN and signed infinity. Missing values remain `Value::None`.
Boolean scalars do not count as real numbers. Integer controls require integer values.
A text that names one choice of a fixed set, such as a method, a metric, or a policy, follows the choice-name rule
of `designopt_core::choice_names`: the ASCII letters `A` to `Z` are lowered and `_` reads as `-`, and nothing else
changes. The bridge passes the canonical name to the native code. Option keys and record keys stay exact.
`PlainValue` excludes objects and callbacks and can cross threads as owned data.
Evaluator metadata uses it. A host attaches a plain tree to a `DesignEvaluation` (`metadata` keyword) or returns one
from `evaluator_snapshot` and `start_batch_row_metadata`. Native run records must be able to move between threads,
so the bridge stores the tree as `PlainValue` and returns the same tree in `evaluation_metadata`,
`evaluator_snapshot`, and the `metadata` getter. An object or a callback in the tree is a type error.

A completed bridge call does not imply optimization success.
Read the native `status`, `solver_status`, `success`, `feasible`, and `message` fields.
Missing observations never become false feasibility or a numeric zero.
The bridge retains native work admission, physical callback order, histories, and diagnostic availability.
Box membership trials and region constructions have different costs and counter scopes.
The native construction cap does not count every membership-only trial.

## Callbacks and counted probes

Objects and callbacks stay on their creating thread.
Shared ownership does not make native state transferable to another thread.
A frozen dynamic region is the exception: native code can move it to a worker thread.
Its provider keeps the callback record, the callbacks, and the error latch in thread-local storage of the creating thread,
behind a handle that can cross threads (an owner-thread cell). No `unsafe` code is involved.
A query on another thread returns a region callback failure and runs no host code.
A region that drops on another thread releases its host state on the owner thread at the next region construction there.
Every callback receives a positional list and a temporary native scope.
Foreign callback arguments are borrowed for that invocation. Clone values before retaining them.
Scope services take raw arguments, without the outer operation envelope.
They expire when the callback returns.

Point callbacks use `point.objective` and `point.constraints` for counted native probes.
A constraints callback returns a `ConstraintResiduals` object, a list `[inequality, equality]`,
or a record with the keys `inequality` and `equality`.
The plain forms pass the same constructor checks. They avoid one nested constructor call per evaluation.
The point operations `optimize_population`, `covariance_matrix_adaptation`, `sampling`, `pareto_search`,
`optimize_population_domain`, `pareto_search_domain`, `optimize_gradient`, `limited_memory_bfgs`,
`pattern_search`, `pattern_search_with_constraints`, `optimize_constrained`, `verify_constrained_stationarity`, `bayesian_optimization`, and `solve` accept `vectorized=False` by default.
Other point operations do not accept the keyword.
With `vectorized=True`, the objective receives one real matrix with one design per row and returns one value per row.
A Pareto objective returns one objective row per design. A constraints callback returns a list with one residual reply per row.
A convergence callback of `optimize_gradient` and of the constrained methods receives one state record
`{iteration, point, starting_point, objective_value, starting_objective_value, tolerance, constraints}` and returns a Boolean stop request.
A custom `acquisition_function` of `bayesian_optimization` uses `point.surrogate_prediction` with a design matrix
or `{points, uncertainty_kind}` and receives `{mean, standard_deviation, uncertainty_kind}` from the model fitted before
that acquisition. The native solver lends the model only for that call, so a scope service, not an object, carries it.
With `modeled_feasibility`, a retained iteration record holds `previous_feasibility_model`, a factory-only `FeasibilityModel`
object. Its `probability` method returns the probability of feasibility of design rows with the formula of the search,
so a host that redraws the score of an iteration uses the values that the search used.
The `evaluation` merit record of the gradient, L-BFGS, trust-region, and domain population operations takes host callbacks:
`scalarizer` maps objective rows to one value per row, and the penalties and the barrier map a one-row residual matrix to a matrix of the same shape.

Other host callbacks return plain values. A distance function in a metric position maps `[first, second]` to the distance matrix.
A variant scorer (`variant_good`, `variant_bad`) maps `[deficits, weights]` to one score per row.
A stencil model or adapter may return a `FunctionEvaluation` object, whose string metadata the result keeps per call.
A truss modulus function maps the modulus matrix to a matrix of the same shape.
A `training_weight_function` maps `[measures, lower_limits, upper_limits]` to one weight per fit row.
The native solvers then send each complete independent batch in one call: a population generation, a derivative stencil, or a complete poll.
This saves one host crossing per design. The counted rows stay the same; `objective_batches` and `constraint_batches` count calls.
A denied probe returns None. The callback must immediately return None.
The adapter restores the native denial before it parses a derivative or selected point.
The custom method of moving asymptotes (MMA) solver receives objective, initial variables, bounds, and constraints.
These are four separate arguments.
Its supplied native callables use the active `bridge.callback` scope service.

Component rankers can request lazy native measures through their scope.
Family optimizers use `evaluate` with a real sample matrix.
A family `metaheuristic` uses `sso_regions.assignment_cost` with one label vector (a list or an index array).
It returns the verified finite cost of the decoded assignment, or `+inf` for an assignment without a verified design
and after a budget or cancellation stop. Invalid labels fail the request. The family call then returns that first error,
also when the callback catches it. This is a step protocol: the host drives the outer search one cost request at a time,
while the native family call keeps the label decoding, the memo, and the budget.
These services join the owning native ledger. They do not make hidden uncounted model calls.
Foreign family callbacks receive supplied option channels as separate appended records.
This replaces Python keyword expansion while preserving every supplied option.

Each native query on a `dynamic_region` first takes a working copy of the provider.
By default, that copy calls the host snapshot callback, so mutable host state stays detached.
`stateless=true` promises that no provider callback keeps mutable state.
Working copies then share the callbacks without a host call. A classify query makes one host call instead of two.
A wrong promise lets one query change the result of another. A provider that counts its own calls sees fewer calls.

Callback surrogates require explicit fit, predict, and snapshot providers.
The snapshot provider must detach mutable captures for retained fitted models.
Nested model calls restore the enclosing callback-failure session after return or unwinding.

## Failures and evidence

`BridgeError` separates binding failures from algorithm result statuses.
The first host callback failure keeps its category and message.
Language wrappers retain the original host exception for rethrow.
Native errors can add plain evidence under schema `designopt.error-details/1`.
This includes case or region context and the `truss_rejection` signal.
Error evidence contains no native object or callback handles.

Malformed evidence becomes checked `details_validation_error` text.
It cannot replace an earlier host failure or expose an invalid array view.
A later native panic can add `native_panic.message` while the earlier host failure remains authoritative.
Caught native scope panics resume only inside Rust after the foreign callback returns.
This permits normal Rust unwinding to poison an interrupted native object borrow.

## Use and qualify

Start with the [C++ guide](../../cpp/README.md) or [Julia guide](../../julia/DesignOptRsWrapper/README.md).
The [C API guide](../designopt-capi/README.md) defines ownership and thread rules.
Run the separate local lanes in [qualification.md](../../qualification.md#foreign-rust-qualification).
Rust tests and static checks do not replace C++ compiler tests or Julia package tests.
Source registrations and successful examples do not establish complete cross-language parity.
