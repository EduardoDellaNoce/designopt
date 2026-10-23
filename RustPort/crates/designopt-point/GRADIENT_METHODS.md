# Native gradient methods and line searches

The `gradient_methods` module minimizes finite scalars over finite box bounds.
The `line_search` module selects finite scalar steps along supplied directions.
The `differentiation` module provides bounded first and second derivatives.
All numerical work runs in Rust. Mutable callbacks can hold local state.

## Solver API

Import `LocalOptions`, `GradientCallbacks`, and the required method from `designopt_point::gradient_methods`.

```rust,ignore
steepest_descent(objective, initial_view, bounds, &local_options, callbacks)
quasi_newton(objective, initial_view, bounds, &local_options, callbacks)
conjugate_gradient(objective, initial_view, bounds, &local_options, callbacks, coefficient_callback)
modified_newton(objective, initial_view, bounds, &newton_options, callbacks, hessian_callback)
```

`objective` is `&mut dyn designopt_point::Objective`.
`initial_view` is one `ndarray::ArrayView1<'_, f64>` inside `&designopt_core::DesignBox`.
All methods return `designopt_core::Result<GradientOptimizationResult>`.

`GradientCallbacks::default()` uses bounded numerical derivatives and no user callbacks.
Its optional fields are:

- `gradient`: `&mut dyn Gradient`, differentiating the complete objective scalar.
- `convergence`: `&mut dyn FnMut(f64, f64, usize) -> bool`, receiving consecutive scalars and the one-based step.
- `progress`: `&mut dyn FnMut(&GradientIteration) -> bool`, observing attempted searches independently of history retention.

The convergence callback replaces the objective-change rule.
Returning true requests stationarity verification. It does not certify convergence directly.
The progress callback requests `Stopped`, which is not a successful convergence result.

Conjugate gradients accept an optional `ConjugacyCoefficientCallback` as the final argument.
Its signature is `FnMut(ArrayView1<'_, f64>, ArrayView1<'_, f64>) -> Result<f64>`.
The vectors are current and previous full gradients. The returned coefficient must be finite.
`None` selects the guarded Fletcher-Reeves formula.

Modified Newton accepts an optional `&mut dyn differentiation::Hessian` as its final argument.
`Hessian::evaluate(&mut self, ArrayView1<'_, f64>) -> Result<Array2<f64>>` returns a finite symmetric matrix.
A matching mutable closure implements this trait automatically.
`None` selects bounded numerical second derivatives.

## Distinct direction calculations

Steepest descent uses `d = -g` before active-bound projection.
The negative gradient gives greatest local linear decrease per unit Euclidean displacement.

Conjugate gradients use `d = -g + beta * previous_direction`.
Fletcher-Reeves uses `beta = dot(g,g) / dot(previous_g,previous_g)`.
The public `fletcher_reeves_coefficient` returns zero for negligible or nonfinite squared-norm ratios.
A non-descent recurrence restarts with zero coefficient.
The recurrence keeps the projected direction before optional normalization.
Only the line-search copy is normalized, so normalization does not alter recurrence scale.
Exact searches on a quadratic produce conjugate directions in exact arithmetic.
Bounds and inexact searches can remove that property, which makes the descent safeguards necessary.

Quasi-Newton uses `d = -H*g`, where `H` approximates the inverse Hessian.
It starts from identity and applies the Broyden-Fletcher-Goldfarb-Shanno (BFGS) inverse secant update.
The relative curvature guard admits only usable positive `dot(step, gradient_change)` values.
Nonfinite updates are discarded. Non-descent matrix directions reset identity.
The matrix costs quadratic storage and update work in the variable count.
Limited-memory BFGS avoids this dense storage when variable counts make it costly.

Modified Newton solves `hessian * d = -g`.
Its default Cholesky check tests positive definiteness, meaning positive curvature in every direction.
A failed check selects negative-gradient motion by default.
A singular or nonfinite linear solve also selects negative-gradient motion.
The later projected-descent safeguard can replace an unsuitable indefinite Newton direction.
Disabling the definiteness check does not disable that final safeguard.

Every method removes outward direction components at active bounds.
An eight-relative-machine-epsilon band accounts for rounding near a face.
When projection removes useful model descent, the method tries projected negative-gradient motion.
It never treats a zero direction as convergence without the stable stationarity test.

## Local options

`LocalOptions` defaults to 100 attempted searches and no objective-call cap.
`objective_tolerance` and `gradient_tolerance` both default to `1e-6`.
The first controls a progress stop. The second controls a stationarity certificate.
The gradient step is `sqrt(f64::EPSILON)`; the Hessian step is `cbrt(f64::EPSILON)`.
The dense curvature tolerance is `1e-12`.
Direction normalization is disabled by default.

`line_search` defaults to `LineSearchOptions::GoldenSection(GoldenSectionOptions::default())`.
Set `LineSearchOptions::Armijo(BacktrackingOptions)` explicitly to choose sufficient-decrease backtracking.
Armijo can cost fewer evaluations, but it does not refine a local line minimum.
This choice can change the path and final solution quality.
The port preserves the more thorough Python golden-section default.

Diagnostics use `retain_history`, `retain_derivatives`, `retain_line_search`, `history_stride`, and `history_limit`.
All retention flags default to true. The stride defaults to one, and the optional recent-record cap defaults to `None`.
Counts and attempted-step totals remain independent of retention.

`ModifiedNewtonOptions` contains `local: LocalOptions`, `check_positive_definite=true`, and `gradient_fallback=true`.

## Truthful termination and counts

The stable projected-gradient norm limits each derivative by its available distance toward descent.
For a positive derivative, its magnitude is `min(g_i, x_i-lower_i)`.
For a nonpositive derivative, its magnitude is `min(-g_i, upper_i-x_i)`.
This equals the exact-arithmetic mapping `abs(x_i-clip(x_i-g_i))` without subtracting a rounded gradient step.
It preserves nonzero derivatives at large coordinates and under strict small-gradient tolerances.

`Converged` requires that norm to meet `gradient_tolerance`.
A progress stop with a larger norm returns `Stalled` and `success=false`.
Search failure, unavailable representable progress, objective budgets, and user stops are also non-success outcomes.
`feasible` certifies the supplied inclusive box only. These methods do not check general constraints.

`GradientOptimizationResult` stores the method, retained and initial designs/scalars, termination,
box feasibility, attempted-search count, counts, optional stationarity norm, elapsed seconds, and history.
An unavailable scalar or derivative uses `None`, including a zero-budget initial stop.
An improved candidate survives budget interruption during line search or final gradient verification.

Objective counts include actual numerical probes and rejected line samples.
Gradient and Hessian counts include attempted calculations, even when a budget interrupts numerical work.
Subproblem counts include attempted Newton linear solves.
General-constraint counts are zero because this module does not invoke constraint callbacks.
Numerical searches reuse a known center scalar and evaluated accepted line values.
This avoids duplicate deterministic model work relative to the Python loop's explicit endpoint re-evaluation.
Custom searches verify the selected endpoint through a separate counted objective call.

## Standalone line searches

`line_search::golden_section_search` takes objective, start, direction, finite maximum step, options, and optional starting value.
`line_search::backtracking_search` additionally takes a finite supplied gradient before its options.
The supplied gradient avoids unbounded numerical probes for domain-limited callbacks.
Starting values must equal the actual objective at the starting design.

Golden-section defaults match Python: separate 20-iteration bracketing and sectioning limits,
relative interval tolerance `0.1`, initial maximum-step fraction `0.01`, expansion factor `2`, and evaluated interpolation.
Expansion or contraction seeks a sampled bracket or a decreasing admissible endpoint.
Golden-ratio interior comparisons refine the interval under a local unimodality assumption.
A guarded scaled parabola proposes the final interpolation point.
When interpolation is evaluated, the result keeps the best evaluated scalar if the proposal is worse.
This safeguard prevents an interpolated proposal from discarding a better sampled point.

Armijo defaults are sufficient-decrease fraction `0.3`, contraction `0.707`, and 30 trials.
The test requires strict improvement and sufficient decrease of the actual rounded displacement.
A failed search returns a zero selected step while preserving rejected-trial evidence.

`ScalarLineSearchResult` contains the selected step/point/scalar, best evaluated step/point/scalar,
line completion flag, budget flag, actual objective-call count, and optional phase history.
Line completion does not certify gradient stationarity or global optimality.
With `evaluate_final_step=false`, the selected interpolation scalar is `None`.
The best evaluated candidate remains available independently of this proposal and optional history.

## Custom line-search API

Each local method has an additive function ending in `_with_line_search`.
Keep the original arguments, then add `&mut dyn line_search::LineSearch` as the last argument.
The conjugate method keeps its coefficient callback before this argument.
The Newton method keeps its Hessian callback before this argument.
Existing functions, `GradientCallbacks`, and default policies remain unchanged.

Implement `LineSearch::search(objective, point, direction, maximum_step) -> Result<LineSearchResult>`.
A matching mutable closure also implements the trait.
The objective is `&mut dyn Objective`; point and direction are borrowed `ArrayView1<f64>` values.
Return the root `LineSearchResult` type with a finite multiplier in `[0, maximum_step]`.
The allowance for rounded endpoints is `32*EPSILON*max(1, maximum_step)`.
The solver clips only excursions inside that allowance and rejects larger violations.
Convert `ScalarLineSearchResult` with `.into()` to reuse either native standalone search.
The conversion preserves every trace record, including unevaluated interpolation with a `None` scalar.
Both result types use the root `LineSearchIteration` record, including phase and actual working interval.

The selected multiplier is independent of `converged` and rejected trace samples.
The solver evaluates that endpoint independently and retains changed endpoints even if their scalar increases.
This permits custom policies with intentional nonmonotone choices and matches the Python callback contract.
The custom completion flag never certifies gradient stationarity.
A zero multiplier with failed completion returns `NoFeasibleStep`.
Any completed selection that cannot change stored coordinates returns `NoRepresentableProgress`.
Its iteration record keeps the selected custom multiplier, even when coordinate rounding prevents movement.
Native default policies retain their strict-improvement safeguard.

All custom scalar queries and endpoint verification share the hard objective budget.
Scalar queries must have matching finite coordinates. The callback owns their model domain.
The solver counts actual calls and ignores the callback's reported `n_trials` for budget accounting.
An interrupted custom callback retains the previous accepted design, even if the callback swallows the budget error.
An endpoint verification blocked by the budget also retains that design.
The solver cannot infer an accepted multiplier from arbitrary custom probes.
Custom best-point fields compare only the solver-verified starting and selected endpoints.
The search count excludes the separate endpoint verification; total result counts include it.
Custom trace records retain supplied phase labels and working intervals.
Use `LineSearchPhase::Custom(String)` for a callback-defined phase name.
`LineSearchPhase::as_str()` borrows the phase and returns its name.
Present trace scalars must be finite. `None` means the search did not evaluate that record.
The solver's independent endpoint verification does not rewrite earlier unavailable trace scalars.
Supplied trace scalars remain callback evidence and do not replace independent endpoint evaluation.

## Scalar-aware derivative callbacks

Use `ObjectiveGradient::new(callback)` for a mutable `(scalar, point) -> Result<Array1<f64>>` callback.
The type is exported at the crate root. Pass it through the existing optional gradient argument.
Use `differentiation::ObjectiveHessian::new(callback)` for a mutable `(scalar, point) -> Result<Array2<f64>>` callback.
Pass it through the existing Newton or trust-region Hessian argument.
Both adapters can borrow local state. No solver signature or callback structure field changes.

The scalar argument is `&mut dyn Objective`. It evaluates the actual complete objective used by that solver.
The point is a borrowed finite `ArrayView1<'_, f64>`.
Return one finite gradient component per variable or a finite symmetric square Hessian.
The callback owns its numerical stencil and probe domain. It can capture the box for bounded probes.
Built-in bounded finite-difference functions can evaluate the supplied scalar directly.

All scalar probes consume the enclosing solver's hard objective budget.
Gradient and Hessian counts record one callback attempt, including incomplete attempts.
If a scalar probe exhausts that budget, the solver returns `MaxEvaluations` without exceeding the cap.
This remains true when a callback catches the probe error and returns a fabricated derivative.
No incomplete derivative can certify stationarity or produce an unverified accepted step.
Model errors that are not budget exhaustion propagate normally.

Existing point-only analytic closures remain supported unchanged.
`Gradient::evaluate_with_objective` and `Hessian::evaluate_with_objective` default to their point-only methods.
The adapters override these methods. Their point-only `evaluate` methods reject missing scalar context explicitly.
Direct calls to `evaluate_with_objective` use the supplied scalar; only a solver context supplies its budget ledger.

## Bounded derivative API and limits

`differentiation::finite_difference_gradient` and `finite_difference_hessian` take a mutable objective,
one finite bounded design view, a box, a positive relative step, and an optional finite center scalar.
They return a finite vector or symmetric matrix.
`differentiation::projected_gradient_norm` exposes the validated stable stationarity measure.
`differentiation::bfgs_inverse_update` exposes the guarded dense update and its applied/skipped decision.
`differentiation::bfgs_hessian_update` exposes the corresponding direct Hessian update.
`differentiation::finite_difference_jacobian` accepts a mutable `VectorFunction` and returns response derivatives in rows.
Its optional center response uses `Option<ArrayView1<'_, f64>>` and saves the center callback.
Response width must stay finite and constant across probes. Empty responses produce zero-row matrices.
Fixed coordinates contribute zero columns. The callback trait accepts matching mutable vector-response closures.

The stencils use central probes inside bounds and one-sided probes near an endpoint.
Fixed variables contribute zero gradients and Hessian rows/columns without objective probes.
Actual rounded probe positions determine interpolation weights.
The Hessian reuses axial samples when mixed-derivative stencils overlap them.

Require three representable probes per free coordinate and finite normal squared steps.
Assume a locally smooth deterministic scalar at ordinary engineering magnitudes in double precision.
Unsupported stencils and nonfinite callback derivatives return explicit errors.
Smaller steps reduce truncation error but amplify objective noise and floating-point rounding.
No method certifies a global optimum.

## Direct secant update and step classification

`bfgs_hessian_update(&hessian, step.view(), gradient_change.view(), curvature_tolerance)`
returns `Result<(Array2<f64>, bool)>` from the public `differentiation` module.
Use a nonempty finite square matrix and matching finite vectors.
The matrix must be symmetric within relative `1e-8` and absolute `1e-12` tolerance.
The native curvature tolerance must lie in `[0,1)`; `1e-12` is the usual choice.
Invalid dimensions, values, symmetry, or controls return `InvalidInput`.
Inputs remain unchanged. A rejected update returns an unchanged owned matrix and `false`.

Broyden-Fletcher-Goldfarb-Shanno (BFGS) uses displacement `s`, gradient change `y`, and current Hessian `B`.
Require both relative tests:

```text
s^T y   > tolerance * norm(s) * norm(y)
s^T B s > tolerance * norm(s) * norm(B s)
```

Then calculate the visible direct update:

```text
B_new = B - (B s)(B s)^T / (s^T B s) + y y^T / (s^T y)
```

The two rank-one vectors are divided by their denominator square roots before outer multiplication.
This avoids unnecessary raw-square overflow and underflow.
Both guards are relative; small positive curvature has no arbitrary absolute floor.
Nonfinite or unrepresentable arithmetic rejects the update conservatively with `false`.
This includes overflowing norm products and lost positive rank-one factors or terms.
It can skip an update that a more extensively rescaled formula could compute.
The accepted matrix satisfies the direct secant relation `B_new*s = y` in exact arithmetic.
If the input is positive definite, positive curvature preserves that property in exact arithmetic.
This public utility does not replace the separately owned constrained solver's internal policy.

`is_negligible_step(step.view(), reference.view())` returns `Result<(bool, f64, f64)>`.
The values are the decision, Euclidean step norm, and tolerance, in that order.
Require finite vectors. Empty vectors and independent lengths are valid.
For example, a reference can concatenate the two endpoints of a displacement.
The mathematical decision matches Python:

```text
step_norm <= sqrt(f64::EPSILON) * max(1, reference_norm)
```

Scaled squares preserve tiny nonzero steps and avoid avoidable raw-square overflow.
The reference is scaled before its norm to keep a representable tolerance when the raw norm would overflow.
Nonfinite input returns `InvalidInput`. An unrepresentable returned diagnostic returns `Numerical`.
All successful numerical outputs are finite and nonnegative.
This classification indicates a small displacement at floating-point scale.
It does not certify stationarity, feasibility, or solver convergence.

## Current scope differences

The Rust local methods accept explicit scalar objectives and boxes, rather than Python problem scalarization objects.
General constraint feasibility belongs to the separate constrained module.
This module exposes golden-section and Armijo choices plus mutable custom line-search callbacks.
Custom gradient, Hessian, conjugacy, convergence, and progress callbacks are also supported.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
