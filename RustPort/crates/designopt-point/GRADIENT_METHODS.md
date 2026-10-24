# Native gradient methods and line searches

The gradient methods minimize finite scalar objectives at finite designs inside `PointBounds`.
Each endpoint can be finite or outward infinite. A fixed coordinate has equal finite endpoints.
The line search selects a finite nonnegative multiplier. Numerical derivatives fit the supplied bounds.

## Native interfaces

Import the methods, `LocalOptions`, and `GradientCallbacks` from `designopt_point::gradient_methods`.

```rust,ignore
steepest_descent(objective, initial_view, bounds, &options, callbacks)
quasi_newton(objective, initial_view, bounds, &options, callbacks)
conjugate_gradient(objective, initial_view, bounds, &options, callbacks, coefficient)
modified_newton(objective, initial_view, bounds, &options, callbacks, hessian)
```

`objective` is `&mut dyn Objective`. `initial_view` is a finite `ArrayView1<f64>`.
`bounds` is `&PointBounds`. Each method returns `Result<GradientOptimizationResult>`.
All four methods use `LocalOptions`. Newton has no separate positive-definiteness or fallback switches.

`GradientCallbacks` can supply a gradient, a convergence rule, and a progress observer.
Analytic gradients describe the complete objective scalar. `ObjectiveGradient` can probe that actual scalar.
`Hessian` returns a finite symmetric matrix. `ObjectiveHessian` permits counted scalar probes.
Omitted derivatives use the bounded numerical formulas described below.

The convergence callback receives consecutive scalar values and the completed step number.
A true return requests a final stationarity check. It does not certify convergence.
The progress callback observes a completed search and can request `Stopped`.
This callback runs before the next endpoint derivative check, independently of history retention.

## Defining direction calculations

Steepest descent starts with `d = -g`.
Only outward motion at an exactly active bound is removed.

Conjugate gradients use `d = -pg + beta * previous_direction`.
Here `pg` retains the interior gradient and zeros blocked outward components.
The coefficient callback receives the current and previous projected gradients.
The default Fletcher-Reeves coefficient is the squared ratio of their Euclidean norms.
Scaled norm accumulation avoids unnecessary raw-square overflow.
The first coefficient is ineffective. A changed blocked-coordinate mask also sets the effective coefficient to zero.
A non-descent recurrence restarts with projected negative-gradient motion.
The recurrence stores the direction before optional normalization.

Dense quasi-Newton starts with an identity inverse Hessian `H`.
A usable positive-curvature pair applies the inverse Broyden-Fletcher-Goldfarb-Shanno (BFGS) update.
A failed curvature guard keeps the current matrix.
For free coordinates F and active coordinates A, use the reduced inverse matrix
`H_FF - H_FA * solve(H_AA, H_AF)`.
This Schur complement represents the free Hessian system. Using only `H_FF` gives a different step.
The dense matrix requires quadratic storage and update work.

Modified Newton solves the free Hessian system after an identity shift.
Try zero shift when every free diagonal is positive.
Otherwise start with `1e-3 - min(diagonal)`.
A failed Cholesky factorization doubles the shift, with a minimum next shift of `1e-3`.
The accepted shift makes the reduced quadratic positive definite.
The iteration records `hessian_shift`.

Every method projects outward direction components at exact faces.
A non-descent direction falls back to the projected negative gradient.
The descent test uses the plain floating-point dot product.
Optional normalization affects only the line-search copy.
An endpoint is clipped and snapped toward a reached finite face within four rounding units.
The stored objective value must describe that exact endpoint.

## Defaults and numerical derivatives

`LocalOptions` defaults to 100 completed searches, unlimited objective rows, and no direction normalization.
Objective and gradient tolerances both default to `1e-6`. Dense inverse curvature tolerance defaults to `1e-12`.
The curvature tolerance accepts every finite nonnegative value, including values above one.

`gradient_step`, `hessian_step`, and `typical_x` are `CoordinateControl` values.
Use `Scalar(value)` or `PerCoordinate(Array1<f64>)`. Each entry must be positive and finite.
Gradient steps default to `cbrt(EPSILON)`, about `6.055e-6`.
Hessian steps default to `1e-4`. Typical coordinate scales default to one.
Coordinate i starts with `h = relative_step[i] * max(abs(x[i]), typical_x[i])`.

Finite differences use nominal central or one-sided three-point formulas.
Near a face, select the side with more room and shorten h to fit two probes.
Fixed coordinates contribute zero derivatives.
Preflight every stencil before sampling the scalar.
Submit every explicit probe in a derivative sweep through one counted batch.
Three probes must be finite, distinct, and close enough to their nominal offsets.
A distorted stencil returns an error instead of silently using different weights.
Sum weighted value differences before dividing by h.
Second derivatives divide twice; they do not form h squared.
This supports narrow intervals whose squared step underflows.

`finite_difference_gradient`, `finite_difference_hessian`, `finite_difference_jacobian`, and
`finite_difference_gradient_and_hessian` take optional bounds, relative and typical controls, and a known center.
The Jacobian stores responses in rows and variables in columns.
The combined gradient/Hessian sweep reuses the Hessian samples.
Numerical Newton also shares this sweep when both missing derivatives have equal coordinate steps.
Smoothness limits truncation error. Noise and rounding limit useful small steps.

`damped_bfgs_hessian_update(B,s,y)` returns `(updated, BfgsUpdateRecord)`.
The record has `skipped`, `damping`, `curvature`, and `model_curvature`.
If `s^T y < 0.2 s^T B s`, Powell damping mixes y with B*s to retain positive model curvature.
Zero steps or nonpositive model curvature leave B unchanged.
Nonfinite update arithmetic returns a numerical error.
`is_negligible_step` compares each displacement with ten spacings of that coordinate's reference scale.
It returns the decision, Euclidean norm, and a tolerance vector.

## Search acceptance and work

Golden section remains the default. Armijo is an explicit cheaper sufficient-decrease policy.
Changing this choice can change the path and solution quality.

Standalone searches take objective, start, direction, maximum step, optional bounds, options, and known starting value.
The maximum step can be positive infinity.
Backtracking additionally takes an optional scalar directional derivative before options.
Omission computes a bounded numerical gradient and reuses the known center.
Do not supply a full gradient vector in that argument.

Golden defaults are 20 bracketing/sectioning iterations, relative section tolerance `0.1`,
absolute initial step `1`, fallback maximum-step fraction `0.01`, and expansion factor `2`.
The fallback fraction applies when the absolute step exceeds the admissible maximum.
The guarded quadratic proposal is always evaluated.
Only a strict improvement at the returned proposal accepts it.
Best sampled diagnostics remain available, but do not replace the selected proposal.

Armijo defaults are fraction `0.3`, contraction `0.707`, initial step `1`, and 30 trials.
It accepts `f(x+t*d) <= f(x) + fraction*t*dot(g,d)`, including equality.
The scalar slope refers to the proposed direction, including when coordinate addition rounds.
Repeated rounded trial points are actual callbacks.

Each `_with_line_search` function adds a mutable `LineSearch` as its final argument.
The callback returns a finite multiplier inside `[0, maximum_step]` and an acceptance flag.
A false flag rejects the selection and records zero actual step.
A true flag can accept a nonmonotone endpoint, but cannot certify stationarity.
Reuse a scalar only from the last actual callback at matching endpoint coordinates.
Supplied trace values cannot establish endpoint evidence.

## Termination and diagnostics

Stationarity uses the infinity norm of the blocked-component gradient.
Interior components keep their full gradient units, even inside narrow intervals.
The success threshold is `gradient_tolerance * max(1, initial_projected_norm)`.
Only verified stationarity returns `Converged`.
A small objective change with a nonstationary final gradient returns `Stalled`.
A rejected search returns `NoFeasibleStep`.
An accepted step with unchanged stored coordinates returns `NoRepresentableProgress`.

Denied derivative or search work retains the last accepted design.
An interrupted search contributes no completed iteration.
A gradient or Hessian counter increases only after that derivative calculation completes.
Optional `analytic_gradient` and `analytic_hessian` counters record callback availability and attempts.
An absent callback gives `None`. A supplied callback starts at `Some(0)` before initial objective admission.
Each analytic attempt increments its optional counter before invocation, including a failed or budget-interrupted attempt.
Completed `gradient` and `hessian` counters keep their existing meaning.
Objective counts include actual callback rows and batches, including rejected trials.
No blocked callback contributes a row.
A denied complete stencil invokes no probe, even when a smaller partial stencil would fit.
A nested merit boundary counts its own transformed rows and batches.
Its batch closure admits physical objective rows first, then physical constraint rows.
Only the outer physical ledger reports those actual callback rows.
The inner merit limit remains independent of the shared physical budget.
The crate-private `limited_memory_bfgs_counted` body accepts that prepared boundary.
The public L-BFGS wrapper constructs the physical boundary.
An unavailable initial observation leaves `feasible=None`.
Observed bound feasibility uses `Some(true)`.
`solver_status` preserves the solver reason before any later shared qualification.

History, derivative arrays, and line traces are optional.
Progress callbacks remain active when history is disabled.
History stride and recent-record caps change storage, not decisions or counts.
No result certifies a global optimum.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
