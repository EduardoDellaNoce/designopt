# Native gradient methods and line searches

The gradient methods minimize finite scalar objectives at finite designs inside `PointBounds`.
Each endpoint can be finite or outward infinite. A fixed coordinate has equal finite endpoints.
The line search selects a finite nonnegative multiplier. Numerical derivatives fit the supplied bounds.
The lesson `point_gradient_search` of `designopt-examples` compares the four methods in the Rosenbrock valley, and
`point_progress_views` replays a steepest-descent run in the gradient and line-search progress views.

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

The convergence callback receives one `ConvergenceState` after each completed step with a changed endpoint:
the one-based `iteration`, the designs `starting_point` and `point`, their objectives `starting_objective_value`
and `objective_value`, the `tolerance` (`objective_tolerance`), and `constraints: None`.
A rule can therefore test the displacement or one coordinate, not only the objective change.
A true return requests a final stationarity check. It does not certify convergence.
DesignOptPy passes the same state to its `convergence_function`.
The progress callback observes a completed search and can request `Stopped`.
This callback runs before the next endpoint derivative check, independently of history retention.

The plain entry points check the box only. `gradient_method_with_constraints` adds nonlinear constraints:

```rust,ignore
gradient_method_with_constraints(method, objective, initial_view, bounds, constraints,
    &options, &evaluation, callbacks, hooks)
```

`constraints` is `&mut NonlinearConstraints`, and `evaluation` is the `EvaluationOptions` merit policy
(DesignOptPy `LocalOptions.evaluation`). The method minimizes the merit; see the README section "Merit evaluation".
`GradientMethodHooks` holds the modified-Newton Hessian, the conjugacy coefficient, and a custom line search.
A hook that does not belong to `method` is an input error. Supplied derivatives describe the merit.
`limited_memory_bfgs_with_constraints` and `trust_region::trust_region_with_constraints` are the family entry points.
Every merit row costs one objective row and one constraint row; `max_evaluations` caps their sum.
A `+inf` trial merit (a barrier outside its interior) is a rejected trial; its record keeps `+inf`.
`+inf` ranks after every finite merit, so the trial fails acceptance at any finite merit magnitude.
A custom line search or derivative callback that evaluates the solver scalar receives `+inf` there.
A `+inf` merit at a finite-difference probe is an `Evaluation` error.
The final qualification reads the residuals of the returned design: a fresh query without a cap,
or the agreeing residuals observed with its merit rows under a cap. A merit minimum at an infeasible
design reports `Infeasible`. `constraint_violation` is the largest raw excess of that evidence;
the plain entry points report `Some(0.0)` for a design in the box.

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
The solver applies the complement to the free gradient with vectors and does not form it:
`t = H_AF g_F`, solve `H_AA z = t`, then `d_F = -(H_FF g_F - H_FA z)`.
Only `H_AA` is copied, and its LU factorization has one right-hand side.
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
Native line-search trials use the same clipping and snapping, so an accepted trial is the endpoint
and its value needs no second call. Custom searches keep clipped trials without snapping.

## Defaults and numerical derivatives

`LocalOptions` defaults to 100 completed searches, unlimited objective rows, and no direction normalization.
Objective and gradient tolerances both default to `1e-6`. Dense inverse curvature tolerance defaults to `1e-12`.
`objective_relative_tolerance` defaults to `0.0`, which keeps the absolute objective-change rule.
The curvature tolerance accepts every finite nonnegative value, including values above one.

`gradient_step`, `hessian_step`, and `typical_x` are `CoordinateControl` values.
Use `Scalar(value)` or `PerCoordinate(Array1<f64>)`. Each entry must be positive and finite.
Gradient steps default to `cbrt(EPSILON)`, about `6.055e-6`.
Hessian steps default to `1e-4`. Typical coordinate scales default to one.
Coordinate i starts with `h = relative_step[i] * max(abs(x[i]), typical_x[i])`.
With `use_relative_step_size = false` the solvers use the absolute step `h = step[i]` instead.

Finite differences use nominal central or one-sided three-point formulas.
Near a face, select the side with more room and shorten h to fit two probes.
Fixed coordinates contribute zero derivatives.
Preflight every stencil before sampling the scalar.
Submit every explicit probe in a derivative sweep through one counted batch, or through
consecutive counted batches of at most `evaluation_batch_size` rows.
Three probes must be finite, distinct, and close enough to their nominal offsets.
A distorted stencil returns an error instead of silently using different weights.
Sum weighted value differences before dividing by h.
Second derivatives divide twice; they do not form h squared.
This supports narrow intervals whose squared step underflows.

`finite_difference_gradient`, `finite_difference_hessian`, `finite_difference_jacobian`, and
`finite_difference_gradient_and_hessian` take optional bounds, relative and typical controls, and a known center.
The Jacobian stores responses in rows and variables in columns.
Without a known center, the standalone gradient and Jacobian evaluate the center only when a one-sided
stencil weights it, or when no coordinate has a probe. Central probes give the center zero weight.
The combined gradient/Hessian sweep reuses the Hessian samples.
Numerical Newton also shares this sweep when both missing derivatives have equal coordinate steps
and equal offsets (`gradient_relative_points == hessian_relative_points`).
The shared sweep runs in two stages. The axial stage gives the gradient and the Hessian diagonal.
The stationarity test runs next, and only a nonstationary design pays for the mixed stage.
With equal general offsets, the complete core Hessian plan runs before the stationarity test,
and its first derivatives give the gradient.

`gradient_relative_points` and `hessian_relative_points` select general integer stencils of
`designopt_core::StencilDifferentiationPlan`, fitted inside the bounds, with the known objective
value as the base value. Set `gradient_step` for the stencil; the default suits three points.
`retain_derivative_records` keeps the finite-difference records of each iteration in
`gradient_record` and `hessian_record`; the records do not change counts, iterates, or statuses.
Smoothness limits truncation error. Noise and rounding limit useful small steps.

`gradient_stencil` selects `FirstDerivativeStencil::Central`, the default, or `Forward`.
A forward gradient reuses the known center and evaluates one probe per free coordinate.
Its truncation error is O(h), so set `gradient_step` to `DEFAULT_FORWARD_GRADIENT_STEP`, which is `sqrt(EPSILON)`.
Its relative error near `1e-8` can still block a stationarity test near `1e-6` on a badly scaled problem.

`hessian_differences` selects the modified-Newton Hessian formula when no Hessian callback is supplied.
`ObjectiveFourProbe`, the default, uses `2n` axial and `2n(n-1)` mixed objective rows.
`ObjectiveTwoProbe` uses `n(n-1)` mixed rows. For central stencils it forms
`H_ij = (f_pp + f_mm - f_i+ - f_i- - f_j+ - f_j- + 2 f(x)) / (2 h_i h_j)` from the axial samples.
The pure fourth derivatives cancel, but the error gains the mixed term `h_i h_j f_iijj / 4`,
and the seven-term sum has more rounding noise. One-sided pairs keep the four-probe formula.
`GradientDifferences` forms each Hessian column from central differences of the gradient callback.
It averages the matrix with its transpose. Each probe is one analytic gradient attempt in the counts.
It requires a gradient callback. Both alternatives can change the path, the counts, and the status.

`adaptive_initial_step` starts each native line search after the first at
`1.01 * 2 * (f_k - f_(k-1)) / (g_k^T d_k)` instead of `initial_step`.
Quasi-Newton and Newton directions keep at most `initial_step`. The default is false.
The adapted trial changes the sample positions and the path; the gain depends on the problem scaling.

`damped_bfgs_hessian_update(B,s,y)` returns `(updated, BfgsUpdateRecord)`.
The record has `skipped`, `damping`, `curvature`, and `model_curvature`.
If `s^T y < 0.2 s^T B s`, Powell damping mixes y with B*s to retain positive model curvature.
Zero steps or nonpositive model curvature leave B unchanged.
Nonfinite update arithmetic returns a numerical error.

`differentiation::bfgs_inverse_update_with_record(H,s,y,curvature_tolerance,include_terms)` returns the inverse
update of `bfgs_inverse_update`, bit for bit, with a `BfgsInverseUpdateRecord`.
The record has `applied`, `skip_reason`, `curvature` (`s^T y`), and `curvature_threshold` (`curvature_tolerance*|s|*|y|`).
`BfgsSkipReason` is checked in this order: `NoChange` (`s` or `y` is zero), `Nonfinite` (`s^T y` overflows),
`Curvature` (`s^T y` not above the threshold or `f64::MIN_POSITIVE`), and `Nonfinite` (update arithmetic overflows).
Its names are `no-change`, `curvature`, and `nonfinite`, as in DesignOptPy.
With `include_terms`, the record keeps `first_term = H`, `second_term = c*u*s^T`, and `third_term = u*p^T + p*u^T`,
with `u = s/(s^T y)`, `p = H*y`, and `c = 1 + y^T p/(s^T y)`. The update is `first - third + second`, then symmetrized.
The terms are `None` when not requested or when a skip came before the update arithmetic.
They cost three `n x n` matrices. Quasi-Newton keeps calling `bfgs_inverse_update`.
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

`accepted_trial` and `last_rejected_trial` do not depend on `retain_history`; the switch changes only `history`.
Golden section reports its quadratic-interpolation record: accepted, or rejected. A reused sample value keeps that record.
A zero-length golden line reports its start record, at step zero, as the last rejected trial.
Backtracking reports its last trial. With a zero step limit or a direction that is not a descent direction, it
evaluates no trial and reports neither. A budget-ended search and a custom search report neither.
`n_evaluations` counts the objective calls of a standalone search, including its start and slope probes.

`golden_section_search_with_evaluator` and `backtracking_search_with_evaluator` take an `ObjectiveEvaluator`
in place of the objective. Each row is one `ObjectiveEvaluator::evaluate` call, so the policies run for every trial.
An accepted search sets `accepted_evaluation` to the decomposition record of its accepted design.
A `+inf` trial merit is valid: the search keeps `+inf` in its records and rejects the trial at any finite merit magnitude.
A `+inf` merit at a finite-difference probe, including the `line_slope_estimate` probes, is an `Evaluation` error.
The plain searches keep their rule that every objective value is finite.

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

The default objective-change rule is `objective_change_within_tolerance(f_(k-1), f_k, objective_tolerance,
objective_relative_tolerance)`. It passes when
`|f_k - f_(k-1)| <= objective_tolerance + objective_relative_tolerance * max(|f_k|, |f_(k-1)|)`.
A NaN or infinite value never passes. With the zero relative default, the rule is the plain absolute test, bit for bit.
A positive relative tolerance evaluates the test divided by `max(|f_k|, |f_(k-1)|)`, so it stays finite near `f64::MAX`.
With `objective_tolerance = 0` and a positive relative tolerance, a positive rescaling of the objective
does not change the decision. A `GradientCallbacks::convergence` callback replaces the rule. Its `ConvergenceState`
carries the absolute `objective_tolerance` as `tolerance`, and not `objective_relative_tolerance`.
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
