# Native bounded residual solvers

Gauss-Newton and Levenberg-Marquardt minimize `0.5 * ||r(x)||^2`.
The residual callback returns a fixed nonempty finite vector at each finite design.
An optional analytic Jacobian has one residual per row and one variable per column.

```rust,ignore
gauss_newton(residual, initial_view, bounds, &options, jacobian, progress)
levenberg_marquardt(residual, initial_view, bounds, &options, jacobian, progress)
```

`bounds` is `Option<&PointBounds>`. Omission selects an unbounded finite-design domain.
Finite and outward-infinite endpoints are allowed.
`jacobian` and `progress` are optional mutable callbacks.
Both solvers return `Result<LeastSquaresResult>`.

## Linear models and bounded steps

Compute `g = J^T r`. Zero outward components at exact active faces for stationarity.
Solve the residual model only on free coordinates.
The native implementation uses singular-value decomposition (SVD).
It avoids explicitly forming `J^T J`, whose condition number is squared.
A relative rank threshold permits dependent columns and minimum-norm solutions.

Gauss-Newton solves `J_free*p = -r`.
Project outward motion, then fall back to projected `-g` if the plain dot product gives no descent.
Armijo backtracking uses the scalar proposed slope and includes threshold equality.
Each trial is clipped and snapped toward reached finite faces, so an accepted trial is the stored endpoint.

Levenberg-Marquardt solves `[J_free; sqrt(mu)*I]p = [-r; 0]`.
The positive damping mu penalizes step length.
Shorten the direction to fit bounds and use the actual bounded displacement in model prediction.
Accept strict objective reduction with sufficient model agreement.
Poor agreement increases damping. Strong agreement reduces it.
A rejected trial reuses the unchanged residual and Jacobian.
The rank comes from the singular values of `J_free` alone, and a rejected trial reuses it.
Damping at its maximum with no accepted progress returns `NoFeasibleStep`.

`closed_form_damped_steps` forms every damped step from one SVD `J_free = U S V^T`:
`p = -V diag(s_i / (s_i^2 + mu)) U^T r`. The default is false.
The relative cutoff applies to `sqrt(s_i^2 + mu)`, the singular values of the augmented matrix.
A rejected trial then costs `O(m n)` work instead of a new `O((m + n) n^2)` decomposition.
The step inherits the accuracy of the decomposition of J. For ill-conditioned Jacobians it can
differ from the augmented solve by much more than rounding, so the path and the status can change.

Numerical Jacobians use bounded nominal three-point probes by default.
They reuse the known center residual and use `cbrt(EPSILON)` by default.
`jacobian_stencil = FirstDerivativeStencil::Forward` evaluates one probe per free variable with O(h) error.
Set `jacobian_step` to `DEFAULT_FORWARD_GRADIENT_STEP` with it.
`jacobian_relative_points` selects a general core stencil instead; it requires the central stencil.
The Jacobian step is relative, `jacobian_step * max(abs(x_i), typical_x_i)` with `typical_x = 1` by default,
or absolute with `use_relative_step_size = false`. It stays scalar; a per-coordinate `typical_x` gives
per-coordinate relative steps. `evaluation_batch_size = Some(k)` admits each Jacobian sweep in chunks of
`k` residual rows. `retain_derivative_records` keeps `jacobian_record` in each attempt record that
computed a new Jacobian.
Every probe remains inside the optional bounds.
The finite-difference helper preflights finite, distinct, sufficiently accurate nominal offsets.
The physical residual boundary admits every explicit Jacobian probe before the first callback.
A denied complete stencil adds no partial residual work.

## Termination, budgets, and diagnostics

Successful stationarity requires the projected gradient infinity norm to meet
`gradient_tolerance * max(1, initial_projected_norm)`.
A completed step does not itself certify its endpoint.
A normal final allowed step returns `MaxIterations` until another permitted pass checks the new Jacobian.
A small step requests one final verification pass, even at the ordinary step limit.
That pass returns `Converged` or nonstationary `Stalled`.

The progress callback runs after a completed step and before its later verification pass.
A true request returns `Stopped`.
A denied search or trial retains the previous accepted endpoint and adds no completed iteration.
A denied endpoint Jacobian retains the accepted step and leaves its stationarity unavailable.

Residual callbacks count as objective rows and batches.
Jacobian attempts count as gradient calculations, including an interrupted numerical attempt.
Each SVD residual-model solve counts as a subproblem.
A zero row budget leaves residuals, objective, and feasibility unavailable.
`solver_status` preserves the solver reason before later shared qualification.

`final_damping` is the Levenberg-Marquardt damping for the next trial, independent of history retention.
It is `initial_damping` when no trial completed, including a denied initial residual and an initial cost overflow.
Otherwise it is `next_damping` of the last completed trial, also after a `Stopped` request.
A budget denial or a numerical stop inside a trial keeps the current damping.
Gauss-Newton has no damping, so its `final_damping` is always `None`.

Defaults are 100 completed steps, unlimited rows, gradient tolerance `1e-8`,
relative step tolerance `1e-12`, Jacobian step `cbrt(EPSILON)`, and rank threshold `max(rows, columns) * EPSILON`.
`rank_tolerance` replaces that threshold with a relative singular-value cutoff in `(0, 1)`.
History stores starting residual/Jacobian data, bounded directions, acceptance, damping, and actual counts.
`retain_derivatives` (default true) keeps the Jacobian in each record. With false, `jacobian` is `None`.
A record then holds no `m x n` matrix, so the history needs `O(k (m + n))` values for `k` records instead of `O(k m n)`.
The switch changes only the records, not the path, the counts, or the status.
History retention does not change callback timing or work.
The solver builds an iteration record only when history is retained or a progress callback observes it.

Stationarity can occur at nonzero residuals or at a nonminimum stationary point.
Neither method certifies a global optimum.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
