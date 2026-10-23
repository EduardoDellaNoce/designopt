# Changelog

## Native parity continuation — 2026-10-22

- Repair default coefficient geometry for rounded ordinary intervals and movable subnormal intervals. Derive probe radii from represented centers and round inward when needed.
- Preserve representable mixed coefficients and symmetric quadratic contributions with binary-scaled products and quotients across recovery, transformations, evaluation, and validation.
- Return `NumericalError` when a nonzero complete product overflows or rounds to zero. This preserves truthful failure at unsupported scales.

- Add direct guarded BFGS Hessian updates with both relative curvature checks and explicit applied/skipped evidence.
- Add finite scale-aware step classification with returned norm/tolerance diagnostics, scaled norms, and explicit unsupported-range errors.
- Add typed constrained derivative and policy providers through additive entry points.
- Use actual counted derivative contexts and independent objective/residual budget flags.
- Add custom coefficient/inner solvers with physical endpoint checks and standalone reciprocal MMA preserving fixed coordinates.
- Add typed bounded affine/quadratic callback recovery with stable grouped outputs, fixed-coordinate handling, original-coordinate coefficients, bounded batches, and optional probe metadata.
- Add separate independent sampled validation evidence, variation checks that exclude objective constants, and actual callback row/batch counts for recovery and validation.
- Add callback LP/QP workflows over the existing native solvers. Failed model validation retains its evidence and prevents a solve. Coefficient certificates do not prove callback polynomial identity.
- Align Levenberg-Marquardt acceptance thresholds with Python's `[0,0.25)` domain. This prevents rejection policies that leave ordinary damping unchanged.

- Unify native and custom line-search history with optional scalar values, phase labels, and actual working intervals.
- Preserve unevaluated interpolation records during native-to-custom conversion. Keep callback phase names without replacing their evidence.
- Add scalar-aware gradient and Hessian callback adapters without changing solver signatures or point-only analytic callbacks.
- Count custom derivative probes against the solver objective budget. Preserve budget termination when a callback swallows a blocked-probe error.
- Align the trust-region default trial limit with current Python: 100 instead of the previous native 200. This can stop earlier with a lower-quality endpoint; an explicit larger limit remains available.
- Add feasibility-first constrained pattern polling with actual signed residual evidence, per-residual tolerances, independent objective/residual caps, and explicit rejection handling.
- Preserve zero-length golden-search phase and its zero working interval without additional objective calls.

## 0.1.0 — 2026-10-22

- Add native projected limited-memory BFGS for finite scalar objectives and finite boxes.
- Accept stateful mutable Rust objectives, optional analytic gradients, and progress callbacks.
- Add bound-aware three-point numerical gradients, Armijo backtracking, one restart, and guarded curvature pairs.
- Return separate termination, box-feasibility, objective-count, gradient-count, and stationarity evidence.
- Add optional objective budgets, elapsed time, and retained history with spacing and recent-record limits.
- Add derivative-free bounded pattern search with first-improvement or complete polling and reproducible optional poll randomization.
- Require a complete unsuccessful poll for mesh convergence. Preserve budget-interrupted poll evidence without claiming convergence.
- Compute projected-gradient norms from available bound distances. Preserve nonzero derivatives when coordinate-step subtraction rounds away.
- Add native steepest descent, Fletcher-Reeves nonlinear conjugate gradients, dense guarded inverse-BFGS quasi-Newton, and checked modified Newton.
- Add bounded numerical Hessians, stateful analytic Hessians, standalone golden-section/Armijo line searches, and custom conjugacy/convergence/progress callbacks.
- Distinguish progress stops from first-order convergence through `Stalled` and stable stationarity verification.
- Add native trust-region trials with truncated conjugate gradients, bounded Cauchy comparison, actual/predicted reduction, and Hessian reuse after rejection.
- Add mirrored normalized Nelder-Mead updates with fixed-coordinate exclusion, rank-loss rebuilding, dual geometric/scalar-spread stopping, and partial initialization/shrink budget evidence.
- Add bounded vector-response numerical Jacobians with mutable callbacks, fixed-coordinate zeros, finite-width validation, and optional center-response reuse.
- Stop explicitly when a finite trust-model reduction ratio overflows. Do not hide unavailable agreement behind ordinary rejected iterations.
- Add custom mutable line-search callbacks through additive local-method entry points. Verify selected endpoints independently and share exact objective budgets.
- Preserve custom selected multipliers independently of line-search completion, including intentional non-improving choices. Keep native default safeguards unchanged.

- Add native differential evolution, particle swarm, genetic search, covariance matrix adaptation,
  direct sampling, and Pareto search with explicit generators, hard budgets, and optional diagnostic records.
- Add simplex linear programming, convex active-set quadratic programming, Gauss-Newton,
  and Levenberg-Marquardt with original-coordinate feasibility and numerical evidence.
- Add physical feasible-start recovery, penalty/barrier, augmented Lagrangian, sequential linear/quadratic
  programming, and reciprocal moving-asymptotes models with independent final physical checks.
- Preserve extreme-scale bound residuals and reject uncertain quadratic recession certificates.
- Attempt representable Newton displacements after unsuccessful endpoint optimality checks.
- Exclude fixed coordinates from moving-asymptotes poles and reciprocal arithmetic.

Projected limited-memory BFGS does not implement L-BFGS-B.
General nonlinear constraint checks belong to the explicit constrained entry points.

- Add target-aware objective scalarization with checked broadcast options, signed weights, explicit term selection, linear/quadratic/signed-worst aggregation, and optional selected-term diagnostics. Require positive objective width and reject unsupported finite arithmetic explicitly.

### Population continuation

- Add physical residual constraints and integer domains for native swarm, genetic search, full-covariance adaptation, and Pareto search.
- Add missing-row sampling, immutable convergence state, native genetic callback stages, and standalone genetic operators.
- Preserve separate original objective/residual hard caps and feasible-first original-model incumbent evidence.
- Budget independent final Pareto residual checks and separate observed archives from physically verified returned tradeoffs.
- Retain final archive rejections with their original residuals. Expose exact or relative violation-rank ties independently of physical tolerances.
- Add explicit summed residual-excess ranking while preserving the existing maximum-excess default.
- Add explicit direct-sampling sweep policies, generated-mode initial rows, and benchmark registry study metadata.
- Add real-valued Michalewicz steepness with explicit errors for non-real or nonfinite outputs.
