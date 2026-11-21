# Native bounded trust-region optimization

`trust_region` minimizes one finite scalar inside interval bounds.
It accepts analytic derivatives or uses bounded three-point numerical derivatives.
It returns the retained design and separates rejected model proposals from accepted motion.

## Native API

```rust,ignore
use designopt_point::trust_region::{trust_region, TrustRegionOptions};

let result = trust_region(
    objective,         // &mut dyn Objective
    initial_view,      // ArrayView1<'_, f64>
    bounds,            // &PointBounds
    &TrustRegionOptions::default(),
    gradient,          // Option<&mut dyn Gradient>
    hessian,           // Option<&mut dyn differentiation::Hessian>
    progress,          // Option<&mut TrustRegionProgressCallback<'_>>
)?;
```

The result type is `TrustRegionResult`, wrapped in `designopt_core::Result`.
Mutable objective and derivative callbacks can borrow local state.
`TrustRegionProgressCallback` is `dyn FnMut(&TrustRegionIteration) -> bool`.
Returning true requests the ordinary non-success status `Stopped`.
Callback observation does not require retained history.

## Model and acceptance steps

1. Calculate the stable projected-gradient norm at the retained design.
2. Stop successfully only when that norm meets the initial-gradient-scaled tolerance.
3. Form a finite symmetric analytic or numerical Hessian.
4. Exclude fixed coordinates and active-bound coordinates whose negative gradient points outward.
5. Approximately minimize the quadratic model inside a Euclidean ball by truncated conjugate gradient.
6. Stop that recurrence at nonpositive curvature, the ball boundary, its residual target, or the free-coordinate limit.
7. Shorten the model displacement to satisfy the box.
8. Compare its predicted reduction with a bounded projected-negative-gradient Cauchy step.
9. Evaluate the better predicted bounded proposal and compare actual with predicted reduction.
10. Accept only strict scalar improvement with sufficient positive model agreement.

The quadratic model is `f(x) + dot(g,p) + dot(p,H*p)/2`.
Its predicted reduction is the negative of the displacement terms.
The reduction ratio is `actual_reduction / predicted_reduction` when prediction is positive and finite.
The trial must exceed `acceptance_threshold` and improve the objective to be accepted.
A poor ratio below `0.25` quarters the radius.
A ratio above `0.75` doubles the radius when the step nearly reaches the boundary, up to `maximum_radius`.

The Cauchy step minimizes the model along the bounded projected negative gradient.
It protects model decrease when clipping the conjugate-gradient proposal reduces its quality.
The model prediction uses the actual rounded bounded displacement.
Radius-scaled sphere geometry avoids unnecessary overflow in the trust-boundary intersection.

A rejected trial leaves the retained design unchanged.
Its gradient and Hessian remain valid and are reused for the next smaller-radius proposal.
An accepted trial invalidates the old Hessian.
The progress callback runs before obtaining the new retained-design gradient.
The next model calculates a new Hessian only when another trial is required.
With equal gradient and Hessian steps and no derivative callbacks, the gradient comes from the axial
Hessian samples. The mixed samples run only after the stationarity test fails, so each new design
saves the `2n` gradient rows.

## Options

Defaults match the Python trust-region policy:

- `max_iterations=100`, with an optional unlimited `max_evaluations=None`.
- `gradient_tolerance=1e-6` and `gradient_step=cbrt(f64::EPSILON)`.
- `hessian_step=1e-4`, with `typical_x=1`. Both steps are relative with the default
  `use_relative_step_size=true`, and absolute with false.
- `gradient_relative_points=None` and `hessian_relative_points=None` keep the nominal stencils.
  Offsets select general core stencils; then the gradient and the Hessian are computed separately.
- `evaluation_batch_size=None` admits one sweep per counted batch; `Some(k)` admits chunks of `k` rows.
- `retain_derivative_records=false`; true keeps `gradient_record` and `hessian_record` per trial.
- `gradient_stencil=FirstDerivativeStencil::Central`. `Forward` halves the gradient rows with O(h) error;
  use `gradient_step=DEFAULT_FORWARD_GRADIENT_STEP` with it.
- `hessian_differences=HessianDifferences::ObjectiveFourProbe`. `ObjectiveTwoProbe` uses `n(n-1)` instead of
  `2n(n-1)` mixed rows. `GradientDifferences` differences the gradient callback and requires one.
- `initial_radius=1`, `maximum_radius=100`, and `minimum_radius=1e-12`.
- `acceptance_threshold=0.1` and conjugate-gradient relative `cg_tolerance=0.1`.
- `retain_history=true`, `retain_derivatives=true`, `history_stride=1`, and `history_limit=None`.

Radii and derivative steps must be positive and finite.
The default trial limit matches current Python and reduces the previous native limit from 200 to 100.
This reduces the allowed model work and can stop earlier with a lower-quality endpoint.
Set `max_iterations=200` explicitly when that larger search budget is desired.
Require `minimum_radius <= initial_radius <= maximum_radius`.
The acceptance threshold lies in `(0,0.25)`, and the residual fraction lies in `(0,1)`.
History spacing and any supplied cap must be positive.

## Result evidence and limits

`TrustRegionResult` stores retained and initial points/scalars, status, success, feasibility,
attempted trials, counts, optional stable stationarity norm, final radius, `constraint_violation`, elapsed seconds, and history.
For `trust_region`, `feasible` refers to observed inclusive-bound feasibility. It is `None` before any permitted observation.
`solver_status` preserves the solver reason before later shared qualification.
`Converged` requires verified stable projected-gradient stationarity.
`trust_region` certifies no general constraint feasibility, and no result certifies a global minimum.

`trust_region_with_constraints` minimizes the merit of an `EvaluationOptions` policy over the residuals of its
`NonlinearConstraints`. Each merit row costs one objective and one constraint row; `max_evaluations` caps their sum.
A `+inf` trial merit is a rejected trial, so the radius contracts. A `+inf` probe merit is an `Evaluation` error.
The final qualification follows `gradient_method_with_constraints` (see `GRADIENT_METHODS.md`): a merit minimum at an
infeasible design reports `Infeasible`, and `constraint_violation` reports its largest raw excess.

Records include both the proposed `trial_point` and retained `point`.
They keep trial scalar, actual and predicted reduction, ratio, acceptance decision, old and new radii,
conjugate-gradient count/reason, Cauchy selection, optional starting derivatives, counts, and time.
An unavailable trial scalar, actual reduction, or ratio uses `None`.
A zero objective budget prevents the initial call and leaves both initial and retained scalars unavailable.
An accepted design survives a budget stop during its numerical gradient, with unavailable stationarity evidence.

Objective counts include numerical derivative probes and rejected trials.
Gradient and Hessian counts include completed calculations.
Subproblem counts record truncated conjugate-gradient solves, one per constructed model proposal.
History thinning does not change work totals or callback timing.

Numerical derivatives require a locally smooth deterministic scalar and three representable bounded probes per free coordinate.
Dense Hessians require quadratic storage and numerical objective work in the free-variable count.
Internal model arithmetic outside the finite supported range returns `NumericalError` with `success=false`.
An overflowing actual-to-predicted reduction ratio uses `None` and stops with this status.
It does not count as ordinary finite model disagreement or certify an accepted endpoint.
A repeated rounded trial is evaluated. Rejection shrinks the radius until its minimum is reached.
A radius below `minimum_radius` before stationarity returns `NoFeasibleStep`.

Interior projected-gradient components keep full derivative units.
Only outward components at exact active faces are zeroed for the stationarity norm.
The threshold is `gradient_tolerance * max(1, initial_projected_norm)`.

The model holds outward components within eight relative rounding units of a finite face.
Infinite endpoints have no rounding band.
Held components are snapped to that face when the trial is formed.
This model rule is distinct from the exact-face stationarity test.
Derivative controls accept positive scalar or coordinate-vector `CoordinateControl` values.
See [GRADIENT_METHODS.md](GRADIENT_METHODS.md) for their bounded three-point formulas.
Denied trial work contributes no completed iteration.
A progress-callback stop request takes precedence over later endpoint derivative work.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
