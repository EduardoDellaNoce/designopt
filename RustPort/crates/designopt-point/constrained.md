# Native constrained point optimization

The `designopt_point::constrained` module minimizes a scalar objective over a finite design box.
It also evaluates nonlinear inequality and equality residuals.
Every numerical step runs in Rust.

## Callback and tolerance contract

`ConstraintCallback::evaluate` receives one design as `ArrayView1<f64>`.
It returns `ConstraintResiduals` with separate inequality and equality vectors.
Inequalities use `c(x) <= 0`. Equalities use `h(x) = 0`.
`ConstraintTolerances` supplies one finite, nonnegative absolute tolerance for every residual.
The tolerance vector lengths define the callback output dimensions.
Empty vectors represent absent constraint families.
`NonlinearConstraints::new` binds the stateful callback to those tolerances.

The constrained entry points use the existing `Objective` callback type.
They accept positive infinity as an explicit raw objective rejection signal.
This accepted superset applies only to constrained entry points.
Existing finite-only point methods keep their finite scalar contract.
NaN and negative infinite objectives return callback errors.
Positive infinite inequality residuals reject a design.
Negative infinite inequalities are inactive requirements.
An infinite equality residual rejects a design. NaN residuals return callback errors.
Callback errors and dimension changes return `Err`.

Residual tolerances check physical feasibility. They do not shift the optimization constraint boundary.
For example, the mathematical inequality remains `c <= 0` when its acceptance tolerance is `1e-6`.
Store scaled residuals in the callback when different engineering units need comparable numerical conditioning.

```rust
use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{
    augmented_lagrangian, AugmentedLagrangianOptions, ConstraintResiduals,
    ConstraintTolerances, NonlinearConstraints,
};
use ndarray::{array, ArrayView1};

fn solve() -> Result<()> {
    let bounds = DesignBox::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![x[0] - 0.5], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6)?,
    )?;
    let result = augmented_lagrangian(
        &mut objective, array![0.0].view(), &bounds, &mut constraints,
        &AugmentedLagrangianOptions::default(), None,
    )?;
    assert!(result.success);
    assert!((result.point[0] - 0.5).abs() < 2e-6);
    Ok(())
}
```

## Feasible-start recovery

`feasible_start` evaluates only constraint residuals.
It minimizes the squared positive tolerance excess of inequalities and equalities.
It tries the supplied design before optional reproducible uniform box restarts.
`strict_margin > 0` instead requires every active inequality to satisfy `c <= -strict_margin`.
This option can prepare an interior design for a logarithmic barrier.
Equalities retain their configured absolute tolerances.

The result reports the best observed recovery design and independently evaluated residuals.
Its `success` means only that the requested start criterion passed.
It makes no objective-optimality claim.
An unsuccessful local recovery does not prove that the problem is infeasible.
`retain_history` controls storage of the actual recovery inner results.

## Exterior penalties and logarithmic barriers

`penalty_barrier` solves a sequence of bounded transformed objectives.
The default exterior penalty is:

```text
f(x) + [sum(max(c_i(x), 0)^2) + sum(h_j(x)^2)] / factor
```

The default update halves the positive `factor` after each outer solve.
This increases the cost of physical violations.
It also makes the subproblem more ill-conditioned near a narrow feasible set.
The final physical multipliers are `lambda_i = 2*max(c_i,0)/factor` and `mu_j = 2*h_j/factor`.

`PenaltyMode::LogBarrier` uses:

```text
f(x) - factor*sum(log(-c_i(x))) + sum(h_j(x)^2)/factor
```

It rejects active inequalities at or outside `c_i = 0`.
The initial design must therefore have strictly negative active inequality residuals.
Smaller factors weaken the inequality barrier and strengthen the equality penalty.
Its physical inequality multipliers are `lambda_i = -factor/c_i`.
An inactive negative infinite inequality contributes no barrier term and has zero multiplier.
For a smooth inner solve, physical residual derivatives estimate the nearest linearized inequality boundary.
The solver caps its numerical derivative step at one thousandth of that estimated interior distance.
This reduces barrier crossings as the interior shrinks.
The estimate is local. Strong constraint curvature can still invalidate distant probes.

`ConstrainedInnerSolver` selects projected limited-memory BFGS or coordinate pattern search.
BFGS means Broyden-Fletcher-Goldfarb-Shanno inverse-curvature updates.
It is the default for smooth transformed objectives.
Pattern search polls coordinate directions and can handle nonsmooth transformed objectives.
Its geometric inner convergence does not establish constrained stationarity.
Changing the inner method can change computational cost and the final solution quality.

## Augmented Lagrangian

`augmented_lagrangian` adds physical multipliers to quadratic violation terms.
For penalty strength `p > 0`, it solves:

```text
f + mu^T h + p*||h||^2/2
  + [||max(0, lambda+p*c)||^2 - ||lambda||^2]/(2*p)
```

It then applies `lambda = max(0, lambda+p*c)` and `mu = mu+p*h`.
These multiplier updates can enforce constraints without continually increasing penalty strength.
The method increases `p` when feasibility and inactive-multiplier progress decrease too slowly.
The penalty cap prevents unlimited numerical growth. Reaching it does not establish convergence.

## Sequential linear and quadratic programming

`SequentialOptions` controls both sequential programming entry points.
Each method builds constraint derivatives from one bounded physical stencil sweep.
The methods omit inactive negative infinite inequalities from their finite affine models.
Their original-row multiplier mapping remains explicit.

`sequential_linear_programming` minimizes `gradient(f)^T s` over a bounded displacement `s`.
Its constraints are `J_c*s <= -c` and `J_h*s = -h`.
The native two-phase simplex method solves this linear program.
Coordinate move limits prevent unlimited reliance on a local affine model.
Accepted full steps expand those limits. Short or rejected steps contract them.

`sequential_quadratic_programming` minimizes `gradient(f)^T s + s^T B s/2` with the same affine constraints.
The native convex active-set solver computes this quadratic step.
Its phase-I linear program can repair an infeasible affine starting point.
The Hessian model `B` starts as the identity matrix.
Guarded BFGS secant updates use physical Lagrangian gradient changes after accepted steps.
Both endpoint gradients use the same updated physical multipliers.
This avoids mixing multiplier changes into a curvature secant.
The update must also admit a triangular matrix factorization that verifies numerical positive curvature.
This Cholesky factorization prevents roundoff from passing an indefinite model to the convex solver.

Both methods search the physical merit `f + weight*(sum(max(c,0)) + sum(abs(h)))`.
The merit weight increases when physical model multipliers require a larger penalty.
Backtracking requires an actual merit decrease and an Armijo fraction of predicted decrease.
An infeasible affine model can trigger larger moves before termination.
Such a failed local model never proves nonlinear physical infeasibility.
Final physical first-order checks qualify convergence, even when a subproblem has an optimality certificate.
Optional outer records retain the actual native `ProgramResult` and its original-row multipliers.

## Method of moving asymptotes

`method_of_moving_asymptotes` builds convex separable reciprocal models for the objective and inequalities:

```text
model(x) = sum(p_i/(U_i-x_i) + q_i/(x_i-L_i)) + r
```

The positive coefficients match each row's current value and gradient.
Positive derivatives contribute to `p`; negative derivatives contribute to `q`.
Equal regularization additions preserve the matched gradient and add local convex curvature.
Equality residuals use affine models.
Fixed coordinates retain their physical bounds and have zero numerical derivatives.
Reciprocal coefficient construction, pole checks, and reciprocal evaluation include only free coordinates.
This prevents unused fixed-coordinate magnitudes from blocking optimization of free coordinates.
Diagnostics list `free_coordinates` explicitly. Sum reciprocal terms only over these indices.
Fixed-coordinate coefficient columns are zero, and their pole entries equal the physical fixed value.

The asymptotes `L` and `U` are reciprocal poles where denominators vanish.
Free-coordinate move bounds stay strictly between those poles and inside the physical box.
Consecutive direction reversals shrink pole distances.
Consecutive same-sign moves expand them.
Distance caps limit numerical growth and collapse.
Nonfinite reciprocal coefficients produce an explicit numerical termination before approximation evaluation.

The native augmented-Lagrangian method solves each reciprocal approximation.
A subsequent physical L1 merit search accepts only improving original-model designs.
Physical stationarity and complementarity checks use original derivatives and candidate physical multipliers.
Each retained record includes approximation results, poles, move bounds, and reciprocal coefficients.
Approximation callbacks have separate counts. They do not consume the original-model callback budget.
This basic method does not implement globally conservative approximation updates.
It can fail on poor local models without proving physical infeasibility.

## Analytic providers and policy callbacks

Every existing entry point retains its original signature and native defaults.
The additive `*_with_callbacks` entry points accept a mutable `ConstrainedCallbacks` record before the progress callback.
`feasible_start_with_callbacks` appends that record after its options argument.
Missing fields select the native behavior.
Analytic providers and custom policies can change the optimization path, computational cost, and final solution quality.
Callbacks can retain local state. They do not require thread-safe state or global lifetimes.

`gradient` accepts the shared `Gradient` trait.
A point-only provider returns the original objective gradient.
`ObjectiveGradient::new` also supplies the actual original scalar through `evaluate_with_objective`.
Each scalar probe consumes the enclosing objective budget and must remain inside the physical box.
Objective-only derivative probes do not invoke physical constraints.
The original scalar context preserves positive infinity as raw rejection, including probes away from the current point.
It rejects NaN and negative infinity. It does not replace rejection with a finite merit value.

`jacobian` accepts `ConstraintJacobian` and returns `ConstraintJacobians { inequality, equality }`.
Each matrix has one row per physical residual and one column per design coordinate.
`ContextConstraintJacobian::new` supplies the actual residual callback through `evaluate_with_constraints`.
Its probes consume only the residual budget.
Provider dimensions and finite values are checked before use.
Fixed-coordinate derivatives are zeroed because those coordinates have no feasible motion.
Inactive negative infinite inequality rows also have zero derivative contributions.

Sequential methods and moving asymptotes use these providers in model construction and endpoint stationarity checks.
Penalty and augmented-Lagrangian smooth inner solves combine them through the transformed objective's chain rule.
Their final stationarity checks use the same original providers with physical multipliers.
Omitted derivative families use bounded numerical differences independently.
Analytic providers must describe the supplied physical functions accurately. Their accuracy is a caller contract.

`hessian` accepts the shared `Hessian` trait for sequential quadratic programming.
`ObjectiveHessian::new` receives the actual scalar selected by `hessian_model`.
`ConstrainedHessianModel::Lagrangian` uses the current physical multipliers. `Objective` selects the original scalar alone.
Both contexts preserve positive infinite rejection. Lagrangian probes consume both physical callback budgets.
The provider must return a finite symmetric design-sized matrix.
Resolved negative curvature receives a diagonal shift before the convex quadratic subproblem.
That shifted curvature is a step model. It does not change original physical values or final stationarity evidence.
Without an explicit Hessian provider, guarded Lagrangian BFGS updates remain the default.

The following policy fields replace specific native decisions:

- `linear_solver` receives a `LinearProgram` and `SimplexOptions`. It returns `ProgramResult`.
- `quadratic_solver` receives a `QuadraticProgram`, displacement start, and `ActiveSetOptions`. It returns `ProgramResult`.
- `move_limits` receives the physical point, current allowance, and physical box. It returns a physical move sub-box.
- `line_search` uses the shared `LineSearch` trait with the actual counted physical L1 merit and maximum multiplier one.
- `convergence` receives consecutive original scalars, actual endpoint residuals, iteration, and a configured tolerance.
- `penalty_update` receives the initial divisor, current divisor, and completed iteration. It must return a positive finite divisor.
- `inner_optimizer` receives the actual counted transformed scalar, bounded start, physical box, and remaining evaluation allowance.
- `mma_solver` receives a complete `MmaSubproblem` and its native augmented-Lagrangian options.

Custom program endpoints must independently satisfy their coefficient model and dimensions.
Custom line-search multipliers must lie in `[0,1]`. Their physical endpoints are evaluated independently.
A search completion flag does not replace a physical merit acceptance test.
A convergence request can stop the method, but failed physical first-order checks produce `Stalled`.
`convergence_tolerance` can supply a hook tolerance separately from physical stationarity and complementarity tolerances.

`CustomInnerResult` stores `point`, `status`, optional `n_iterations`, and `message`.
It makes no physical success claim.
Stopped, numerical failure, and exhausted evaluation statuses propagate to enclosing methods.
Known objective and residual work comes from the enclosing ledger, not provider-reported totals.
Custom internal iteration and derivative work remains provider-owned when it is not observable through these callbacks.
The inner optimizer receives `None` when neither enclosing callback family has a hard evaluation cap.
The same custom inner optimizer contract is available for residual-only feasible-start recovery.
Recovery can report physical feasibility while retaining an unsuccessful work-limit status.

Protected scalar and residual contexts retain an exhaustion flag.
A callback cannot catch a blocked-probe error and then manufacture a successful work-limit result.
The reserved independent final checks remain inside both hard callback caps.

## Standalone reciprocal subproblems

`MmaSubproblem` stores the matching point, positive and negative coefficient matrices, constants, poles,
finite move bounds, affine equality values and gradients, and residual tolerances.
Row zero is the objective. Later rows are nonpositive reciprocal inequalities.
Objective-only subproblems are valid.
All free-coordinate move bounds must lie strictly between their poles.
Fixed-coordinate coefficient columns must be zero. Their physical fixed values remain unchanged.

`mma_subproblem(&problem, &options, optional_solver)` uses the same path as outer moving asymptotes.
The default solver is native augmented Lagrangian.
It returns the actual coefficient-model objective, residuals, physical feasibility, multipliers, and first-order evidence.
An optional `MmaSubproblemSolver` can replace the coefficient-model solve.
Its status and candidate are independently checked against the coefficient model.
An out-of-box custom candidate cannot report success and has no verified objective value.
Approximation arithmetic and checks have separate counts from original physical model callbacks.

## Physical results and stopping evidence

`objective_value` and `final_constraints` always describe the original physical model.
Inner results describe the transformed merit and use a separate finite scalar view.
Finite merit values are clipped to `[-1e100, 1e100]`.
Rejected or invalid positive merits receive `1e110`.
Every clipped or rejected merit increments `finite_view_clips`.
This clipping preserves a finite inner interface. It can flatten extremely large merit values.
Analytic inner derivatives are zero on the finite view's clipped constant regions.
Physical stationarity always uses original derivatives and residuals.
Use sensible physical scaling to avoid that loss of search information.
Raw rejection remains visible in the physical result and `rejected_evaluations`.

`feasible` reports fresh physical residual and box feasibility.
`final_checked` reports whether independent final callbacks ran.
`converged` and `success` require all of these checks:

- The independently evaluated physical residuals pass their own tolerances.
- The raw objective is finite.
- The projected Lagrangian-gradient infinity norm passes `stationarity_tolerance`.
- `max(abs(lambda_i*c_i))` passes `complementarity_tolerance`.
- The final model matches the model used for the stationarity check.

The Lagrangian is `f + lambda^T c + mu^T h`.
Projected stationarity measures `max(abs(x - clip(x - gradient(L))))` in exact arithmetic.
The implementation evaluates the equivalent bound-distance expression to reduce cancellation.
Configured analytic providers or bound-aware differences supply derivatives inside the physical box.
At a bound, or after a rejected probe, an available one-sided difference can replace a central difference.
An unavailable derivative cannot produce a convergence certificate.

These are Karush-Kuhn-Tucker first-order checks.
They assume locally smooth, deterministic model outputs and meaningful derivative scales.
They do not prove a local minimum, global optimality, or physical infeasibility.
Stateful callbacks are supported, but callbacks must return the same physical values at repeated designs.
A changed independent final evaluation invalidates cached stationarity evidence.

## Budgets and diagnostics

`max_evaluations` caps invoked original objective callbacks.
`max_constraint_evaluations` separately caps invoked residual callbacks.
Inner solves, derivative probes, and independent final checks all consume these budgets.
The implementation reserves one objective and residual call for independent final verification.
A zero budget prevents both callbacks and returns no physical evidence.
Budget exhaustion is an ordinary result with `success = false`.
Counts report actual work even when history retention is disabled or thinned.

Optional outer records retain original values, multipliers, first-order measures, inner results, counts, and time.
`history_stride` and `history_limit` change storage only.
The progress callback observes every completed outer endpoint and can request a non-successful stop.
Inner history follows the selected inner optimizer's own controls.

## Component release notes

- Fixed original gradient and objective/Lagrangian Hessian contexts to preserve counted positive infinite rejection.
- Retained finite-only transformed merit contexts, invalid-scalar errors, caught work-limit flags, and independent physical final checks.
- Added analytic objective gradients, constraint Jacobians, and explicit objective/Lagrangian SQP Hessians through additive callback entry points.
- Added counted derivative contexts, independent derivative-family probes, and work-limit flags that survive caught callback errors.
- Added custom coefficient solvers, physical merit searches, move boxes, convergence policies, inner optimizers, and penalty updates.
- Added standalone reciprocal MMA subproblems and a shared outer/standalone native solve path.
- Fixed moving asymptotes for large unused fixed coordinates by excluding them from reciprocal arithmetic and pole checks.
- Added native typed nonlinear residuals and per-residual physical tolerances.
- Added residual-only feasible-start recovery with optional strict inequality margins.
- Added exterior penalties, logarithmic barriers, and augmented-Lagrangian multiplier updates.
- Added native sequential linear and quadratic programming with physical merit search.
- Added reciprocal moving-asymptotes models, adaptive poles, and native approximation solves.
- Added separate physical verification, first-order evidence, callback budgets, and optional outer diagnostics.
- The parent maintains the shared component and workspace changelogs during parallel integration.
