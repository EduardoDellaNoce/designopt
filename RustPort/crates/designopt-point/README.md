# Native point optimization

`designopt-point` provides native local, population, multiobjective, constrained, and mathematical programming methods.
The walkthrough below uses projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) over finite box bounds.
The method uses recent design displacements and gradient changes to estimate inverse curvature.
It is a local smooth method. It does not certify a global minimum.
This method is not L-BFGS-B. It does not implement generalized Cauchy-point or bounded subspace minimization.

See [GRADIENT_METHODS.md](GRADIENT_METHODS.md) for steepest descent, nonlinear conjugate gradients,
dense quasi-Newton, modified Newton, bounded derivatives, and native or custom line searches.
See [TRUST_REGION.md](TRUST_REGION.md) for truncated-Newton trust-region models and acceptance evidence.
See [NELDER_MEAD.md](NELDER_MEAD.md) for distinct derivative-free mirrored geometric simplex updates.
See [population.md](population.md) for stochastic population methods, explicit generators, and Pareto results.
See [programming.md](programming.md) for linear/quadratic programs, least squares, and numerical certificates.
See [constrained.md](constrained.md) for physical constraint recovery, penalty/barrier, augmented Lagrangian,
sequential programming, and moving asymptotes.

## Minimal native API

```rust
use designopt_core::{DesignBox, Result};
use designopt_point::{limited_memory_bfgs, LimitedMemoryBfgsOptions};
use ndarray::{array, ArrayView1};

fn main() -> Result<()> {
    let bounds = DesignBox::new(array![-2.0], array![2.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok((x[0] - 1.0).powi(2))
    };
    let result = limited_memory_bfgs(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &LimitedMemoryBfgsOptions::default(),
        None, // Use bound-aware numerical derivatives.
        None, // No progress callback.
    )?;
    assert!(result.success);
    assert_eq!(result.counts.objective, calls);
    Ok(())
}
```

The complete function signature is:

```rust,ignore
pub fn limited_memory_bfgs(
    objective: &mut dyn Objective,
    initial_point: ndarray::ArrayView1<'_, f64>,
    bounds: &designopt_core::DesignBox,
    options: &LimitedMemoryBfgsOptions,
    gradient: Option<&mut dyn Gradient>,
    progress: Option<&mut ProgressCallback<'_>>,
) -> designopt_core::Result<OptimizationResult>;
```

`Objective::evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64>` returns one finite scalar.
`Gradient::evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>>` returns one finite derivative per coordinate.
Both traits have blanket implementations for matching mutable closures.
Callbacks need no `Send`, `Sync`, or `'static` bound. They can borrow local mutable state.
The gradient must differentiate the complete objective scalar.
The objective and gradient must remain consistent throughout a solve.
Mutable state is useful for counters, caches, and external numerical models.

The starting vector must be finite and lie inside the nonempty finite box.
Fixed coordinates are valid. The solver removes their motion and skips their numerical probes.
The solver borrows inputs and owns all returned arrays.

## Algorithm

1. Evaluate the starting scalar and its analytic or numerical gradient.
2. Compute the stable projected-gradient norm and compare it with `gradient_tolerance`.
3. Apply recent displacement/gradient-change pairs using the two-loop inverse-Hessian recursion.
4. Remove outward motion at active bounds, including relative rounding-scale proximity.
5. Clear unsuitable curvature memory and use projected negative-gradient motion when needed.
6. Shorten a feasible step until strict improvement and Armijo sufficient decrease both hold.
7. Retry once with projected negative-gradient motion if a memory-based search fails.
8. Calculate the accepted gradient and retain a pair only when its positive curvature passes the guard.

The backward loop removes known curvature components. The forward loop reconstructs the inverse-Hessian product.
The remaining component uses the scalar scale `gamma = (s dot y) / (y dot y)`.
Here `s` is a design displacement and `y` is its gradient change.
Storage and direction work grow in proportion to `memory_size * dimension`.
The relative guard requires `s dot y > curvature_tolerance * norm(s) * norm(y)`.
Armijo decrease alone does not guarantee positive curvature, so this guard is necessary.

The Armijo test uses the actual bounded displacement, `g dot (trial - x)`.
It requires `f(trial) < f(x)` and `f(trial) <= f(x) + c * g dot (trial - x)`.
A smaller multiplier reduces the predicted decrease and can make the local linear approximation more accurate.

The projected-gradient norm uses the available distance toward descent for each coordinate.
For `g_i > 0`, its component is `min(g_i, x_i - lower_i)`.
For `g_i <= 0`, its magnitude is `min(-g_i, upper_i - x_i)`.
This equals `abs(x_i - clip(x_i - g_i))` in exact arithmetic.
It avoids rounding a small gradient step away before measuring stationarity at a large coordinate.

## Options and defaults

| Field | Default | Domain and purpose |
| --- | --- | --- |
| `memory_size` | `10` | Positive retained-pair cap. |
| `max_iterations` | `200` | Maximum attempted searches; zero evaluates only the initial scalar. |
| `max_evaluations` | `None` | Optional objective-call cap, including probes. Zero prevents all model calls. |
| `gradient_tolerance` | `1e-6` | Finite nonnegative projected-gradient tolerance. |
| `gradient_step` | `sqrt(f64::EPSILON)` | Positive finite relative numerical step. |
| `curvature_tolerance` | `1e-10` | Relative curvature guard in `[0, 1)`. |
| `sufficient_decrease_fraction` | `1e-4` | Armijo fraction in `(0, 1)`. |
| `step_contraction_factor` | `0.5` | Backtracking multiplier in `(0, 1)`. |
| `max_line_search_iterations` | `40` | Positive trial cap per search attempt. |
| `retain_history` | `true` | Store optional numerical diagnostic records. |
| `history_stride` | `1` | Positive spacing; first and latest records are also selected. |
| `history_limit` | `None` | Positive optional cap retaining the latest selected records. |

Smaller memory or trial limits can reduce work but can change the optimization path and solution quality.
Diagnostics do not change curvature memory, search decisions, or work counts.

## Numerical differences and supported domain

Each free coordinate begins with `h = gradient_step * max(1, abs(x_i))`.
Interior coordinates use central probes. Endpoints use three probes on the permitted side.
The step shrinks when needed to keep one-sided probes inside the box.
Weights differentiate the polynomial through the actual rounded probe positions.
Each gradient uses the already-known center scalar and two objective calls per free coordinate.
Fixed coordinates contribute zero without probes.

The finite-difference domain is ordinary engineering magnitudes in double precision.
Each free coordinate requires three distinct finite representable probes and normal finite `h*h`.
A box one floating-point spacing wide cannot provide three probes.
An unsupported stencil returns a numerical error that identifies the variable and step.
Supply an analytic gradient for such a box.
Smaller steps reduce truncation error but amplify rounding error and objective noise.
The default assumes a locally smooth, deterministic objective at the probe scale.

## Results, budgets, and feasibility

`OptimizationResult` contains the retained point, optional scalar, status, success, box feasibility,
initial point and scalar, attempted-step count, evaluation counts, projected-gradient norm, elapsed seconds, and history.
`objective_value` and `initial_objective_value` are `None` only when a zero budget prevents the initial call.
`projected_gradient_norm` is `None` when no gradient exists at the returned point.
This includes budget exhaustion during the gradient after an accepted step.
The improved accepted design remains the result even when its derivative cannot be completed.

For limited-memory BFGS, `Converged` requires the projected-gradient tolerance.
Its `success` requires that status and verified box feasibility.
`MaxIterations`, `MaxEvaluations`, `NoFeasibleStep`, `NoRepresentableProgress`, `Stopped`, and `NumericalError` are non-success statuses.
Invalid options, invalid callback values, unsupported stencils, and callback errors return `Err`.
These errors never become successful solver results.

`feasible` covers the supplied inclusive box only. General nonlinear constraints and Python scalarization are not implemented here.
If a caller embeds penalties in its scalar, box feasibility does not certify those penalized constraints.

Objective counts record actual callback invocations, including numerical probes and rejected trials.
Gradient counts record attempted analytic calls or numerical gradient calculations.
The shared count type also provides constraint, Hessian, and subproblem fields.
Limited-memory BFGS and box-only pattern search leave these unused-work counts at zero.
A partially completed numerical gradient still counts as an attempted gradient.
Budget checks occur before each objective call. The configured cap is never exceeded.

`ProgressCallback` is `dyn FnMut(&LimitedMemoryBfgsIteration) -> bool`.
It observes each attempted search independently of retained history. Returning true requests `Stopped`.
A budget stop takes precedence over a callback stop.
No callback runs before the first search, or when initial stationarity ends the solve.

History records include starting and retained designs, gradients, directions, searches, pairs used,
inverse scale, restart evidence, curvature decisions, work counts, elapsed time, and stationarity evidence.
Counts and attempted-step totals do not depend on history thinning.

## Derivative-free pattern search

`pattern_search` minimizes a finite scalar without derivatives through positive and negative coordinate polls.
It accepts the same mutable `Objective`, starting vector, and `DesignBox` as limited-memory BFGS.
The complete native signature is:

```rust,ignore
pub fn pattern_search(
    objective: &mut dyn Objective,
    initial_point: ndarray::ArrayView1<'_, f64>,
    bounds: &designopt_core::DesignBox,
    options: &PatternSearchOptions,
    progress: Option<&mut PatternSearchProgressCallback<'_>>,
) -> designopt_core::Result<PatternSearchResult>;
```

Each displacement equals the relative mesh times a coordinate's box width.
The method clips candidates, removes zero motion and duplicate points, then orders candidates lexicographically.
Fixed coordinates create no candidates. Box widths must be finite and representable.

The default accepts the first candidate improving the incumbent by more than `objective_tolerance`.
The incumbent is the best retained candidate.
With `complete_poll=true`, the method evaluates all candidates and chooses the best qualifying scalar.
It applies `objective_tolerance` against the incumbent once, then ranks qualifying scalars directly.
Complete polling costs more evaluations and can follow a different path from first improvement.
Neither choice guarantees a better global basin.

Accepted polls expand the mesh. Complete unsuccessful polls contract the mesh.
An incomplete unsuccessful poll never contracts the mesh or certifies convergence.
Convergence requires a complete unsuccessful poll followed by a mesh at or below tolerance.
An all-fixed box also converges after the initial scalar evaluation.
`Converged` and `success` refer to this geometric stopping test for pattern search.
They do not certify gradient stationarity or a global minimum.
A nonfixed box with no representable poll motion returns `NoRepresentableProgress` with `success=false`.

| Pattern option | Default | Purpose |
| --- | --- | --- |
| `max_iterations` | `100` | Maximum attempted coordinate polls. |
| `max_evaluations` | `Some(10_000)` | Optional hard scalar-call cap, including the initial call. |
| `initial_mesh_size` | `0.1` | Positive finite relative initial displacement. |
| `mesh_expansion` | `2.0` | Finite factor greater than one after improvement. |
| `mesh_contraction` | `0.5` | Factor in `(0, 1)` after a complete unsuccessful poll. |
| `mesh_tolerance` | `1e-6` | Positive finite geometric stopping tolerance. |
| `objective_tolerance` | `0.0` | Finite nonnegative required incumbent improvement. |
| `complete_poll` | `false` | Compare all candidates instead of accepting the first improvement. |
| `randomize_poll` | `false` | Shuffle the unique bounded candidates. |
| `random_seed` | `0` | Reproducible ChaCha8 seed for optional shuffling. |
| `retain_history` | `true` | Retain optional evaluated-poll records. |
| `history_stride` | `1` | Positive spacing with first and latest records also selected. |
| `history_limit` | `None` | Positive optional cap on the most recent selected records. |

`PatternSearchResult` contains the retained point and optional scalar, initial point and scalar,
status, success, box feasibility, message, attempted-poll count, evaluation counts, elapsed time,
`final_mesh_size`, and optional `history`.
No derivative is calculated. Its gradient count is zero.

`PatternSearchProgressCallback` is `dyn FnMut(&PatternSearchIteration) -> bool`.
The callback observes every attempted poll, independently of retained history.
Its records include the pre-update and post-update mesh, evaluated candidates, selected candidate,
poll completeness, retained design, cumulative counts, and elapsed time.

The `pattern_search` entry point supports finite box-only objectives.
Use [PATTERN_SEARCH.md](PATTERN_SEARCH.md) for `pattern_search_with_constraints`, which compares actual physical residuals before objective values.
Optional randomized polling uses a reproducible seed instead of Python's default fresh generator.
Mesh convergence also requires an unsuccessful complete poll, even when the initial mesh already meets tolerance.

## Local qualification

Use the installed Rust compiler and the environment in `../../PORTING.md`.
Run `cargo test --manifest-path RustPort/Cargo.toml -p designopt-point` from the repository root.
Run the native workflow with `cargo run --manifest-path RustPort/Cargo.toml -p designopt-point --example bounded_quadratic`.
Store behavior output separately from static-check and package output under `artifacts/2026-10-22_rust-port/point`.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.

See [SCALARIZATION.md](SCALARIZATION.md) for reusable target-aware vector objective scalarization and optional selected-term diagnostics.
