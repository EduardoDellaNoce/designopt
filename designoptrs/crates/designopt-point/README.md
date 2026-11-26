# Native point optimization

`designopt-point` provides native local, population, multiobjective, constrained, and mathematical programming methods.
The walkthrough uses projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) with explicit point bounds.
The method uses recent design displacements and gradient changes to estimate inverse curvature.
It is a local smooth method. It does not certify a global minimum.
This method is not L-BFGS-B. It does not implement generalized Cauchy-point or bounded subspace minimization.

Native types also own shared workflow evidence and method rules.
`EvaluationCounts::named_counts` yields named optional counts, followed by the existing total callback rows.
It preserves unavailable analytic providers as `None` and available unused providers as `Some(0)`.
`constrained::ConstrainedCallbacks::supports_control` reports whether a named control applies to the selected method.
Unknown controls return `None`. Adapters keep host-specific types, absent-value handling, and error messages.

See [GRADIENT_METHODS.md](GRADIENT_METHODS.md) for steepest descent, nonlinear conjugate gradients,
dense quasi-Newton, modified Newton, bounded derivatives, and native or custom line searches.
See [TRUST_REGION.md](TRUST_REGION.md) for truncated-Newton trust-region models and acceptance evidence.
See [NELDER_MEAD.md](NELDER_MEAD.md) for distinct derivative-free mirrored geometric simplex updates.
See [population.md](population.md) for stochastic population methods, explicit generators, and Pareto results.
See [bayesian.md](bayesian.md) for Gaussian-process Bayesian optimization of expensive objectives with actual constraint evidence.
`hypervolume::pareto_hypervolume` measures the objective region that a Pareto archive dominates up to a reference point.
Pareto search uses it for its optional hypervolume target, its only success criterion besides fixed bounds.
`HypervolumeOptions::workers` computes the top-level slices of four or more objectives on several threads.
The slice volumes are added in slice order, so the value and the unavailable signal do not depend on the worker count.
See [programming.md](programming.md) for linear/quadratic programs, least squares, and numerical certificates.
See [constrained.md](constrained.md) for physical constraint recovery, penalty/barrier, augmented Lagrangian,
sequential programming, and moving asymptotes.

## Minimal native API

```rust
use designopt_core::Result;
use designopt_point::{limited_memory_bfgs, LimitedMemoryBfgsOptions, PointBounds};
use ndarray::{array, ArrayView1};

fn main() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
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
    bounds: &PointBounds,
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

### Row-batch callbacks

Solvers often hold several independent designs at once.
Examples are a population generation, the probes of a finite-difference stencil, and a complete coordinate poll.
By default, a solver still calls `evaluate` once per design, and each call is one counted callback batch.
`Objective`, `MultiObjective`, and `ConstraintCallback` also have two optional methods.
`accepts_row_batches` returns false by default. When it returns true, the solver sends each complete batch to `evaluate_rows` in one call.
`evaluate_rows` receives one design per matrix row and returns one value, vector row, or residual record per row.
This form is a row-batch callback.
The adapters `RowBatchObjective`, `population::RowBatchMultiObjective`, and `constrained::RowBatchConstraints` wrap a closure of this form.

The callback can then evaluate its rows in one vectorized model call or on threads of its own.
The solvers themselves stay single-threaded. They admit the complete batch before the call and keep their budget rules.
The designs, the random stream, and the accepted values stay the same for a deterministic model.
`objective_batches` and `constraint_batches` count calls, so they fall to one per batch.
The whole batch runs before the solver checks any value. A failing or nonfinite row no longer prevents the later rows of its batch.
Constrained solvers evaluate all objective rows of a batch before all its constraint rows. A stateful callback sees this other order.
An inner merit generation of a penalty method is admitted as a whole. Under a binding budget, its row counts can differ from the row-by-row path.

| Solver work | Batch sent in one call |
| --- | --- |
| Differential evolution, particle swarm, genetic search, CMA-ES, direct sampling | Initialization, each generation, each sampling batch |
| Pareto search | Initial population, each offspring batch |
| Domain population methods | The same batches, objective channel and constraint channel |
| Gradient, Hessian, and Jacobian sweeps | All probes of one stencil, or chunks of at most `evaluation_batch_size` rows |
| Nelder-Mead | Independent vertices of one step |
| Pattern search with `complete_poll` | All candidates of one poll that need a callback |
| Penalty and augmented Lagrangian inner solvers | One merit batch, sent on as one physical batch per channel |

The starting vector must be finite and lie inside matching nonempty bounds.
`PointBounds` permits negative-infinite lower endpoints and positive-infinite upper endpoints.
NaN, inward infinities, and reversed intervals are invalid. Equal finite endpoints fix a coordinate.
Sampling methods and methods that convert to `DesignBox` still require finite geometry.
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

The stationarity calculation zeros a gradient component only when an active bound blocks descent.
An interior component keeps its full gradient magnitude.
The infinity norm is divided by `max(1, initial_projected_norm)` for relative stopping.
Invalid evidence remains NaN and cannot pass the stopping test.

## Options and defaults

| Field | Default | Domain and purpose |
| --- | --- | --- |
| `memory_size` | `10` | Positive retained-pair cap. |
| `max_iterations` | `200` | Maximum attempted searches; zero evaluates only the initial scalar. |
| `max_evaluations` | `None` | Optional objective-call cap, including probes. Zero prevents all model calls. |
| `gradient_tolerance` | `1e-6` | Finite nonnegative relative projected-gradient tolerance. |
| `gradient_step` | `CoordinateControl::Scalar(EPSILON.cbrt())` | Positive finite scalar or coordinate steps. |
| `typical_x` | `CoordinateControl::Scalar(1.0)` | Positive finite coordinate scales. |
| `curvature_tolerance` | `1e-10` | Relative curvature guard in `[0, 1)`. |
| `sufficient_decrease_fraction` | `1e-4` | Armijo fraction in `(0, 1)`. |
| `step_contraction_factor` | `0.5` | Backtracking multiplier in `(0, 1)`. |
| `max_line_search_iterations` | `40` | Positive trial cap per search attempt. |
| `gradient_stencil` | `FirstDerivativeStencil::Central` | `Forward` halves the gradient probes with O(h) error. |
| `gradient_relative_points` | `None` | Distinct integer offsets of a general gradient stencil; they require `Central`. |
| `use_relative_step_size` | `true` | False uses `gradient_step` as an absolute step at every design. |
| `evaluation_batch_size` | `None` | Positive row cap per counted batch of a sweep; `None` sends one sweep per batch. |
| `retain_derivative_records` | `false` | Keep the finite-difference record of each gradient in `gradient_record`. |
| `adaptive_initial_step` | `false` | Start a search with an empty memory at `min(1, 1/norm(d))`. |
| `retain_history` | `true` | Store optional numerical diagnostic records. |
| `retain_memory` | `true` | Copy the curvature pairs into each record; false leaves `memory` empty. |
| `history_stride` | `1` | Positive spacing; first and latest records are also selected. |
| `history_limit` | `None` | Positive optional cap retaining the latest selected records. |

Smaller memory or trial limits can reduce work but can change the optimization path and solution quality.
Diagnostics do not change curvature memory, search decisions, or work counts.
`LocalOptions` and `TrustRegionOptions` have the same derivative fields, plus `hessian_relative_points`.
`LeastSquaresOptions` has `jacobian_relative_points`, `typical_x`, `use_relative_step_size`,
`evaluation_batch_size`, and `retain_derivative_records`. `ConstrainedOptions` has `gradient_relative_points`,
`jacobian_relative_points`, `typical_x`, `use_relative_step_size`, `evaluation_batch_size`, and
`retain_derivative_records`; `SequentialOptions` adds `hessian_relative_points` for SQP.

## Numerical differences and supported domain

Numerical steps use `relative_step_i * max(abs(x_i), typical_x_i)`.
With `use_relative_step_size = false` the solvers use the step itself, `h_i = step_i`, at every design.
An absolute step can round away at large coordinates; the representability check then reports it.
`CoordinateControl::{Scalar, PerCoordinate}` supplies positive finite scalar or per-coordinate controls.
The least-squares and constrained steps stay scalar. A per-coordinate `typical_x` with
`typical_x_i >= max(abs(lower_i), abs(upper_i))` gives the constant step `step * typical_x_i` inside finite bounds.
First derivatives default to `EPSILON.cbrt()`; second derivatives default to `1e-4`.
Bound-aware three-point stencils shift or shrink within the permitted intervals.
`FirstDerivativeStencil::Forward` is an opt-in two-point form with O(h) truncation error.
It uses one probe per free coordinate and the step `DEFAULT_FORWARD_GRADIENT_STEP`, which is `sqrt(EPSILON)`.
`HessianDifferences` selects the numerical Hessian of modified Newton and trust region.
Fixed coordinates have zero derivatives and need no probes.
The driver validates every stencil before evaluating any probe.
Collapsed nodes or excessive nominal-offset rounding cause a numerical error before callback work.
Derivative arithmetic divides by steps sequentially; it does not require a normal finite `h*h`.
Smaller steps reduce truncation error but increase roundoff and model-noise sensitivity.

General stencils: `gradient_relative_points`, `hessian_relative_points`, and `jacobian_relative_points`
select caller-chosen integer offsets, such as `[-2, -1, 0, 1, 2]`, for that derivative of a solver.
The solver builds a `designopt_core::StencilDifferentiationPlan` with the step, step mode, `typical_x`,
the bounds, and the known value at the design as `base_value`, and evaluates the plan rows through its
counted objective, residual, or constraint channel. The default step suits the three-point stencil,
so set the step for a general stencil. A plan without free coordinates makes no counted call.
Modified Newton reads its gradient from the Hessian sweep only with equal steps and equal offsets;
trust region reads it only without offsets. The constrained final check keeps the nominal central
stencil and uses the step mode, `typical_x`, and row cap. A general constrained stencil needs all its
nodes, so a rejected or nonfinite probe makes that derivative unavailable, without a one-sided fallback.

`evaluation_batch_size = None` admits one sweep as one counted batch, and an objective that accepts row
batches receives it in one call. `Some(k)` admits and evaluates each consecutive chunk of at most `k` rows,
so a run near its row limit can spend the rows that fit. Other objectives still receive one row per call.

`finite_difference_gradient_and_hessian` shares unique probes between both derivative orders.
The standalone derivative APIs accept optional `PointBounds`, coordinate controls, and a known center value.
A known center is reused. Without one, central stencils need no center value, so the standalone
gradient and Jacobian evaluate it only for a one-sided stencil or a probe-free sweep.
Analytic callbacks remain useful when a narrow interval cannot resolve three nodes.

## Results, budgets, and feasibility

With `retain_derivative_records = true`, iteration records keep a `designopt_core::StencilDerivativeResult`
for each finite-difference derivative of that iteration: `gradient_record` and `hessian_record`
(`GradientIteration`, `TrustRegionIteration`), `gradient_record` (`LimitedMemoryBfgsIteration`),
`jacobian_record` (`LeastSquaresIteration`), and `gradient_record`, `constraint_jacobian_record`, and
`hessian_record` (SLP, SQP, and MMA `ConstrainedIteration`). A record holds the evaluated probes in call
order, their outputs, the requested offsets and physical steps, the evaluated-row count, and the
conditioning of the applied stencils. A known center value adds no row. Solver records keep no call
metadata. A record is None without the switch, for an analytic derivative, for a gradient-difference
Hessian, and for a rejected trial that reuses the derivatives of its unchanged design. Records do not
change counts, iterates, or statuses. Penalty and augmented-Lagrangian records keep none.

`OptimizationResult` retains the returned and initial designs, optional observed objectives, counts, timing, and optional history.
`solver_status` preserves the method's stopping decision when required qualification is unavailable or budget-denied.
Completed physical infeasibility changes nominal `Converged` or `Optimal` to `Infeasible` in both status fields.
`feasible: Option<bool>` distinguishes verified true, verified false, and unavailable qualification.
A denied required final check returns `MaxEvaluations`, `success=false`, and `feasible=None`.
A known infeasible endpoint cannot retain nominal successful convergence.
Box feasibility concerns supplied bounds. Penalty terms alone do not verify original physical constraints.
The result keeps an accepted improved point when its next derivative cannot be completed.
The plain gradient methods, `limited_memory_bfgs`, and `trust_region` check the box only and report
`constraint_violation: Some(0.0)` for a design in the box. Their `_with_constraints` entry points also check the
residuals of their constraints: without a cap one fresh constraint query decides, as in DesignOptPy; under a cap the
agreeing residuals observed with the merit rows of the returned design decide. The constrained methods below use the
stricter conjunction of the accepted witness and the fresh verdict; for a deterministic callback both rules agree.

`constraint_violation: Option<f64>` is the largest raw excess (tolerance zero) of the returned design, in residual units,
from the same evidence as `feasible`: positive inequality and absolute equality residuals, and in a workflow check and in
`FeasiblePopulationResult` also the bound excess and the integer excess. It is `None` exactly when the verdict is unavailable, `0.0` for a design that meets every
requirement exactly, and `+inf` for a rejected residual. With one shared tolerance `t`, a feasible design has a value at most `t`.
`ConstrainedOptimizationResult`, `ConstrainedPatternSearchResult` (whose `violation` stays the tolerance-adjusted excess),
`NelderMeadResult`, `FeasiblePopulationResult`, `FeasibleParetoResult` (the largest value of its archive), `FeasibleStartResult`,
the gradient-method results `GradientOptimizationResult`, `OptimizationResult`, and `TrustRegionResult` (`Some(0.0)` for a
feasible plain run), `BayesianOptimizationResult`, and `workflow::SolveResult` carry it. `SolveResult` copies the value of the
native record of its `PointSolver` variant. Other box-only results get no field, because their verdict reads no residual.

`EvaluationBudget { total: None }` is unlimited; `Some(0)` admits no callback rows.
Cloned `EvaluationLedger` handles share state.
Reservations admit the complete declared callback operation before it starts.
Constrained coordinators admit the objective channel before the constraint channel.
Complete numerical stencil batches reserve all required rows separately for each channel.
An endpoint does not reserve its objective and residual rows as one indivisible pair.
Late residual denial preserves already invoked objective work and the prior accepted witness.
Unstarted rows are released. Started failing callbacks still count.
Exact use of the cap is distinct from denial of later requested work.
Population and constrained entry points can join nested work through their explicit ledger options.
Standalone local objective caps still include numerical probes and rejected trials.
Nested transformed merit rows/batches use their own inner allowance and do not double-count physical work.
Population policies can reserve a whole initialization or generation before starting that population work.

Population and Pareto results (`PopulationResult`, `FeasiblePopulationResult`, `ParetoResult`, `FeasibleParetoResult`) record `initial_rng_state`.
It is a copy of the caller's generator before the first draw of the run, when that generator is a `ChaCha8Rng`.
Passing a clone of it as the generator, with the same inputs, options, and deterministic callbacks, repeats the run.
It is `None` for another generator type, and for direct sampling of explicit points, which draws nothing.
The entry points therefore take `rng: &mut (impl Rng + 'static)`. Native seeds do not reproduce NumPy samples.

Counts separate objective and constraint rows from actual callback batches.
A scalar callback contributes one batch per row. A genuine vectorized call contributes one batch for its complete row set.
Analytic derivative attempts use optional analytic counters and do not fabricate objective rows.
Completed numerical derivative sweeps, Hessians, and subproblems retain their own counts.
`None` denotes an unavailable analytic channel; `Some(0)` denotes an available unused channel.
An observation witness attaches qualification to the actual accepted observation, including noisy or repeated coordinates.

Limited-memory BFGS requires its relative stationarity test for convergence.
Its history reports direction fallback, curvature acceptance, searched trials, and observed endpoints.
History thinning does not change work counts or solver decisions.
Progress callbacks see attempted searches independently of retained history.

## Merit evaluation

The `merit` module composes one objective scalar from raw objective columns and constraint terms.
`merit::ObjectiveEvaluator` (also at the crate root) binds an `Objective` or a `population::MultiObjective`,
optional `constrained::NonlinearConstraints`, and an `EvaluationOptions` policy.
The policy has the DesignOptPy field names: `scalarizer`, `penalty_constant`, `inequality_penalty`,
`equality_penalty`, `inequality_barrier`, `inequality_lagrange`, `equality_lagrange`,
`inequality_merit_weight`, and `equality_merit_weight`.
`EvaluationOptions::default()` adds no constraint term: the merit is the only objective column, or the row sum of several columns.

With penalty constant `r`, the merit of one design is the scalarized objective plus
`sum(lambda_i * c) + sum(w_i * max(c, 0)) + sum(lambda_e * h) + sum(w_e * |h|)`, plus
`r * sum(B(c)) + (sum(P_i(c)) + sum(P_e(h))) / r` when `r > 0`.
The default penalties are `merit::squared_inequality_penalty` and `merit::squared_equality_penalty`.
`merit::logarithmic_barrier` and `merit::inverse_barrier` are the provided barriers; wrap one with `PenaltyFunction::new`.
A length-one multiplier or weight vector applies to every residual of its group.
Penalties are divided by `r`, so a smaller `r` strengthens them. A barrier is multiplied by `r`, so a smaller `r` weakens it.
The terms change the minimized scalar. They never certify feasibility.

`evaluate` returns one `ObjectiveEvaluation` record per design with the raw columns, the scalarized objective, the merit,
the residuals, and the penalty and barrier totals before scaling. It runs the policies also at `r == 0`, so records explain the merit.
Each record also keeps the per-constraint decomposition: `inequality_penalty_terms`, `equality_penalty_terms`, and
`barrier_terms` hold one raw policy value per residual, and the totals are their sums. A term is zero where its policy did not
run, for example every penalty term when the barrier replaces the inequality penalty, so the terms show which constraint
drives a total. `evaluate_batch` returns the same decomposition as one `ObjectiveEvaluationBatch` with sample-row arrays
(row `i` describes design `i`); `record(i)` gives the per-design record of a row. A zero-row batch calls no callback and keeps
the objective and residual widths that earlier calls established.
`values` and `values_and_constraints` run no policy at `r == 0`. `values_and_constraints` also returns the residuals of the same call.
Policy values may be `+inf` (a saturated penalty or a barrier at its boundary); NaN and `-inf` are evaluation errors.
Under `NonfiniteModelPolicy::Reject`, a rejected design has merit `+inf` and an inactive `-inf` inequality adds no term.
The evaluator implements `Objective`, so every scalar solver of the crate can minimize the merit.
`counts()` reports the objective and constraint rows and batches that the evaluator invoked; it enforces no budget.
`gradient_methods::gradient_method_with_constraints`, `limited_memory_bfgs_with_constraints`, and
`trust_region::trust_region_with_constraints` minimize this merit with budgeted physical rows and qualify the returned design.
The domain population methods read the same policy from `PopulationFeasibilityOptions::evaluation` and apply its
terms to the residuals that they already observed, so no callback runs twice.

## Trajectories for result figures

The figures of `designopt-plotting` take plain arrays, not solver results.
The module `designopt_point::trajectory` converts a result into those arrays.
`RetainedTrajectory::trajectory()` returns a `PointTrajectory`: the initial design, then every retained record.
It copies the values and makes no model call, so counts and results do not change.

| Field | Content |
| --- | --- |
| `iterations` | 0 for the initial design, then the one-based iteration number of each record. Numbers keep their gaps. |
| `points` | One design per row, shape (rows, n). Row 0 is `initial_point`. |
| `objective_values` | The recorded scalar of each row. `None` marks an unavailable value, for example a missing initial evaluation. |
| `gradients` | The retained gradient of each record with its `origin`, the record's `starting_point`. `None` for row 0 and for records without a gradient. |
| `feasible` | The recorded feasibility verdict of each record, when the result keeps one. Row 0 is `None`. |

Sparse retention (`history_stride` above 1) keeps record numbers such as 1, 2, 4, 6.
The trajectory keeps these numbers, because renumbered rows would compress the solver work between records.

The trait is implemented for `GradientOptimizationResult`, `OptimizationResult` (projected limited-memory BFGS),
`TrustRegionResult`, `LeastSquaresResult`, `NelderMeadResult`, `PatternSearchResult`, and `ConstrainedPatternSearchResult`.
Gradient methods and the trust-region method keep a gradient only with `retain_derivatives: true`.
Limited-memory BFGS and the least-squares methods keep one in every record; a least-squares gradient is `J^T r`.
Only `ConstrainedPatternSearchResult` records a feasibility verdict.
A caller of another result type, such as a population, constrained, or programming result, builds a `PointTrajectory` from its public fields.

To draw the result dashboard `designopt_plotting::point_optimization_results_svg`, pass `iterations`, `points.view()`,
and the objective values converted to `f64`, with NaN for an unavailable value:
`trajectory.objective_values.iter().map(|v| v.unwrap_or(f64::NAN)).collect::<Vec<f64>>()`.
The caller evaluates the objective landscape, because the plotting crate calls no model, and resolves the gradient arrow
with `summary_gradient` (below). The per-variable figures `design_variable_summaries_svg` take `iterations`,
`points.view()`, and the bounds. For the scalarized-objective views `scalarized_objectives_svg`, the caller evaluates the raw
objective rows once on the recorded designs, for example with `MultiObjective::evaluate_rows(trajectory.points.view())`,
outside the solver counts.
Lesson `steepest_descent` in `designopt-examples` shows the complete conversion.

`summary_gradient(trajectory, policy, region, objective, options)` resolves the schematic gradient arrow of a figure under a
`GradientPolicy` (`"retained"`, `"reference"` the default, `"none"`; the DesignOptPy `gradient_policy` values, exact):

| Policy | Arrow | Objective calls |
| --- | --- | --- |
| `Retained` | the first retained gradient after the initial row whose gradient and origin have two finite entries, whose gradient is not zero, and whose origin lies in the plotted region (bounds included); an empty gradient is unavailable evidence and is skipped | none; pass no objective |
| `Reference` | a finite-difference gradient of the passed scalar (the objective, or the merit of a merit background) at the start design clipped to the region, with the region as bounds | the rows of the stencil, reported in `evaluations`: 4 for two free coordinates with the central stencil, 3 with the forward stencil |
| `None` | no arrow (`Ok(None)`) | none; pass no objective |

`ReferenceGradientOptions` holds `relative_step` (`Scalar(DEFAULT_GRADIENT_STEP)`), `typical_x` (`Scalar(1.0)`), and `stencil`
(`Central`; `Forward` halves the probe rows at an `O(h)` truncation error, with the matching step
`DEFAULT_FORWARD_GRADIENT_STEP`). It applies only to the reference policy; options or an objective with another policy are input
errors, so no input goes without effect. A probe batch goes to `evaluate_rows` in one call when the objective accepts row
batches. The returned `SummaryGradient` holds the policy, the record iteration (retained), the origin, the gradient, and
`evaluations`; `legend_label()` gives the shared legend text. Convert it to `designopt_plotting::GradientArrow` with its origin,
its gradient, and `legend_label()`. A retained gradient is the derivative of the solver's evaluator scalar at the design where
the solver evaluated it, so it matches a background that shows that scalar.

## Other local and programming methods

Golden-section and Armijo line searches start with absolute step one by default.
`adaptive_initial_step` in the local options starts later searches from the previous decrease instead.
A golden-section final step equal to a sampled step reuses its value without another call.
`reuse_bracket_middle` and `line_slope_estimate` are opt-in policies that save one or `2n - 2` rows.
Golden-section returns an actually observed strictly improving candidate.
Armijo accepts equality in its sufficient-decrease inequality.
A custom search with `converged=false` rejects its multiplier.
Only a matching actual last probe can supply an accepted endpoint observation.
The removed final-step evaluation toggle has no replacement alias.
`ScalarLineSearchResult` keeps `accepted_trial` and `last_rejected_trial` whatever `retain_history` says,
so retention changes only `history`. Custom searches report neither.
`golden_section_search_with_evaluator` and `backtracking_search_with_evaluator` search the merit of an
`ObjectiveEvaluator` and return the decomposition record of the accepted design in `accepted_evaluation`.
Their `+inf` trial merits are rejected trials, and a `+inf` probe merit is an `Evaluation` error.

Dense BFGS uses `damped_bfgs_hessian_update`.
Powell damping blends insufficient curvature with the current Hessian model before the rank-two update.
The result includes `BfgsUpdateRecord` with skip, damping, and curvature evidence.
Newton records its applied Hessian shift. Conjugate gradients record the effective recurrence coefficient.
These decisions remain distinct from limited-memory descent fallback.
The removed `ModifiedNewtonOptions` and undamped-update interface have no aliases.

Gauss-Newton and Levenberg-Marquardt accept optional point bounds and use singular-value decomposition on free columns.
`closed_form_damped_steps` reuses one decomposition for all damped trials of one Jacobian; see [LEAST_SQUARES.md](LEAST_SQUARES.md).
Their rank and damping controls affect numerical steps; a finite iteration limit does not establish a least-squares optimum.
Linear programming defaults to Dantzig pivots. Bland pivots remain an explicit alternative.
Small reduced costs require attainable-gain checks before an optimality decision.
Quadratic-program start preparation uses a scaled displacement program and at most 100 feasibility iterations by default.
Results retain that program and its result. Its certificates use displacement coordinates.
Callback LP/QP results retain separate recovery, validation, and final original-residual evidence.
Unresolved coefficient outputs become finite constants with explicit evidence and a Python warning.
Four independent validation designs are used by default.
`CoefficientProbeOptions::max_evaluations` (default `None`, no cap) rejects a recovery or validation whose design rows exceed the cap, before any callback.
`CoefficientRecoveryEvidence::bounds` reports the declared probe domain, with infinities for absent bounds; see [programming.md](programming.md).
Coefficient certificates do not establish that a callback is globally affine or quadratic.
Native binary-scaled coefficient products can retain a finite complete transform when an intermediate quotient underflows.
That representable-domain extension differs from the target NumPy intermediate check.

## Population decisions and availability

Particle swarm uses inertia `0.7298`, cognitive/social coefficients `1.49618`, and independent positive-uniform draws.
Velocity bounds are fractions of coordinate width; the default fraction is `0.2`.
An optional velocity sampler receives the resulting physical velocity box.
Zero iterations draw no velocities. Other population methods reject a supplied velocity sampler.
The removed coefficient-normalization option has no alias.

Differential evolution excludes the target from its three donor sources and clips full-factor donors.
Default binomial crossover retains a forced coordinate. Unchanged projected trials reuse their observations.
Genetic results identify reused observations and support singleton populations.
Empty mutation selections invoke no callback. Inverse fitness requires positive finite values and uses `min(f)/f`.
A nonfinite objective is an error by default, as in every other population method.
`InvalidObjectivePolicy::PositiveInfinity` explicitly admits positive-infinite rejected objectives.
NaN and negative infinity remain errors under that policy.
A one-member population uses best-objective change for its default convergence test.
Larger populations use objective range. Explicit convergence tolerance overrides the active default.
Complete initialization and generations reserve their objective and constraint rows together.
Results distinguish planned initial rows from evaluated rows and preserve the loop's `solver_status`.
Denied final archive verification retains observed evidence with unavailable qualification and `success=false`.
A small population spread or a stalled archive does not certify global optimality.

`PopulationFeasibilityOptions::constraint_selection` chooses how the domain methods compare designs.
The default `ConstraintSelection::FeasibleFirst` ranks by the largest tolerance-adjusted excess, then by the original objective.
`ScalarMerit` ranks by `FeasiblePopulationCandidate::merit` only, in differential evolution, particle swarm, the genetic algorithm, and CMA-ES.
The domain population methods read the merit terms from `PopulationFeasibilityOptions::evaluation` (see "Merit evaluation");
`FeasibleFirst` rejects a merit term, because its ranking would not read it.
Direct sampling and Pareto search reject `ScalarMerit` and every merit term. Without constraints both modes give the same run.
Under `FeasibleFirst` with the default `ContinueSearch`, no convergence test, also no custom convergence callback, stops a population with a physically infeasible member.
The callback still runs after every generation. Under `ScalarMerit` no such gate applies.
The constraints qualify the returned design in both modes, so a scalar-merit stop at an infeasible point reports `Infeasible`.
See [population.md](population.md), "Feasible-first comparison".

## Bayesian optimization

`bayesian::bayesian_optimization` minimizes an expensive scalar inside a finite box with a Gaussian-process surrogate.
It ports DesignOptPy `bayesian_optimization` with its option, record, and result names; see [bayesian.md](bayesian.md).
`bayesian_optimization_with_callbacks` replaces the sampler, the acquisition, the acquisition optimizer, the exploration schedule, the model trainer, or the stop rule.
`workflow::solve` runs it as `workflow::PointSolver::Bayesian` (name `"bayesian"`), with the native collaborators and the solve budget.

- Work and budget: `max_iterations` (30), `initial_evaluations` (10), `trial_batch_size` (100), `evaluate_from_batch` (1), `max_evaluations`, and `evaluation_ledger`.
  Every objective row, constraint row, direct acquisition query, and fresh final observation counts. A denied batch ends the run with `MaxEvaluations`.
- Acquisition: expected improvement (default) or probability of improvement with latent uncertainty, or a custom acquisition, and the exploration offset `initial_exploration` (0.2), halved from iteration 2 by default.
- Constraints: inequalities `c <= tolerance` and equalities `abs(h) <= tolerance`. The search queries the actual constraints by default (one budget row per query) or the predicted means of per-column models (`use_surrogate_constraints`). Actual residuals decide feasibility.
- Modeled feasibility (`modeled_feasibility`): one model per inequality column gives the probability of feasibility `PF` (`FeasibilityModel`); the search score is the acquisition times `PF` with a feasible observation and `PF` alone without one, with no constraint query in the search. Each record names its score (`acquisition_kind`: `acquisition`, `feasibility_weighted`, `feasibility`) and keeps `predicted_feasibility` and `previous_feasibility_model`.
- Work budgets of the surrogate: `max_model_fits` and `max_acquisition_rows` stop the run with `MaxModelFits` (`"max_model_fits"`) and `MaxAcquisitionRows` (`"max_acquisition_rows"`); the result counts `model_fits` and `acquisition_rows`. `warm_start_hyperparameters` starts each built-in refit at the previous fitted values of the same response.
- Model: `GaussianProcess` with the kernel families `squared_exponential` (default), `exponential`, `matern32`, `matern52`, and `rational_quadratic`, and the bases `zero`, `constant` (default), `linear`, and `quadratic`. The fit maximizes the marginal likelihood from data-based starts.
- Result signals: `success` and `converged()` require a feasible `ObjectiveThreshold`. `useful_completion` also accepts a finite feasible incumbent at `MaxIterations`, `NoFeasibleStep`, or `FinalObjectiveThresholdFailed`. `feasible` comes from the selected observation row; it is `None` when no observation exists or a requested fresh final observation was denied. `constraint_violation` is the raw excess of the same row (tolerance zero), `None` together with `feasible`.
- Records: each `BayesianIteration` keeps one `AcquisitionOptimizerOutput` per trial start when `retain_trial_points` is true. Unreported evidence is `None`.

The default acquisition search is the native sequential quadratic programming method, the analog of the SciPy SLSQP default of DesignOptPy.
Tradeoff: it does not reproduce SLSQP trajectories and uses more direct constraint queries per search than SLSQP, because its derivatives are central differences.
Seeded runs differ from DesignOptPy anyway, because native seeds do not reproduce NumPy samples.

## Constrained algorithms

Constrained methods accept `PointBounds` and one total objective-plus-constraint row budget.
The removed per-channel constrained caps have no aliases.
A custom convergence callback receives one `ConvergenceState` per completed iteration, with both designs, both
objectives, the tolerance, and the endpoint residuals; the gradient methods use the same callback type.
Final first-order verification solves a native feasible-direction linear program.
Its result is local stationarity evidence, not a global certificate.
Penalty, barrier, SLP, SQP, and MMA results keep that evidence in `stationarity_evidence` (`StationarityEvidence`).
`verify_constrained_stationarity` runs the same check at one caller design, with `StationarityCheck` inputs.
Sequential linear programming uses elastic merit models and actual/predicted reduction ratios.
Default move limit is 0.5 of coordinate width, update factor 0.5, and minimum move limit `1e-6`.
Sequential quadratic programming defaults to diagonal curvature shifts and `use_bfgs=false`.
It retains applied shifts, optional Powell-damped BFGS updates, rejected searches, and failed subproblem evidence.
Both sequential methods default to 100 outer iterations.
The moving-asymptotes method uses Svanberg's 2007 artificial-variable model and a perturbed optimality-system solver.
Defaults use 1,000 outer iterations, asymptote fraction one, update 0.7, move fraction 0.1, and `raa0=1e-2`.
Artificial linear/quadratic costs default to 1,000 and one; the subproblem uses tolerance `1e-7` and 200 iterations.
These algorithms differ from older reciprocal-only or fixed-inner-solver descriptions.
Their original residual checks remain separate from finite solver guidance and inner success flags.
The default MMA objective-change stop requires feasibility. A true custom stop also ends an infeasible completed endpoint.
Shared qualification then reports `Infeasible` in both status fields, with no success.
Custom MMA probes need finite matching variables, with design coordinates strictly between reciprocal poles.
Move bounds and nonnegative artificial variables constrain returned selections; they do not constrain every probe.
Rounded pole or move-bound collisions return `NoRepresentableProgress` at the last accepted design.

Penalty and barrier inner solves default to differential evolution, as in DesignOptPy. A population search tolerates the nonsmooth merit of these methods.
It needs finite bounds, and an infinite bound is an input error. Its seeded `ChaCha8` stream repeats a run exactly.
Equalities receive `sum(P_e(h))/factor` in both modes. `PenaltyOptions::equality_penalty_function` supplies `P_e`; `None` keeps `h^2`.
`penalty_barrier` adds no Lagrange multiplier terms and no merit weights to its subproblems.
This omission is deliberate: the augmented Lagrangian method covers multiplier terms.
Augmented-Lagrangian inner solves default to quasi-Newton with 300 iterations and objective tolerance `1e-12`, as in DesignOptPy. The augmented Lagrangian merit stays smooth, so a gradient method suits it.
Quasi-Newton accepts infinite bounds. `ConstrainedOptions::inner_solver` is `None` for the default of each method.
Projected limited-memory BFGS and pattern search are explicit alternatives with their own controls.
Inner merit limits remain separate from physical limits.
Feasible-start recovery reserves its required final residual row before inner work.
Its objective weights the squared equality excess with `FeasibleStartOptions::equality_residual_weight` (default `1.0`, finite and positive).
`constrained::nonlinear_constraint_violation` returns the DesignOptPy measure `sum(max(c, 0)) + w * sum(h^2)` of one residual record.
An inner limit ends one start and permits later restarts while physical capacity remains.
A completed recovery-satisfying probe prevents unnecessary restarts, including after a custom inner own-limit error.
Unavailable internal physical derivative evidence returns `NumericalError`; it does not create a zero derivative.

Constrained results retain the accepted objective and `final_constraints` observation witness.
An unlimited final residual query qualifies feasibility without replacing that witness or re-querying the objective.
Final feasibility requires both the accepted witness and the fresh verdict to be feasible.
Changed residual values preserve convergence when both verdicts remain feasible. Either infeasible verdict prevents success.
This conservative conjunction is an explicit native extension for stateful callbacks that disagree between observations.
It differs from the target's fresh-only feasibility field and keeps result status and feasibility consistent.
See [constrained.md](constrained.md) for method-specific formulas and collaborator contracts.

## Workflows

`workflow::solve` runs any native scalar solver, or a caller's `workflow::CustomSolver`, on one `workflow::PointProblem`
and returns one `workflow::SolveResult` envelope. The native record stays in `SolveResult::details`.
`workflow::PointSolver` names the solvers as DesignOptPy `solve` does: `"sqp"` (the default, the closest native analog of SLSQP),
`"slp"`, `"augmented-lagrangian"`, `"mma"`, `"pattern-search"`, `"nelder-mead"`, `"differential-evolution"`,
`"particle-swarm"`, `"genetic-algorithm"`, `"covariance-matrix-adaptation"`, `"sampling"`, `"bayesian"`,
`"steepest-descent"`, `"conjugate-gradient"`, `"quasi-newton"`, `"modified-newton"`, `"limited-memory-bfgs"`, and
`"trust-region"`.
A gradient method holds `workflow::GradientSolver { options, evaluation }`; with constraints it minimizes the merit of `evaluation`.
The mapped workflows qualify a Bayesian result by its selected observation, as DesignOptPy does.
One evaluation budget covers every phase and every policy check of a solve.
`workflow::WorkflowOptions` adds evaluation logs (`log_evaluations`, `log_history_limit`), best-feasible selection
(`return_best_feasible`, `reuse_history_residuals`), a second refinement solver (`refinement`, with `returned_phase`),
feasible-start recovery before each phase (`feasible_start`, with `feasibility_result`; finite bounds and no integer
coordinates), one returned-design tolerance for every final, phase, and best-feasible verdict
(`return_constraint_tolerance`, at most the smallest source tolerance), and a constraint back-off
(`constraint_backoff`, `backoff_tolerance`, and `workflow::backed_off_bounds`) that solves a tightened problem and
checks its design against the original constraints.
A returned earlier design reports `BestFeasibleSelected` and never claims convergence.

The mapped workflows `workflow::optimize_quantities_of_interest`, `workflow::optimize_quantities_of_interest_pareto`,
and `workflow::optimize_performance_score` optimize quantities of a bottom-up mapping over its free coordinates.
The residuals come from separate inequality and equality mappers, or from one `combined` mapper that returns both groups per call.
Rejected rows (a `+inf` measure) get finite placeholders and a rejection inequality, and the final check reads the raw response.
A noisy mode qualifies the returned design with one fresh observation.

```rust
use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::workflow::{PointProblem, PointSolver, SolverSelection, WorkflowOptions, solve};
use ndarray::{ArrayView1, array};

fn main() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2)) };
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0].view());
    let solver = PointSolver::default();
    let result = solve(&mut problem, SolverSelection::Native(&solver), &WorkflowOptions::default())?;
    assert!(result.success);
    Ok(())
}
```

See [WORKFLOWS.md](WORKFLOWS.md) for the solver table, the input errors, the policies, the adapter rules of the mapped
workflows, the `CustomSolver` route to workflow policies in a mapped workflow, and the native limits.
The examples crate's deterministic beam recipe remains a specific adapter, with an explicit one-design response cache.

## Derivative-free pattern search

`pattern_search` minimizes a finite scalar without derivatives through positive and negative coordinate polls.
It accepts a mutable `Objective`, starting vector, and finite `DesignBox`.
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
The method clips candidates, removes zero motion, then orders candidates lexicographically.
Each candidate changes one coordinate, so that order is the minus steps of coordinates 0 to n-1,
then the plus steps of n-1 to 0, and no two candidates coincide.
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
| `reuse_poll_values` | `false` | Reuse the stored value of an exactly repeated candidate design. |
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

## Benchmark study metadata

`benchmarks::get_benchmark` returns a shared immutable `BenchmarkDefinition`.
Its bounds and response limits describe the study. Its callback evaluates designs without clipping them to those bounds.
`regime` states whether the study classifies requirements or explores an all-good response shape.
An all-good study has no separating requirement boundary in its stated design domain.
This label does not change the response formula or provide an optimization certificate.

`BenchmarkRegime::RequirementClassification` has the stable name `requirement-classification`.
`BenchmarkRegime::AllGoodShapeOnly` has the stable name `all-good-shape-only`.
Entries with unbounded response limits use the all-good regime.
`Levy-2` also states this regime explicitly, although it has a finite response limit.

`output_names` and `output_units` contain one string per response column, in callback order.
Ordinary entries use `Output 1`, `Output 2`, and so on, with `dimensionless` units.
Both micro-actuator entries name `Pull-in displacement` in `micrometer` and `Pull-in voltage` in `V`.
`MicroActuator3D-Log10Voltage` is the three-coordinate actuator with output two replaced by `log10` of the voltage in volts.
Its upper limit is `2 = log10(100)`, and it has the same domain, A-space mask, and displacement limit.
It names `Log10 of pull-in voltage` in `log10(V)`.
Output scaling: in volts, the output spans about five orders of magnitude over the domain (about 0.04 V to 2900 V), so a regression surrogate fitted in volts is dominated by values far above the limit.
The logarithm is strictly increasing, so in exact arithmetic both entries have the same good designs and the same classification boundary.
A label-only classifier is not affected by the scale. A voltage within rounding of the limit can get the other label.
Clone a definition to edit a local copy. Its `validate` method checks aligned bounds, roles, and output metadata widths.
The native benchmark catalogue is not currently exposed through the Python, C++, or Julia bindings.
Their existing individual benchmark functions keep their current contracts.

## Local qualification

Use the installed Rust compiler and the environment in `../../PORTING.md`.
Run `cargo test --manifest-path designoptrs/Cargo.toml -p designopt-point` from the repository root.
Run the native workflow with `cargo run --manifest-path designoptrs/Cargo.toml -p designopt-point --example bounded_quadratic`.
Store behavior output separately from static-check and package output.
Put each kind in a new folder below the ignored `.artifacts` directory, named `YYYY-MM-DD<-HH-MM-SS>_descriptive-name`.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.

See [SCALARIZATION.md](SCALARIZATION.md) for reusable target-aware vector objective scalarization and optional selected-term diagnostics.
