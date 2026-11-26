# Constrained point optimization

The constrained methods minimize a scalar objective with inequality and equality residuals.
Inequalities use `c(x) <= 0`. Equalities use `h(x) = 0`.
All numerical models and solvers run in Rust.
The lessons `point_constrained_search` and `programming_solver_demos` of `designopt-examples` compare SLP, SQP, penalty,
augmented-Lagrangian, barrier, and moving-asymptotes runs on problems with known optima and check each run independently.

## Inputs, callbacks, and evidence

Each objective callback receives one finite design vector.
`ConstraintCallback` returns inequality and equality vectors in physical row order.
`ConstraintTolerances` supplies one finite nonnegative tolerance per physical residual.
These tolerances qualify feasibility. They do not shift the mathematical constraint boundary.

`NonlinearConstraints::with_optional_tolerances(callback, None, None)` is the omitted form.
The absolute tolerance `DEFAULT_CONSTRAINT_TOLERANCE` (`1e-6`) applies to every row.
The first residual evaluation of the solver fixes the row counts, so later evaluations must return the same counts.
No callback runs before the solver starts. Every physical callback therefore counts and stays under `max_evaluations`.
A zero budget makes no callback, and the tolerance vectors and multipliers stay empty.

Native SQP also accepts a bound-only model through `NonlinearConstraints::bound_only(callback)`.
The callback must return two genuinely empty residual vectors.
The solver checks the callback once at the start: its first residual request calls it, counts one constraint row, and validates the empty widths.
Every later residual request, also the fresh final check, uses empty residuals without a call or a budget reservation.
So a bound-only solve charges one constraint row, and the objective rows get the rest of `max_evaluations`.
A callback that would return rows later is not called again, so that error is no longer found.
SQP keeps the same displacement-bound quadratic program and final feasible-direction verification.
Numerical constraint Jacobians have shape `(0,n)` and need no residual derivative probes.
`NonlinearConstraints::new` keeps its nonempty admission rule.
Penalty/barrier, augmented Lagrangian, SLP, the MMA outer solver, and feasible-start recovery retain their existing nonempty admission rules.

`PointBounds` permits outward infinite endpoints and finite fixed coordinates.
Sequential linear programming (SLP), sequential quadratic programming (SQP), and augmented Lagrangian accept these bounds.
Penalty continuation accepts the bounds supported by its selected inner optimizer.
The default inner optimizer, differential evolution, needs finite bounds. Quasi-Newton, the augmented Lagrangian default, accepts infinite bounds.
The Method of Moving Asymptotes (MMA) and randomized feasible-start recovery require finite bounds.
Core `DesignBox` remains a finite geometry type.

`max_evaluations` limits objective and constraint callback rows together.
The shared ledger admits the objective callback first, then the combined constraint callback.
An initial constraint denial preserves the scalar for SLP, SQP, and MMA, with unavailable feasibility.
Penalty and augmented Lagrangian hide this incomplete initial scalar, but retain its charged row.
An incomplete trial never replaces an accepted endpoint.
It records each actual callback before invocation. Failed callbacks still consume rows.
Analytic derivative arithmetic does not consume rows. Its requested model probes do.
A caught denial remains visible to the enclosing solver.
Separate objective and constraint counts describe actual work; they are not separate budgets.
Explicit derivative batches admit all objective probes before all constraint probes.
Native scalar providers each count as one actual callback batch.
An objective or residual callback that accepts row batches receives each admitted channel batch in one call instead.
With `ConstrainedOptions::evaluation_batch_size = Some(k)`, the SLP, SQP, and MMA sweeps, the SQP Hessian,
and the final check admit each channel sweep as consecutive batches of at most `k` rows.
That covers every derivative stencil, each inner differential-evolution generation, and each complete inner poll.
The merit boundaries then send complete batches too. An inner generation is admitted as a whole,
so under a binding budget its row counts can differ from the row-by-row path.
The denial still ends the outer solve at the same accepted design, so the outer status and design stay the same.
The nested solver counts merit rows in its own diagnostics, without charging another physical row.
Its own merit limit stays separate from the shared physical row limit.
The custom convergence callback (`ConstrainedCallbacks::convergence`) has the type `ConvergenceCallback` of the
gradient methods. It receives one `ConvergenceState` after each completed outer iteration: the designs
`starting_point` and `point`, their original objectives, the endpoint residuals in `constraints`, the iteration,
and `tolerance`, which is `convergence_tolerance` or else `common.objective_tolerance`.
For the augmented Lagrangian and penalty methods, `starting_point` is the accepted design where the inner solve started.
The default objective-change rule of penalty, barrier, SLP, SQP, and MMA is
`gradient_methods::objective_change_within_tolerance(f_(k-1), f_k, common.objective_tolerance, common.objective_relative_tolerance)`.
It passes when `|f_k - f_(k-1)| <= objective_tolerance + objective_relative_tolerance * max(|f_k|, |f_(k-1)|)`.
A NaN or infinite value never passes. The relative tolerance defaults to `0.0`, which keeps the absolute rule bit for bit.
A custom convergence callback replaces the rule; its `ConvergenceState::tolerance` carries only the absolute tolerance.
The augmented Lagrangian method applies no objective-change rule, so it reads neither tolerance.
Final stationarity controls remain in `common.stationarity`.

A true custom convergence decision has these method-specific effects:
Karush-Kuhn-Tucker (KKT) conditions combine feasibility, stationarity, multiplier signs, and complementary slackness.

| Method | Effect of a true custom decision |
| --- | --- |
| MMA | Stop at the completed endpoint. An infeasible endpoint produces `Infeasible`. |
| Exterior penalty | Request termination. Physical qualification produces `Infeasible` when needed. |
| Barrier | Require the duality gap, then qualify the requested stop physically. |
| SLP and SQP | Require feasibility before declaring convergence. Their zero-step failure rules remain separate. |
| Augmented Lagrangian | Return `Stalled` when the requested stop fails physical KKT conditions. |

Feasible success still uses the selected first-order checks.

Completed endpoints retain their objective and residuals as one accepted observation.
A budget-limited finalizer reuses that observation.
An unlimited finalizer checks residuals once more for the final feasibility verdict.
It retains the accepted objective and residual witness in the result.
Publication combines accepted feasibility and fresh feasibility with logical AND.
Both must pass before `feasible=Some(true)` is published.
An accepted infeasible observation remains infeasible even when the stateful callback later returns feasible residuals.
A fresh infeasible verdict also prevents success and removes cached optimality measures.
When both verdicts are feasible, changed residual values preserve convergence.
This is an explicit native extension of the Python target's fresh-verdict-only publication for unlimited runs.
It keeps the published feasibility consistent with the retained physical evidence under stateful callbacks.
The fresh callback still runs and consumes its actual rows. Its errors retain their original identity.
Unavailable feasibility is `None`, not false.
`solver_status` retains the algorithm decision before a budget or stop qualification.
Final infeasibility replaces both converged status fields with `Infeasible`, as in the Python target.
`budget_exhausted` reports a denied required physical operation.
The iteration count describes completed outer records, including records omitted by retention controls.

Retention controls of `ConstrainedOptions` decide which evidence the outer records keep. None of them changes the
iterates, the counts, the statuses, the messages, or a stop decision, and a progress callback still observes every
completed record, built with the switches applied.

| Control | Default | Methods | Effect |
| --- | --- | --- | --- |
| `retain_history` | `true` | all | `false` keeps no outer record. |
| `history_stride` | `1` | all | Positive record spacing; the first and latest records are also kept. |
| `history_limit` | `None` | all | `Some(k)` keeps the newest `k` selected records; `Some(0)` keeps none, as `retain_history: false` does. |
| `retain_derivatives` | `true` | SLP, SQP, MMA | `false` sets `linearization`, `SqpDiagnostics::curvature_matrix`, and the MMA coefficients to `None`, and the native SLP elastic LPs keep no tableau. |
| `retain_inner_results` | `true` | penalty, barrier, augmented Lagrangian | `false` sets `inner_result` to `None`. |

`ConstrainedIteration::linearization` holds the objective gradient and both residual Jacobians of the iteration's
linearization, taken at the design before the iteration (`linearization.point`), as a `ConstraintLinearization`.
A record keeps about `n + n * (m + p)` derivative numbers, and SQP keeps `n * n` more for its curvature matrix.
Record-only copies are built only for a kept record or a progress callback, so a run without history and without a
progress callback copies no derivative.
DesignOptPy has the same switches on its SLP, SQP, MMA, augmented-Lagrangian, and penalty options, and also
`retain_evaluations`, which keeps the objective evaluation record of each design. DesignOptRs has no such switch:
the native `Objective` returns one scalar, which `objective_value` already holds, so no objective decomposition exists
to retain.

Feasible-start recovery uses residual-only callback rows and a required final residual observation.
It minimizes the squared tolerance excess `sum((c - t)_+^2) + w * sum((|h| - t)_+^2)` with its inner
solver and seeded restarts. `FeasibleStartOptions::equality_residual_weight` is `w` (default `1.0`,
finite and positive, checked by `FeasibleStartOptions::validate`). The weight sets the exchange rate
between inequality and equality excess in this preparation objective only; feasibility of the main
solve keeps its own tolerances. DesignOptPy recovery minimizes `sum(max(c, 0)) + w * sum(h^2)` with
SLSQP instead. Both objectives are zero exactly at a feasible start, and the weight has the same role,
but the recovered start can differ between the languages. `constrained::nonlinear_constraint_violation`
computes the DesignOptPy measure of one residual record.
Its `feasible` value is `Some(bool)` after that observation and `None` when admission is denied.
Its `solver_status` preserves the nominal recovery outcome before final qualification.
Denial produces `MaxEvaluations` and prevents success.
Recovery reserves the final residual row before the inner solves.
An inner merit-row limit ends one start and permits later restarts when physical capacity remains.
It does not become a shared physical budget denial.
A qualifying physical probe ends recovery before another restart, even when the custom inner method then reaches its own limit.
The reserved final residual observation still qualifies that retained design.

A raw nonfinite objective or residual is an error at each solver callback boundary by default, as in Python.
A failed model evaluation then stays visible, instead of a silent search around it.
`NonlinearConstraints::with_rejection` selects `NonfiniteModelPolicy::Reject` for a caller that uses infinity as a signal.
Under that policy, positive infinite objectives and inequalities reject a design, and infinite equalities reject a design.
A rejected design returns a status and keeps the accepted design. Negative infinite inequalities are inactive rows.
NaN values and negative infinite objectives remain errors under both policies.
The family SQP adapter and the compensation rejection residual select this policy.
Inactive rows are omitted from finite LP, QP, and MMA models.
An MMA candidate rejected by the original model does not replace the last accepted endpoint.
Clipped solver values never establish physical feasibility or convergence.
Unavailable analytic merit derivatives produce a `NumericalError` result at the accepted design.
This includes finite centers whose numerical physical probes are all rejected.

## Final stationarity verification

Penalty, SLP, SQP, and MMA first apply their own stopping rules.
A feasible convergence claim then uses one shared feasible-direction linear program (LP):

```text
minimize    gradient(f) dot d
subject to  J_active d <= 0
            J_equality d = 0
            norm(d, 1) <= radius
            d_i >= 0 at an active lower bound
            d_i <= 0 at an active upper bound
            d_i = 0 for a fixed coordinate
```

The implementation splits each direction into allowed nonnegative positive and negative parts.
Inactive bounds do not truncate a direction by their remaining distance.
The descent rate is `max(0,-gradient(f) dot d)/radius`.
Without active nonlinear constraints, it equals the projected-gradient infinity norm.
This follows from the duality of the one-norm ball and the infinity norm.

`StationarityOptions` defaults to verification, radius one, and native simplex controls.
The default relative tolerance is `max(sqrt(constraint_tolerance),1e-6)`.
The threshold multiplies it by `max(1,norm(projected_initial_gradient,infinity))`.
The default activity tolerance is `max(constraint_tolerance,1e-8)`.
Physical row tolerances supply their strictest common scale.
For bound-only SQP, empty channels use `DEFAULT_CONSTRAINT_TOLERANCE`, as in DesignOptPy, so the relative threshold is `1e-3`.
The absence of rows must not tighten the test by a factor of 1000.
Bound activity scales by positive finite coordinate width, or one otherwise.
Barrier multipliers can also activate nearby inequalities when their derivative contribution exceeds the threshold.

SLP and SQP pass the derivatives of their last iteration to this check.
After a zero step, or a merit search rejected at step zero, the final design is the design of that sweep.
The check then reuses those derivatives instead of sweeping again, when the iterations use the central stencil.
A deterministic model gives the same derivatives, so the verdict does not change. The run saves `4n` rows.
A run that ends after an accepted step sweeps fresh derivatives at its new design.

An LP that ends without an optimum cannot certify stationarity.
Failed verification changes a convergence claim to `Stalled`.
A denied probe changes it to `MaxEvaluations`.
An all-fixed feasible design needs no derivative or verification LP. Its evidence reports the threshold `tolerance`,
because the projected start gradient of a fixed design is zero, so the scale is exactly one.
These checks establish tolerance-limited first-order evidence. They do not prove a minimum.

`ConstrainedOptimizationResult::stationarity_evidence` keeps the `StationarityEvidence` of the final check:
the verdict `stationary`, the descent rate `measure` (`None` when the LP value is not finite), the `threshold`,
the LP `direction` and `directional_derivative`, the `linearization` (design, objective gradient, and both Jacobians),
the masks `active_inequalities`, `active_lower_bounds`, and `active_upper_bounds`, the `linear_program` result,
and the counts `gradient_evaluations` and `jacobian_evaluations`.
A count is one when the check computed that derivative, analytically or numerically, and zero when every coordinate
is fixed, when SLP or SQP reused the derivatives of its last sweep, or (for the Jacobians) without residual rows.
A blocked direction set that is not all fixed computes the derivatives and the masks, solves no LP, and is stationary.
The evidence is `None` when the check did not run (no convergence claim, an infeasible design, or `verify: false`),
when it did not complete, and for the augmented Lagrangian, which uses its own KKT checks.
`stationarity` and `stationarity_threshold` of these results are `measure` and `threshold` of the evidence.
The default `StationarityOptions::simplex_options` keeps no pivot record, so the evidence holds the LP result
without pivot history. A caller's `retain_history`, `retain_tableau`, and `history_limit` apply to that LP and
never change its verdict.

`verify_constrained_stationarity` runs the same check at one caller design, outside a solver.
`verify_constrained_stationarity_with` adds analytic `gradient` and `jacobian` providers from `ConstrainedCallbacks`;
it uses no other field.
`StationarityCheck` supplies the inputs that do not come from the callbacks:

| Field | Default | Meaning |
| --- | --- | --- |
| `scale` | `1` | Positive finite scale of the threshold `tolerance * scale`. The solvers use `max(1, ||pg_0||_inf)`. |
| `objective_value` | `None` | Known objective at the design, the stencil base value. `None` evaluates it once, unless every coordinate is fixed. |
| `constraint_values` | `None` | Known residuals at the design. `None` evaluates them once, also when every coordinate is fixed. |
| `inequality_multipliers` | `None` | Nonnegative estimates, one per inequality residual, for the barrier activity rule. |
| `gradient_step` | `DEFAULT_GRADIENT_STEP` | Step of the numerical objective gradient; `use_relative_step_size` sets its meaning. |
| `jacobian_step` | `DEFAULT_GRADIENT_STEP` | Step of the numerical residual Jacobians, with the same step mode. |
| `use_relative_step_size` | `true` | `true`: `h_i = step * max(|x_i|, typical_x_i)`; `false`: `h_i = step` at every design. |
| `typical_x` | `1` | Positive typical coordinate magnitude of the relative steps, one scalar or one value per variable. |
| `evaluation_batch_size` | `None` | Most rows in one objective or residual callback call of a sweep; `None` sends each sweep in one call. |

These five derivative controls have the names and meanings of the `ConstrainedOptions` fields, which the solvers
pass to their final check. For a deterministic model, the row cap changes the callback calls only, not the
derivative values or the verdict. The DesignOptPy `DerivativePolicy` default row cap is 1.
The numerical derivatives always use central differences, whatever the difference scheme of a solver.
A problem without residual rows uses `NonlinearConstraints::bound_only`, and the check is the projected-gradient test.
Its Jacobians are empty, so the check does not call a `jacobian` provider, in the solvers and in the public function.
`options.verify` is ignored, and no evaluation budget applies. Invalid inputs return `InvalidInput` before any
callback. An unavailable derivative returns `Numerical`: a rejected design, a nonfinite probe value that the
`nonfinite_policy` of the constraints refuses, or probes without a finite difference quotient.
A callback error, a derivative of the wrong form, and a refused nonfinite value at the design itself return `Evaluation`.
The refusal of a probe is itself the `Numerical` error, also inside a derivative provider that probes the model.
When a provider recovers from it, a later callback error keeps its `Evaluation` kind.
DesignOptPy `verify_constrained_stationarity` implements the same check; its `derivative_policy` holds the
derivative controls.

## Penalty and barrier continuation

Exterior mode minimizes `f + [sum(P(c))+sum(P_e(h))]/factor`.
The default elementwise penalty is `P(c)=max(c,0)^2`.
`PenaltyFunction` can supply another elementwise transformation.
It must return one nonnegative value per residual. Positive infinity can reject a residual.

Barrier mode minimizes `f + factor*sum(B(c)) + sum(P_e(h))/factor`.
`PenaltyMode::Barrier` is the one barrier mode, and `barrier_function` selects `B`, as in DesignOptPy.
The default logarithmic barrier is `B(c)=-log(-c)` for `c<0`.
`PenaltyFunction::inverse_barrier` is the other provided barrier, `B(c)=-1/c` on the same domain.
Both are positive infinity at `c>=0`. A custom barrier may return negative finite values.
The direct squared and logarithmic formulas retain efficient native paths.

The equality penalty `P_e` is `h^2` by default in both modes, and the equality multipliers are `2*h/factor`.
`PenaltyOptions::equality_penalty_function` supplies another `P_e`, as DesignOptPy `equality_penalty_function` does.
It must return one nonnegative value or positive infinity per residual; another value is an input error.
Its multipliers are `P_e'(h)/factor`, from the central difference with step `1e-6*max(abs(h),1)`.
The duality gap and the barrier multipliers use only inequalities, so `P_e` does not enter them.
`penalty_barrier` adds no Lagrange multiplier terms and no merit weights to its subproblems.
This omission is deliberate: the augmented Lagrangian method covers multiplier terms.

A gradient-based inner solver needs a start strictly inside the barrier domain, because a clipped merit has no slope.
Without such a start, `QuasiNewton` and `LimitedMemoryBfgs` return `NoFeasibleStep` before any solve.
A direct inner solver or a custom optimizer has no such gate.
The default differential evolution ranks designs, so it can reach the interior from a start outside it.

The first predecessor objective is positive infinity.
An unchanged initial design cannot terminate the first solved subproblem.
An objective plateau must also be physically feasible.
The plateau test is the objective-change rule of `common`, with both tolerances.
Barrier mode additionally requires `sum(lambda_i*(-c_i)) <= duality_gap_tolerance`.
The default gap tolerance is `1e-6`.
Multiplier estimates use `lambda_i=factor*B'(c_i)`.
Barrier function derivatives use central differences in `log(-c)` with offset `1e-3`.
The relative error for the inverse barrier is about `2e-7`. The default logarithmic barrier uses its exact derivative.
These probes stay inside the barrier domain.

Each outer iteration starts its inner solve at the accepted design.
`PenaltyOptions::reuse_observations` and `AugmentedLagrangianOptions::reuse_observations` default to true.
A one-row inner request at the accepted design then reuses the accepted observation, without a model call.
This holds for the native inner solvers and for a custom inner optimizer.
The inner merit boundary still counts that row, so inner results do not change.
After the inner solve, an endpoint equal to the accepted design, the latest observation, or the lowest-merit inner row reuses that observation.
A custom inner optimizer has no tracked lowest-merit row, so its endpoint is matched against the accepted design and the latest observation.
This saves up to two objective and two residual rows per outer iteration.
The reuse assumes a deterministic model. A caller with a model that can change between calls sets the option to false.

The default factor update halves the factor.
It runs only when another subproblem will run.
No minimum-factor floor replaces the continuation criterion.
An outer stop request takes priority over an inner numerical failure.
History retains the actual factor, optional duality gap, and the inner result.
`retain_inner_results: false` sets `inner_result` of each record to `None`; the outer decisions stay.

## Augmented Lagrangian

The Powell-Hestenes-Rockafellar objective is

```text
f + mu dot h + penalty*norm(h,2)^2/2
  + [norm(max(0,lambda+penalty*c),2)^2-norm(lambda,2)^2]/(2*penalty)
```

After each inner solve, update `lambda=max(0,lambda+penalty*c)` and `mu=mu+penalty*h`.
Raise the penalty only when feasibility and inactive-multiplier progress are insufficient.
The stable native multiplier arithmetic remains unchanged.

The progress measure of an outer iteration is

```text
max(norm(h,infinity), norm(max(c,-lambda_start/penalty),infinity))
```

where `lambda_start` holds the inequality multipliers that the subproblem kept fixed.
It equals the largest multiplier change divided by the penalty, so it is zero only at a feasible endpoint
whose inactive inequalities have zero starting multipliers. An empty constraint family contributes zero.
When the measure exceeds `required_progress` times the measure of the previous outer iteration,
the next subproblem uses `min(penalty*penalty_growth, maximum_penalty)`.
The first outer iteration compares with positive infinity, so it never raises the penalty.

Each augmented-Lagrangian record holds `ConstrainedIteration::augmented_lagrangian`, an
`AugmentedLagrangianDiagnostics` value with the start-of-iteration evidence:

- `starting_point`: the accepted design at the start of the subproblem, which is the previous outer endpoint
  (the initial design for the first outer iteration);
- `starting_inequality_multipliers` and `starting_equality_multipliers`: the multipliers that the subproblem
  kept fixed (zeros for the first outer iteration);
- `progress_measure`: the measure above, with the record's `penalty_parameter`.

With the record's endpoint, updated multipliers, and `penalty_parameter`, these fields explain each penalty decision.
Other methods leave the field `None`. Progress callbacks see the field also when history is off.
`retain_inner_results: false` sets `inner_result` of each record to `None`; the outer endpoints, multipliers, and
penalty decisions stay.
DesignOptPy stores the same four values in `AugmentedLagrangianIteration`.

Stationarity uses the Lagrangian gradient with only bound-blocked components set to zero.
It does not clip gradient magnitude by bound distance.
The threshold is `stationarity_tolerance*max(1,norm(projected_initial_objective_gradient,infinity))`.
The default stationarity tolerance remains `1e-5`.
History reports the actual threshold.
Physical feasibility, stationarity, and complementary slackness must all pass.
A candidate becomes accepted only after its required endpoint evidence completes.

## Sequential linear programming

SLP uses a linearized exact-penalty model with variables `[d,t,u,v]`:

```text
minimize    gradient(f) dot d + weight*sum(t,u,v)
subject to  c + J_c d - t <= 0
            h + J_h d - u + v = 0
            move_lower <= d <= move_upper
            t,u,v >= 0
```

This elastic LP remains feasible when no physical feasible step exists inside the move box.
Each elastic variable of the linearized row `r(d)` has the upper bound `2 * (|r(0)| + sum_j |J_ij| * max(|move_lower_j|, |move_upper_j|))`.
The sum bounds `|r(d)|` over the move box, and the factor two leaves room for its rounding.
The elastic costs are positive, so every optimum sets `t = max(0, r(d))`, `u = max(0, r(d))`, and `v = max(0, -r(d))`, inside these bounds.
The bounds therefore keep every optimum. They give each elastic column a finite movement limit, so the simplex weak-duality bound can charge a
rounding-level negative reduced cost on such a column instead of rejecting the optimal tableau. Without the limit, an objective slope just above the
penalty weight left no verified dual bound, and SLP stopped with `NumericalError`.
A variable stays unbounded above when its bound, or its bound times its cost (the weight, or one for the violation-only LP), is not finite,
because the simplex scales a bounded column by its bound and an overflowing scaled cost would stop the solve with an error.
A supplied `linear_solver` receives this bounded program, as in DesignOptPy.
Tradeoff: each finite bound adds up to one tableau row per elastic variable (the guarded tableau omits a bound row that a caller row implies),
so the pivot path, and on an elastic LP with several optimal steps the returned step, can change.
At an infeasible design, SLP also solves a violation-only LP.
It raises the weight by ten, at most ten times, until restoration and merit decrease are sufficient.
This feasibility steering permits progress through infeasible physical endpoints.

A failed elastic LP stops SLP with `NumericalError` at the last accepted design.
This rule includes the merit LP, violation-only LP, and reweighted merit LPs.
Nonnegative slack variables make each model feasible. Finite move bounds keep its minimum bounded.
A failed solve therefore indicates a step-computation failure, including an inner pivot or evaluation limit.
It does not exhaust the outer physical callback budget.
`subproblem_failure` retains the complete failed `ProgramResult`, including its own status and message.
The outer message identifies the failed iteration and inner status.
Accepted observations, completed history, and physical callback counts retain their usual meaning.

SLP accepts an actual/predicted merit-reduction ratio of at least `0.1`.
It expands the move allowance at ratios of at least `0.75`.
It contracts the allowance at ratios below `0.25`.
Rejected trials retry inside the same outer iteration.
At the smallest allowance, a scaled predicted slope distinguishes zero steps from unavailable descent.
A repeated infeasible zero step returns `Infeasible` when the stopping criterion passes.
The default stopping criterion is the objective-change rule of `common`, with both tolerances.
This is a termination signal, not a global infeasibility proof.

Defaults are move allowance `0.5`, update `0.5`, minimum allowance `1e-6`, and initial weight one.
The default optimality tolerance is `1e-6`.
Relative moves use `allowance*max(abs(x),1)`.
Absolute moves use `allowance*(upper-lower)`.
The resulting move box must be finite and inside the physical bounds.
A supplied move callback overrides both selections.
SLP has no line-search callback in this interface.
History retains move allowance, weight, actual/predicted reductions, rejected trials, and the elastic LP result.
With `retain_derivatives` (default `true`), each record also keeps `linearization`, the gradient and Jacobians of its
elastic LP, and the elastic LP keeps its pivot records with tableaus (`SequentialOptions::simplex_options`).
`retain_derivatives: false` drops the linearization and solves the native elastic LPs with `retain_tableau: false`;
a supplied `linear_solver` still receives `simplex_options` unchanged.

## Sequential quadratic programming

SQP solves a quadratic objective model with hard linearized residual constraints.
Displacement bounds are the full physical bounds minus the current design.
An infeasible QP linearization returns `NoFeasibleStep`.
An unsuccessful QP with another status returns `NumericalError`.
The result retains the failed QP, its status, and its message.
Custom program results retain the actual `initial_point`, optional `preparation_program`, and recursive `preparation_result` evidence.
The Python parser requires these fields and reads the same native linear-program objects and nested dictionaries that the serializer returns.
A QP iteration limit does not exhaust the outer physical callback budget.
Contradictory custom results claiming success with an explicit work-limit or stop status retain that non-successful native status.

The default curvature policy is `DiagonalShift` with minimum curvature `1e-8`.
It scales the symmetric matrix before eigenvalue calculation.
It raises the smallest eigenvalue to `max(minimum_curvature,100*spacing(max_abs_entry))`.
This also handles zero and weak positive curvature.
`Strict` passes the assembled matrix unchanged to the convex QP validator.
The shift changes only the current step model, not the stored BFGS approximation.
History and the final result report shifts.
With `retain_derivatives` (default `true`), each record keeps `linearization` and `SqpDiagnostics::curvature_matrix`,
the matrix of the step model before the shift: the numerical or supplied Hessian, or the damped BFGS matrix.
The step model used this matrix plus `curvature_shift` on its diagonal. DesignOptPy and DesignOptRs differentiate the
Lagrangian directly when the multipliers are nonzero, so no separate objective Hessian is kept.

The merit line search fits no parabola through a rejected or clipped sample, because a placeholder has no curvature.
It then takes the best sample of its final bracket.
The stop decision reads the last line-search trial directly, so history retention cannot change a status.

When `use_bfgs` is true, SQP uses Powell-damped Broyden-Fletcher-Goldfarb-Shanno updates.
Both secant gradients use the newest physical multipliers.
For `s dot y < 0.2*s dot B s`, damping mixes `y` with `B s`.
This retains weak or negative curvature information while preserving positive model curvature.
The result records damping and both curvature measures.
Numerical or supplied objective/Lagrangian Hessians remain available when BFGS is disabled.
`common.gradient_step` controls objective differences, `common.jacobian_step` controls residual differences,
and `hessian_step` controls numerical Hessians. Second differences have another best step than first differences.
These steps are relative, `step * max(abs(x_i), typical_x_i)`, or absolute with `use_relative_step_size = false`.
`gradient_relative_points`, `jacobian_relative_points`, and `SequentialOptions::hessian_relative_points` select
general core stencils for the SLP, SQP, and MMA iterations; they require `DifferenceScheme::Central`.
A general stencil needs all its nodes, so a rejected or nonfinite probe makes that derivative unavailable.
The final check keeps the nominal central stencil and reuses the last derivatives only without offsets.
`retain_derivative_records` keeps `gradient_record`, `constraint_jacobian_record`, and the SQP
`hessian_record` in the SLP, SQP, and MMA iteration records. Penalty and augmented Lagrangian ignore it.

Each merit row receives `abs(lambda)+max(1,abs(lambda))`.
Later weights use the larger of that value and its average with the previous weight.
A line search with `converged=false` rejects the step even when it returns a positive multiplier.
SQP keeps the design and records step size zero.
Only a rejected evaluated zero trial can still satisfy the stopping rule.
The default stopping rule is the objective-change rule of `common`, with both tolerances.
Other rejection returns `NoFeasibleStep`.
Tiny QP steps use coordinate rounding scales and `10*QP_tolerance*finite_width`.

## Method of Moving Asymptotes

MMA matches each finite objective and inequality row with reciprocal terms.
For width `w`, derivative `df`, and poles `L,U`, the 2007 coefficients are

```text
common = 0.001*abs(df) + raa0/w
p = (max(df,0)+common)*(U-x)^2
q = (max(-df,0)+common)*(x-L)^2
r = f-sum(p/(U-x)+q/(x-L))
```

The common addition cancels in the first derivative and adds curvature to both reciprocal sides.
Each record keeps `MovingAsymptotesDiagnostics` with `p` in `positive_coefficients`, `q` in `negative_coefficients`,
and `r` in `constant`, objective row first, and the iteration's `linearization`. With `retain_derivatives: false`,
the two coefficient matrices and the linearization are `None`; `constant` stays. A record with every coordinate fixed
has no reciprocal model: both coefficient fields and the linearization are `None`, and `constant` is empty.
The default `raa0=1e-2` gives conservative near-stationary steps on normally scaled problems.
It supports interior optima that the earlier nearly monotone approximation could miss.
Larger regularization changes step quality and speed. It is an exposed mathematical choice.

The first two iterations place poles one design width from the point.
Later sign reversals contract distances by `asymptote_update=0.7`.
Equal motion signs relax them by `(1/asymptote_update)^asymptote_relaxation_exponent`, with exponent `0.5`.
Zero motion participates in the sign comparison.
Distances are clamped to `(0.01,10)` widths on every iteration.
Update one and exponent zero are valid endpoints.
Move bounds lie `move_limit_fraction=0.1` of the way from each pole toward the design.
They intersect physical bounds. There is no additional width-based move cap.

Each equality becomes two affine inequalities.
One nonnegative artificial variable relaxes each approximation row:

```text
minimize    f0_approx(x) + sum(c*y+d*y^2/2)
subject to  fi_approx(x)-y_i <= 0
            alpha <= x <= beta
            y >= 0
```

Defaults are `c=1000` and `d=1`.
Large enough `c` gives an exact penalty with `y=0` at a solution.
Smaller costs can trade physical violation for objective improvement.
Final physical feasibility reports that tradeoff.
Hard-constraint augmented Lagrangian subproblems are not equivalent to this model.

The native primal-dual interior-point solver follows barrier parameters `1,0.1,...`.
It reaches the first parameter at most `subproblem_tolerance=1e-7`.
Each level allows `subproblem_max_iterations=200` Newton steps.
The reduced Newton system has one row per free coordinate and soft inequality.
A fraction-to-boundary step keeps positive variables positive and designs strictly inside move bounds.
Up to 50 halvings seek a smaller Euclidean residual norm.
Success requires the largest final perturbed Karush-Kuhn-Tucker residual to be at most `0.9*epsilon`.
Intermediate levels guide the path; they do not determine final success.

MMA evaluates a successful subproblem design directly. It has no physical merit backtracking.
Explicit subproblem failure returns `NumericalError` at the last accepted physical point.
Failed subproblem evidence remains available.
The outer default is 1000 iterations, with objective-change stopping and final feasible-direction verification.
The default stopping rule is the objective-change rule of `common`, with both tolerances, and requires feasibility.
A custom convergence callback returning true stops MMA even when the endpoint is infeasible.
That completed physical check produces `Infeasible` in both status fields, without success.
SLP keeps its feasibility prerequisite for custom stops.
Rounded move bounds that collide with a pole or each other produce `NoRepresentableProgress`.
They do not raise an invalid-input error for an otherwise valid problem.

Fixed coordinates never enter reciprocal arithmetic or the subproblem.
Their diagnostic poles are NaN, meaning unavailable.
An all-fixed design creates one record without derivatives or a subproblem.
It returns `Converged`, `Infeasible`, or `NoFeasibleStep` according to feasibility and the criterion.
Stop callbacks retain priority.

`mma_subproblem` accepts finite positive-width coefficient models.
It returns design, artificial variables, complete objective, tri-state success, message, and final numerical evidence.
That evidence includes Newton iterations, residual norm, barrier parameter, and multipliers.
A custom native solver receives an owned `MmaSubproblemContext` with a feasible `[x,y]` start and bounds.
The context provides objective and constraint methods for finite probes strictly between reciprocal poles.
These probes may cross move bounds or the artificial-variable lower bounds.
The solver returns all variables and `Some(true)`, `Some(false)`, or `None` success evidence.
The Python callback receives `(objective,start,bounds,constraint)` and returns `(variables,success)`.
The returned candidate is checked separately for dimension, finite values, and all solution bounds.
Invalid returned candidates raise errors.
Unavailable success never becomes a verified subproblem certificate.
