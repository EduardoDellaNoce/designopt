# Changelog

## Unreleased

- Result signal, superseding the earlier `Stalled` entry of this release: the Pareto archive stall is the convergence test of Pareto
  search. `PopulationStop::ArchiveStall` and `FeasiblePopulationStop::ArchiveStall` report `OptimizationStatus::Converged`,
  `is_convergence` is true, and `success` is true for a nonempty feasible archive, as before. A stall before a hypervolume target also
  reports `Converged`. The stall checks only that the archive stopped changing; it proves neither a complete front nor Pareto stationarity.
  A constrained archive that stalls and loses every row in the final check still reports `Infeasible`.
  The differential-evolution inner solver of the constrained methods now takes its public status from `PopulationStop::status`.
- Add `hypervolume::pareto_hypervolume`: the hypervolume of minimized objective rows up to a reference point, without sampling.
  Two objectives use a staircase sum, and more objectives use hypervolume by slicing objectives (HSO).
  An exact power-of-two scale per objective keeps thin boxes from underflowing. An overflowed value is `None` (unavailable), and so is
  a value whose scaled distances or slice products fall below the normal range, where measure can be lost.
- Add `ParetoSearchOptions::hypervolume_target` (default `None`, no change). A reached target stops the search with `ObjectiveThreshold` and success.
  It is checked after every archive update, including the initial archive. Records hold `hypervolume`; results hold `final_hypervolume` and `hypervolume_target`.
  `pareto_search_with_domain` recomputes the hypervolume on the checked archive. When removed rows lower it below the target,
  `success` is false and `public_status` is `FinalObjectiveThresholdFailed`.
- Add the benchmark entry `MicroActuator3D-Log10Voltage` and its model `electrostatic_parallel_plate_micro_actuator_log10_voltage_model`.
  Output two is `log10` of the pull-in voltage in volts, with the upper limit `2 = log10(100)`. The domain, the A-space mask, and the displacement limit are those of `MicroActuator3D`.
  The logarithm is strictly increasing, so the good designs are the same in exact arithmetic. It gives a regression surrogate a well-scaled output. Existing entries do not change.
- Give `solve_linear_program` the tableau of DesignOptPy `simplex`.
  It scales each coordinate by its finite positive bound width, shifts it by its lower bound, and splits only a coordinate with lower bound negative infinity.
  A finite lower bound needs no row, and each row scale excludes the right-hand side.
  The material reduced-cost test, ratio ties, cleanup, and budget order follow the same rules. Pivots use plain Gauss-Jordan elimination.
  Dantzig and Bland now follow the Python path on a 100-row, 50-variable test problem: Dantzig takes 89 pivots to the optimum, where the old tableau stopped at the limit of 100 with a worse objective.
  Behavior changes: the simplex origin and `initial_point` are the lower bound; `ProgramIteration::basis` uses the new column order;
  a scaled coefficient outside the floating-point range returns `Err`; a material violation on a narrow box can now report `Infeasible`.
  Rounding-level coefficients are eligible pivots, as in DesignOptPy. They can produce `NumericalError` on a problem that the old cancellation guard resolved.
  The active-set QP keeps its own model, but its feasibility repair uses this solver, so a repaired start can change.
- Require a finite weak-duality lower bound before `solve_linear_program` returns `Optimal`, with the row-implied limits and the gap test of DesignOptPy.
  Without this bound the result is `NumericalError`. `evidence.dual_lower_bound` and `evidence.duality_gap` now hold this bound.
  The dual is now a least-squares solve on all model rows, as in DesignOptPy. It costs more than the earlier LU factorization, and it does not change the pivots.
- Verify an infeasibility certificate against the caller coefficients and right-hand sides, with a cancellation error bound. An uncertain certificate returns `NumericalError`, also through QP feasibility repair.
  `InfeasibilityCertificate::contradiction` now uses caller units.
- Prove `Infeasible` only with an exact coefficient sign on each coordinate without a bound in the descending direction, so a small remainder cannot hide a distant feasible point. An unsafe product rejects the proof.
  Finite-endpoint terms now include the coefficient-evaluation error. `InfeasibilityCertificate::contradiction` is now `min(g' x) - R`.
  Tradeoff: a truly infeasible problem with general real rows and a free coordinate in the Phase-I basis can return `NumericalError`.
- Remove bound multipliers from `InfeasibilityCertificate`. `inequality_multipliers` now holds only caller inequality rows, because the proof already minimizes the combined row over the box.
  The field `stationarity_residual` is removed from the certificate: an exact-sign proof requires it to be zero. It was zero on each returned certificate.
- `solve_linear_program` reports `Unbounded` when the origin is feasible within rounding and the direction is an improving recession direction on the caller model.
  The origin and the objective slope use a cancellation error bound. The row slopes use exact signs, because a rounding-level slope grows without limit along a ray.
  The earlier exact origin rule refused true rays, such as one with `3*x1 = 1` in a row. A failed check or a Phase-I ray returns `NumericalError`. `solve_quadratic_program` keeps its exact origin rule.
  Tradeoff: a truly unbounded problem with a binding row of general real coefficients can return `NumericalError`. On two random problem sets of 2700 problems each, 41% to 44% of true `Unbounded` results became refusals, including every result of the family with general real equality rows.
  Limit: the origin check stays relative, so rows that are inconsistent only at a rounding level, such as `3*x1 = 1`, `3*x1 = 1 + 2^-51`, can still return `Unbounded`.
- Remove the absolute artificial-value limit from artificial-basis cleanup. The final relative checks on the caller model qualify the point.
- Accumulate the lower-bound shift of each row with one compensated sum, so `lower = upper = [1e16, -1e16, 1]` with `x1+x2+x3=1` is no longer `Infeasible`.
- Record the ratio of the selected row as the simplex history `step_size`, not the minimum ratio of the tied rows.

- Add `PopulationStop::status` and `FeasiblePopulationStop::status`: the public `OptimizationStatus` with the names of DesignOptPy. `as_str` keeps the detail.
- Change the active-set QP multipliers to `W' lambda = -(g + H p)`, and apply the final small correction `x + p` at acceptance.
  A failed final certificate now returns `NumericalError` instead of a further step. The rounding floor and Householder QR stay.
- Make a raw nonfinite objective or residual an error by default in SLP, SQP, MMA, penalty, barrier, augmented Lagrangian,
  feasible start, pattern search, Nelder-Mead, and population residuals. Add `NonfiniteModelPolicy` and
  `NonlinearConstraints::with_rejection` for explicit rejection. Change the genetic default to `InvalidObjectivePolicy::Error`.
- Replace `PenaltyMode::LogBarrier` and `InverseBarrier` with `PenaltyMode::Barrier` and `barrier_function`.
  `PenaltyFunction::inverse_barrier` provides the inverse barrier. `supports_control` uses the method name `barrier`.
- Apply the barrier start gate only to a gradient inner solver. Differential evolution can reach the interior from outside it.
- Remove `PopulationViolationMeasure` and the fields `violation_measure`, `violation_scale`, and `scaled_violation`.
  The largest tolerance-adjusted excess ranks infeasible designs.
- Add `BruteForceOptions::initial_designs`, and move it from `DirectSamplingOptions`. Supplied rows run first inside the same budget.
- Add `ConstrainedOptions::jacobian_step` and `SequentialOptions::hessian_step`. Defaults stay.
  `gradient_step` now controls only objective differences.
- Use the default constraint tolerance as the stationarity base with no residual rows, so the relative threshold is `1e-3`.
- Test CMA-ES convergence before the numerical range.
- Take the best sample of a golden-section bracket beside a rejected or clipped sample. A placeholder has no curvature.
- Read the last SQP line-search trial directly, so `line_search_options.retain_history` cannot change a status.
- Use the golden ratio expression `2-(1+sqrt(5))/2`. This changes results only at rounding level.

- Fix active-set QP false stalls. The working-set stationarity test now allows a rounding floor of `8*n*eps` times the
  largest coordinate scale, and multipliers use Householder QR instead of the `nalgebra` singular-value decomposition.
  Before, a coordinate with a tiny scale stopped the solver with `no_representable_progress` or `max_iterations`,
  and nearly dependent rows could produce a wrong multiplier sign. Tolerances, limits, and the final KKT certificate do not change.

- Add benchmark study `regime`, `output_names`, and `output_units` metadata without changing formulas or search limits.
  State the all-good regime explicitly for `Levy-2` and entries with unbounded response limits.
  Name the micro-actuator displacement and voltage columns with their physical units.
  Validate output metadata widths and keep catalogue records native; no new binding exports are added.

- Report failed elastic SLP subproblems as `NumericalError` while retaining the complete inner result.
  Preserve the last accepted observation and keep inner work limits separate from the outer evaluation budget.
- Include bound-width coordinate scales in simplex final primal-feasibility allowances.
  Reject material narrow-interval violations and accept residuals within a wide-coordinate allowance.
  Preserve pivot decisions, exact recession checks, conservative nonfinite checks, and QP qualification.
  This cross-language tolerance agreement permits larger absolute residuals on wider domains.
  It does not bound native tableau rounding.
  Apply the same allowance to actual linear callback residuals. Narrow-domain residuals that previously passed can now reject an optimum.
  Exclude unrelated zero-coefficient coordinates from row normalization to prevent extreme scales from hiding a violation.

- Add `EvaluationCounts::named_counts` for a shared allocation-free projection of actual and unavailable counters.
- Own constrained callback applicability in `ConstrainedCallbacks::supports_control`.
  Keep host error messages, callback admission, and numerical behavior unchanged.

- Record supplied analytic gradient and Hessian providers as available before initial objective admission.
  Count attempts before invocation, including errors and budget interruption. Keep completed derivatives and physical work counts separate.

### Shared domains, counts, and qualification

- Add PointBounds with outward infinite endpoints for applicable methods.
  Keep finite-box requirements explicit for sampling and simplex geometry.
- Admit each real endpoint's objective before its combined constraints; reserve complete stencil batches separately per channel.
  Retain invoked objective work after late residual denial, actual callback batches, and optional analytic attempts.
- Preserve observation identity through final qualification.
  Completed physical infeasibility changes nominal Converged/Optimal to Infeasible in both status and solver_status.
  Budget denial preserves nominal solver_status, reports unavailable required evidence, and prevents success.

### Local and constrained methods

- Default first-derivative steps to cube-root epsilon, second-derivative steps to 1e-4, and typical scales to one.
  Add scalar/vector controls, known-center reuse, and combined gradient/Hessian probes.
- Use blocked-component relative stationarity, Powell-damped Hessian updates, absolute initial line steps,
  strict observed golden selection, and explicit custom-search rejection.
- Add optional residual-solver bounds while retaining direct singular-value-decomposition solves.
- Replace fixed constrained descriptions with feasible-direction stationarity, elastic SLP ratio acceptance,
  shifted-curvature SQP, and the artificial-variable MMA subproblem.
  Retain rejected searches, curvature changes, and failed subproblem evidence. Remove obsolete schemas without aliases.
- Accept genuine bound-only native SQP models through `NonlinearConstraints::bound_only`.
  Keep the same bound quadratic program and final stationarity verification without adding a residual row.
  Preserve the nonempty admission rules of the other constrained methods.
- Honor true custom MMA stops at infeasible completed endpoints. Keep default stopping feasibility requirements.
- Separate pole-interior MMA callback probes from bounded returned selections, including artificial-variable bounds.
- Return NoRepresentableProgress for rounded move/pole collisions before constructing a subproblem.
- Keep recovery's required final residual reservation while allowing restarts after inner merit limits.
  Stop further restarts after a recovery-satisfying observed probe, including after a custom inner own-limit error.
- Return NumericalError for unavailable internal physical derivatives without hiding callback exceptions.
- Use unlimited final residual rechecks only for feasibility qualification; retain accepted objective and final_constraints witnesses.
  Require accepted-witness and fresh feasibility together. Either infeasible verdict prevents success.
  This conservative stateful-callback rule explicitly extends the target's fresh-only feasibility field.

### Programs and populations

- Default simplex to Dantzig pivots and QP feasibility preparation to 100 iterations.
  Retain scaled preparation programs, unavailable Phase-I feasibility, and callback endpoint qualification.
- Check complete original-model KKT evidence before a rounded QP trial reports `NoRepresentableProgress`.
  Return `Optimal` only when no recession ray is proposed and the configured certificate checks pass.
  Require the full tangent step to round back to the accepted point and no material multiplier to require release.
  A shortened blocking step alone cannot qualify the endpoint as optimal.
  Keep tolerance values, coordinate-scale stopping checks, and completed-step counts unchanged.
- Return unresolved coefficient outputs as finite constants with explicit evidence and Python warnings.
  Validate nominal probes before callbacks and use four independent validation designs by default.
- Adopt target differential-evolution donor/crossover reuse, particle-swarm width-scaled velocity defaults,
  singleton genetic decisions, finite-only fitness, and total-row generation accounting.
- Retain forced crossover coordinates, reused observation flags, planned initial rows, and denied Pareto verification evidence.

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
