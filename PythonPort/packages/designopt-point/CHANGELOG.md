# Changelog

## Unreleased

- Fix: `PlotOptions.save_options` and `AnimationOptions.frame_save_options` pass nested mappings to `Figure.savefig`
  as plain dictionaries. Before, the read-only snapshot of a nested option such as `pil_kwargs` made the PNG writer
  raise `AttributeError` on `pil_kwargs.copy()`. The stored option snapshots do not change.

- Behavior change: `optimize_quantities_of_interest` and `optimize_quantities_of_interest_pareto` default to
  `constraint_tolerance=None`. The noisy final observation then uses the tolerance of the solver's own feasibility
  verdict: the `constraint_tolerance` that a Bayesian result records, else the constraint-source tolerance `1e-6`.
  Before, the fixed `1e-6` could reject a residual that a Bayesian `constraint_tolerance` override accepted. Other
  solvers keep `1e-6`. An explicit value applies to the final observation only. (archived decision PBO-2)

- Fix: option records store a NumPy integer in an `int` or `int | None` field as the equal built-in `int`
  (`_normalize_real_fields`, `FeasibleStartOptions`, `LPBackendOptions`, `EvaluationBudget`, and the SciPy adapter
  options). Before, `max_iterations=np.int8(127)` overflowed in `max_iterations + 1`, so differential evolution ran no
  generation and backtracking made no trial. (audit relevance review PY-2)

- Behavior change: point plot exports (`PlotOptions.save_path`, `plot_bayesian` `save_folder`, and
  `AnimationOptions.individual_frames_path`) render into a temporary sibling file and then replace the destination
  through `designopt.core.io.outputs.staged_output_files`. An existing file is still replaced, and the help now
  states it. A failed export keeps the previous bytes; individual animation
  frames are replaced as one set. (audit relevance review PY-3)

- Behavior change and new record: a failed elastic LP stops `sequential_linear_programming` with `NUMERICAL_ERROR`
  and the message `SLP subproblem failed at iteration k: <LP status>: <LP message>`.
  Before, the LP status passed through, so an LP pivot limit reported `MAX_ITERATIONS` with `budget_exhausted=True`.
  The new `SlpResult.subproblem_failure` keeps the failed LP result, as
  `SqpResult.subproblem_failure` does. (audit relevance review CONS-3)

- Behavior change: the final primal check of `simplex` scales every row allowance by the coordinate scales:
  `tolerance * (abs(b) + abs(A) @ (abs(x) + s))`, with the bound width `s`. Bound allowances do not change. A finite
  upper bound, which the solver also checks as a row, now gets the same allowance in both checks. For example,
  `x = 5e-7` with `x <= 0` on `[0, 1]` and tolerance
  `1e-6` now passes. (audit relevance review CONS-2)

- Behavior change and new option: `method_of_moving_asymptotes` uses the approximation coefficients of Svanberg
  (2007), `p = (U - x)**2 * (1.001 * max(df, 0) + 0.001 * max(-df, 0) + raa0 / w)` and
  `q = (x - L)**2 * (0.001 * max(df, 0) + 1.001 * max(-df, 0) + raa0 / w)`, instead of the 1987 form with `p` or `q`
  zero. New field `MmaOptions.raa0` (finite, nonnegative, default `1e-2`). The value and gradient still
  match; the common part adds curvature, so each approximation is strictly convex and a step can stop inside its move
  bounds. MMA iterates and results change slightly everywhere. Asymptote updates, artificial variables, and the
  interior-point subproblem solver do not change. An interior optimum converges only for about
  `raa0 > asymptote_distance_bounds[0] * H * w**2 / 8` (curvature `H`); otherwise the iterate oscillates and the run
  ends in `STALLED` or `MAX_ITERATIONS`. The default `1e-2` departs from Svanberg's `1e-5` and covers normally scaled
  problems (`H * w**2` up to about 8), for example `(x - 0.3)**2` on `[0, 1]`, which does not converge with `1e-5`.
  Tradeoff: steps are slightly more conservative. (R3-01)

- Behavior change: under a finite `evaluation_budget`, the callback accounting boundary also records an objective
  batch with a non-finite value (NaN or an infinity) as feasibility evidence, when its constraint rows were observed.
  The finiteness filter now applies only to incumbent selection: only a feasible row with a finite raw scalar
  objective can become the incumbent. Before, one non-finite value removed the whole batch from the evidence, so a
  noisy or stateful constraint that violated the returned design in that batch was ignored, and the earlier feasible
  observation certified the design. Effect on budgeted row counts: such a batch can add or remove the final check, one
  constraint query at the returned design. It certifies a design that it alone observed, so no query runs; or it
  conflicts with another observation, so the query runs or ends in `MAX_EVALUATIONS` with `feasible=None`. A completed
  query costs one constraint row per nonlinear callback: one for a `combined` callback, two for separate `inequality`
  and `equality` callbacks. The budget can deny the equality callback after the inequality callback has spent its row.
  Objective rows and runs without a budget do not change. (R3-03)
- Interface change (breaking, no alias): `AugmentedLagrangianOptions.feasibility_tolerance` is renamed
  `constraint_tolerance` (default `1e-6`), the name of the constraint tolerance of the other point methods.
  It still sets only the feasibility check of the KKT test; the final `feasible` verdict
  keeps the tolerance of each constraint source. Results do not change. (point-constrained:PC-19)
- Behavior change and new field: `augmented_lagrangian` measures stationarity with the projected gradient of the
  updated Lagrangian (blocked components zero, `_projected_gradient`) in the infinity norm, and the check passes when
  it is at most `stationarity_tolerance * max(1, ||pg_0||_inf)`, with the projected objective gradient `pg_0` at the
  initial design. The new `AugmentedLagrangianIteration.stationarity_threshold` keeps this limit.
  Before, it compared `max|x - clip(x - g)|` with the absolute `stationarity_tolerance`.
  Reason: the mapping mixes design and gradient units and certified a nonstationary design in a box narrower than the
  tolerance; this is the stationarity test and scale of the line-search methods and of the default inner
  solver. Tradeoffs: the run evaluates one objective
  gradient at the initial design (objective rows only; `counts.gradient` includes it), and an initial projected
  gradient norm above one loosens the threshold in proportion (for example `4e-5` instead of `1e-5` for an initial
  gradient norm of 4), so such runs can stop earlier at a less stationary design. A denied scale gradient returns the
  initial design with its objective and residuals and `MAX_EVALUATIONS`. (R2-078, point-gradient:PG01,
  point-constrained:PC-19)
- Behavior change: the stationarity gradient of `augmented_lagrangian` receives the zero-penalty Lagrangian value of
  the returned design, `candidate_value + equality @ mu + inequality @ lambda` with the updated multipliers, as
  `value_at_point`. Each outer iteration evaluates one objective row and one row per nonlinear constraint callback
  fewer. Values do not change for deterministic callbacks. Reason: the value at the design is already known.
  (R2-016, point-constrained:PC-19, point-gradient:PG14)
- Behavior change and new method: `ConstraintValues.violation` returns the largest excess per row, the standard
  reported violation; the new `total_violation` returns the former sum, which pattern and Pareto search keep using.
  The constraint plot shows the largest violation. Feasibility verdicts do not change. (evaluation-mapping:EM-06)
- Fix (behavior change): `optimize_performance_score` reports a failed final qualification when a raw physical deficit
  of the selected observation is positive; before, deficits within the solver tolerance passed as feasible. The status
  is `FINAL_FEASIBILITY_FAILED` (R2-010, below). (evaluation-mapping:EM-07)
- Behavior change: a mapped workflow reports `objective = inf` for a selected design that the model rejected, and
  gives the solver the inequality placeholder 0 instead of 1 for rejected rows. Tradeoff: solver paths
  through rejected rows can change; rejected rows stay infeasible. (evaluation-mapping:EM-08)
- Behavior change: a mapped inequality may return `-inf` only in a row whose raw response contains `-inf`; otherwise
  `ValueError`. Before, `log(0)` became a satisfied residual. (evaluation-mapping:EM-09)
- Behavior change: `EvaluationOptions` rejects negative merit weights; they rewarded larger
  violations. (evaluation-mapping:EM-11)
- Behavior change: `ObjectiveEvaluator` calls the penalty and barrier policies only when `penalty_constant > 0` or
  records are requested, and penalties may saturate to `+inf`. Before, a large residual raised even when the penalty
  was unused. The README states this rule. (evaluation-mapping:EM-12)
- Behavior change and new options: the mapped-workflow response cache reuses a response only for the exact latest
  matrix. New `noisy_repeat_evaluations=False` takes one fresh final observation,
  kept in `MappedOptimizationResult.final_evaluation`, and `constraint_tolerance=1e-6` sets its check. Tradeoff:
  deterministic runs can need extra model rows. (workflow-policies:WF-01)
- Behavior change: feasible-start recovery keeps the linear constraints as hard constraints and minimizes only the
  nonlinear violation, the standard phase-one problem (`nonlinear_constraint_violation`). Recovery
  stays opt-in. (point-global:PG-14)
- New features: mapped workflows accept an empty start when no variable is fixed, and the new
  `optimize_quantities_of_interest_pareto` returns `MappedParetoResult` for two or more mapped objectives. A rejected
  archive design gives `REJECTED_DESIGN` (R2-010, below) and `success=False`. (point-global:PG-22)
- New statuses: `OptimizationStatus.REJECTED_DESIGN` (`"rejected_design"`) and
  `OptimizationStatus.FINAL_FEASIBILITY_FAILED` (`"final_feasibility_failed"`).
  Neither is a success. (R2-010, workflow-policies:WF-02, evaluation-mapping:EM-07)
- Behavior change: the mapped workflows report `REJECTED_DESIGN` for a raw `+inf` rejection (both modes and the mapped
  Pareto archive), `FINAL_FEASIBILITY_FAILED` for a positive raw physical deficit and for a noisy mapped residual
  above `constraint_tolerance`, and `FINAL_OBJECTIVE_THRESHOLD_FAILED` for a failed noisy threshold recheck. A
  Bayesian fresh final observation that violates the constraints (`reevaluate_final_candidate=True`) reports
  `FINAL_FEASIBILITY_FAILED`. Before, all feasibility failures reported `INFEASIBLE`, and a failed threshold recheck
  kept `OBJECTIVE_THRESHOLD` with `success=False`. `success`, `feasible`, and the returned design do not change,
  except the mapped Pareto `feasible` (R2-012, below).
  Reason: truthful signals; `INFEASIBLE` is also a solver-run verdict (LP and QP certificates, SLP and SQP at an
  infeasible stationary design), and the three names state whether a model rejection, a requirement violation, or a
  threshold recheck failed. (R2-010, workflow-policies:WF-02, evaluation-mapping:EM-07)
- Behavior change: after a failed mapped final qualification, `solver_status` keeps the termination of the solver run
  (for example `CONVERGED` or `MAX_ITERATIONS`), also in the mapped Pareto archive. Before, it became `INFEASIBLE`
  when it equaled `status`. Reason: the qualification describes the returned design, not the solver run, so no
  evidence of the run is lost. The accounting boundary's own final feasibility verdict
  still sets `solver_status`. (R2-011, workflow-policies:WF-02, point-gradient:PG13)
- Behavior change: a deterministic non-Bayesian mapped run now returns the mapping record that qualified the returned
  design in `MappedOptimizationResult.final_evaluation` (the reused response, or the one more observation of the
  returned design). No model rows are added. A deterministic Bayesian result keeps `None`:
  `selected_observation_index` identifies its qualifying observation, and `response_retention="all"` keeps the
  mapping record of that batch. Before, `final_evaluation` was `None` in deterministic mode. Reason: one contract for
  both workflows. (R2-013, evaluation-mapping:EM-07)
- Behavior change: a mapped Bayesian result whose selected observation is rejected reports
  `optimization.objective_value=inf` together with `REJECTED_DESIGN`, `feasible=False`, and `success=False`, in one
  construction, in deterministic and noisy mode. `solver_status`, `selected_observation_index`, the point, and the raw
  `evaluated_objectives` (with the finite placeholder) do not change. `BayesianOptimizationResult` now accepts the
  objective `inf` for status `REJECTED_DESIGN` instead of exact equality with the observation objective. Before, the
  qualified copy kept the placeholder 1. Reason: the placeholder is adapter data, not an objective value of the
  design. (R2-014, evaluation-mapping:EM-08, Sol T1-03)
- New options and behavior change: `optimize_quantities_of_interest_pareto` accepts
  `noisy_repeat_evaluations: bool = False` and `constraint_tolerance: float = 1e-6`, with the validation of the scalar
  workflow. Noisy mode evaluates every solver request again, observes every archive design once more after the search,
  returns the objective rows of that fresh observation (rejected rows `inf`), and checks each row for a raw rejection,
  a mapped inequality above the tolerance, or an absolute mapped equality above the tolerance. The new
  `MappedParetoResult.final_feasible` holds one verdict per archive row (`~rejected` in deterministic mode). When any
  row fails, in either mode, `optimization.feasible` is False together with `success=False` and the status
  `REJECTED_DESIGN` or `FINAL_FEASIBILITY_FAILED` (R2-010): `MultiobjectiveOptimizationResult.feasible` returns False
  for these two statuses, also when the archive check of the solver was unavailable. Before, `feasible` stayed True
  for a nonempty archive, so a result could report a failed qualification together with `feasible=True`. Reason: a
  noisy mapping otherwise reused responses silently and qualified the archive with a reused observation, and a failed
  qualification must not report a feasible archive, and the scalar mapped workflow sets `feasible` False for
  the same statuses. Default change: a deterministic run with a rejected archive row now
  reports `feasible=False`; the search and the returned archive do not change. (R2-012, evaluation-mapping:EM-07,
  workflow-policies:WF-03)
- Behavior change: `steepest_descent`, `conjugate_gradient`, `quasi_newton`, and `modified_newton` test first-order
  stationarity after every gradient evaluation: the projected-gradient infinity norm must be at most
  `gradient_tolerance * max(1, ||pg_0||_inf)`. Before, an absolute mapping that mixes design and
  gradient units could certify a narrow-box design with gradient 1. A coordinate within `4 * eps` of a bound after a
  step is placed on it. Tradeoff: the relative threshold is less strict for badly scaled large objectives.
  (point-gradient:PG01)
- Behavior change and interface change (breaking, no alias): `golden_section_search` evaluates its returned step and
  accepts it only for a strict decrease; `converged` means "accepted". The line-search methods keep the design after a
  rejected search and stop with `NO_FEASIBLE_STEP`. Before, a solver could commit an uphill point.
  `GoldenSectionOptions.evaluate_final_step` is removed, and the line-search plots mark the design-update step. Cost:
  one final evaluation per search. (point-gradient:PG02)
- Behavior change: `GoldenSectionOptions` and `BacktrackingOptions` gain `initial_step=1.0`, the natural
  Newton step; before, 1% of the limit or the full limit.
  `sectioning_relative_tolerance` must lie in `(0, 1]`. Tradeoff: golden search on wide boxes brackets nearer the
  start and can select another local minimum on multimodal lines. (point-gradient:PG03)
- Behavior change: the guarded interpolation of `golden_section_search` tests the 1-norm condition number,
  and an overflowed vertex returns the best sample instead of the middle one. Ordinary brackets do not
  change. (point-gradient:PG04)
- Behavior change (default) and new option: finite-difference gradient and Jacobian steps default to `cbrt(eps)` and
  Hessian steps to `1e-4` (before `sqrt(eps)` and `cbrt(eps)`); before, the gradient of `1e10 + x**2` came out 0. New
  `LocalOptions.typical_x=1.0`, and step options accept one value per variable. Trajectories change; probe counts do
  not. (point-gradient:PG05)
- Behavior change: bounded stencils apply the nominal weights and raise `ValueError` when rounding distorts a probe
  offset beyond the stencil representation limit. The `h**2` gate is removed, so narrow boxes such as
  `[0, 1e-160]` work. (point-gradient:PG06)
- Breaking change: `modified_newton` requires a `hessian_function` value symmetric within `1e-8 * max|H|` and uses its
  symmetric part; before, Cholesky read only the lower triangle of any matrix.
  (point-gradient:PG07)
- Behavior change and interface change (breaking): `conjugate_gradient` uses projected gradients and restarts when the
  blocked set changes. The coefficient function is also called on the first step, with a zero previous gradient;
  `conjugacy_coefficient` holds its raw value and the new `effective_coefficient` the used value. Interior runs do not
  change. (point-gradient:PG08)
- Behavior change: `fletcher_reeves_coefficient` returns `(||g_k|| / ||g_(k-1)||)**2` with overflow-safe norms;
  before, an `eps` cutoff made it zero near gradient norms of `1.5e-8`. (point-gradient:PG09)
- Behavior change and interface change (breaking, no alias): `modified_newton` repairs indefinite curvature with the
  smallest tried multiple of the identity (Nocedal and Wright, Algorithm 3.3); before, it fell back to
  the negative gradient. `ModifiedNewtonOptions` is removed (use `LocalOptions`), and `used_gradient_fallback` becomes
  `hessian_shift`. Cost: one Cholesky factorization per shift. (point-gradient:PG10)
- Behavior change: at active bounds, `modified_newton` and `quasi_newton` take the projected-Newton step on the free
  coordinates. Before, removing outward components afterwards moved free coordinates wrongly. `quasi_newton` no longer
  resets to the identity, and `reset_to_identity` is removed. Interior runs do not change. (point-gradient:PG11)
- Fix: `bfgs_inverse_update` symmetrizes as `0.5 * H + 0.5 * H.T` and tests finiteness afterwards, so an overflowing
  update is skipped instead of returning an infinite matrix. A negative or nonfinite `curvature_tolerance` raises
  `ValueError`. (point-gradient:PG12)
- Interface change (breaking, no alias) and behavior change: `EvaluationBudget` has one field, `total`, for objective
  and constraint rows together; replace `objective=a, constraints=b` with
  `total=a + b`. A denied batch stops the gradient solvers with `MAX_EVALUATIONS` and the last accepted design instead
  of raising. A denied final check gives `feasible=None`, and `solver_status` keeps the loop status. The constrained
  methods (SLP, SQP, MMA, `penalty_barrier`, `augmented_lagrangian`) and `pareto_search` follow the same contract;
  before, they raised `EvaluationBudgetExceededError` and lost the completed run (Sol findings C1-01 and C1-02). A
  denied initial evaluation returns the start with a NaN objective and `final_constraints=None`
  (`ConstrainedOptimizationResult.final_constraints` is now `ConstraintValues | None`). When the budget admits the
  initial objective row and denies the initial constraint batch, SQP, SLP, and MMA return the start with the observed
  objective as `objective_value` and `initial_objective_value`, `feasible=None`, and `MAX_EVALUATIONS`, because that
  row was observed and charged (S1-07); `penalty_barrier`
  and `augmented_lagrangian` keep the NaN objective for a denial in either batch (R2-049,
  point-constrained:PC-09). A later denial keeps the last
  accepted design, residuals, history, and counts. A denied final stationarity check gives `MAX_EVALUATIONS` instead
  of `CONVERGED`, because the claim was not verified. When an inner solver of `penalty_barrier` or
  `augmented_lagrangian` catches a denial and returns, the outer method stops at its last accepted design instead of
  judging the inner design; an inner budget stop is never convergence evidence. `MultiobjectiveOptimizationResult`
  gains `solver_status` and `qualification_available`, and `final_population_constraints` can be `None`: a denied
  initial population or final archive check gives `feasible=None`, and after a denied archive check `solver_status`
  keeps the loop status. The derivative counters of these methods count only completed derivatives, and
  `augmented_lagrangian` `counts.subproblems` counts every returned inner solve. Reason: a budget stop is a normal
  termination with truthful evidence. (point-gradient:PG13)
- Behavior change and new function: the line-search methods reuse the trial value at the accepted design, and each
  distinct finite-difference probe design is evaluated once. `finite_difference_hessian` gains `value_at_point`;
  `finite_difference_gradient_and_hessian` takes the gradient from one Hessian stencil. Cost: fewer objective rows;
  deterministic values do not change. (point-gradient:PG14)
- Behavior change: the four line-search methods accept outward infinite bounds, and the line searches accept
  `maximum_step=inf`. `limited_memory_bfgs` and `trust_region` also accept them (point-gradient:PG17). SLP, SQP, and
  the augmented Lagrangian method accept them too, and `penalty_barrier` leaves them to its base optimizer (R2-045,
  below). `method_of_moving_asymptotes` keeps the finite-box requirement. (point-gradient:PG15)
- Interface change (breaking, no alias): `backtracking_search` takes `directional_derivative` instead of `gradient`
  and gains `bounds`; `golden_section_search` gains `bounds`. With bounds, trials are clipped to the box and
  derivative probes stay inside it. (point-gradient:PG16)
- Behavior change: `LineSearchResult.last_rejected_trial` also returns the single `"zero_length"` start record of a
  rejected zero-length golden-section search, so a solver reports the no-descent text
  instead of the positive-rejection text. Before, it returned None. Reason: on a zero-length line the start is the
  only admissible point, so the search selected the start itself. (R2-042, point-gradient:PG02)
- Behavior change: `_is_descent_direction` uses the plain dot product `direction @ gradient < 0`.
  Before, it divided both vectors by their largest components first. Tradeoff: when the
  products underflow below the float64 range, quasi-Newton and modified Newton now replace a descent direction by the
  projected negative gradient and record `descent_fallback`; no change within ordinary magnitudes. Reason: policy P1.
  (R2-044)
- Behavior change: `is_negligible_step` compares each coordinate with `10 * spacing(max |reference|)`;
  before, a norm test treated a step of `1e-10` at `x = 1` as zero. SLP and SQP now line-search small steps, so some
  runs take more iterations. (point-gradient:PG20)
- Breaking behavior and interface change (no alias): `sequential_linear_programming` is the steered l1 exact-penalty
  method. Each iteration solves an always-feasible elastic linear program with `simplex`, steers the penalty
  weight at infeasible designs, and accepts a trial by its merit ratio. Before, it kept only feasible trials, so
  `x - 2 = 0` from `x = 0` stopped at the start; now it converges. `SlpOptions`: `move_limit_update` 0.5 (was 0.9),
  `minimum_move_limit` `1e-6` (was 0.05), new `initial_penalty_weight`, `optimality_tolerance`, and `simplex_options`;
  the line-search and retry options are removed. New record `SlpIteration`. Tradeoff: intermediate designs can be
  infeasible, and iterates and counts change. (point-constrained:PC-07)
- Breaking behavior change: `absolute_move_limits` moves each coordinate by `move_limit * (upper - lower)`, a fraction
  of the box width; before, `move_limit` was in physical units. The default relative mode does not
  change. (point-constrained:PC-08)
- Behavior change: `sequential_linear_programming`, `sequential_quadratic_programming`, `penalty_barrier`, and
  `augmented_lagrangian` accept outward infinite bounds. Before, they raised `ValueError("local optimization requires
  finite bounds.")`. SLP needs a finite move box: the default relative move limits are finite for every design, while
  `relative_move_limit=False` (width-scaled absolute limits) with an infinite width raises the move-box
  `ValueError`. SQP scales an infinite-width coordinate by one. `penalty_barrier` leaves the bounds to
  its base optimizer: the default `differential_evolution` still raises its own finite-bounds error, and
  `base_optimizer=quasi_newton` accepts them. The augmented Lagrangian passes them to
  its inner solver; the default `quasi_newton` accepts them. `method_of_moving_asymptotes` keeps the finite-bounds
  requirement, because its asymptotes lie a multiple of the design width from the design. Reason: no step of
  these four methods needs a finite box. Results for finite
  bounds do not change. (R2-045, R2-016, point-constrained:PC-08, PC-19)
- Behavior change: `sequential_quadratic_programming` sets merit weights strictly above the QP multipliers;
  before, a zero multiplier gave the weight `1e-6`. A rejected merit search keeps the design and stops with
  `NO_FEASIBLE_STEP`. A QP step below the subproblem accuracy (rounding, or `10 * tolerance * width`) is a zero step,
  and a zero step that does not converge stops the run. Tradeoff: a true step below the subproblem accuracy is not
  taken. (point-constrained:PC-09)
- Behavior change and new options: `SqpOptions` gains `curvature_policy` (`"diagonal-shift"` default, or `"strict"`)
  and `minimum_subproblem_curvature=1e-8`. The shift changes only the step model, not the BFGS matrix.
  New `SqpResult` and `SqpIteration` records. Tradeoff: zero or weak curvature is lifted to `1e-8`, so a zero Hessian
  gives a regularized, bound-limited step. (point-constrained:PC-10)
- Breaking interface change (no alias): `damped_bfgs_hessian_update` replaces `bfgs_hessian_update`, applies Powell
  damping, and returns a `BfgsUpdateRecord`; `SqpOptions.curvature_tolerance` is removed. Before, weak or negative
  secant curvature skipped the update. The default route (`use_bfgs=False`) does not change. (point-constrained:PC-11)
- New field: `SqpResult.subproblem_failure` keeps the `QuadraticProgrammingResult` of the step subproblem that failed
  and stopped the run, or `None`. (R2-024, point-constrained:PC-03,
  PC-04, PC-09)
- Behavior change: a failed QP step subproblem stops `sequential_quadratic_programming` with `NO_FEASIBLE_STEP` for an
  `INFEASIBLE` QP and with `NUMERICAL_ERROR` for every other QP status, for example `MAX_ITERATIONS` or `UNBOUNDED`.
  The message is `SQP subproblem failed at iteration k: <QP status>: <QP message>`.
  Before, the run passed the QP status through, so a QP iteration limit gave the false budget signal
  `MAX_ITERATIONS` with `budget_exhausted=True`, and an unbounded QP model reported `UNBOUNDED`; the failed QP result
  was discarded. Reason: an SQP result must not report its own budget or an unbounded objective when only the step
  subproblem failed. (R2-024, point-constrained:PC-03, PC-04, PC-09)
- Behavior change (default): `DerivativePolicy` gradient and Jacobian steps default to `cbrt(eps)` and the Hessian
  step to `1e-4` (before `sqrt(eps)` and `cbrt(eps)`), so central differences have lower rounding
  error. Iterates change; probe counts do not. (point-constrained:PC-12)
- Breaking behavior change: `sequential_quadratic_programming` requires a `hessian_function` result symmetric within
  `1e-8 * max|H|` and uses its symmetric part; a larger asymmetry raises `ValueError`.
  (point-constrained:PC-12)
- Breaking behavior and interface change (no alias): the final stationarity check of SLP, SQP, MMA, and
  `penalty_barrier` reports `STALLED` instead of `NO_FEASIBLE_STEP` when descent remains. It uses these rules: an
  l1-direction linear program with `simplex` (`StationarityOptions.simplex_options` replaces
  `linear_program_options`), a tolerance relative to the initial projected gradient, and width-relative bound
  activity. Inactive bounds no longer truncate the direction. Tradeoff: designs near a narrow bound now report
  `STALLED` when descent remains. (point-constrained:PC-13)
- Behavior change: the private `_jacobians` helper of SLP, SQP, MMA, and the final stationarity check takes the
  residuals that the solver holds at the design as a required argument and evaluates no constraint row at the design
  itself. Before, it evaluated the residuals once more before every Jacobian. Each numerical Jacobian now costs only
  its probe rows, and an analytic `jacobian_function` costs no constraint row; each derivative step and each
  stationarity check saves one row per constraint callback. Values do not change for deterministic callbacks.
  Budget-limited runs reach further; tests that pin row counts change. Reason: the round-1 reuse rule PG14 and the
  base-value reuse rule: a value that the solver already holds at the design is not evaluated again. Tradeoff: a
  stateful or noisy constraint callback is not queried again at the design. (R2-048, point-gradient:PG14,
  point-constrained:PC-12)
- Breaking behavior and interface change (no alias): `method_of_moving_asymptotes` solves Svanberg's subproblem with
  artificial variables by a native primal-dual interior-point method; SciPy SLSQP is no longer used.
  New `MmaOptions` fields `artificial_linear_cost=1000`, `artificial_quadratic_cost=1`, and
  `subproblem_tolerance=1e-7`; the `subproblem_solver` contract and the records change. An inconsistent linearization
  no longer stops the run. Tradeoff: `c = 1000` assumes values of order 1 to 100. (point-constrained:PC-14)
- Behavior change and new option: `MmaOptions.asymptote_distance_bounds=(0.01, 10.0)` clamps the asymptote
  distances. Fixed coordinates leave the subproblem; with every coordinate fixed, one iteration without
  derivatives decides the status. Tradeoff: better conditioning, less curvature adaptation. (point-constrained:PC-15)
- Behavior change: `MmaOptions.asymptote_update` accepts the interval `(0, 1]` and `asymptote_relaxation_exponent`
  accepts finite values `>= 0`. Before, the options
  required `(0, 1)` and `> 0`. The value 1 keeps the asymptote distances fixed (the classical fixed-asymptote
  configuration, no oscillation damping), so a run can cycle until `max_iterations`; the exponent 0 contracts after
  oscillation and never relaxes. Both endpoints define valid MMA variants and give no false signal. The defaults stay
  0.7 and 0.5. (R2-046, point-constrained:PC-14)
- Behavior change and new option: `penalty_barrier` cannot converge after one subproblem, and barrier mode also
  requires the duality gap below `PenaltyOptions.duality_gap_tolerance=1e-6`. The factor updates only before a next
  subproblem. Before, a bound could freeze the design away from an active constraint and report `CONVERGED`. Tradeoff:
  penalty mode needs two outer solves, and barrier runs can need about 20 times more inner solves.
  (point-constrained:PC-16)
- New options: `PenaltyOptions.penalty_function` (default `squared_inequality_penalty`) and `barrier_function`
  (default `logarithmic_barrier`, or `inverse_barrier`). Defaults
  give the same formulas. A NaN or `-inf` merit now raises `ValueError`. (point-constrained:PC-17)
- Behavior change: `penalty_barrier` calls `options.stop_callback` for the completed outer record before it tests an
  inner `NUMERICAL_ERROR`. A `True` result, or an inner `STOPPED`, gives `STOPPED` ("Stopped by outer or inner
  callback."); an inner `NUMERICAL_ERROR` without a stop request still gives `NUMERICAL_ERROR` ("Inner optimizer
  reported a numerical failure."). Before, an inner `STOPPED` or `NUMERICAL_ERROR` ended the run before the outer
  callback was called. Reason: one rule for every method: the request of a completed
  iteration decides its status, as in `augmented_lagrangian`. (R2-016, point-constrained:PC-19)
- Documentation: `OptimizationStatus.STOPPED`, `StopCallback`, `ParetoStopCallback`, and the README state the shared
  stop-callback call point (after the completed record, before the method's own stop tests), the priority of a stop
  request. The SciPy adapters keep `STOPPED` for a backend code without
  another name. (R2-016)
- Behavior change: with `bounds`, a coefficient probe may cross a bound by at most `4 * spacing(|center| + scale)` and
  is clipped; before, about 6 percent of random intervals were rejected. A `center` on a bound of a
  movable coordinate without `scale` raises `ValueError`; before, the coordinate got a false zero coefficient.
  (core-numerics:CNUM-11)
- Behavior change: the coefficient extractors and callback wrappers raise `ValueError` when rounding changes a probe
  offset by more than `max(1e-6 * |factor|, 32 * eps)`. Before, a center of `1e16` with scale 3 returned the slope
  1.3333 without a signal. (core-numerics:CNUM-12)
- Breaking behavior change: when every recovered coefficient is zero below the floating-point resolution of the center
  value, the extractors return the model with a `RuntimeWarning` instead of raising `ValueError`, so the valid
  constant `1e20` is accepted. (core-numerics:CNUM-13)
- Behavior change: quadratic recovery uses the centered diagonal `((f(+e) - c) + (f(-e) - c)) / 2` and raises
  `ValueError` for nonfinite or underflowing coefficients. Before, `f = 1e308` returned `inf` and NaN terms.
  (core-numerics:CNUM-14)
- New function and extra: `extract_program_coefficients_symbolic` recovers exact coefficients with SymPy and proves
  the polynomial degree, which numeric probes cannot. The new extras `designopt-point[symbolic]` and `[all]` install
  `sympy`, and the umbrella `designopt` installs `designopt-point[all]`. The numeric routes do not change.
  (core-numerics:CNUM-15)
- Behavior change: numeric model validation of `extract_program_coefficients` and both callback wrappers uses the
  four validation designs (the probe center and three fixed off-center patterns) with their allowances, and
  checks every constraint column like the objective. Before, `1e10 + x**2` passed
  as an affine constraint. Cost: the wrappers evaluate four validation rows instead of three. (core-numerics:CNUM-16)
- Behavior change: `validation_tolerance` of `optimization_linear_programming` and
  `optimization_quadratic_programming`, and `tolerance` of `extract_program_coefficients`, must be positive and
  finite. The wrappers check it before any callback runs, also when
  `validate_model=False`. Before, zero was accepted, and the wrappers checked the value only inside the validation
  step. Reason: a zero tolerance reads as strict validation but demands bit-exact agreement, so it rejected valid
  affine models such as `-0.1*x - 0.2*x` for the rounding of the recovered coefficients. Tradeoff: none for the
  default `1e-8`; `validation_tolerance=0` and `tolerance=0` now raise `ValueError`. (R2-023, core-numerics:CNUM-16)
- Breaking interface change (no alias): `optimization_linear_programming` solves its model with the dense two-phase
  `simplex` and takes `SimplexOptions` instead of `LPBackendOptions`. Before, the HiGHS absolute tolerance returned
  `x = 0` as `OPTIMAL` for `min -1e-8 * x` on `[0, 1]`. Tradeoff: dense tableaus are slower for large programs; use
  `solve_linear_program` (HiGHS) for those. (point-constrained:PC-01)
- Behavior change: `optimization_linear_programming` and `optimization_quadratic_programming` evaluate the constraint
  callback once at the returned design. A residual passes within
  `tolerance * (1 + |b| + |A| @ |x|)` with the solver tolerance. A violation sets `feasible=False` and
  `success=False` and replaces `OPTIMAL` by `INFEASIBLE` in `status` and `solver_status`, with the message "The
  numeric model candidate violates callback constraints."; other statuses stay. A pass
  keeps the solver `feasible` value. Before, no callback ran at the candidate: for `min -x` on `[0, 1]` with
  `c(x) = 0.1 - (x - 1)**2` and `validate_model=False` the wrapper returned `OPTIMAL` at `x = 0.8`, where `c = 0.06`.
  Reason: four validation designs are evidence, not proof, of the model degree, and `validate_model=False` skips
  them. Tradeoff: one more constraint row per call when a constraint callback exists; tests that pin row counts gain
  one row. This `INFEASIBLE` does not certify that the callback problem is infeasible. (R2-022,
  point-constrained:PC-03, point-constrained:PC-01, core-numerics:CNUM-16)
- Breaking behavior change: `solve_quadratic_program` follows these active-set rules: width scaling, scaled
  initial activity, relative stationarity, multiplier-contribution release, and the certificate residuals. The
  duality-gap sign is corrected; before, a multiplier on an inactive row could cancel remaining descent and pass a
  false optimum. `lagrange_tolerance` must be positive. Iteration counts can change slightly.
  (point-constrained:PC-03)
- Breaking behavior change and new options: `solve_quadratic_program` repairs an infeasible clipped start with simplex
  Phase I instead of HiGHS, with the new `ActiveSetOptions.feasibility_max_iterations=100`. A failed repair returns
  the clipped start with `feasible=False` and a status. New `preparation_iterations` and `preparation_result` keep the
  evidence. Tradeoff: a repair can stop at 100 pivots. (point-constrained:PC-04)
- Behavior change: the active-set flat-descent test suppresses a zero-curvature slope only within the roundoff bound
  of the full gradient. Before, 198 of 200 random constant-objective problems with a rotated equality reported a false
  `UNBOUNDED`. (point-constrained:PC-05)
- Behavior change: `simplex` sets `feasible` from its primal feasibility check after every Phase II end (`OPTIMAL`,
  `MAX_ITERATIONS`, `UNBOUNDED`, and a failed certificate) and leaves it `None` when Phase I or the artificial-basis
  cleanup stops first. `solve_quadratic_program` checks every new point: it must
  be finite and its scaled residuals must stay within `10 * tolerance * max(1, |b| + |A| @ |x|)`; a failed check stops
  with `NUMERICAL_ERROR` ("The computed step violates finite-state or primal-feasibility requirements.") at the last
  checked point. The QP result then reports `feasible=True` after every normal return, `False` after a failed start
  repair, and the primal check of the final certificate when that certificate fails. Before, both solvers left
  `feasible=None` on normal paths. Reason: every returned iterate carries a truthful feasibility signal, and the
  callback qualification (R2-022) needs the solver evidence. Tradeoff: a QP step that drifts beyond
  `10 * tolerance` now stops with `NUMERICAL_ERROR` instead of continuing. (R2-021, point-constrained:PC-03)
- Behavior change: `solve_quadratic_program` no longer rejects a violated constant row (all coefficients zero) before
  the start repair. Phase I of the repair simplex proves the infeasibility (positive artificial sum), so the result
  reports `INFEASIBLE` with `preparation_result` and its pivot count. `preparation_result` is `None` only when the
  clipped start was feasible. Reason: one path through Phase I, and the repair evidence stays
  available. Tradeoff: none for the status; the repair simplex runs for such a model. (R2-019,
  point-constrained:PC-04)
- New capability: `simplex` accepts lower bounds of `-inf` through a free-coordinate split; each split adds one
  tableau column. (point-global:PG-18)
- New option and changed default: `SimplexOptions.pivot_rule` (`"dantzig"` default, or `"bland"`) with the
  attainable-gain materiality rule; before, a Bland-type first-column order. Tradeoff: Dantzig usually needs
  fewer pivots but loses
  Bland's anti-cycling guarantee; set `pivot_rule="bland"` for it. Budgeted partial results change.
  (point-global:PG-19)
- Behavior change: the dense simplex scales each coordinate by `upper - lower` when that width is finite and positive,
  by `max(|lower|, |upper|)` when both bounds are finite but the width overflows, and by 1 otherwise (including the
  split parts of a free coordinate). It scales before the lower-bound shift, `z = x / s - lower / s`.
  Before, a coordinate without a finite width used the largest `|rhs / coefficient|`
  estimate of the rows, and the shift came first. Reason: one rule, "a coordinate unit is its bound width"; the
  attainable-gain materiality rule (PG-19) already keeps small slopes over unbounded ranges material, because
  `cost * step` does not change under column scaling. Finite bounds with an overflowing width now solve: `min x` on
  `[-1e308, 1e308]` returns `OPTIMAL` at `-1e308` instead of `NUMERICAL_ERROR`. Tradeoff: pivot sequences change for
  LPs with unbounded columns or row-limited bounded columns, so partial results under a pivot budget change and pivot
  counts can rise or fall (Dantzig on unit-scaled unbounded columns). Unique optima do not change. The certificate
  floor of one normalized objective unit follows the width scale. (R2-018, point-global:PG-19, point-global:PG-18)
- Breaking behavior and interface change: `differential_evolution` applies canonical DE/rand/1/bin:
  three distinct donors other than the target, the full mutation factor, per-coordinate projection, and binomial
  crossover with one forced coordinate. Before, the donors could include the target and `crossover_probability=0`
  disabled variation. `population_size >= 4` and `0 < mutation_factor <= 2`; `recombination_mask` is a coordinate
  mask, and the plot style fields become `target_vector` and `recombination_donor`. Seeded results change, also for
  the default `penalty_barrier`. (point-global:PG-01)
- Breaking behavior change: `particle_swarm` uses the canonical inertia-weight update with independent factors per
  coordinate, the Clerc-Kennedy defaults `inertia=0.7298` and `cognitive=social=1.49618`, and `velocity_bounds=0.2` as
  a fraction of each design width. Before, 0.5 coefficients and 0.3 absolute units. `normalize_coefficients` and
  `randomize_coefficients` are removed. Seeded results change. (point-global:PG-02)
- Breaking behavior change: `particle_swarm` clips each coordinate that leaves the box and zeroes only that velocity
  coordinate (an absorbing bound). Before, one crossed coordinate shortened the whole move. Seeded results change.
  (point-global:PG-03)
- New options: `particle_swarm(..., velocity_sampling_function=..., velocity_sampling_options=...)`, called as
  `(velocity_box, population_size, rng, options)` with `velocity_box = [lower; upper]` of the velocity limits in
  design units. The returned rows must be finite, of
  shape `(population_size, n_variables)`, and inside the velocity limits; otherwise `ValueError`. The callback runs
  only when `max_iterations` is positive, because no update uses the velocities otherwise. `None` keeps the
  uniform draw inside the limits. Reason: the
  initial-velocity policy, for example zero or Latin-hypercube velocities, is a meaningful particle-swarm choice. No
  default changes; the default uniform draw is also skipped for `max_iterations=0`, where no update uses it, so the
  returned result does not change. (R2-037)
- Behavior change: `genetic_algorithm` reuses the known value of a proposal that repeats a population row
  (`evaluation_is_reused`), and ages grow every generation, so `maximum_population_age` is truthful. Tradeoff: reuse
  assumes a deterministic objective. The objective row count can fall. (point-global:PG-04)
- Behavior change: `genetic_algorithm` calls `mutation_function` only when at least one row is selected for mutation,
  as it calls `crossover_function` only for selected pairs. Before, it also called it with an empty matrix. The
  default operators draw no random values for an empty selection, so default runs do not change. Reason: a custom
  mutation operator never has to handle an empty matrix. (R2-037)
- Behavior change: `normalized_fitness` gives `+inf` zero fitness and accepts `exponent >= 0`; `genetic_algorithm`
  reports the new `NO_FINITE_CANDIDATE` without a finite incumbent instead of raising, and accepts barrier objectives.
  `inverse_fitness` returns `min(f) / f` for finite positive values. Default finite runs do not change.
  (point-global:PG-05)
- Behavior change: one-member `genetic_algorithm` and `particle_swarm` runs use the best-objective change (tolerance
  `1e-6`). Before, the zero objective range stopped them as `CONVERGED` after one generation.
  Tradeoff: more generations and better designs. (point-global:PG-06)
- Breaking behavior change: `sampling_optimization` evaluates at most `max_evaluations` supplied points, in batches of
  `ceil(sqrt(n))` rows by default; processing every supplied point below the cap reports the new
  `EVALUATIONS_COMPLETED`. Before, supplied points ignored the cap. Tradeoff: a point set longer than
  `max_evaluations` (default 1000) is truncated. (point-global:PG-07)
- Behavior change: a sampling row is feasible only with a finite objective, passing residuals, and a position in the
  design domain. Outside sweep rows stay recorded as diagnostics but cannot become the incumbent or reach the
  threshold. (point-global:PG-08)
- Behavior change: `sampling_optimization` with `objective_threshold=np.inf` stops at the first batch with a feasible
  design; before, the threshold was ignored. (point-global:PG-09)
- Breaking behavior change: the default Bayesian Gaussian process is fitted by maximum marginal likelihood on
  standardized inputs and responses, with a constant mean and the noise floor `max(1e-3, 0.01 * std(y))`.
  Before, a fixed unit-amplitude kernel on raw coordinates. In the fit, the length scale (standardized design units)
  and the signal standard deviation (response units) are at least `1e-6`, which keeps the kernel finite, and no
  setting has an upper bound. A design coordinate whose sample standard deviation is below `sqrt(eps)` (about
  `1.49e-8`) stays in design units (center 0, scale 1); before, only a zero deviation did, and such a coordinate was
  stretched to unit spread, which changed the predicted uncertainty. New options `signal_variance` and
  `noise_standard_deviation_lower_bound`. Removed without alias: `noise_bounds` and `length_scale_bounds` (default
  `(1e-3, 1e3)`); an interim `signal_variance_bounds` (default `(1e-6, 1e6)`) is also gone. Reason: the hard
  bounds fitted a different model; for example, a constant response stopped at the
  signal variance `1e-6` with a far response deviation of `0.00141421` instead of `0.001`. Tradeoff: each fit costs
  one L-BFGS-B search with lower bounds only, and seeded runs choose different designs. (point-global:PG-10)
- Behavior change (default): `BayesianOptions` and `GaussianProcess.fit` let `kernel_length_scale`,
  `signal_variance`, and `noise` default to `None`, the data-based start: length scale
  `max(1e-3, mean column standard deviation of the standardized designs)` (1 unless a coordinate is near-constant),
  signal and noise standard deviations `max(1e-3, std(y) / sqrt(2))`, with a fitted noise at least the lower bound
  plus `1e-3` and a fixed noise at least the lower bound. With `fit_hyperparameters=False`, these values are the fixed
  settings. Explicit floats keep their meaning. Before, the defaults were
  1, 1, and `1e-8` in standardized units. Reason: the marginal likelihood has several local maxima, and the S1-04 and
  SR04 contract is the exact marginal-likelihood fit with its data-based starts, which the `designopt-surrogate` GP
  already follows. Tradeoff: the data-based start gives half of the response variance to noise, so on small data
  sets a fit can stop at a smoother, noisier model than the former near-interpolating start, and acquisition choices
  and selected designs can change. With `fit_hyperparameters=False`, the default fixed noise becomes
  `std(y) / sqrt(2)` instead of `1e-8`. Pass explicit start values to keep the former start. (R2-035,
  point-global:PG-10, surrogate-regression:SR04)
- New option and behavior change: `BayesianOptions.max_training_samples` (default `None`) fits each model to the
  newest observations. With `retain_surrogates=False`, models are fitted only when an acquisition needs them.
  `model_trainer` may return any `SurrogateModel`. Tradeoff: a finite window lowers the fitting cost but can change
  acquisition choices. Default runs fit the same models. (point-global:PG-11)
- New option: `BayesianOptions.reevaluate_final_candidate` (default `False`) observes the selected design once more; a
  failing fresh observation withdraws threshold success (`FINAL_FEASIBILITY_FAILED` since R2-010, or the new
  `FINAL_OBJECTIVE_THRESHOLD_FAILED`). (point-global:PG-12)
- Behavior change: when the acquisition returns only known designs, `bayesian_optimization` counts that iteration in
  `n_iterations` and keeps a `BayesianIteration` record with its trial points, candidates, and scores and empty
  evaluated arrays (incumbent and model unchanged), then stops with `NO_FEASIBLE_STEP`. Before, it stopped before the
  count and the record. `plot_bayesian_progress_1d` draws no newly evaluated series for such a record. Reason: the
  iteration did real work (sampling and acquisition optimization), so `n_iterations` stays truthful and the evidence
  that explains the stop remains. Results that stop for lack of new candidates report one
  more iteration and one more record. (R2-037)
- Behavior change: `bayesian_optimization` also calls `stop_callback` for the completed iteration that finds no
  unevaluated candidate; a `True` result gives `STOPPED` instead of `NO_FEASIBLE_STEP`. A
  `reevaluate_final_candidate` observation that reaches `objective_threshold` no longer turns a `STOPPED` run into
  `OBJECTIVE_THRESHOLD`; the run keeps `STOPPED` with `success=False`. Before, the no-new-candidate record got no
  call, and a fresh final observation promoted a stopped run to a success. Reason: a stop request is no convergence
  evidence, and every completed iteration gets the call. (R2-016)
- Behavior change: `expected_improvement` and `probability_of_improvement` use the Gaussian formulas for every
  positive deviation; before, deviations up to machine epsilon used the zero-uncertainty limit, a scale-dependent
  cutoff. (point-global:PG-13)
- Behavior change: under `problem.evaluation_budget`, `differential_evolution`, `genetic_algorithm`, `particle_swarm`,
  and `bayesian_optimization` stop with `MAX_EVALUATIONS` and keep their best design instead of raising. A denied
  initial batch reports `feasible=None` without a constraint query. Under a finite evaluation budget, the accounting
  boundary qualifies the returned design from, in this order: (1) the result's own record of that design
  (`final_constraints` of a constrained, pattern-search, `nelder_mead`, or `covariance_matrix_adaptation` result),
  so the reported objective and the verdict come from one observation (the witness rule); (2) the verified
  observations of the design from all batches, the incumbent observation included, only when they all agree on one
  feasibility verdict (R2-034; interim rules took the incumbent first and then the first matching row of the newest
  batch, sol review U2-01). Rule (2) matches coordinates only. Conflicting verdicts at one design come from a noisy
  or stateful callback, so they give the final constraint query instead; a budget that denies that query gives
  `MAX_EVALUATIONS`, `feasible=None`, `success=False`, and the nominal `solver_status`. When the verdicts agree,
  rule (2) can still pair the reported objective with another observation of the same design; the documentation
  states this limit. Tradeoff: a budgeted run stores its evaluated rows, and conflicting observations cost one more
  constraint row or end in a budget stop. Runs without a budget do not change, and the witness order changes no
  result for deterministic callbacks. (point-global:PG-16)
- Fix (status): `genetic_algorithm` reports `NO_FINITE_CANDIDATE` when an age replacement leaves no member with a
  finite objective after a finite incumbent was found, and returns that incumbent. Before, the early stop reported
  `MAX_ITERATIONS`, although the iteration limit did not end the run. (point-global:PG-16)
- Behavior change: without `convergence_function`, `differential_evolution`, `genetic_algorithm`, and
  `particle_swarm` pass `convergence_options` to the default criterion. Its only option, `tolerance`, replaces
  `population_tolerance` (or `1e-6` for one
  member); another name raises `TypeError`. Before, the options were silently ignored. The default range rule also
  returns `False` without a `RuntimeWarning` for a population with an infinite objective. (point-global:PG-16)
- New field: `SamplingResult.selected_observation_index`, the evaluated row of the returned design, or `None` after a
  denied first batch; `SamplingResult.selected_constraints` returns its residual row. `SamplingResult` now lives in
  `designopt.point.results` (as `BayesianOptimizationResult`) and is still exported by `designopt.point`. (R2-036,
  point-global:PG-16, point-gradient:PG13)
- Behavior change: `sampling_optimization` catches a batch that `problem.evaluation_budget` denies and returns
  `MAX_EVALUATIONS`, `success=False`, the incumbent of the completed batches, and a message that names the denied
  callback kind; a denied first batch returns the first planned row with a NaN objective, empty evaluated arrays,
  `selected_observation_index=None`, and `n_iterations=0`. The accounting boundary qualifies a sampling result from
  its selected row (also without a budget, with the finite-objective rule of sampling), so final qualification spends
  no extra constraint row. Before, a budget smaller than the planned rows raised `EvaluationBudgetExceededError`, and
  an unbudgeted run queried the constraints once more at the returned point. `feasible` is the same value for
  deterministic callbacks. Reason: a budget stop is a normal termination (S1-07), and sampling selects an observed
  row, so its verdict is that row's observed verdict; a fresh query costs a row and can describe
  another observation of a noisy callback. Mapped sampling runs keep their model row count, because the mapped
  workflow observes the returned design for its own qualification. (R2-036, point-global:PG-16, point-gradient:PG13,
  Sol S1-07)
- Fix: `optimize_quantities_of_interest` and `optimize_performance_score` observe no design for qualification when
  the evaluation budget denied the initial batch; the objective stays NaN and `feasible` stays `None`, in both modes.
  Before, the workflow evaluated the unevaluated start once more, outside the budget. The workflow now returns
  before qualification when the solver returns no design. (point-gradient:PG13)
- Breaking behavior change: a sampling sweep (`outside_points="sweep"`) with `integer_variables` evaluates the
  supplied points unchanged; rows outside the bounds or with fractional integer coordinates are
  infeasible diagnostics. (point-global:PG-20)
- Breaking behavior change: `nelder_mead` and `covariance_matrix_adaptation` return status `MAX_EVALUATIONS` with the
  best retained design when the evaluation budget denies a batch; before, they raised `EvaluationBudgetExceededError`.
- Fix: when the problem evaluation budget denies a `nelder_mead` expansion, the result keeps the evaluated reflection
  that beat the best vertex. Before, the run returned the older best vertex. (point-global:PG-17)
- Behavior change: `nelder_mead` and `covariance_matrix_adaptation` accept linear and nonlinear constraints instead of
  raising `ValueError`. The merit uses the penalty, barrier, merit-weight, and multiplier terms of
  `options.evaluation`; the default `penalty_constant=0` leaves the search unconstrained, and the accounting boundary
  classifies the returned design (`INFEASIBLE` for a converged infeasible design). `max_evaluations` now counts the
  objective rows plus the nonlinear constraint callback rows; every batch is planned
  in whole designs, `floor(remaining_rows / (1 + callback_count))`, and the final check reuses the constraint rows
  observed at the returned design, so it stays inside the cap. A cap that admits no complete design returns the
  initial design with objective NaN and `MAX_EVALUATIONS`. Unconstrained runs do not change. Reason: a penalty merit
  with an independent final verdict is a meaningful constraint treatment for derivative-free search, and the other
  direct-search methods have it. New helper: `designopt.point._accounting.with_row_cap`.
  (R2-017, point-global:PG-17, point-gradient:PG13, sol amendment T1-02)
- Fix and new fields: `nelder_mead` keeps the constraint witness (the constraint values observed with the accepted
  objective value) with each retained vertex, and `covariance_matrix_adaptation` keeps it with its incumbent.
  The result returns it in `final_constraints`: `nelder_mead` now
  returns a `ConstrainedOptimizationResult`, and `PopulationOptimizationResult` gains `final_constraints` (default
  None; best-feasible selection in `solve` replaces it by the residuals of the selected design). The accounting
  boundary qualifies the returned design with this witness. Before, a vector objective discarded the matched
  constraint evidence, so a fixed design under a two-row cap ended with `MAX_EVALUATIONS` and `feasible=None`; and a
  design observed twice borrowed the earlier feasible observation by coordinate equality, so a stateful constraint
  could report `feasible=True` for an infeasible accepted observation. The boundary also keeps the matched constraint
  evidence of a vector objective for the methods without a witness; only its incumbent still needs one raw scalar
  per row. This evidence certifies a design only when every verified observation of that design agrees on the
  verdict; otherwise the final check queries the constraints again. Without this rule, the wider evidence made a
  `differential_evolution` run with a two-column objective and four equal initial members whose constraint rows
  differed (only the first was feasible) borrow that first verdict for the accepted infeasible member and report
  `CONVERGED`, `feasible=True`, and `success=True`. It now reports `MAX_EVALUATIONS`, `feasible=None`, and
  `success=False` when the budget denies the final query, with `solver_status` `CONVERGED`. New methods:
  `ObjectiveEvaluator.values_and_constraints` returns the merits with the constraint values of the same batch, and
  `ConstraintValues.row` selects the witness of one design. Deterministic scalar runs do not change; deterministic
  vector-objective runs under a finite budget no longer spend a final constraint row. (R2-017, sol review U1-01,
  U1-02, U2-01)
- Behavior change: `limited_memory_bfgs` and `trust_region` use the projected-gradient stationarity rule, accept
  outward infinite bounds, and return `MAX_EVALUATIONS` at the last accepted design when the budget denies a batch.
  Before, an absolute mapping could certify a narrow-box design, and a budget denial raised. Tradeoff: the relative
  threshold is less strict for badly scaled large objectives. (point-gradient:PG17)
- Behavior change and new option: `limited_memory_bfgs` uses the shared bound rules and `backtracking_search`, and
  `trust_region` places held coordinates exactly on their bounds and requires a symmetric `hessian_function`.
  Both options records gain `typical_x`. Tradeoff: the L-BFGS Armijo test accepts an equal value when
  the predicted decrease is below rounding. (point-gradient:PG17)
- Breaking behavior change: `gauss_newton` and `levenberg_marquardt` test stationarity relative to the initial
  residual gradient, linearize at the start of each pass, and report `STALLED` instead of `NO_FEASIBLE_STEP` after a
  small step that fails the test. A run that uses all iterations ends with `MAX_ITERATIONS` and one Jacobian fewer.
  Tradeoff: an initial gradient norm above one can stop earlier at a less accurate design.
  (point-gradient:PG18)
- New options: `LeastSquaresProblem` gains `bounds: Bounds | None = None` (None means `-inf` to `inf` in every
  coordinate; the start must lie inside) and `evaluation_budget: EvaluationBudget | None = None` (a cap on the
  residual callback rows, finite-difference probes included; analytic Jacobian calls cost no row). `gauss_newton` and
  `levenberg_marquardt` use an active-set step: the stationarity test uses the projected gradient with the
  scale `max(1, ||pg0||_inf)`, the linear model is solved on the free columns, Gauss-Newton projects its direction
  and searches inside the box, and Levenberg-Marquardt removes outward step components, shortens the trial to the
  box, and computes the predicted reduction from the evaluated trial step. A denied residual row returns
  `MAX_EVALUATIONS` with the last accepted design; a denied initial evaluation returns the initial design, objective
  NaN, and `final_residuals=None` (`LeastSquaresResult.final_residuals` is now `FloatArray | None`). An accepted
  Gauss-Newton step that leaves the design unchanged reports `NO_REPRESENTABLE_PROGRESS`. `to_optimization_problem`
  passes the bounds and the budget. Before, both solvers were unbounded and had no budget. Reason: physical parameter
  limits (for example a positive rate constant) and a work cap for expensive simulations fit residual fitting.
  (R2-001, point-gradient:PG18)
- Behavior change: the finite-difference residual Jacobian reuses the known residual vector at the current design,
  so each numerical Jacobian uses one residual row fewer (two rows per free coordinate). Unbounded runs without a
  budget give the same designs; residual counts fall by one per Jacobian. The Levenberg-Marquardt predicted reduction
  now uses the evaluated trial step `trial_point - x`, which can differ from the solved step by rounding, and the
  record keeps this step in `search_direction`. Reason: the reuse rule (PG14), and fewer residual rows
  under a budget. (R2-001, point-gradient:PG14)
- Behavior change: `gauss_newton` no longer stops with `NO_FEASIBLE_STEP` when the Gauss-Newton direction does not
  descend; it takes the projected negative gradient and records `descent_fallback=True` in `GaussNewtonIteration`.
  The inline search is replaced by `backtracking_search`, so a trial that meets the Armijo inequality with an equal
  cost is now accepted (the former extra `trial_value < current_value` test is removed), and `line_search` now starts
  with the start record at step 0. Both differences occur only with rank truncation in the minimum-norm solve or
  rounding. Tradeoff: a step whose required decrease is below the cost resolution can be accepted with an equal cost;
  the stationarity test still decides success, so this cannot give a false `CONVERGED`. Reason: the projected
  negative gradient descends at every nonstationary design, and one Armijo rule serves every backtracking
  user. (R2-002,
  point-gradient:PG17, point-gradient:PG18)
- Behavior change: `_crowding_distance` of `pareto_search` raises `ValueError` ("objective span ... exceeds the
  float64 range; rescale the objectives") for a finite objective span above the float64 range. Before, it divided
  the column by its largest magnitude.
  Reason: policy P1, plain formulas and owned errors outside ordinary engineering magnitudes. (R2-069,
  workflow-policies:WF-03)
- New options: `ackley` and `branin` accept their benchmark coefficients as keywords; a coefficient that is not a
  finite real scalar raises `ValueError`. The defaults do not change.
  (truss-examples:TE-11)
- Behavior change: integer controls use the core rule `designopt.core.validation.validate_integer`. The options
  records keep their error types: `TypeError` for a wrong type and `ValueError` for a value below the minimum. The
  messages now state the requirement and the received value. The private `designopt.point.options._validate_integer`
  is removed.
- Behavior change: `ObjectiveLogger` and `ConstraintLogger` raise `TypeError` instead of `ValueError` for a
  `history_limit` that is a Boolean or is neither an integer nor `None`. A negative limit still raises
  `ValueError`. They now accept a NumPy integer limit and store it as a built-in `int`.
- Behavior change: `extract_affine_coefficients`, `extract_quadratic_coefficients`, and
  `extract_program_coefficients` raise `TypeError` instead of `ValueError` for an `n_dimension` of the wrong type.
  `CoefficientProbeOptions` does the same for `batch_size`. NumPy integers are now accepted; `batch_size` is
  stored as a built-in `int`. Fix: an invalid `batch_size` now names `batch_size` in the error; before, the
  message named `n_dimension`.
- Typing: array inputs that were annotated `object` are annotated `numpy.typing.ArrayLike` in
  `solve_quadratic_program`, `simplex`, `mma_subproblem`, `absolute_move_limits`, `relative_move_limits`,
  `nondominated_mask`, `normalized_fitness`, `inverse_fitness`, `expected_improvement`,
  `probability_of_improvement`, `GaussianProcess.fit`, `GaussianProcess.predict`,
  `LeastSquaresProblem.evaluate_residuals`, `OptimizationResult.merit_function`, and `FunctionEvaluation.values`.
  The `simplex` documentation now states that `None` or an empty array is a valid `lower` or `upper` bound, as the
  code already accepted. The first argument of an `AcquisitionFunction` callback is typed `FloatArray`, the array
  that the Bayesian optimizer passes. Calls are unchanged.
- Interface change (no alias): the package root `designopt.point` imports every listed name when it is imported.
  This is an eager import. The lazy-loading hooks (the module-level `__getattr__` and `__dir__` and the
  `_EXPORT_MODULES` map) are removed. One literal `__all__` lists the root names; strict type checking reads it.
  The plot functions and plot option records (`plot_results`, `plot_population_progress`, `PlotOptions`,
  `AnimationOptions`, `AnimationController`, `PlotResult`, `ProgressStyleOptions`, `SliderOptions`, and the other
  `plot_*` functions and `animate_population`) are no longer root names. Import them from `designopt.point.plotting`.
  Importing the root does not import Matplotlib.
- Interface change (no alias): public types no longer live in underscore modules. `EvaluationBudgetExceededError` is
  defined in `designopt.point.results`. `methods/_constrained.py` is renamed `methods/constrained.py`
  (`StationarityOptions`), and `methods/_population.py` is renamed `methods/population.py` (`PopulationState`,
  `population_objective_range`, `best_objective_change`). The root still lists these names.
  `designopt.point.problem` no longer re-exports `FloatArray`, `BoolArray`, and `IntArray`; import them from
  `designopt.core.arrays`, their only import path.
- Import time (fresh processes, median of 9 paired runs on the development machine, where
  `import numpy, scipy.optimize` takes 0.84 s). The comparison root is a lazy (PEP 562) root rebuilt over the current
  modules, so only the root design differs; it is not the exact earlier root. `import designopt.point` takes 1.04 s,
  against 0.005 s for the lazy root, because it now imports every bundled solver. The typical import
  `from designopt.point import OptimizationProblem, solve` takes 1.01 s, against 1.03 s. Requesting every root name
  takes 1.03 s, against 1.54 s, because the root no longer loads Matplotlib. Medians of cases that do the same work
  differ by up to about 0.07 s between runs.
- Interface change: the random-generator field of every options record is named `rng`, the name of all DesignOpt
  packages. It replaces `generator` in `PopulationOptions` (differential evolution, genetic algorithm, particle
  swarm), `CovarianceMatrixAdaptationOptions`, `BayesianOptions`, `ParetoSearchOptions`, `PatternSearchOptions`,
  `SamplingOptions`, `ScipyDifferentialEvolutionOptions`, and `FeasibleStartOptions`; there is no alias. The genetic
  operators `roulette_wheel_selection`, `heuristic_crossover`, `arithmetic_crossover`,
  `variable_exchange_crossover`, `uniform_mutation`, and `boundary_mutation` name their Generator parameter `rng`.
  New option: `rng` accepts a nonnegative integer seed or `None` as well as a `Generator`; the solver converts it with
  `numpy.random.default_rng`. An integer seed creates a new generator at each solve, so repeated solves with one
  options record give the same result. A supplied Generator gives the same draws as before. Booleans and negative
  seeds raise.
- New diagnostic: every stochastic result records `initial_rng_state`, the bit-generator state of its generator
  before the first draw, in `OptimizationResult` and `MultiobjectiveOptimizationResult`. Restoring that state into a
  new generator replays the run, also a run with `rng=None`. The replay is exact only when every draw comes from the
  bit state; SciPy quasi-Monte Carlo samplers (Latin hypercube, and the `"sobol"` and `"halton"` initial populations
  of SciPy differential evolution) spawn child generators from the seed sequence, so their replay needs a full
  copy of the generator, made with `designopt.core.sampling.copy_generator`, or an integer seed. Deterministic
  methods record `None`; pattern search records a state only with `randomize_poll=True`, and sampling optimization
  only for generated points.
- Behavior change: a `solve` workflow (feasible-start recovery, best-feasible selection, logging, or refinement)
  converts the `rng` of the solver options into one Generator before the run and passes it to the recovery. The
  recovery and the solver therefore advance one generator in sequence, as `FeasibleStartOptions` documents, also for
  an integer seed. Results with a supplied Generator do not change.
- Fix and interface change: `solve(..., log_evaluations=True)` keeps the constraint callback layout, so the counts
  report the rows that the user callbacks received. `ConstraintLogger` now replaces each user callback with a
  recorder in the new attribute `ConstraintLogger.logged_constraints`: a `combined` callback stays combined, and
  separate `inequality` and `equality` callbacks stay separate. Before, the logger acted as one combined callback
  that ran every nonlinear callback. With separate callbacks, a single scalar solve without `refinement`,
  `feasible_start`, and `return_best_feasible` then counted logger rows instead of user-callback rows (SciPy SLSQP:
  34 counted rows for 68 user rows; SQP: 45 for 90), and the `constraints` evaluation budget applied to logger
  rows. A solver that requests one group at a time, such as the SciPy adapters, also ran both callbacks for each
  request, so logging added user rows (SLSQP with `return_best_feasible=True`: 80 user rows with logging against 48
  without) and a budget could stop a logged run earlier. Now each user callback runs as often with logging as without it,
  and the counts equal the user-callback rows (SLSQP 36, SQP 90, with and without logging). Designs do not change
  for deterministic callbacks. `ConstraintLog` records one entry per user-callback call: `values` holds
  `(inequality, equality)` residual pairs, with `None` for a group that the call did not evaluate, instead of
  `ConstraintValues` records. The new properties `inequality_samples` and `equality_samples` give the design rows
  aligned with `inequality` and `equality`; a group that no retained call returned stacks to a `(0, 0)` matrix
  (before, an absent separate group gave one zero-column row per call). With separate callbacks, `samples` lists a design once for each
  callback call, and `number_of_evaluations` counts the rows of each user callback, as `counts.constraints` does.
  Calling a `ConstraintLogger` directly still evaluates both groups and returns `(inequality, equality)`; with
  separate callbacks it now records two entries, one for each callback.
- Fix: the results that a `solve` workflow retains (`search_result`, `refinement_result`, and each recovery
  `feasibility_result`) kept the counted callbacks of the run. Their `merit_function` charged the finished run and
  raised `EvaluationBudgetExceededError` after the run used its whole evaluation budget, and the workflow result
  could not be saved with `pickle`. The recovery objective was also a local function. When a workflow returns,
  `solve` now gives these retained results the caller's callbacks; a recovery result gets the violation of the
  caller's constraints as its objective, now a module-level callable record. The rebuild is recursive, so it also
  reaches the phases of a nested workflow result that a custom `SolverSpec` solver returns. Thus their merit adds no row to the
  finished run, and a workflow result with module-level callbacks pickles. The counted evaluation during the run,
  the designs, the statuses, and the counts do not change. The `inner_result` records of the augmented Lagrangian
  and penalty methods still keep the counted callbacks of their run.
- Interface change: `OptimizationProblem` keeps its two constraint sources as supplied. `constraints` holds only the
  nonlinear callbacks and `linear_constraints` only the coefficient rows; before, construction silently replaced
  `constraints` with a hidden composite that also evaluated the linear rows. New members evaluate both sources:
  `problem.evaluate_constraints(points)` returns the linear residual columns first, then the nonlinear columns, each
  with its source tolerance; `problem.evaluate_constraint_group(points, group)` returns one group and runs only the
  callbacks of that group; `problem.has_constraints` tells whether either source exists; and
  `problem.constraint_tolerance` is the smallest source tolerance (the value that the composite used to report).
  Replace `problem.constraints.evaluate(points)` with `problem.evaluate_constraints(points)` wherever linear rows must
  count. For a problem with only linear constraints, `problem.constraints` is now `None`. A copy made with
  `dataclasses.replace` keeps both sources without special handling. Solver results do not change. `nelder_mead` and
  `covariance_matrix_adaptation` still reject every constraint source; their message now says "does not support
  constraints". The constrained local methods report "this optimizer requires constraints." for a problem without a
  source.
- Interface change: `BayesianOptimizationResult` moved from `designopt.point.methods.bayesian_optimization` to
  `designopt.point.results`; `from designopt.point import BayesianOptimizationResult` still works. The accounting
  boundary checks every result against this type, so a solve with any other method no longer imports the Bayesian
  module and `scipy.stats` (audit probe: a first steepest-descent solve took 1.56 s with that import and 0.99 s
  without it). Expected and probability of improvement now use `scipy.special.ndtr` for the standard normal
  distribution function and the closed-form density `exp(-z**2 / 2) / sqrt(2 * pi)`, in two documented helpers. The
  values equal those of `scipy.stats.norm`, which uses the same formulas.
- Interface change: `bayesian_optimization` no longer has `use_probability_of_improvement`. Pass
  `acquisition_function=probability_of_improvement`, as for any other acquisition.
- Interface change: one gradient-callback contract for every local point method. `gradient_function(scalar, point)`
  now also applies to steepest descent, conjugate gradient, quasi-Newton, modified Newton, trust region, and L-BFGS;
  before, these methods passed a third argument `relative_step`. A callback that needs a finite-difference step
  captures it from its own scope. The constrained local methods (SLP, SQP, MMA, penalty) type their
  `line_search_function` with the shared `LineSearch` contract and check their single start with the shared rule, so
  their error messages for an integer, unbounded, or multi-row start now say "local optimization".
- Interface change: the module `designopt.point.workflow_contracts` is removed. `MappedOptimizationResult` and
  `ResponseRecord` live in `designopt.point.workflow_mapping`, and the solver type aliases in
  `designopt.point.workflow_dispatch`. `from designopt.point import MappedOptimizationResult` still works.
- Interface change: `SamplingOptions` no longer has `sampling_function` and `sampling_options`. Pass them as keyword
  arguments of `sampling_optimization`, as for the genetic algorithm and differential evolution. Before, the two routes
  could disagree, and the keyword argument silently won.
- Interface change: `TrustRegionIteration.trial_step` is removed; it always equaled `search_direction`.
- Interface change: the result fields `objective_log`, `constraint_log`, `feasibility_options`, and `backend_result`
  carry their real types (`ObjectiveLog`, `ConstraintLog`, `FeasibleStartOptions`, and SciPy `OptimizeResult`,
  each or `None`) instead of `object`. The callback protocols `ObjectiveFunction`, `ConstraintFunction`, and
  `CombinedConstraintFunction` are no longer `runtime_checkable`; they document the call contract for type checkers.
- New: every callback-accounted point result reports `elapsed_seconds`, the wall-clock time of the whole solver call
  measured with `time.perf_counter`, including the final feasibility check. A nested solver result keeps its own time.
  Gauss-Newton and Levenberg-Marquardt measure their own loop. `None` means that the route did not measure the time,
  for example the coefficient-based linear and quadratic program solvers.
- New: `GradientIteration.descent_fallback` records when steepest descent, conjugate gradient, quasi-Newton, or modified
  Newton replaced a projected method direction that was not a descent direction by the projected negative gradient.
  Before, only the modified-Newton Hessian check and linear-solve fallback were recorded (`used_gradient_fallback`).
- New: `history_limit` on `TrustRegionOptions`, `LimitedMemoryBFGSOptions`, `NelderMeadOptions`,
  `CovarianceMatrixAdaptationOptions`, `AugmentedLagrangianOptions`, and `LeastSquaresOptions` (Gauss-Newton and
  Levenberg-Marquardt), with the rule of the other solver options: `None` or a positive cap. Every options class with
  `history_stride` now has it.
- Behavior change: `ObjectiveLogger`, `ConstraintLogger`, and `solve(..., log_history_limit=...)` accept a zero
  cap, which retains no call while the row counters continue. This is the history rule of the SciPy adapters: `None`
  or a nonnegative integer.
- Behavior change: the local methods reuse the objective value that they already hold. Steepest descent, conjugate
  gradient, quasi-Newton, modified Newton, trust region, L-BFGS, SLP, SQP, and MMA pass the current value to the
  finite-difference gradient, and the four line-search methods pass it to the golden-section search. Each saves one
  objective row per gradient and one per line search (about two rows per iteration). For a deterministic objective the
  iterates do not change; `counts.objective` decreases. For a noisy objective the stencil and the line search use the
  earlier observation at the current design instead of a fresh one. `finite_difference_gradient` has the new
  parameter `value_at_point`, and `golden_section_search` the new parameter `starting_value`.
- Behavior change: `trust_region` keeps the Hessian after a rejected trial, because the design and its gradient do not
  change; it computes a new Hessian only after an accepted step. `counts.hessian` decreases (for example 2 instead of 3
  Hessians for three trials with one rejection), and `counts.subproblems` now counts the conjugate-gradient solves, one
  per trial. Iterates do not change for a deterministic Hessian.
- Behavior change: SQP with BFGS updates and the Lagrangian formulation stores the objective gradient and the
  constraint Jacobians of the previous design and combines them with the current multipliers. Before, it
  differentiated the previous design again in every iteration. `counts.gradient` and the constraint rows decrease;
  iterates do not change for deterministic callbacks.
- Fix: `_normalize_real_fields`, which checks the scalar float fields of the option records, accepts `float` and
  `float | None` both as text and as type objects, and raises `TypeError` for another spelling such as
  `Optional[float]`. Before, an unrecognized spelling skipped the real-value check silently.
- Cleanup without a change of results: the linear and quadratic program models and the simplex use the coefficient
  validators of `LinearConstraints`, so their messages name the field (for example "inequality_matrix must have one
  column per design variable."). The point modules import `as_float_array` from `designopt.core.arrays` directly.
  `DEFAULT_CONSTRAINT_TOLERANCE` (`1e-6`) in `designopt.point.problem` names the default residual tolerance.
  Feasible-start recovery and `nonlinear_constraint_violation` share one violation measure, and one function merges
  the objective and constraint logs of a refinement workflow. The refinement workflow no longer sums the row counts
  that its accounting boundary replaces; `EvaluationCounts` documents that the boundary owns the row and batch
  counts. Dead status-message branches and unused genetic-algorithm and pattern-search state are removed.
- Documentation: `ParticleSwarmOptions.randomize_coefficients` stated that the signed draws can repel a particle
  from its remembered design, unlike the textbook draws on `[0, c]`; point-global:PG-02 removes the option.
  (A former note that Gauss-Newton and Levenberg-Marquardt have no design bounds and no `evaluation_budget` is
  superseded by R2-001.)
- Interface change: the SciPy adapters take one typed options record, like every other point solver.
  `scipy_minimize(problem, options=ScipyMinimizeOptions(...))` replaces the keyword parameters `method`, `options`
  (the SciPy mapping), `gradient`, `hessian`, `history_limit`, and `retain_backend_result`; the SciPy mapping is now
  `ScipyMinimizeOptions.scipy_options`. `scipy_differential_evolution(problem,
  options=ScipyDifferentialEvolutionOptions(...))` replaces `seed`, `options`, `history_limit`, and
  `retain_backend_result`; the random-generator field is `rng` and takes a NumPy `Generator`, an integer seed, or
  `None` (see the `rng` entry above). `solve(problem, "scipy-minimize", ...)` and
  `solve(problem, "scipy-differential-evolution", ...)` require these records and reject a mapping with `TypeError`.
  Before, `solve` could not select the SciPy method (`{"method": "Powell"}` gave the SciPy warning "Unknown solver
  options: method" and SLSQP ran) and could not seed differential evolution (`{"seed": 1}` raised `TypeError`).
  The differential-evolution generator now also seeds integer feasible-start recovery in `solve`, as the population
  solver generators do. The records reject the keys that the adapters set themselves (`method` for minimize;
  `x0`, `seed`, `rng`, `callback`, `constraints`, `integrality`, `bounds`, `func`, `args` for differential evolution),
  and the differential-evolution record rejects `vectorized=True` and `workers != 1` at construction.
  A `SolverSpec` without `options_type` now passes the options value unchanged instead of copying a required mapping.
- Interface change: `solve` no longer has `call_style`, `solver_arguments`, and `solver_keyword_arguments`, and
  `SolverCallStyle` is removed. A custom solver is called as `solver(problem)`, or `solver(problem, options=options)`
  when `options` is not `None`. Adapt another parameter list with a closure or `functools.partial`. The solver always
  receives the counted problem, so `counts` report the user rows that it caused. Before, the `"custom"`,
  `"unconstrained"`, and `"constrained"` styles passed unwrapped callbacks, and `counts.objective` could report 0 for
  real model rows.
- Interface change: `OptimizationResult.merit_function` is a method, `merit_function(points)`, instead of a stored
  function field. It builds an `ObjectiveEvaluator` from `problem` and `evaluation_options` and returns one merit
  value per design row. `evaluation_options` is typed `EvaluationOptions | None`; the method raises `ValueError` when
  it is `None`. To change the merit of a result, replace `evaluation_options` (or the problem objective).
  The merit no longer adds a local function to a result, so a solver result whose callbacks are module-level
  functions can be saved with `pickle`. With the retained-results fix below, this also holds for a workflow result
  that retains a phase result (`search_result`, `refinement_result`) or a recovery `feasibility_result`.
  Plots use the method when `evaluation_options` is set and the problem objective otherwise, as before.
- Fix: a refinement workflow (`solve(..., refinement=...)`) saved the default evaluation policy on its
  `SequentialOptimizationResult`, so its merit disagreed with its `objective_value` under a nondefault scalarizer
  (for example `merit(point) = 0.52` against `objective_value = 1.96`). The result now carries the
  `evaluation_options` of the refinement phase.
- Fix: `return_best_feasible=True` kept a final design outside the problem domain when no feasible candidate had a
  lower objective. The early return checked only the residuals. For example, a sampling sweep of `x = 0.5` and
  `x = 3` on the bounds `[0, 1]` returned `x = 3` with `feasible=False`. A candidate now must also satisfy
  `problem.domain_contains` (bounds and integer variables), so the sweep returns `x = 0.5` with
  `BEST_FEASIBLE_SELECTED`.
- Fix: `scipy_minimize` reports SciPy work limits as budget statuses. Before, the Nelder-Mead, Powell, and TNC limits
  gave `STOPPED` with `budget_exhausted=False`, and the L-BFGS-B `maxfun` limit gave `MAX_ITERATIONS`. Now Nelder-Mead
  and Powell `maxfev` give `MAX_EVALUATIONS` and `maxiter` gives `MAX_ITERATIONS`; TNC `maxfun` gives
  `MAX_EVALUATIONS`; L-BFGS-B uses the SciPy precedence (`nit >= maxiter` gives `MAX_ITERATIONS`, otherwise
  `MAX_EVALUATIONS`); COBYQA `maxfev` gives `MAX_EVALUATIONS` and `maxiter` gives `MAX_ITERATIONS` (its
  initialization reports the `maxiter` code with `nit = 0` also when `maxfev` stops it, so `nfev >= maxfev` decides
  there); COBYLA gives
  `MAX_EVALUATIONS` for its limit code (2 before SciPy 1.16, 3 from SciPy 1.16) only when `nfev` reached `maxiter`,
  because each of these codes has another meaning in the other SciPy version; a Powell NaN result gives
  `NUMERICAL_ERROR`. Unknown codes still give `STOPPED`.
- Behavior change: the SciPy adapters run only the callbacks of the requested constraint group. SciPy requests the
  inequality and the equality group in separate calls. Before, each request evaluated both separate callbacks, so
  each callback ran twice per design (SLSQP probe: 34 rows for each callback, now 18). The new method
  `NonlinearConstraints.evaluate_group(points, group)` returns one group. A `combined` callback still runs once per
  group request. Iterates do not change for deterministic callbacks; `counts.constraints` decreases.
  With `log_evaluations=True`, the loggers keep this callback layout (see the logging entry above).
- Behavior change: the SciPy adapters record history from the SciPy observation (x, fun) instead of evaluating the
  objective again for each record. The objective rows now equal SciPy `nfev` plus the one initial-value row
  (SLSQP probe: 17 rows instead of 22; Nelder-Mead: 73 instead of 110). TNC passes only x, as SLSQP and COBYLA do in
  older SciPy versions; then each retained record still evaluates the objective once. `history_limit=0` now records
  nothing and makes no history evaluation. A differential-evolution record of a generation whose best member is
  infeasible keeps the SciPy value positive infinity; before, the adapter evaluated the objective there. Iterates do
  not change. For a non-repeatable objective, history values are now the values that SciPy observed.
  When SciPy reports no `nit` (COBYLA in recent SciPy), `n_iterations` counts the callback iterations instead of the
  retained records.
- Fix: when a problem combines linear and nonlinear constraint sources, the constrained first-order check (SLP, SQP,
  MMA, penalty) uses the smaller source tolerance, `problem.constraint_tolerance`, instead of the larger one for its
  active set and its acceptance. Before, a loose nonlinear tolerance could make a strict
  linear row active and certify `CONVERGED` at a design that the strict row does not support (example: `x = 1e-4`
  for `min x` subject to `-x <= 0` with tolerance `1e-8` and an inactive nonlinear row with tolerance `1e-2`; now
  `NO_FEASIBLE_STEP`). Tradeoff: a row of the looser source that lies inside its bound by more than the stricter
  tolerance counts as inactive, so the check can reject a design that the looser tolerance alone would accept.
  Evaluated residuals still keep one tolerance per source column.

- Behavior change: steepest descent, conjugate gradient, quasi-Newton, and modified Newton report `CONVERGED` and
  `success=True` only at a first-order stationary design. When the objective-change stop rule fires (or a supplied
  `convergence_function` requests a stop), the solver computes one more gradient `g` at the accepted design `x`.
  It reports `CONVERGED` when the projected gradient norm `max|x - clip(x - g, lower, upper)|` is at most the new
  `LocalOptions.gradient_tolerance` (default `1e-6`, the tolerance that `trust_region` and `limited_memory_bfgs`
  already use). Otherwise it reports the new non-success status `OptimizationStatus.STALLED`. Since
  point-gradient:PG01, the threshold is `gradient_tolerance * max(1, ||pg_0||_inf)`, tested after every gradient
  evaluation, with the infinity norm of the projected gradient.
  Before, a small objective change alone gave success; for example, conjugate gradient on the Rosenbrock function
  with default options reported success at a projected gradient of `1.35e-2`.
  Tradeoff: iterates and iteration counts do not change, but each such stop costs one extra gradient (with finite
  differences, up to `2 * n_variables + 1` objective rows), and many runs that reported success now report
  `STALLED`. To certify these runs, tighten `objective_tolerance`, raise `max_iterations`, or use `trust_region` or
  `limited_memory_bfgs`. `counts.gradient` includes the extra gradient. Modified Newton reports `counts.hessian`
  separately; the check computes no Hessian. The augmented Lagrangian default inner quasi-Newton solve pays the same
  extra gradient per inner stop; its outer iterates and statuses do not change.
- Fix: steepest descent, conjugate gradient, and modified Newton report `NO_REPRESENTABLE_PROGRESS` instead of
  `CONVERGED` when an accepted step cannot change the stored coordinates. Quasi-Newton already did. Before, for
  example, `1e16 * x**2` started at `x = 1` with lower bound `1 - 16 * eps` reported success at the unchanged design,
  where the gradient is about `2e16`.
- Fix: conjugate gradient with `normalize_direction=True` fed the normalized direction into the Fletcher-Reeves
  recurrence, which breaks conjugacy. The recurrence now keeps the unnormalized projected direction, and only the
  line-search copy is normalized. On a two-dimensional quadratic with exact line searches, two iterations now reach the
  minimum for both settings (before, `|x_2|` was `9.1e-2` with normalization). Iterates with `normalize_direction=True`
  change. The retained `search_direction` stays the normalized line-search direction.
- Fix: `BayesianOptimizationResult.solver_status` was always `None`, because the record skipped the common result
  initialization. It now equals `status`, as on every other result without best-feasible selection.
- Fix: `mma_subproblem` raises `ValueError` for negative positive or negative coefficients, which make the reciprocal
  subproblem nonconvex, and for a candidate whose size differs from the design size. A candidate outside
  `[lower_bound, upper_bound]`, for example from a custom `subproblem_solver`, gives `success=False` and
  `objective_value` NaN.
- Behavior change: `solve_linear_program` returns `phase_one_status=None` and `phase_two_status=None`. HiGHS reports one
  status for the whole solve, so the earlier phase values were invented. `simplex` now returns `slack_values` in the
  layout of the HiGHS adapter: `b - A @ x` for each inequality row, then `x - lower` and `upper - x` for each
  variable. Before, it returned the inequality rows followed by `upper - x` only for finite upper bounds.
  `LinearProgrammingResult` documents the layout.
- Behavior change: an iteration or evaluation budget stop is never a success. `sampling_optimization` reports
  `success=True` only for `OBJECTIVE_THRESHOLD`; a completed sample set, including an explicit `points` sweep, reports
  `MAX_EVALUATIONS` with `success=False`. `pareto_search` reports `success=True` only for the archive-stall
  `CONVERGED` stop with a nonempty archive; an iteration-budget stop reports `MAX_ITERATIONS` with `success=False`.
  `feasible` still tells whether the returned design or archive is usable. Bayesian `useful_completion` is unchanged.
- Documentation: the README lists every use of `NO_FEASIBLE_STEP`, and the internal constrained-result finalizer
  states that the accounting decorator, not the finalizer, replaces `CONVERGED` with `INFEASIBLE`.
- Interface change: `DerivativePolicy` moved from `designopt.core` to `designopt.point.differentiation`, next to the
  bounded stencils that use its relative steps. Import it from `designopt.point`. Its fields, defaults, and
  validation are unchanged.
- Behavior change: the package requires SciPy 1.12 or later (`scipy>=1.12,<2`) instead of 1.11.4. SciPy 1.12 also passes
  the `intermediate_result` record to `differential_evolution` callbacks, so the point SciPy adapters can record
  backend observations without extra objective calls.
- Packaging: the wheel and sdist builds ignore `.gitignore` (`[tool.hatch.build] ignore-vcs = true`). The explicit
  package list defines the build inputs, so a subpackage named like an ignored folder (for example `lib/`) can no
  longer drop out of the archives silently.
- Behavior change: `designopt-point` requires Matplotlib 3.11 or later (`matplotlib>=3.11,<4`) instead of 3.8.
  Matplotlib before 3.11 cannot draw a three-dimensional polygon collection, such as a surface, with
  `facecolor="none"`.
- Behavior change: `solve(..., return_best_feasible=True)` now gives the returned design a status that describes it.
  When selection returns an earlier design, `status` is the new `OptimizationStatus.BEST_FEASIBLE_SELECTED` and
  `success` is `False`. The solver did not stop at that design, so its termination is not a convergence
  certificate for it. The new result field `solver_status` keeps the termination of the solver run, after the final
  feasibility check. It equals `status` on every result without selection, including the phases of a refinement
  workflow. Before, a solver that converged to an infeasible design returned the selected feasible start with
  status `INFEASIBLE` and `feasible=True`, so the status and the design disagreed. A run whose converged feasible
  design had a better feasible earlier design returned that earlier design with `CONVERGED` and `success=True`.
- Behavior change: Numerical derivatives make fewer callback evaluations. Returned designs do not change.
  - SQP, MMA, SLP and the final stationarity check, which penalty also uses, estimate the inequality and equality
    Jacobians in one finite-difference sweep. Each probe design evaluates the constraints once, and the rows split
    into the two families. Before, each Jacobian evaluated the current design up to four times and ran one sweep for
    each family. Each sweep called both constraint callbacks at every probe.
  - `finite_difference_jacobian` and `finite_difference_gradient` no longer evaluate the callback a second time at
    the point. A one-sided stencil near a bound has a probe at the point, and it now reuses the value there.
    A central stencil whose solved center weight is a rounding residue instead of exactly zero also did this.
    That term multiplies a zero difference, so the derivatives do not change. The Hessian already skipped it.
  - `finite_difference_jacobian` takes `value_at_point`, a known callback value at the point. It then makes no
    callback at the point.
  With deterministic callbacks, 45 runs of SQP, MMA, SLP, augmented Lagrangian, penalty with differential evolution
  (seeded), quasi-Newton and steepest-descent bases, quasi-Newton, steepest descent, Gauss-Newton and
  Levenberg-Marquardt return bit-identical points, objectives, statuses, iteration counts and histories.
  Gradient, Hessian and subproblem counts are unchanged. Reported objective and constraint counts drop, so an
  `EvaluationBudget` runs out later, and a budget-limited run can stop at a later design.
  Reported constraint rows before and after with default options:
  module docstring examples SQP 39 and 33, MMA 31 and 21, SLP 20 and 14;
  `(x0 - 0.3)**2 + (x1 - 0.7)**2` with `x0 <= 0.8`, `x1 <= 0.9` and `x0 + x1 = 0.8` from `(0.5, 0.5)`
  SQP 166 and 124, MMA 288 and 134, SLP 116 and 56, penalty with quasi-Newton 1,902 and 1,888;
  constrained Rosenbrock (`make_problem("rosenbrock_constrained")` in
  `examples/simple_examples/point_optimization.py`) SQP 127 and 115, MMA 1,025 and 763, SLP 902 and 702.
  Objective rows on constrained Rosenbrock are SQP 127 and 125, MMA 770 and 762; quasi-Newton from a start at a
  bound uses 55 and 52, and the Gauss-Newton docstring example 13 and 12 residual evaluations.
- Point plotting has one module for each kind of view. `gradient` holds every derivative and line-search view,
  including `plot_gradients` and `plot_line_search`, which moved from `results`. `animation` holds `AnimationOptions`,
  `SliderOptions`, `AnimationController`, and `plot_create_gif_video_slider`, which moved from `base`.
  `plot_population_progress` builds its generic or stage panels and then shares one animate-or-draw step.
  Constraint boundaries, recorded-step arrows, and stage legends each have one drawing step instead of two or three
  copies. Unused private code is gone. The plotting modules have 5,229 lines instead of 5,943.
  A probe of 78 plotting routes compared the figures before and after this change. The routes cover every public
  function, static and animated, with saved images and animations. Plotted arrays, styles, labels, legends, axis
  limits, every animation frame, and saved file bytes are bit-identical. The only difference is the default filename
  given below for the former `plot_objective_value_progress_2d`.
- Behavior change: Point plotting has one function for each view.
  `plot_objective_value_progress_2d` is removed. `plot_objective_value_progress_nd` draws the same figure for a
  two-variable result. With a folder `save_path`, that figure is now saved as `objective_progress.png` instead of
  `objective_progress_2d.png`. The `default_filename` parameter of `plot_objective_value_progress_nd` is removed.
  `plot_differential_evolution_progress`, `plot_genetic_algorithm_progress`, and `plot_particle_swarm_progress` are
  removed. Call `plot_population_progress(result, stage="differential_evolution")`, `stage="genetic_algorithm"`, or
  `stage="particle_swarm"`; these calls draw identical figures and keep the default filenames.
  The four names are also gone from the `designopt.point` exports.
- Behavior change: `AnimationOptions` is the only channel for animation settings.
  `plot_create_gif_video_slider` no longer accepts `frames_per_second`, `interactive_slider`, `save_path`,
  `save_individual_frames`, `dpi`, `slider_options`, `selected_frames`, `frame_filename`, `frame_save_options`,
  `writer`, `writer_options`, or `pause_between_frames`. Set the matching `AnimationOptions` field instead:
  `interactive_slider=False` is `AnimationOptions(slider=SliderOptions(enabled=False))`, and
  `save_individual_frames` is `individual_frames_path`.
  The animated plots no longer accept `slider_options`; pass `AnimationOptions(slider=SliderOptions(...))`.
  `plot_population_progress` no longer accepts `frames_per_second` or `save_path`.
  `plot_point_line_search_progress` keeps `pause_between_frames` with its default `True`.
  An out-of-range `SliderOptions.initial_frame` still raises `IndexError`, now before the slider axes is added to the
  caller's figure.
- Behavior change: `plot_point_optimization_contour_2d` takes `ax=` instead of `figure=` and draws into that axes.
  Before, it searched the supplied figure for its first two-dimensional axes and created one if none existed.
  `plot_line_search`, `plot_point_line_search_progress`, and `plot_bayesian` now also accept `ax=`.
  With `ax=None`, each function creates the same figure as before.
- The README now holds the point method explanations from the removed `docs/point-optimization.md` and
  `docs/api/point.md`: the problem statement with a worked constrained example, the solver capability table, the
  custom-solver `call_style` contract, the collaborator call layouts, the workflow options, mapped-workflow infinity
  handling, LP and QP conventions, and the result signals. The README states that `INFEASIBLE` means that the run
  returned no feasible design; only the LP and QP solvers certify infeasibility. The `resource_policy` options that
  the removed pages described for plots, animations, and coefficient recovery no longer exist and are not documented.
- Behavior change: Point finite differences (`finite_difference_gradient`, `finite_difference_jacobian`,
  `finite_difference_hessian` and the native methods that use them) now have one stated numeric domain:
  ordinary engineering magnitudes in double precision. The point README section "Finite-difference derivatives"
  states the step rule and this domain. Outside the domain, a local check raises `ValueError`:
  - A step `h` whose square is not a normal float64 number raises `ValueError` that names `relative_step` and the
    design variable. With the default steps, this occurs for `|x|` above about 2e159 in Hessians and 9e161 in
    gradients and Jacobians, and for a bounded span below about 3e-154. Before, gradients and Jacobians returned
    values there. Large coordinates gave Hessian weights that were subnormal, with reduced precision, or zero, so
    the curvature was inaccurate or silently zero. Small bounded spans gave infinite Hessian weights.
    A subnormal number is smaller than about 2.2e-308 and has fewer significant bits.
  - A derivative that is not finite raises `ValueError` that names its entry. Before, it returned infinity or NaN.
  - A box narrower than the stencil, for example one floating-point spacing wide, still raises `ValueError`.
    The message now names `relative_step`, the design variable and its value. SLP and SQP raise it for such a box.
  In-domain results are unchanged. 45 runs of 13 native methods on docstring and analytic problems return
  bit-identical points, objectives, statuses and counts. Gradients, Jacobians and Hessians at 1,000 random points
  with `|x|` from 1e-6 to 1e6, with and without bounds, are bit-identical.
- Behavior change: Remove the wrappers `optimization_constrained_local_wrapper`, `optimization_genetic_algorithm_wrapper`,
  `optimization_pattern_search_wrapper`, `optimization_pattern_search_local_wrapper` and
  `optimization_pareto_search_wrapper` from `designopt.point.workflow_wrappers` and from the `designopt.point` exports.
  Their behavior is now in workflow options of `solve`: `log_evaluations` and `log_history_limit` record the callback
  calls, `feasible_start` recovers a feasible start, `return_best_feasible` selects the best retained feasible design,
  and `refinement` with `refinement_options` runs a second scalar solver from the returned design.
  Each option is off by default, so a `solve` call without them is unchanged.
  For example, `optimization_constrained_local_wrapper(problem, options=o)` is now
  `solve(problem, "scipy-minimize", options=o, feasible_start=FeasibleStartOptions(), return_best_feasible=True)`.
  `find_feasible_initial_point` is gone: `feasible_start=None` skips recovery.
  The wrapper keywords `inequality_matrix`, `inequality_rhs`, `equality_matrix`, `equality_rhs` and `integer_variables`
  are gone: put linear constraints and integer variables on `OptimizationProblem`.
  The workflow options apply to named scalar and Pareto solvers. Custom and residual solvers raise `ValueError`.
  With the former wrapper defaults passed explicitly, 14 recorded wrapper routes return bit-identical designs,
  objectives, statuses, counts, histories, logs and recovery results.
  With both recovery and best-feasible selection off, a run is now the plain solver call. It no longer spends one
  redundant final constraint row for each phase. Thus logging alone gives the same counts as a plain run.
  The design, objective and status are unchanged. On the constrained Rosenbrock example problem with `maxiter` 30,
  the constraint rows drop from 66 to 65. On a two-phase pattern-search and SLSQP run of a one-variable quadratic,
  they drop from 19 to 17.
- Behavior change: `solve` and `describe_solver` accept one name for each solver. The names
  `optimization-constrained-local-wrapper`, `optimization-genetic-algorithm-wrapper`, `optimization-pattern-search-wrapper` and
  `optimization-pareto-search-wrapper`, and the alias `cma-es` raise `ValueError` ("unknown solver"). Use
  `scipy-minimize`, `genetic-algorithm`, `pattern-search`, `pareto-search` and `covariance-matrix-adaptation`.
  `SolverSpec` no longer has the `aliases` field.
- Behavior change: Rename the population convergence criteria to what they compute.
  `convergence_criterion_max_population_variance` is now `population_objective_range`: it compares the largest and
  smallest current population objectives, not a variance. `convergence_criterion_optimum_candidate_variance` is now
  `best_objective_change`: it compares the best objectives of successive generations, not a design variance.
  Seeded differential evolution, genetic algorithm and particle swarm runs with either criterion are bit-identical.
- Behavior change: `GoldenSectionOptions` has one sectioning tolerance, `sectioning_relative_tolerance`, with the
  former effective default 0.1. The duplicate field `tolerance` and the property `effective_sectioning_tolerance`
  are gone. `sectioning_relative_tolerance` is now the second field, where `tolerance` was.
  Golden-section, SLP, SQP and steepest-descent results are bit-identical for the same tolerance.
- Behavior change: Point plot options have one spelling for each value. `line_type="plot"` (use `"line"`),
  `subplot_structure="separate"` (use `"grid"`) and `show_grid="on"` or `"off"` (use `True` or `False`) raise
  `ValueError`. `SliderOptions(initial_frame="first")` or `"last"` raises `TypeError`; use `0` or `-1`.
  The `initial_frame` default is now `-1`, the same last frame as the former `"last"`.
- Differential evolution, particle swarm, CMA-ES and Nelder-Mead evaluate merits without building per-row
  decomposition records that they discard. Results and counts are identical; differential evolution on a 10-D sphere
  spends about 60% less time.
- `mma_subproblem` now uses the subproblem solver of `method_of_moving_asymptotes`, so one function builds and solves
  the reciprocal subproblem for both. The method results are bit-identical. On three hand-derivable subproblems
  (one-dimensional without constraints, one-dimensional with an active reciprocal inequality, and two-dimensional
  with a linearized equality), the new path returns the same point and objective as the former `scipy_minimize` path.
- Behavior change: `mma_subproblem` takes `options` (`MmaOptions`; it reads `tolerance` and
  `subproblem_max_iterations`, by default 1e-6 and 200; since point-constrained:PC-14, `subproblem_tolerance=1e-7`
  replaces `tolerance` there) and `subproblem_solver` (the callback of
  `method_of_moving_asymptotes`) instead of `optimization_function` and `optimization_options`.
  It returns the new `MmaSubproblemResult` (`point`, `objective_value`, `success`, `message`) instead of
  `OptimizationResult`. Before, SciPy defaults applied (`ftol` 1e-6, 100 iterations).
  A `subproblem_solver` that returns a non-finite design raises `ValueError`.
- Behavior change: Coefficient extraction (`extract_affine_coefficients`, `extract_quadratic_coefficients`, and
  `extract_program_coefficients`) and the callback probes of `optimization_linear_programming` and
  `optimization_quadratic_programming` read each callback output with the core output-group rule
  `designopt.core.arrays.as_output_group`, as constraint residuals already did. For one point, a vector is one
  output row and a scalar is one value. An empty vector is a group without columns. Before, coefficient
  extraction read every vector as one column, so these outputs raised `ValueError`, also when a probe batch held
  one point. Results for previously accepted outputs are unchanged.
- Invalid constraint residuals from `normalize_constraint_matrix` and constraint callbacks raise the `ValueError`
  messages of the core output-group rule. The accepted shapes and the results are unchanged.
- Behavior change: Population convergence criteria have one call, `criterion(state, **convergence_options)`.
  `state` is the new frozen record `PopulationState`, exported from `designopt.point`. It holds the one-based
  `iteration` and the eight states `optimum_candidate`, `optimum_candidate_previous`, `optimum_objective_value`,
  `optimum_objective_value_previous`, `population`, `population_previous`, `objective_value_population`,
  and `objective_value_population_previous`. Its arrays are read-only copies.
  `differential_evolution`, `genetic_algorithm`, and `particle_swarm` no longer inspect the criterion's parameter list.
  Before, a criterion with eight positional parameters or an `optimum_candidate` parameter received eight positional
  arguments, and any other criterion received `(values, tolerance, iteration, convergence_options)`.
  Rewrite a compact criterion to read `state.objective_value_population` and `state.iteration`.
  It no longer receives `population_tolerance`, which only the default criterion uses; bind a tolerance with
  `functools.partial` or pass it in `convergence_options`.
  The built-in criteria, now named `population_objective_range` and `best_objective_change`,
  take `state` and the keyword `tolerance`. Results of the default and built-in criteria are unchanged.
- Behavior change: `genetic_algorithm` always calls the crossover callback as
  `crossover_function(parent_one, parent_two, generator, fitness_one=..., fitness_two=..., **crossover_options)`.
  Before, it passed the fitness keywords only when parameter inspection found them.
  A callback that ignores parent fitness must accept the two keywords, for example with `**_`.
  `crossover_options` that contain `fitness_one` or `fitness_two` now raise `ValueError` before any model evaluation.
  Before, the error came at the first crossover. Results of the built-in crossover operators are unchanged.
- Behavior change: `penalty_barrier(..., barrier=True)` reads only `base_optimizer.supports_infinite_objective`.
  `differential_evolution` now sets this attribute to `True`. Before, the method also accepted
  `differential_evolution` and every `functools.partial` of it by identity after unwrapping the partial.
  A wrapper, such as `functools.partial(differential_evolution, ...)`, must now set the attribute itself:
  `solver.supports_infinite_objective = True`. Without it, barrier mode raises `ValueError` before model evaluation.
  Results of accepted barrier runs are unchanged.
- Behavior change: `solve` no longer accepts `call_style="auto"`, and `SolverCallStyle` no longer contains `"auto"`.
  Before, `"auto"` chose a custom-solver call style from the solver's parameter names and count.
  Pass `"problem"` (the default), `"unconstrained"`, `"constrained"`, or `"custom"` explicitly.
- Behavior change: Mapped workflows convert results with the core contract, `designopt.core.coerce_mapping_result`
  and `designopt.core.coerce_evaluation`. See the core README section "Evaluator and mapping results".
  `optimize_quantities_of_interest` now also accepts a bare performance array from `response`.
  A `response` result object other than `MappingResult` raises `TypeError`. Before, an object with `performance_measure`,
  `physical_feasibility_measure`, and `metadata` fields, or with deficit fields such as a `DesignEvaluation`, was accepted.
  `optimize_performance_score` keeps the rejection of measure results. The `TypeError` now names the accepted forms.
  Results for other accepted responses are unchanged.
- Behavior change: Remove the protocols `DeficitEvaluator` and `ResponseMapping` from `designopt.point.workflow_contracts`.
  Use `designopt.core.DesignEvaluator` and `designopt.core.BottomUpMapping`.
  Remove the unused `designopt.point.problem.as_float_array`. `designopt.core.arrays.as_float_array` converts values
  without the finite-value check.
- Behavior change: remove algorithm and plotting resource limits that had no documented need.
  `CoefficientProbeOptions`, `PlotOptions` and `AnimationOptions` no longer accept `resource_policy`.
  `plot_bayesian_progress_1d` no longer accepts `resource_policy`.
  Coefficient recovery no longer rejects more than 128 variables, although it needs only `n + 1` affine probe rows.
  It also no longer rejects callback rows or memory estimates before it calls the model.
  Plots no longer run the shared preflight that raised `OverflowError` for sample, query, pair, panel, figure or memory estimates.
  For progress plots it assumed 1800 x 1500 pixels per panel and rejected 11 variables. A panel has about 500 x 400 pixels.
  Animations and figure saving no longer estimate frame-buffer memory.
  Results for inputs that were accepted before are unchanged.
  Scientific budgets, such as iteration and evaluation budgets, `EvaluationBudget` and `panel_budget`, remain.

- Document the cost and precision of the default `penalty_barrier` subproblem solver, differential evolution,
  and recommend a gradient-based base optimizer for smooth problems. The default is unchanged.
- Fix crashes in linear programs, quadratic programs, SLP and SQP when HiGHS returns a point outside a variable bound by roundoff.
  Snap each coordinate whose violation is within the HiGHS primal feasibility tolerance onto its bound.
  Report the objective, slack and starting point at the snapped point. A larger violation still raises.
- Behavior change: `optimize_performance_score` raises TypeError when the evaluator returns only measure fields.
  Before, it scored those measures as deficits and ranked designs by the wrong quantity.
- Behavior change: steepest descent, conjugate gradient and modified Newton stop as converged after zero iterations
  when the projected descent direction is zero, as quasi-Newton does. Before, they took one zero step first.
  They report `NO_FEASIBLE_STEP` when the line search fails with a zero step. Before, they compared a gradient
  norm with `objective_tolerance`, which has different units. Gradient counts now include every computed gradient.
- Behavior change: `INFEASIBLE` now replaces only a converged status, for every point method.
  A run that stops at its iteration or evaluation budget with an infeasible design keeps that budget status and
  reports `feasible=False`. Before, Bayesian optimization, sampling, pattern search, the SciPy adapters and an
  empty Pareto archive reported `INFEASIBLE`. The accounting layer now makes this verdict once. The duplicate
  final checks in nine methods are gone, so most constrained runs report one constraint evaluation fewer.
- Behavior change: SQP, MMA and SLP evaluate only the objective where they discarded the constraint values.
  Objective-gradient probes, SLP line-search probes and SQP Hessian probes with all multipliers zero
  no longer call the constraint callbacks. The default evaluation options gave those constraint terms
  zero weight, and with zero multipliers the SQP Lagrangian equals the objective. Thus the values are unchanged.
  The SQP merit search and the Lagrangian Hessian with nonzero multipliers still use the residuals.
  Without an evaluation budget, iteration histories, returned points, objectives and statuses are unchanged.
  Reported constraint counts drop, and an `EvaluationBudget` with a constraint limit runs out later
  (point-gradient:PG13 later replaces the per-kind limits with one `total`).
  Such a run therefore stops at a later design, and its budget incumbent can differ.
  With `EvaluationBudget(constraints=25)` on the module docstring example, SQP now stops with the incumbent
  `x = 0.5` instead of `x = 0.04`, and SLP converges instead of stopping.
  Measured on `(x0 - 0.3)**2 + (x1 - 0.7)**2` with `x0 <= 0.8`, `x1 <= 0.9` and `x0 + x1 = 0.8`
  from `(0.5, 0.5)`, each constraint callback received these design rows before and after:
  SQP 172 and 83, MMA 210 and 144, SLP 145 and 58.
  The reported constraint counts, with two callbacks per design, are 344 and 166, 420 and 288, 290 and 116.
  On the module docstring examples, the counts are SQP 77 and 39, MMA 51 and 31, SLP 49 and 20.
  The one-sweep constraint Jacobian at the top of this section lowers these counts further.
- Behavior change: `log_evaluations=True` no longer changes the result of best-feasible selection, now
  `solve(..., return_best_feasible=True)` and formerly part of the SciPy constrained local and pattern-search wrappers.
  Best-feasible selection compares the start, the retained history and the final design, with or without logs.
  Before, every logged objective sample was also a candidate, and its constraints were evaluated again.
  A finite-difference probe could then replace the result. On the constrained Rosenbrock example problem
  (`make_problem("rosenbrock_constrained")` in `examples/simple_examples/point_optimization.py`), the logged SciPy constrained local wrapper
  returned `x0 = 0.5000000149` instead of `0.5` and used 143 instead of 84 constraint rows.
  Selection now evaluates the candidate constraints in one batch. It reuses these residuals for the final-design
  check and for the residual record of a selected design. Unlogged runs use one constraint row fewer,
  or two when a retained design replaces the result. That problem now uses 83 rows with or without logs.

- Explain Gaussian-process scale, mapped bounds, solver starting points, merit contours, and reference-arrow geometry.
  Remove an ignored private convergence input. Preserve constraint-source feasibility tolerances.
- Apply caller population styles through sparse-history plots. Compare displayed populations without fixing scatter order or grouping.
  Name the genetic survivor regression after bounded populations and paired objective values.

- Document exact callback layouts, output-major coefficient shapes, derivative scales, search assumptions, and phase budgets.
  Correct Pareto dominance, mapper outputs, scalarization selection, and recovered-program result meanings.
- Show recorded line-search stages, including Armijo backtracking. Distinguish a failed no-motion fallback from criterion satisfaction.
  Preserve the returned zero-step contract. Use saved iteration identifiers in sparse teaching animations.
- Clarify controlled numerical test expectations and use stable validation tokens. Preserve public plot and history contracts.

- Show default line search and constraint-source tolerances directly in method decisions. Remove private forwarding layers.
  Clarify callbacks, validation, histories, and method theory. Compute plot merits without unused decomposition records.
  Replace incidental sampling and formatting expectations with numerical, feasibility, and ownership checks.

- Validate recovered objective variation independently of a large constant offset.
  Honor callback batch limits during recovery and validation.
- Normalize line interpolation coordinates without changing the physical search.
  Evaluate transformed batch merits without allocating decomposition records that callers discard.
- Preserve the best qualified pattern-search candidate and truthful partial-poll completion signals.
  Stabilize roulette selection, Pareto crowding, and Gaussian-process arithmetic on extreme finite values.
  Calculate exact Pareto ranks without retaining the quadratic dominance graph.
- Replace broadcast mapping-cache comparisons with row indexing. Preserve batch output order and avoid repeated model rows.
  Count completed sequence stages separately from caller-supplied identifiers.
- Expose read-only solver discovery.
  Preserve teaching panels, renderer layouts, and scientific defaults.

- Preserve explicit positive-infinity barrier rejection through nested objective evaluation and native differential evolution.
  Raw objective callbacks still require finite output.
- Add independent logger ownership and scaled quadratic-programming constraint regressions.
  Check objective and constraint plotting context for recovered linear and quadratic problems.
- Use response uncertainty by default for public point Gaussian process (GP) predictions.
  Name latent acquisition uncertainty explicitly.
  Latent uncertainty concerns the modeled function without added observation noise. Acquisition scores select the next evaluation.
  Retain Bayesian design of experiments (DOE) and pre-step evidence when histories omit iterations.
  DOE supplies initial trial designs. Pre-step evidence records the state used to choose a step.
  Validate genetic extension outputs and accepted line multipliers.
  Preserve penalty and Pareto stop reasons and structured quadratic program (QP) infeasibility.
- Keep numerical derivative providers and final stationarity settings consistent within each solve.
  Recover physical-domain coefficients in original coordinates using probe batches.
  Copy nested plotting configuration and preserve unavailable derivative evidence.
  Use literal public traces as controlled drawing test data and retain selected solver integration checks.

- Validate empty constraint matrices while preserving declared output groups.
  Preserve each combined source feasibility tolerance and reject missing objective columns.
  Keep real-valued callback validation in loggers.
  Retain inactive physical deficits in mapping records and supply finite satisfied residuals to the solver.
- Retain affine constraints in linear program (LP) and QP result problems.
  Affine constraints use linear terms plus a constant.
  Recover callback coefficients within declared bounds and preserve fixed coordinates.
  Count coefficient recovery and independent validation work.
  Keep HiGHS solver options separate from Python simplex options.
- Add optional callback row limits covering the full solve, with structured row-limit termination and captured best-design evidence.
  Add initial feasibility recovery from a supplied random seed and accurate SciPy derivative counts.
  Add read-only solver descriptions that import implementations only when selected.
  Importing only on request is lazy loading; the protected description fields are immutable.
  Reject unsupported SciPy differential evolution parallel-worker and combined-batch evaluation modes before model evaluation.
  Use explicit exact equality for value records that contain arrays.
- Require positive violation normalization divisors and ordered output targets.
  Explain inverse penalty factor scaling and scalarizer behavior for one objective column.
  A scalarizer combines objective columns into one minimization score.

- Add Python trust-region Newton and projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) methods.
  Add Nelder-Mead, covariance matrix adaptation evolution strategy (CMA-ES), and augmented Lagrangian methods.
  Add Gauss-Newton and Levenberg-Marquardt methods for residual least-squares problems.
  Each method has its own options, retained decisions, executable explanations, and numerical tests with formula-based references.
  Solver selection checks that the problem belongs to the required family. This selection is dispatch.

- Place each optimizer in its own `methods` module with options, iteration records, mathematical explanations, and executable examples.
  Remove old forwarding modules. Update workspace imports, examples, and application programming interface (API) references.
- Use descriptive result fields: `point`, `objective_value`, `initial_point`, and `initial_objective_value`.
  Require `starting_point` in gradient records.
  Name conjugate gradient coefficients and Armijo controls by their roles. Keep numerical defaults unchanged.
- Record starting coordinates, explicit conjugate gradient restarts, and BFGS update and reset decisions in gradient histories.
  Keep this evidence when histories omit intermediate steps.
- Explain history timing, objective meaning, and the implemented Newton, differential evolution, simplex, and active-set variants.

- Restore independent distribution with the current implementation and tests.

- Make `designopt.point` an independently installable point optimization package.
- Split `designopt.point.plotting` into modules for each plotting domain.
  Limit the package root to entry points, options, and results.
