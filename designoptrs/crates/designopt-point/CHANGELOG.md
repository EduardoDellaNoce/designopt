# Changelog

## Unreleased

### Trajectories for result figures

- Add the module `trajectory` with `PointTrajectory` (iteration numbers, designs, recorded scalars as `Option<f64>`, retained gradients with their origins, and feasibility verdicts), `RetainedGradient`, and the trait `RetainedTrajectory`. `trajectory()` returns the initial design at iteration 0 followed by every retained record, with the record iteration numbers unchanged, so sparse history keeps its gaps. It is implemented for `GradientOptimizationResult`, `OptimizationResult`, `TrustRegionResult`, `LeastSquaresResult`, `NelderMeadResult`, `PatternSearchResult`, and `ConstrainedPatternSearchResult`. It copies values and makes no model call. The figures of `designopt-plotting` read these arrays. Result signal: none.

### Solver derivative controls and finite-difference records (breaking for struct literals)

- Add general derivative stencils to the solver options: `gradient_relative_points` (`LocalOptions`,
  `LimitedMemoryBfgsOptions`, `TrustRegionOptions`, `ConstrainedOptions`), `hessian_relative_points` (`LocalOptions`,
  `TrustRegionOptions`, `SequentialOptions`), and `jacobian_relative_points` (`LeastSquaresOptions`, `ConstrainedOptions`),
  all `Option<Array1<f64>>` with default `None` (the nominal stencils, no change). Offsets run the core
  `StencilDifferentiationPlan` with the known value at the design as its base value. They require the central stencil
  and, for Hessians, `HessianDifferences::ObjectiveFourProbe`; `validate()` returns `InvalidInput` otherwise. Tradeoff:
  more rows per derivative, and the default steps suit the three-point stencils. A constrained general stencil needs
  all its nodes, so a rejected or nonfinite probe makes that derivative unavailable (`NumericalError` in SLP), without
  the one-sided fallback of the nominal sweep. An inactive inequality (negative-infinite base value) keeps a zero row
  only when all its probe values are negative infinity; a finite probe value makes the Jacobian unavailable, as in the
  nominal sweep.
- Add `use_relative_step_size` (default `true`, no change) to the same option records. False uses each step as an
  absolute step at every design, for every finite-difference derivative of the run. Add `typical_x` (default `1.0`, no
  change) to `LeastSquaresOptions` and `ConstrainedOptions`; their steps stay scalar.
- Add `evaluation_batch_size: Option<usize>` (default `None`, one counted batch per sweep, no change). `Some(k)` admits
  and evaluates each consecutive chunk of at most `k` rows separately; a row-batch objective receives each chunk in one
  call. `Some(0)` returns `InvalidInput` ("evaluation_batch_size must be positive when supplied").
  Result signal: with `Some(k)`, batch counts rise, and a run near its row limit can spend the rows that fit.
- Add `retain_derivative_records` (default `false`) and the record fields `GradientIteration::{gradient_record,
  hessian_record}`, `LimitedMemoryBfgsIteration::gradient_record`, `TrustRegionIteration::{gradient_record,
  hessian_record}`, `LeastSquaresIteration::jacobian_record`, and `ConstrainedIteration::{gradient_record,
  constraint_jacobian_record, hessian_record}`, each `Option<StencilDerivativeResult>`. A record keeps the probes,
  outputs, requested offsets and steps, row count, and conditioning of one finite-difference derivative, with empty call
  metadata. Constrained records keep the raw probe residuals, so the column of an inactive inequality holds negative
  infinity. Their conditioning estimate forms no derivative weights, so a far-clipped probe gives an estimate near zero,
  not an error. Penalty and augmented-Lagrangian methods ignore the switch. Records do not change counts or statuses.
- Modified Newton reads its gradient from the Hessian sweep only when the gradient and Hessian offsets are also equal;
  with equal general offsets it evaluates the complete core Hessian plan before the stationarity test. Trust region
  reads it only without offsets.
- The constrained final check uses `typical_x`, `use_relative_step_size`, and `evaluation_batch_size` of
  `ConstrainedOptions` with its nominal central stencil, and reuses the last iteration derivatives only without offsets.
- `FunctionEvaluation` moved to `designopt-core`; `designopt_point::coefficients::FunctionEvaluation` re-exports it,
  so existing paths keep working.

### Coefficient recovery domain and row cap (breaking)

- Add `CoefficientProbeOptions::max_evaluations: Option<usize>` (default `None`, no change). Breaking for struct literals of `CoefficientProbeOptions` that do not end with `..Default::default()`. The field caps the design rows of one operation: the probe rows of one recovery, or the four designs of one validation. Affine recovery needs `n_free + 1` rows and quadratic recovery needs `(n_free + 1) * (n_free + 2) / 2` rows, where `n_free` counts the coordinates with a positive scale. Fixed coordinates, batching, and output columns do not change the count. `extract_affine_coefficients`, `extract_quadratic_coefficients`, `validate_affine_coefficients`, and `validate_quadratic_coefficients` compare their planned rows with the cap after the probe geometry checks and before any callback. A cap below them returns `InvalidInput` with `coefficient recovery needs {required} probe rows, which exceeds max_evaluations ({maximum})` or `coefficient validation needs 4 rows, which exceeds max_evaluations ({maximum})`. An absent recovery callback returns its empty model before the check. With `validate_model`, `recover_linear_program`, `recover_quadratic_program`, `solve_linear_program_callbacks`, and `solve_quadratic_program_callbacks` check the 4 validation rows before their first callback. Their final constraint check row is not capped; any cap that admits a recovery admits it. A partial probe set cannot determine the interpolation equations, so the cap rejects the operation instead of returning an incomplete model. DesignOptPy has the same option and error texts. Before, no total row cap existed.
- Add `CoefficientRecoveryEvidence::bounds: ProgramBounds`, the declared probe domain, with negative and positive infinity for absent probe bounds. Breaking for struct literals of `CoefficientRecoveryEvidence`. The callback program routes report the inherited program bounds. With `center` and `scale`, the evidence now holds the full probe geometry: probe options built from these three fields reproduce the same probe rows. The geometry holds `4 * dimension` floats and does not depend on `retain_probes`. Before, the probe bounds stayed private. DesignOptPy reports the same values in `ProbeGeometry`. No result signal changes under the defaults.

### Constrained solver evidence and retention (breaking)

- Add `ActiveSetOptions::lagrange_tolerance` (default `1e-10`, no change with the default tolerances). It is the multiplier-sign tolerance of the active-set QP: at a stationary working-set point, an active inequality is released when its negative multiplier contribution exceeds this value times the gradient-balance terms of a coordinate. Both release tests use it, the small-step test and the test of a represented endpoint after a shortened blocking step. `optimality_tolerance` keeps the KKT residual and gap checks of the final certificate. Before, the multiplier-sign test used `optimality_tolerance`. `validate` rejects a zero, negative, or nonfinite value with `lagrange_tolerance must be finite and positive`. DesignOptPy has the same option. Result signal: for callers that set a non-default `optimality_tolerance`, the multiplier-sign test now uses `lagrange_tolerance`; set it to the old `optimality_tolerance` value to keep the previous release decisions. A changed release decision can change the working set, the iteration count, the point, and the status.
- Add `ConstrainedIteration::augmented_lagrangian: Option<AugmentedLagrangianDiagnostics>` (breaking for struct literals of `ConstrainedIteration`). Every augmented-Lagrangian record now keeps `starting_point` (the previous outer endpoint, or the initial design), `starting_inequality_multipliers` and `starting_equality_multipliers` (the multipliers that its subproblem held fixed), and `progress_measure` (`max(max|h|, max|max(c, -lambda_start / p)|)`, which the penalty-growth rule compares with the previous value). With the endpoint, the updated multipliers, and `penalty_parameter`, these values explain each penalty decision. Before, the solver used the progress measure only internally. Every other method sets the field to `None`. DesignOptPy keeps the same four values in `AugmentedLagrangianIteration`. Results, statuses, and counts do not change.

### Population constraint selection, sampling, and records (breaking)

- Add `population::ConstraintSelection` (`FeasibleFirst`, the default, and `ScalarMerit`, with `as_str` and exact `from_name` names `feasible-first` and `scalar-merit`) and `PopulationFeasibilityOptions::constraint_selection` (default `FeasibleFirst`, no change). `ScalarMerit` ranks two designs by their merit only in the domain differential evolution, particle swarm, genetic algorithm, and CMA-ES, as DesignOptPy `constraint_selection="scalar-merit"` does: replacements, swarm memories, the incumbent, the spread and singleton tests, the genetic fitness (also a custom fitness callback), the genetic `NoFiniteCandidate` tests, and the CMA-ES parents read the merit, and no convergence test waits for a physically feasible population. The constraints still qualify the returned design. Without constraints both modes give the same run. Direct sampling and Pareto search reject `ScalarMerit`, and `ScalarMerit` rejects `InfeasibleObjectiveEvaluation::Skip`, with input errors before any callback. Tradeoff: scalar-merit can return an infeasible design with a lower objective, and agreement among infeasible designs can stop it.
- Add `FeasiblePopulationCandidate::merit`, the scalar that `ScalarMerit` ranks. No merit term exists yet, so it equals `objective_value`, except positive infinity for a residual that rejects the design. Add `best_merit`, the lowest-merit observation, to `FeasiblePopulationIteration` and `FeasiblePopulationResult`; it selects `point` under `ScalarMerit`. `objective_value` stays the original objective in both modes.
- Result signal: under `ScalarMerit`, `success` is true for a convergence stop with a physically feasible returned point and a finite objective, without a condition on the other members, as in DesignOptPy. A convergence stop at an infeasible point reports `public_status() == Infeasible`. Under `FeasibleFirst`, every result is bit-identical.
- Result signal: under `FeasibleFirst` with the default `InfeasibleSpreadPolicy::ContinueSearch`, a true custom convergence decision (`PopulationCallbacks::convergence`) no longer stops a population that has a physically infeasible member, in the domain differential evolution, particle swarm, genetic algorithm, and CMA-ES. The callback still runs after every generation, and the run continues to another stop, so its `solver_status`, `status`, `n_iterations`, `counts`, returned `point`, and `success` can change. This is the gate of the default tests and of DesignOptPy. Runs without constraints, runs whose members are all physically feasible at the decision, and `StopWithEvidence` runs do not change.
- Add `initial_rng_state: Option<ChaCha8Rng>` to `PopulationResult`, `FeasiblePopulationResult`, `ParetoResult`, and `FeasibleParetoResult`, as DesignOptPy and `designopt-sso` record `initial_rng_state`. It is a copy of the caller's generator after input validation and before the first draw, when the generator is a `ChaCha8Rng`; a clone of it, with the same inputs, options, and deterministic callbacks, repeats the run. Another generator type gives `None`, because the generic interface cannot copy its state, and direct sampling of explicit points gives `None`, because it draws nothing. Breaking: every population and Pareto entry point (`differential_evolution`, `particle_swarm`, `particle_swarm_with_velocity_sampling`, `genetic_algorithm`, `covariance_matrix_adaptation`, `brute_force_sampling`, `pareto_search`, and each `_with_domain` and `_with_callbacks` form) takes `rng: &mut (impl Rng + 'static)`, so a generator type that borrows data no longer compiles there. Numerical results do not change.

### Workflows and evaluation policies

- Add the public module `merit` with `EvaluationOptions`, `ObjectiveEvaluator`, and `ObjectiveEvaluation` (also root re-exports), the `Scalarizer` callback, and the default policy functions `squared_inequality_penalty`, `squared_equality_penalty`, `logarithmic_barrier`, and `inverse_barrier`. The evaluator composes a scalarized objective with Lagrange, merit-weight, penalty, and barrier terms, with the field names and the formula of the DesignOptPy `ObjectiveEvaluator`. `evaluate` returns one decomposition record per design; `values` runs no policy at `penalty_constant == 0`. A scalarized value must be finite: a default row sum of finite columns that overflows is an `Evaluation` error, as in DesignOptPy. The evaluator implements `Objective`, so every scalar solver can minimize the merit. Existing solvers and `PenaltyFunction` do not change.
- Add the public module `workflow` with `solve`, `PointProblem`, `PointSolver` (the DesignOptPy solver names, SQP by default), `PopulationSolver`, `SamplingSolver`, `ParetoSolver`, `CustomSolver`, `SolverSelection`, the result envelope `SolveResult` with `SolverDetails`, and `WorkflowOptions`. `solve` checks every input before any callback, holds one evaluation budget for all phases and policy checks, and copies the shared fields of each native result into the envelope; the native record stays in `details`. See `WORKFLOWS.md`.
- Add the workflow policies of DesignOptPy `solve`: `log_evaluations` and `log_history_limit` (evaluation logs that change no design and no count), `return_best_feasible` and `reuse_history_residuals` (the best feasible design among the start, the retained history, and the final design; a replacement reports `BestFeasibleSelected`, `success == false`, and keeps `solver_status`), and `refinement` (a second native solver from the returned design, with both phase results and `returned_phase`). The native residual reuse also covers constrained, pattern-search, and population records, so its constraint counts can be lower than in DesignOptPy. A custom solver gets counted callbacks and the remaining budget, and `solve` qualifies its returned design. After the phase selection, `solve` qualifies the returned design of a two-phase solve once more, as the DesignOptPy workflow boundary does: under a finite budget, the verified observations of that design from both phases decide when they all agree; disagreeing observations (a noisy or stateful model), no observation, or an unlimited budget give one counted constraint query. A budget denial of the best-feasible candidate batch is an `Evaluation` error, as DesignOptPy raises `EvaluationBudgetExceededError` there.
- Add `validate()` to `ParticleSwarmOptions`, `GeneticAlgorithmOptions`, `CovarianceMatrixAdaptationOptions`, and `BruteForceOptions`. Each rejects the controls that need no box, with the messages of its solver, so `solve` checks the options of every phase, the refinement phase included, before any callback. The solvers do not change. `solve` also rejects, before any callback and with the messages of the domain solvers, the values that the domain form always rejects: `ConstraintSelection::ScalarMerit` for sampling, `ScalarMerit` together with `InfeasibleObjectiveEvaluation::Skip` for DE, PSO, GA, and CMA-ES, `GeneticAlgorithmOptions::reuse_equal_designs`, `InfeasibleObjectiveEvaluation::Skip` for GA and CMA-ES, and more start rows than `BruteForceOptions::max_evaluations` for sampling without explicit points.
- Add the evaluation loggers `workflow::ObjectiveLogger` and `workflow::ConstraintLogger` with the logs `ObjectiveLog` and `ConstraintLog` (`inputs`, `values`, `number_of_calls`, `number_of_evaluations`, `truncated`). A call counts before its callback runs, so a failed call stays counted; only successful calls enter the history.
- Add the mapped workflows `workflow::optimize_quantities_of_interest`, `optimize_quantities_of_interest_pareto`, and `optimize_performance_score`, with `QuantityMappers`, `MappedOptions`, `ResponseRetention`, `ResponseRecord`, `MappedOptimizationResult`, and `MappedParetoResult`. Rejected rows get finite placeholders and a rejection inequality, a shared least-recently-used response cache reuses only identical requests, and the final check of the returned design reads its raw response (fresh in noisy mode). This removes the README statement that generic mapped workflow wrappers are not available.
- The rustdoc of `population::MultiObjective` now states that the trait returns one or more objectives and that Pareto search requires two or more.

### Portable toolchain instructions (documentation)

- The local qualification commands of `population.md` add `%USERPROFILE%\.cargo\bin`, where the rustup installer puts
  `cargo`, to `PATH` instead of a personal folder. They no longer set `CARGO_TARGET_DIR`, mark the repository-local
  `CARGO_HOME` as optional, and state that `--offline` needs every dependency in the selected cache.
- `README.md`, `SCALARIZATION.md`, and `population.md` name new `.artifacts` folders by the pattern
  `YYYY-MM-DD<-HH-MM-SS>_descriptive-name` instead of a fixed dated `.artifacts` folder.
  `programming.md` no longer points to historical logs in disposable `.artifacts` folders. Code and results do not change.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Add `PopulationFeasibilityOptions::infeasible_objective` (default `InfeasibleObjectiveEvaluation::Evaluate`, no change). `Skip` evaluates the constraints first and skips the objective at a design whose residuals violate their tolerances, in differential evolution, particle swarm, and direct sampling with a domain. A skipped design has `objective_value: None` and the new flag `FeasiblePopulationCandidate::objective_skipped`. Result signal under `Skip`: `counts.objective`, budget stops, `best_objective`, and the objective tie-break between infeasible designs change. The genetic algorithm and CMA-ES reject `Skip` with an input error, because they select among finite objectives.
- Fix the rustdoc of `differential_evolution_with_domain` and `brute_force_sampling_with_domain`: by default the objective runs before the constraints.
- Compute `pareto_hypervolume` on index lists over one distance buffer. Each slicing depth keeps its cross-section as an insertion-sorted list, and the two-objective sweep drops rows that cannot raise the staircase. Values are bit-identical. A three-objective front of 1000 rows takes 0.23 ms instead of 59 ms.
- `PopulationFeasibilityOptions::infeasible_objective = Skip` also applies to `pareto_search_with_domain`: the vector objective runs only at designs that meet the constraints. A skipped design has `objectives: None` and the new flag `FeasibleParetoCandidate::objective_skipped`, which differs from an invalid vector. Result signal under `Skip`: `counts.objective`, budget stops, and `objective_count` change, and a nonfinite objective at an infeasible design raises no error.
- Add `PopulationFeasibilityOptions::reuse_equal_designs` (default false, no change). The domain population solvers and Pareto search then reuse the stored observation of an equal projected design, without a callback or a budget row. `FeasiblePopulationResult::reused_evaluations` and `FeasibleParetoResult::reused_evaluations` count the reused designs. Result signal under the option: callback counts fall and a budget-limited run continues further. The reuse assumes deterministic models.
- CMA-ES carries the floored eigensystem of each covariance update to the next generation and applies the inverse square root by two matrix-vector products. Each generation now runs one eigendecomposition instead of two and two dense products instead of six; at 100 free coordinates a run is about 2.5 times faster. Result signal: seeded runs differ in the last bits after the first generation, so a borderline convergence decision can change. The loop-start `NumericalError` for a failed decomposition of the rebuilt covariance no longer occurs.
- Compute the Pareto archive change from the rows that the merge removed or inserted, instead of all archive pairs. Values are bit-identical. A generation that leaves a 1000-row archive unchanged no longer costs 2 million distance terms.
- Direct sampling copies the processed rows for a batch record only when a record keeps them, and only once. Records do not change. With history off, 100,000 samples take 0.03 s instead of 0.93 s.
- Pareto search reuses the last hypervolume when a generation adds no archive row, and after a final check that rejects no row. Values do not change.
- Pareto search builds the archive objective matrix only when a hypervolume target is set, and builds it once per generation. Results do not change.
- Add `hypervolume::HypervolumeOptions` and `pareto_hypervolume_with_options`. The option `remove_dominated_rows` (default false) removes the rows whose box another row contains before the slicing. The measure is the same in exact arithmetic; the value can differ in the last bits, and a removed row cannot make the value unavailable. `pareto_hypervolume` keeps every row.
- Add `ParetoProblem::verify_final_archive` (default true, no change). When false, the constrained Pareto search returns the observed archive with its search residuals and skips the final constraint call per archive row. Result signal under the option: `counts.constraints` falls by the archive size, `archive_verification_complete` is false, the new result field `FeasibleParetoResult::verify_final_archive` is false, and `final_hypervolume` is the last search value.
- Pareto search keeps the survivor ranks of the combined ranking for the next tournament and computes only their crowding again. Ranking and crowding borrow the objective vectors. Results do not change.
- Domain population solvers copy the previous population only for a custom convergence callback, and Pareto search moves its survivors instead of copying them. Results do not change.
- Under `PopulationFeasibilityOptions::reuse_equal_designs`, the domain genetic algorithm also reuses the observations of equal siblings and of earlier generations, and marks those rows in `evaluation_is_reused`. The default reuse rule (generation-start rows only) does not change.
- The genetic algorithms find the equal generation-start row of each changed proposal with a map instead of a scan. Reuse does not change. At 10,000 members the lookup takes 4 ms instead of 0.36 s per generation; at 40 members it is a few microseconds slower.
- Result signal: the MMA subproblem Newton step eliminates the smaller diagonal block (Schur complement) and solves a `min(n, m)`-square system with LU instead of the dense `(n+m)`-square system. `MmaSubproblemResult::iterations`, `residual_norm`, and a borderline subproblem success can change at rounding level. With 200 free coordinates and 5 soft rows a subproblem takes about 1 ms instead of 40 ms.
- Result signal: `solve_linear_program` removes the equations and weights of rows with a basic slack before the dual SVD; the weight of such a row is exactly zero. The cutoff keeps the factor of all model rows. Multipliers, `evidence.dual_lower_bound`, infeasibility certificates, and a borderline `Optimal` or `NumericalError` can change at rounding level. A box-bounded vertex-distance program with 200 variables solves about 1.8 times faster.
- Add `ConstrainedOptions::difference_scheme` (default `DifferenceScheme::Central`, no change). `DifferenceScheme::OneSided` uses one probe per free coordinate in the derivative sweeps of SLP, SQP, and MMA iterations, in analytic merit gradients of inner solves, and in the barrier step adaptation, so a sweep costs about half the rows. The final stationarity checks and their threshold gradients keep central differences. Tradeoff: the truncation error is `O(h)`, so use `gradient_step` and `jacobian_step` near `1.5e-8`; iterates, iteration counts, and a status near a tolerance can change.
- Add `SequentialOptions::armijo_line_search` (default `None`, no change). `Some` selects Armijo backtracking for the native SQP merit search, with the directional derivative of the L1 merit model as its slope, so an improving full step costs one merit sample instead of about nine. Tradeoff: backtracking accepts a sufficient decrease instead of the golden-section interval minimum, so steps, iteration counts, and statuses can change; with exact Hessians a run can end `Stalled` where golden section converges.
- Simplex pivots write into a reused second buffer instead of cloning the whole tableau, and tableau column and row removals no longer copy it. Results are bit-identical.
- The active-set QP computes one orthonormal row basis per iteration for its tangent basis and its blocking-row test, grows the initial working-set basis row by row, and projects in place. Results are bit-identical.
- Result signal: the active-set QP takes the reduced Newton step from a Cholesky factorization when a shifted Cholesky factorization certifies clearly positive reduced curvature; otherwise it keeps the eigenvector path with its per-direction checks. Steps change at rounding level, so iteration counts and a borderline `Optimal` or `NumericalError` result can change.
- Result signal: SLP solves the violation-only elastic LP only in a trial whose weighted step leaves linearized violation above the tolerance. Steps and weights do not change. `counts.subproblems` drops (42 to 25 LPs on a 10-variable test), a custom `linear_solver` receives fewer calls, and a failure of the skipped LP no longer stops the run with `NumericalError`.
- Result signal: SQP takes the endpoint of an accepted native merit search from its last sample instead of evaluating it again. `counts.objective` and `counts.constraints` drop by one per accepted step, so a budget stop can occur later. A custom `line_search` endpoint is still evaluated again.
- The QP checks its quadratic once per solve, and the convexity check and the SQP curvature shift compute eigenvalues without eigenvectors. Results are bit-identical.
- `solve_linear_program` marks `active_inequalities` without building dense bound rows, and the active-set ratio test uses a working-set mask. Results are identical.
- Result signal: the barrier step adaptation estimates only the inequality Jacobian. In a barrier run with a gradient-based inner solver, `counts.objective` drops by up to `2n` rows (or `analytic_gradient` by one) and `counts.gradient` by one per outer iteration.
- Result signal: the MMA interior-point loop computes pole distances, weighted coefficients, and approximated rows once per state, keeps only the equality rows as affine rows, and uses a scaled sum of squares for the backtracking residual norm (with the infinity and NaN results of `hypot`). Newton iterates, the number of halvings, and `residual_norm` can change at rounding level.
- MMA builds its physical-order coefficient diagnostics only for retained history or a progress callback, and moves its coefficients into the subproblem instead of copying them. Results are identical.
- Derivative, Hessian, and merit batches no longer copy each probe row into an owned observation. Results are identical.
- Result signal: without multipliers, a start gradient, and an evaluation budget (exterior penalty), the final feasible-direction check runs its LP first and estimates the start gradient only when the measure exceeds the unscaled threshold. A pass then reports the unscaled `stationarity_threshold`, and `counts.objective`, `counts.gradient`, and `analytic_gradient` drop. With `max_evaluations` set the order does not change.
- Add `FirstDerivativeStencil` (`Central` default, `Forward` opt-in) and `DEFAULT_FORWARD_GRADIENT_STEP` (`sqrt(EPSILON)`). `LocalOptions`, `LimitedMemoryBfgsOptions` and `TrustRegionOptions` gain `gradient_stencil`, and `LeastSquaresOptions` gains `jacobian_stencil`. A forward gradient or Jacobian reuses the known center and evaluates one probe per free coordinate instead of two, and uses the backward form at an upper face. Its truncation error is O(h). The default does not change.
- Add `HessianDifferences` with `ObjectiveTwoProbe` for `LocalOptions::hessian_differences` (modified Newton) and `TrustRegionOptions::hessian_differences`. For two central stencils it uses two mixed probes per coordinate pair and reuses the axial samples: about n^2+n rows per Hessian instead of 2n^2. It is second-order accurate with a different error constant (extra term h_i h_j f_iijj/4) and more rounding noise. `ObjectiveFourProbe` stays the default. The default does not change.
- Add `NelderMeadOptions::defer_constraints` (default false). The search reads only objective values. With the switch, constraints are evaluated once, at the returned vertex, with one reserved row, instead of with every design. Result signal when enabled: constraint counts and budget stops change, and a constraint error at a trial is no longer seen. The default does not change.
- Levenberg-Marquardt computes the Jacobian rank from singular values only and reuses it for rejected trials. Result signal: the reported `jacobian_rank` can differ only when a singular value lies within the last-bit difference of the rank cutoff; damped steps are unchanged.
- Add `LevenbergMarquardtOptions::closed_form_damped_steps` (default false). One SVD of the Jacobian serves every damped trial, `p = -V diag(s/(s^2+mu)) U^T r`, so a rejected trial costs O(m n) instead of a new decomposition. The step inherits the accuracy of that SVD. For ill-conditioned Jacobians it can differ from the augmented solve by much more than rounding.
- Result signal: with equal gradient and Hessian steps and no derivative callbacks, `trust_region` reads the gradient from the axial Hessian samples, so each new design saves 2n objective rows. Modified Newton's shared stencil tests stationarity before the mixed Hessian samples, so its final pass saves 2n(n-1) rows. Derivative values do not change. Objective row and batch counts, the Hessian count of the final modified-Newton pass, and budget stops can change.
- Add `LocalOptions::adaptive_initial_step` (default false): after the first iteration, a native line search starts at `1.01 * 2 * (f_k - f_(k-1)) / (g_k^T d_k)`, capped at `initial_step` for quasi-Newton and modified Newton. Add `LimitedMemoryBfgsOptions::adaptive_initial_step` (default false): a search with an empty memory starts at `min(1, 1/||d||)`. The sample positions and the path change when enabled. The default does not change.
- Add `NelderMeadOptions::rank_check_interval` (default 1, every update). A larger interval skips the O(d^3) singular-value rank check on intermediate updates. Result signal when larger than one: a collapsed simplex can wait up to `interval - 1` updates for its rebuild, so the operation history and the path can change. The default does not change.
- Add `LimitedMemoryBfgsOptions::retain_memory` (default true). False leaves `LimitedMemoryBfgsIteration::memory` empty, so a retained record no longer copies up to `memory_size` pairs of two n-vectors. The default does not change.
- Add `HessianDifferences::GradientDifferences` for modified Newton and trust region. Each Hessian column is a central difference of the supplied gradient callback, and the matrix is averaged with its transpose. One Hessian costs 2n gradient calls and no objective rows. Each probe counts as an analytic gradient attempt. The option requires a gradient callback and is off by default.
- Result signal: a golden-section search whose final interpolated step equals an already sampled step reuses that sample instead of calling the objective again. `n_evaluations` and objective counts drop by one in those searches, so budget stops can move.
- Add `GoldenSectionOptions::reuse_bracket_middle` (default false). A valid three-point bracket is sectioned from its sampled middle with one new golden point per iteration, which saves the first sectioning row. The sample positions and the selected step change when enabled. The default does not change.
- Result signal: native line searches inside the gradient methods, projected L-BFGS and Gauss-Newton snap trial points to reached faces exactly as the solver endpoint, so an accepted trial needs no second evaluation. Trial designs move by a few rounding units near faces, so values and counts can change. The public `golden_section_search` and `backtracking_search` are unchanged.
- Add `PatternSearchOptions::reuse_poll_values` (default false). An exactly repeated poll design, such as a candidate clipped to the same bound in successive polls, reuses its stored value (constrained: objective and residuals) without callbacks. Records gain `n_reused_values`. Result signal when enabled: counts and budget stops change, and a nondeterministic model is not sampled again. The default does not change.
- Add `BacktrackingOptions::line_slope_estimate` (default false). `backtracking_search` without a directional derivative then estimates the slope with two probes along the line instead of a full 2n-row gradient, and falls back to the gradient on a degenerate segment. An Armijo decision at its margin can change when enabled. The default does not change.
- Result signal: `finite_difference_gradient` and `finite_difference_jacobian` without a known center no longer evaluate the center for central stencils, whose center weight is zero. One-sided stencils near a face and a sweep without probes still evaluate it. The callback count per call drops by one, and central entries can change in the last digit.
- Generate pattern-search poll candidates in their lexicographic order directly and build each candidate only when it is evaluated. Results, order, and seeded shuffles are unchanged.
- Store `rho` and the initial inverse scale with each L-BFGS pair and apply both two-loop updates in place. Results are unchanged.
- Build a least-squares iteration record only when history is retained or a progress callback observes it. Results are unchanged.
- Result signal: the quasi-Newton active-set direction applies the Schur complement of the inverse matrix to the free gradient with vectors instead of forming the reduced matrix. The direction is the same in exact arithmetic, but last-bit differences can change iterates, counts, and a status near a tolerance.
- Compute the row-independent powers of `perm0db` and `permdb` once per call. Values are unchanged.
- Drop the oldest retained history record in constant time when `history_limit` is set, for the gradient methods, projected L-BFGS, least squares, trust region, Nelder-Mead, and both pattern searches. Retained records are unchanged.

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
- Added optional row-batch callbacks. `Objective`, `population::MultiObjective`, and `constrained::ConstraintCallback` gain `accepts_row_batches` (default false) and `evaluate_rows` (default: one `evaluate` per row), with the adapters `RowBatchObjective`, `population::RowBatchMultiObjective`, and `constrained::RowBatchConstraints`. When a callback accepts row batches, each population initialization, generation, sampling batch, and Pareto offspring batch (scalar, Pareto, and domain methods) is one call. Result signal on this opt-in path only: `objective_batches` and `constraint_batches` count calls, not rows; the whole batch runs before any value is checked, so error paths count all rows of the batch; domain methods evaluate all objective rows of a batch before its constraint rows. The default keeps every output bit-identical.
- Finite-difference gradient, Hessian, and Jacobian stencils and Nelder-Mead vertex batches send all their rows in one call to an objective (and residual callback) that accepts row batches. Result signal on this opt-in path only: `objective_batches` falls to one per stencil; a failing probe no longer stops the later probes of its stencil. Counted single-design evaluation borrows the design (no copy; no behavior change).
- Constrained solvers send each admitted objective and residual channel batch in one call to callbacks that accept row batches: derivative stencils of SLP, SQP and MMA, SQP Hessian sweeps, inner differential-evolution generations and inner polls of penalty, barrier and augmented Lagrangian, and feasible-start recovery batches. Added `NonlinearConstraints::accepts_row_batches` and `NonlinearConstraints::evaluate_rows`. Result signal on this opt-in path only: `objective_batches` and `constraint_batches` count calls; all objective rows of a batch run before its constraint rows; an inner merit generation is admitted as a whole, so under a binding budget its row counts can differ (the outer status and design stay the same).
- With `complete_poll`, pattern search sends the candidates of one poll that need a callback in one call to an objective that accepts row batches; the constrained search sends all objective rows of the poll, then all constraint rows. The admitted prefix fits the remaining budget, so the same leading candidates are evaluated. Result signal on this opt-in path only: `objective_batches` and `constraint_batches` fall to one per poll and channel.
- Added `ConstrainedPatternSearchOptions::skip_ruled_out_constraints` (default false). When true and the incumbent is feasible, a poll candidate whose objective is not below `incumbent - objective_tolerance` gets no constraint callback. Result signal when enabled: `counts.constraints` and `constraint_batches` fall (about 55 to 70 percent in a small test), budget stops come later, `rejected_evaluations` misses residual rejections of skipped candidates, and `reuse_poll_values` stores no skipped candidate; the selected designs stay the same while no budget binds. Changed: `ConstrainedPollEvaluation::constraints`, `violation`, and `feasible` are now `Option`, None only for a skipped candidate.
- Add `HypervolumeOptions::workers` (default `WorkerCount::ONE`). With four or more objectives, `pareto_hypervolume_with_options` computes the top-level slices on up to `workers` threads and adds their volumes in slice order. The value and the unavailable signal are the same, bit for bit, for any worker count. Two and three objectives, and fronts below about 2^20 estimated row visits (fewer than 185 rows of four objectives or 71 of five), stay serial.
- Result signal: each direct-sampling batch record (`brute_force_sampling`, `brute_force_sampling_with_domain`, `brute_force_sampling_with_callbacks`, and the bindings) keeps in `population` only the rows of its own batch, no earlier rows. The records together hold every evaluated sample exactly once, so history memory grows linearly with the sample count (100,000 instead of about 1.6e7 retained rows at 1e5 samples). The record checks `population_spread_satisfied` and `all_physical_feasible` still read every evaluated row.
- Add `HypervolumeOptions::dimension_sweep` (default `false`): measure every three-objective cross-section by an incremental dimension sweep, O(n log n) for three objectives and about n^(m-2) log n for m objectives. The value is unavailable when any positive added or removed area term is below `f64::MIN_POSITIVE`. Tradeoff: the area is summed in another order, so the last bits can differ and a hypervolume-target stop at the boundary can change. The default slicing is unchanged.
- `HypervolumeOptions::dimension_sweep` also returns `None` when a positive removed staircase term rounds to zero, as the unavailable rule requires.
- Result signal: `pareto_search` and `pareto_search_with_domain` compare the hypervolume reference-point length with the first evaluated objective vector and return the input error there. A constrained run whose archive stays empty now returns this input error instead of a normal result with hypervolume 0; an unconstrained run fails after one objective call instead of after the whole initial population.
- Add `HypervolumeOptions::remove_contained_section_rows` (default `false`): remove the rows that another row contains from every cross-section at every slicing depth, and reuse the last cross-section measure while its row list does not change. Tradeoff: the measure is exact, but the sums have other terms, so the last bits can differ and a target stop at the boundary can change; a removed row cannot make the value unavailable, so a value can appear where the default gives `None`. With `workers` above one the value stays the same bit for bit. The default slicing is unchanged.
- Interface: `SequentialOptions::line_search_options` is now `LineSearchOptions` (`GoldenSection`, `Armijo`), default `LineSearchOptions::GoldenSection(GoldenSectionOptions::default())`, so results do not change. `SequentialOptions::armijo_line_search` is removed; select `LineSearchOptions::Armijo(BacktrackingOptions)` instead. Bridge and Python: `line_search_options` takes the nested line-search record of `LocalOptions.line_search` (`kind` `golden-section`, the default, or `backtracking_search`).
- Add `PenaltyOptions::reuse_observations` and `AugmentedLagrangianOptions::reuse_observations` (default `true`): answer the one-row inner start request at the accepted design and an exactly known inner endpoint (equal to the accepted design, the latest observation, or the lowest-merit inner row) from stored observations. Result signal: penalty, barrier and augmented-Lagrangian runs report fewer objective and constraint rows (up to two of each per outer iteration), and a budget-limited run can continue further. Inner results and merit-row counts do not change. The reuse assumes a deterministic model; set the option to `false` for a model that can change between calls. Bridge and Python: `reuse_observations` in the penalty, barrier and augmented-Lagrangian options.
- `reuse_observations` also answers the one-row start request of a custom inner optimizer at the accepted design from the accepted observation. Result signal: such runs report one objective row and one constraint row fewer per outer iteration when the optimizer evaluates its initial point; the custom merit rows still count the request.
- Result signal: after a zero step, or an SQP merit search rejected at step zero, the final stationarity check of SLP and SQP reuses the central derivatives of the last iteration instead of sweeping them again at the same design. Such runs report about 2n fewer objective rows, 2n fewer constraint rows, and one fewer `counts.gradient` sweep; a budget-limited run can end with another termination (designopt-sso: the family cost-search test allowance moves from 12 to 10 evaluations to keep its budget path).
- Result signal: `NonlinearConstraints::bound_only` is checked once at the start of a solve: the first residual request calls the callback, counts one constraint row, and validates the empty widths; later requests, also the fresh final check, use empty residuals without a call or a budget reservation. `counts.constraints` of a bound-only SQP run becomes 1, a finite `max_evaluations` lasts longer, and the designopt-sso family search with exact box bounds reports fewer evaluations and cancel polls. A callback that would return rows only later is no longer detected.
- Add `ParetoSearchOptions::hypervolume_options` (default `HypervolumeOptions::default()`: exact slicing on one thread): the `workers`, `remove_dominated_rows`, `remove_contained_section_rows` and `dimension_sweep` controls of the target hypervolume of `pareto_search` and `pareto_search_with_domain`. `workers` changes only the run time. Bridge and Python: `hypervolume_options` record/dict in the Pareto options; `workers` must be at least one.
- Add `LeastSquaresOptions::retain_derivatives` (default `true`). Interface: `LeastSquaresIteration::jacobian` is now `Option<Array2<f64>>`, `None` when the switch is off. The solver path, counts and status do not change. Bridge and Python: `retain_derivatives` in the least-squares options; record `jacobian` can be `None`.
- With `history_limit` set, constrained and population solvers drop the oldest retained record in constant time. The records do not change.
- Add `GeneticAlgorithmOptions::reuse_equal_designs` (default `false`): the scalar `genetic_algorithm` reuses the observation of every design evaluated earlier in the run and of an equal earlier sibling, marked in `evaluation_is_reused`. Result signal with the switch on: fewer objective calls; a budget-limited run continues further. The domain genetic algorithm rejects the switch and reads `PopulationFeasibilityOptions::reuse_equal_designs`. Bridge and Python: `reuse_equal_designs` in the genetic-algorithm options.
- `solve_linear_program` uses a pivot tolerance. A tableau entry at or below `1e-11` times the largest magnitude of its column counts as zero: it cannot block the entering column or become a pivot, and it does not enter a recession ray. Phase I skips a column without a blocking row instead of proposing a rounding ray. A leaving row whose right-hand side rounding moved below zero leaves at zero. Result signal: fewer `NumericalError` results. On 4000 synthetic barycentric distance programs per family, `NumericalError` fell from 1101 to 0 (targets in convex position, sources near a vertex) and from 761 to 0 (grid or uniform points). On random general programs, it fell from 207 to 174 (32 more `Unbounded`, 2 more `Optimal`). No `Optimal` result became an error, and the objectives of programs that both versions solve agree within 7e-10. One random general program with free coordinates changed from `Unbounded` to `NumericalError`: its earlier ray came from an origin near 1e17 after a rounding-level pivot. Pivot counts, pivot history, the returned vertex among equal optima, and messages can change. The message 'Phase I proposed a ray ...' no longer occurs. DesignOptPy `simplex` has no pivot tolerance yet.
- `solve_linear_program` writes no tableau row for a finite upper bound that one caller row implies (exact check: all nonzero coefficients positive on coordinates with finite lower bounds, and `a[k] * upper[k] + sum(a[j] * lower[j], j != k) - b >= 0`). The weights `w >= 0`, `sum(w) = 1` of a barycentric distance program thus need no bound rows: 4000 distance programs take 0.52 s instead of 1.28 s, and 200 programs with 200 vertices take 0.32 s instead of 11.2 s. Result signal: pivot counts, `ProgramIteration::basis` column indices, and the returned vertex among equal optima can change. `upper_bound_multipliers` is zero for an implied bound, and the implying row carries its multiplier. No status changed in the comparison.
- When the guarded (pivot-tolerance) run returns `NumericalError`, `solve_linear_program` runs the plain textbook tableau once and keeps its result when it is `Optimal`, `Unbounded`, or `Infeasible`, so a true small blocking entry that the tolerance hides no longer turns an exactly solvable program into an error (example: `min -x` with `2^-40 x + y <= 1`, `-x + y <= 0`, `x, y >= 0` is `Optimal` at `x = 2^40`). Result signal: with a plain result, `n_iterations` counts the pivots of both runs, and the message names both runs; a program that both runs fail costs about two solves. On 4000 seeded programs per family, the distance, stationarity, Chebyshev, nonnegative-row and general families keep their guarded results bit for bit, and no earlier `Optimal` result is lost.
- Result signal: a guarded-tableau result of solve_linear_program is Optimal only when every caller row also holds within feasibility_tolerance times the row's own scale abs(b) + abs(A)*abs(x). This caps the width-scaled row allowance abs(b) + abs(A)*(abs(x)+s) for the Optimal decision. A guarded point that fails this check now gives NumericalError with the message "The guarded basis passed the endpoint checks, but its point violates a caller row by more than the feasibility tolerance times the row's own scale.", and the plain fallback tableau runs. A plain result keeps the width-scaled allowance. `feasible` and evidence.primal_residual keep the width-scaled allowance in both runs. Every caller of solve_linear_program sees this tighter Optimal: region geometry and cut lifecycle, family polyhedral tests, SLP and feasible-direction subproblems, and QP feasibility repair. On 4000 seeded programs per family, the distance, stationarity, Chebyshev, nonnegative-row and general families keep their results bit for bit. On exact binary programs over 46 binades: guarded Optimal results at a row violated by more than 1e-9 of its own scale drop from 92 to 0; earlier-Infeasible -> Optimal disagreements drop from 5 to 0; objective disagreements above 1e-7 with the pre-CON-05 solver drop from 16 to 1; 26 Optimal results become Infeasible (5) or NumericalError (21); the fallback runs 256 instead of 184 times. Tradeoff: a correct guarded optimum whose row rounding exceeds the own-scale allowance costs one plain run.
- New option ActiveSetOptions::tangent_basis (TangentBasis::GramSchmidt by default, the present behavior; TangentBasis::Householder). Householder takes the active-set tangent basis and the working-set multipliers from one Householder QR of the working rows. This costs about 4 n^2 k instead of about 4 n^3 operations per iteration; on random convex models it took about 0.75 of the time at n = 10, 0.5 at n = 20, 0.25 at n = 50 and 0.2 at n = 100. Tradeoff (solution quality): it is another orthonormal basis of the same tangent space, so steps and multipliers change by rounding. A step can leave an active bound by a rounding-level amount, and the history, the iteration count, and the status of a near-degenerate model can differ. Both choices keep the Gram-Schmidt independence test. designopt-bridge: the active-set option record accepts tangent_basis ('gram-schmidt' by default, 'householder'). designoptrs (Python): solve_quadratic_program, the callback quadratic workflows and quadratic_program_options accept tangent_basis ('gram-schmidt' by default, 'householder'). The options dictionary passed to a custom quadratic solver now also contains tangent_basis.
- The own-scale row check of a guarded-tableau `Optimal` in `solve_linear_program` divides each row by its largest own term, `abs(b)` or `abs(A[j] * x[j])`, without the coordinate widths, so a coordinate width near the floating-point limit can no longer round a row violation to zero. A row whose own terms overflow or underflow the floating-point range, or whose positive residual rounds to zero after this division, counts as violated, and the plain fallback runs. On the 7 seeded families of 4000 programs, no status, point or objective changes. Tradeoff: a correct guarded optimum at a row whose terms leave the floating-point range costs one plain run.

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
