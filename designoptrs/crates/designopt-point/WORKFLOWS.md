# Solver selection, workflow policies, and mapped workflows

The `workflow` module gives every native scalar solver of `designopt-point` one entry point,
`workflow::solve`, and one result envelope, `SolveResult`. It adds optional policies around a
solver: evaluation logs, best-feasible selection, and a second refinement solver. The mapped
workflows optimize quantities of interest of a bottom-up mapping through the same entry point.
The names of options, fields, and solvers are those of DesignOptPy `solve` and its mapped workflows.

## Solver selection

`PointProblem` holds the objective, the optional `NonlinearConstraints`, the `PointBounds`, zero or
more start rows (`initial_design`), integer coordinates, and the total `EvaluationBudget` of the
solve. `SolverSelection::Native(&PointSolver)` selects a native solver with its options;
`SolverSelection::Custom(&mut dyn CustomSolver)` selects a caller's solver.

| `PointSolver` variant | Name (`as_str`) | Native call |
| --- | --- | --- |
| `Sqp(SequentialOptions)` (default) | `"sqp"` | `sequential_quadratic_programming_with_callbacks`; bound-only without constraints |
| `Slp(SequentialOptions)` | `"slp"` | `sequential_linear_programming_with_callbacks` |
| `AugmentedLagrangian(AugmentedLagrangianOptions)` | `"augmented-lagrangian"` | `augmented_lagrangian_with_callbacks` |
| `MovingAsymptotes(MovingAsymptotesOptions)` | `"mma"` | `method_of_moving_asymptotes_with_callbacks` |
| `PatternSearch(ConstrainedPatternSearchOptions)` | `"pattern-search"` | `pattern_search_with_constraints`, or the box-only `pattern_search` |
| `NelderMead(NelderMeadOptions)` | `"nelder-mead"` | `nelder_mead` |
| `DifferentialEvolution(PopulationSolver<_>)` | `"differential-evolution"` | `differential_evolution_with_domain` |
| `ParticleSwarm(PopulationSolver<_>)` | `"particle-swarm"` | `particle_swarm_with_domain` |
| `GeneticAlgorithm(PopulationSolver<_>)` | `"genetic-algorithm"` | `genetic_algorithm_with_domain` |
| `CovarianceMatrixAdaptation(PopulationSolver<_>)` | `"covariance-matrix-adaptation"` | `covariance_matrix_adaptation_with_domain`, start row 0 as the mean |
| `Sampling(SamplingSolver)` | `"sampling"` | `brute_force_sampling_with_callbacks` |
| `Bayesian(BayesianSolver)` | `"bayesian"` | `bayesian::bayesian_optimization`, start rows as the supplied initial design |
| `SteepestDescent(GradientSolver<LocalOptions>)` | `"steepest-descent"` | `gradient_method_with_constraints`, or the plain `steepest_descent` |
| `ConjugateGradient(GradientSolver<LocalOptions>)` | `"conjugate-gradient"` | `gradient_method_with_constraints`, or the plain `conjugate_gradient` |
| `QuasiNewton(GradientSolver<LocalOptions>)` | `"quasi-newton"` | `gradient_method_with_constraints`, or the plain `quasi_newton` |
| `ModifiedNewton(GradientSolver<LocalOptions>)` | `"modified-newton"` | `gradient_method_with_constraints`, or the plain `modified_newton` |
| `LimitedMemoryBfgs(GradientSolver<LimitedMemoryBfgsOptions>)` | `"limited-memory-bfgs"` | `limited_memory_bfgs_with_constraints`, or the plain `limited_memory_bfgs` |
| `TrustRegion(GradientSolver<TrustRegionOptions>)` | `"trust-region"` | `trust_region_with_constraints`, or the plain `trust_region` |

SQP is the closest native analog of the DesignOptPy default, SciPy SLSQP. `PointSolver::from_name`
returns a variant with default options and seed 0. A population solver and Bayesian optimization
draw from `ChaCha8Rng::seed_from_u64(seed)`; native seeds do not reproduce NumPy samples. A gradient method
holds `GradientSolver { options, evaluation }`: with problem constraints it minimizes the merit of
`evaluation` (DesignOptPy `LocalOptions.evaluation`); without constraints the merit equals the objective
and the plain method runs. The gradient methods accept infinite bounds. Their records keep no residuals,
so `final_constraints` is `None`. Custom derivatives, hooks, and line searches need a `CustomSolver`.
A penalty/barrier method runs as a `CustomSolver`, because DesignOptPy `solve` has no penalty/barrier
name either.

`BayesianSolver` holds `BayesianOptions` and the seed. Bayesian optimization needs finite bounds
and continuous variables, and takes zero or more start rows, at most `initial_evaluations` (zero
rows: it samples every initial row). Its `evaluation_ledger` must stay `None`, because `solve`
owns the budget. `solve` passes no `BayesianCallbacks`, as DesignOptPy `solve` passes options
only; call `bayesian::bayesian_optimization_with_callbacks` directly or wrap it in a
`CustomSolver` to replace a collaborator.

`solve` checks every input before any callback and returns `InvalidInput` for:

- a local solver or CMA-ES without exactly one start row (`"{name} requires one initial design"`);
- integer coordinates with a solver other than DE, PSO, GA, or sampling;
- SLP, augmented Lagrangian, or MMA without nonlinear constraints. DesignOptPy SLP and MMA also run
  without constraints; the native methods need at least one residual;
- a population, sampling, pattern-search, Nelder-Mead, MMA, or Bayesian solver with an infinite
  bound;
- an `evaluation_ledger` in the solver options or a `BruteForceOptions::initial_designs`, because
  `solve` owns both (`"{name} options must not carry {field}; solve owns it"`);
- the `validate` errors of the options of each phase, the refinement phase included;
- Bayesian optimization with constraints that select `NonfiniteModelPolicy::Reject`, because the
  solver has no rejected-design state;
- the option values that the domain form of a population solver always rejects, with its messages:
  an invalid `PopulationFeasibilityOptions::evaluation` merit policy;
  `ConstraintSelection::ScalarMerit` for sampling (direct sampling ranks feasible first only), and
  for sampling also a merit term or a scalarizer of `evaluation` and `retain_evaluations` (direct
  sampling keeps no decomposition records); a scalarizer for DE, PSO, GA,
  and CMA-ES (their domain objective is already scalar); a merit term under `FeasibleFirst` for DE,
  PSO, GA, and CMA-ES (feasible-first ranking would not read it);
  `ScalarMerit` together with `InfeasibleObjectiveEvaluation::Skip` for DE, PSO, GA, and CMA-ES
  (scalar-merit ranking reads every objective), `GeneticAlgorithmOptions::reuse_equal_designs`
  (the domain form reads `PopulationFeasibilityOptions::reuse_equal_designs`),
  `InfeasibleObjectiveEvaluation::Skip` for GA and CMA-ES (both rank finite objectives),
  `BruteForceOptions::lazy_sampling` with explicit sampling points (lazy sampling applies to
  generated rows only), and, for sampling without explicit points, more start rows than
  `max_evaluations` (so a sampling refinement with `max_evaluations == 0`).

So an invalid refinement option runs no search callback. Checks that need the box or the
refinement start (for example velocity-limit lengths, a box-width overflow, or Bayesian start rows
outside the box or more than `initial_evaluations`) run when the phase starts, before its first
callback, as the DesignOptPy solvers check them.

```rust
use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::workflow::{PointProblem, PointSolver, SolverSelection, WorkflowOptions, solve};
use ndarray::{ArrayView1, array};

fn main() -> Result<()> {
    // Minimize (x0 - 1)^2 + (x1 - 2)^2 subject to x0 + x1 - 2 <= 0.
    let mut objective =
        |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2)) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 2.0], array![]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0, 0.0].view());
    problem.constraints = Some(&mut constraints);
    let solver = PointSolver::default();
    let result = solve(&mut problem, SolverSelection::Native(&solver), &WorkflowOptions::default())?;
    assert!(result.success && result.feasible == Some(true));
    assert!((result.point[0] - 0.5).abs() < 1e-5 && (result.point[1] - 1.5).abs() < 1e-5);
    Ok(())
}
```

## Result envelope

`SolveResult` holds the returned `point`, `objective_value` (`None` when no design was evaluated),
`status`, `solver_status`, `success`, `feasible`, `message`, `n_iterations`, `counts`, the start
(`initial_point`, `initial_objective_value`), the witness `final_constraints` (the residuals
observed together with the objective at `point`, when the native record keeps them), the active
`objective_threshold`, `elapsed_seconds`, the logs, the phase results, and `details`, the native
record. `Ok` means that the solver returned an outcome, not that it converged. `success` is true
only for a converged or threshold stop at a verified feasible design.

A population or sampling result gives `status = public_status()`, `solver_status` from its stop
reason, `feasible` only when its qualification was available, and the witness of the candidate at
`point`. Its start fields follow DesignOptPy: DE, PSO, and GA report the initial member with the
smallest violation (then the smallest objective); CMA-ES reports its evaluated initial mean and
sampling its first observed row. A population record in `details` counts the rows of its own phase.
`message` names its stop reason.

A Bayesian result copies `point`, `objective_value`, `status`, `solver_status`, `success`,
`feasible`, `message`, `n_iterations`, `initial_point` (the incumbent of the initial batch), and
`initial_objective_value`. `final_constraints` is the residual row of the selected observation
when the problem has constraints and the record has a verdict; it is `None` after a denied
requested fresh final observation. `objective_threshold` is the threshold of the options when it
is above `-inf`. The `SolverDetails::Bayesian` record counts the rows of its own phase.

## Budget

One `EvaluationLedger` holds `problem.evaluation_budget` for the whole solve. A native phase gets
the smaller of its own row cap and the remaining rows; a population or Bayesian phase gets a ledger
with the remaining rows, and its own `max_evaluations` still applies. The phase rows are then
charged to the solve ledger. Every policy check reserves
its rows on the solve ledger before its call. `counts` reports the rows of all phases and checks;
a phase result reports its own rows and the rows of its policy checks.

## Workflow options

`WorkflowOptions` has the DesignOptPy keyword names. The default adds no policy.

- `log_evaluations` (default false) wraps the objective and the constraint callback of every phase
  in an `ObjectiveLogger` and a `ConstraintLogger`. `log_history_limit` caps the retained calls of
  each log (`None` keeps all, `Some(0)` keeps none). Logging changes no design and no count.
- `return_best_feasible` (default false) returns the best feasible design among the start (with a
  known objective), the retained history records that hold a design and its objective, and the
  final design. A candidate is feasible when its residuals meet the row tolerances and it lies in
  the bounds and on the integer lattice. The lowest feasible objective wins (the earliest candidate
  on a tie) when it is strictly lower than the final objective or the final design is infeasible.
  A replacement reports `BestFeasibleSelected`, `success == false`, and keeps `solver_status`. Its
  verdict comes from the candidate residuals under a finite budget and from one counted constraint
  query at an unlimited budget. A custom solver gives the start and the final design only. When the
  budget denies the candidate batch, `solve` returns an `Evaluation` error with the denial message,
  as DesignOptPy raises `EvaluationBudgetExceededError`; a denied final check is a
  `MaxEvaluations` result instead.
- `reuse_history_residuals` (default true) reuses the residuals that records hold: constrained
  iterations, constrained pattern-search polls, the start of a constrained pattern search,
  population candidates, and the witness (`final_constraints`) of the final design. The other
  candidates are evaluated in one counted batch. DesignOptPy
  reuses only gradient-method records, so the native constraint counts can be lower; the designs
  agree for a deterministic model. The native gradient-method records hold no residuals, so the
  selection evaluates their candidates in the counted batch, and the constraint counts of these
  methods can be higher than in DesignOptPy. Set it to false for a model that can change between calls.
- `refinement` (default `None`) runs a second native solver from the returned design, clipped into
  the bounds. Any `PointSolver` variant can refine.

A solver's stopping test certifies the design where it stopped, so a returned earlier design never
reports convergence.

## Returned phase

With `refinement`, the result has `details = SolverDetails::Sequential`, both phase results in
`search_result` and `refinement_result`, and `returned_phase`. The refinement design is returned
only when its verdict is true and either the search verdict is not true or the refinement objective
is at most the search objective; a tie keeps the refinement. A phase without a verdict is checked
at its design with one counted constraint query. Otherwise the search design is returned, also when
neither phase qualified. The top-level design, objective, status, and witness come from the
returned phase; `initial_point` comes from the search phase; counts, iterations, and logs cover both
phases. `ReturnedPhase::as_str` gives `"search"` or `"refinement"`.

The phase verdicts only select the phase. The returned design is then qualified once more, as the
DesignOptPy workflow boundary does. A design outside the bounds or the integer lattice fails without
a query. Under a finite budget, the verified observations of the returned design decide when they
all agree. `solve` keeps them for both phases and their checks: after each callback call, when the
latest objective call and the latest constraint call had equal design rows, each row and its
residuals become one verified observation. When the observations of the returned design disagree,
or none exists, one counted constraint query decides; at an unlimited budget this query always
decides. `feasible` and `success` describe this final check, a converged design that fails it
becomes `Infeasible`, and a denied query gives `MaxEvaluations`.

The observations match the returned design by its coordinates only, so they cannot tell which
observation the returned phase accepted. For a deterministic model they all agree, so the check
costs no row when one exists. Disagreeing observations come only from a noisy or stateful model.
Then no observation can be chosen safely, the query costs one constraint row, and the model can
fail a design that its phase accepted.

```rust
use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::workflow::{
    PointProblem, PointSolver, ReturnedPhase, SamplingSolver, SolverSelection, WorkflowOptions,
    solve,
};
use ndarray::{ArrayView1, array};

fn main() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 0.2).powi(2)) };
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
    // Sample one coarse design, then refine it with SQP.
    let search = PointSolver::Sampling(SamplingSolver {
        points: Some(array![[0.9]]),
        ..Default::default()
    });
    let workflow = WorkflowOptions {
        refinement: Some(PointSolver::default()),
        log_evaluations: true,
        ..Default::default()
    };
    let result = solve(&mut problem, SolverSelection::Native(&search), &workflow)?;
    assert_eq!(result.returned_phase, Some(ReturnedPhase::Refinement));
    assert!((result.point[0] - 0.2).abs() < 1e-5);
    let log = result.objective_log.as_ref().expect("logging was requested");
    assert_eq!(log.number_of_evaluations, result.counts.objective);
    Ok(())
}
```

## Evaluation logs

`ObjectiveLogger` and `ConstraintLogger` wrap one callback each. A call counts before the callback
runs, so a failed call stays in `number_of_calls` and `number_of_evaluations` (design rows); only a
successful call enters the history. A single-design call is logged as a one-row matrix. The loggers
forward the row-batch choice of their callback. `ObjectiveLog::samples` and `objectives`, and
`ConstraintLog::samples`, `inequality`, and `equality`, stack the retained calls. A native
`ConstraintCallback` always returns both residual groups, so a `ConstraintLog` needs no separate
inequality or equality samples. A problem without constraints has no constraint log; the internal
bound-only callback of SQP is not logged. Policy checks are not logged.

## Custom solvers

A `CustomSolver` receives the problem with counted callbacks and the remaining rows as
`evaluation_budget`, so a nested `workflow::solve` stays inside the budget. A budget denial is a
callback error. `solve` replaces the counts of the custom result and qualifies its returned design:
no query without an objective value; a design outside the bounds or the integer lattice is
infeasible; the returned `final_constraints` decide under a finite budget; one counted query
decides at an unlimited budget. A converged infeasible design becomes `Infeasible`. A denied query,
or a denial that the solver swallowed, gives `MaxEvaluations`. A denial error that the solver
propagates is returned as an error, as DesignOptPy raises it. Every workflow option applies to a
custom solver. `refinement` takes only native solvers; DesignOptPy also accepts a custom solver
specification there.

## Native limits

- SLP, augmented Lagrangian, and MMA need at least one nonlinear constraint.
- `refinement` takes only native solvers.
- `WorkflowOptions` has no `feasible_start` field. DesignOptPy `solve(feasible_start=...)` has no
  native counterpart in this module yet.
- No `PointSolver` variant exists for penalty and barrier methods. Use a `CustomSolver` for them.
- `PointSolver::Bayesian` runs with the native collaborators only; a Bayesian run with callbacks is
  a `CustomSolver`.

## Mapped workflows

`optimize_quantities_of_interest`, `optimize_quantities_of_interest_pareto`, and
`optimize_performance_score` build a free-coordinate problem from a `BottomUpMapping` (or a
`DesignEvaluator` for the score) and caller mappers (`QuantityMappers`). Fixed coordinates
(`MappedOptions::fixed_variables`) keep their start values; every mapping call receives full design
rows. Bounds cover every variable or only the free variables. An empty start (zero rows) needs
bounds of every variable and no fixed variable, and suits population and sampling solvers.

Adapter rules:

- A row with `+inf` in a measure is rejected. The mappers receive only the usable rows. A rejected
  row gets the objective placeholder `1.0` and the residual placeholder `0.0`, and the rejection
  column, the last inequality, is `+1` for it and `-1` otherwise. A `-inf` measure marks an
  inactive requirement and does not reject.
- Objective values of usable rows are finite, with at least one column. Inequality values are
  finite, or `-inf` only in a row with a raw `-inf` measure; the solver receives `-1` for them.
  Equality values are finite. A mapper keeps its width and returns one row per usable row. A mapper
  with an unknown width learns it from one zero-row call when a batch has no usable row; a `(0, 0)`
  objective output then means one column.
- One response cache serves the objective and the constraint adapters. Only an identical request
  matrix reuses a response; the cache keeps the `response_cache_size` most recently used requests.
  `number_of_evaluations` counts the model rows of uncached requests, the final observation
  included. `response_retention` keeps no record (`None`), the first and the latest (`Metrics`, the
  default), or every record up to `maximum_response_records` (`All`).
- The solver objective is the merit of `evaluation` (an `EvaluationOptions`). With a constraint term
  it reads a second constraint adapter on the same cache: cache hits in deterministic mode, fresh
  model rows in noisy mode. Those rows count in `number_of_evaluations` but not in
  `optimization.counts`, because they are not solver callback rows; DesignOptPy counts them as
  constraint rows.
- A run reads one merit policy, as DesignOptPy does. A population or sampling solver whose
  `PopulationFeasibilityOptions::evaluation` sets a merit term or a scalarizer would add a second
  set of terms on the same mapped residuals, so it is an `InvalidInput` error before any model
  call. Put the terms into the `evaluation` of the workflow options.

Qualification of a scalar mapped run:

- No evaluated design (a denied initial batch): nothing is observed, `objective` is `None`.
- Deterministic mode: the response of the returned design (a cache hit when the solver requested
  exactly that design, otherwise one more mapping call) qualifies it. A rejected observation gives
  `RejectedDesign`, `objective == Some(+inf)`, and `feasible == Some(false)`. The performance score
  also requires every raw physical deficit `<= 0`; a positive deficit gives
  `FinalFeasibilityFailed` and keeps the objective.
- Noisy mode (`noisy_repeat_evaluations`): one fresh observation of the returned design gives the
  reported objective (its merit under `evaluation`, `+inf` when rejected) and the final check, in
  this order: rejection; the raw physical deficits of the score; a mapped residual (without the
  rejection column) above `constraint_tolerance` (default `DEFAULT_CONSTRAINT_TOLERANCE`); an
  `ObjectiveThreshold` stop whose fresh objective misses the threshold
  (`FinalObjectiveThresholdFailed`). A passing check keeps the solver verdict.
- A failed check sets `success == false` and a message; `solver_status` keeps the run termination.

A Bayesian result (`details` is `SolverDetails::Bayesian`, from `PointSolver::Bayesian` or a
`CustomSolver`) is qualified by its selected observation, as DesignOptPy qualifies a
`BayesianOptimizationResult`:

- Deterministic mode runs no mapping call, and `final_evaluation` stays `None`. The residual row
  `evaluated_constraints[selected_observation_index]` of the record qualifies the design: a positive
  rejection entry (the last inequality) gives `RejectedDesign` and `objective == Some(+inf)`; in the
  performance score, a positive entry among the other inequalities (the weighted physical deficits,
  whose signs equal the raw deficit signs) gives `FinalFeasibilityFailed` and keeps the objective.
  The rule reads the record, not `final_constraints`, so it also qualifies a result whose requested
  fresh final observation was denied. A record without a selected observation stays unqualified;
  an index outside the observations, or a row without the rejection column, is an `Evaluation`
  error.
- Noisy mode runs the one fresh observation as for every solver, and `objective` is its
  solver-scale value. `optimization.objective_value` keeps the objective of the selected
  observation, except that a rejected fresh observation gives `+inf`. Without an explicit
  `constraint_tolerance` (and always in the performance score), the residual check uses the
  `constraint_tolerance` of the record when it is set.
- A failed qualification also sets `useful_completion = false` in the record. The other fields of
  the record keep the solver's own values.

`optimize_performance_score` minimizes the deficit score of the performance deficits
(`performance_weight`, `score_good`, `score_bad`, or caller `PerformanceScorers`) under the weighted
physical deficits. With SQP, deterministic mode, one start strictly inside the free bounds, a budget
of at least one row, an accepted start, and no physical requirement, the rejection column is the
only constraint and is constant near the start. The workflow then gives SQP no constraint source,
so SQP solves the bound-only model; the start observation is reused by the first SQP request.

The mapped Pareto workflow runs `pareto_search_with_domain` on two or more objective columns. It
observes the archive once (fresh in noisy mode), sets `+inf` objectives for rejected rows, and
reports `RejectedDesign` or `FinalFeasibilityFailed` when a row fails. In noisy mode a reached
hypervolume target must still hold for the fresh rows. The native Pareto record stays unchanged in
`optimization`.

The mapped workflows take no `WorkflowOptions`, as the DesignOptPy mapped workflows take no
workflow keyword. A caller who needs logs, best-feasible selection, or refinement passes a
`CustomSolver` that calls `workflow::solve` with its own `WorkflowOptions`:

```rust
use designopt_core::{MappingResponse, Result};
use designopt_point::workflow::{
    PointProblem, PointSolver, QuantityMappers, QuantityOptions, SolveResult, SolverSelection,
    WorkflowOptions, optimize_quantities_of_interest, solve,
};
use ndarray::{Array2, ArrayView2, Axis, array};

fn main() -> Result<()> {
    // Performance p = (x0 - 1)^2 and physical q = x0 - 0.5; minimize p subject to q <= 0.
    let mut mapping = |designs: ArrayView2<'_, f64>| -> Result<MappingResponse> {
        let x = designs.column(0);
        MappingResponse::new(
            x.mapv(|x| (x - 1.0).powi(2)).insert_axis(Axis(1)),
            x.mapv(|x| x - 0.5).insert_axis(Axis(1)),
        )
    };
    let mut objective = |p: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        Ok(p.to_owned())
    };
    let mut inequality = |_: ArrayView2<'_, f64>, q: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        Ok(q.to_owned())
    };
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: Some(&mut inequality),
        equality: None,
    };
    // A custom solver that adds evaluation logs to the native SQP run.
    let mut logged_sqp = |problem: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
        let workflow = WorkflowOptions { log_evaluations: true, ..Default::default() };
        solve(problem, SolverSelection::Native(&PointSolver::default()), &workflow)
    };
    let result = optimize_quantities_of_interest(
        &mut mapping,
        array![[0.0]].view(),
        array![-2.0].view(),
        array![2.0].view(),
        &mut mappers,
        SolverSelection::Custom(&mut logged_sqp),
        &QuantityOptions::default(),
    )?;
    assert!((result.design[0] - 0.5).abs() < 1e-5);
    assert_eq!(result.optimization.feasible, Some(true));
    assert!(result.optimization.objective_log.is_some());
    Ok(())
}
```

The cache assumes a deterministic mapping, and success does not certify a global optimum or a
complete Pareto front.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
