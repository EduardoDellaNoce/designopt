# Native feasibility-first pattern search

`pattern_search_with_constraints` adds physical inequality and equality comparisons to coordinate polling.
The original `pattern_search` remains the finite box-only method with unchanged arguments and defaults.
Neither method uses derivatives. Geometric convergence does not certify stationarity or a global minimum.

## Native API

```rust,ignore
use designopt_point::{pattern_search_with_constraints, ConstrainedPatternSearchOptions};

let result = pattern_search_with_constraints(
    objective,       // &mut dyn Objective
    initial_point,   // ArrayView1<'_, f64>
    bounds,          // &DesignBox
    constraints,     // &mut constrained::NonlinearConstraints<'_>
    &ConstrainedPatternSearchOptions::default(),
    progress,        // Option<&mut ConstrainedPatternSearchProgressCallback<'_>>
)?;
```

The result is `designopt_core::Result<ConstrainedPatternSearchResult>`.
Options contain `search: PatternSearchOptions` and `max_constraint_evaluations: Option<usize>`.
The search field preserves the existing mesh, objective budget, poll order, and diagnostic controls.
The residual cap defaults to `None`. The objective cap still defaults to `Some(10_000)`.
All new types and the function are exported at the crate root.

Supply a finite starting vector inside a finite box with finite representable widths.
Fixed coordinates are valid. `NonlinearConstraints` binds the existing mutable callback and per-residual tolerance vectors.
At least one residual is required. Tolerances must be finite and nonnegative.
Inequality residuals satisfy `c_i <= tolerance_i`; equality residuals satisfy `abs(h_i) <= tolerance_i`.

Objective and residual values must be finite by default. A nonfinite value returns an evaluation error.
`NonlinearConstraints::with_rejection` selects explicit rejection.
Under it, a positive-infinite objective or inequality and either equality infinity reject the observation.
Negative-infinite inequalities are then inactive. NaN values and negative-infinite objectives stay errors.
Raw values remain in the returned evidence. They are never replaced with finite surrogate residuals or penalties.

## Poll ordering and geometric decisions

Generate the same bounded positive and negative coordinate candidates as box-only pattern search.
Clip coordinates, omit duplicate or unchanged points, then use lexicographic or explicitly randomized order.
First-improvement polling stops after its first qualifying observation.
Complete polling qualifies each observation against the incumbent once, then ranks qualified observations with zero objective tolerance.

The physical comparison follows this order:

1. A nonrejected feasible observation beats an infeasible observation, regardless of objective increase.
2. Two feasible observations compare their objective decrease against `objective_tolerance`.
3. Two infeasible observations compare the sum of positive residual excess beyond each source tolerance.
4. A resolved violation decrease larger than machine epsilon qualifies.
5. Close violations can use objective improvement to break the tie.

The close-violation scale matches Python: absolute `1e-8` plus relative `1e-5` times the incumbent violation.
Explicit rejection uses infinite comparison violation. It can never become physical feasibility.
The original residual vectors remain available for inspection.
An overflowed sum from otherwise finite excesses returns `Numerical` rather than invented rejection or feasibility.

Expand the mesh after acceptance. Contract it only after a complete unsuccessful poll.
Convergence requires that contraction to reach `mesh_tolerance`, or that all coordinates are fixed.
An incomplete poll cannot certify geometric convergence.
`success` requires geometric convergence and actual nonrejected physical feasibility.
A geometrically converged but physically infeasible result has `success=false` and `feasible=false`.
Failure to find a feasible design is not an infeasibility certificate.

## Deliberate differences from Python result signals

Two stopping decisions differ from Python `pattern_search`. Both make the result signal more truthful.

1. No nonzero bounded poll direction. Python reports `CONVERGED` with the message "No nonzero bounded poll direction remains."
   Rust reports `Converged` only when every coordinate is fixed.
   Otherwise it reports `NoRepresentableProgress`, because rounding can remove every poll point without proving stationarity.
2. Mesh tolerance. Python converges as soon as `mesh_size <= mesh_tolerance`, also after an accepted poll.
   Rust requires a complete unsuccessful poll at a mesh at or below `mesh_tolerance`.
   An improving poll is therefore never reported as convergence.
   Python can report `CONVERGED` after an improving step when `initial_mesh_size <= mesh_tolerance`.

DesignOptPy does not follow these rules yet. The maintainer decides whether it changes.

## Physical budgets and failures

Objective and residual callbacks have separate hard caps.
Before either callback, the solver checks that both calls can fit their respective caps.
A zero cap therefore prevents both initial callbacks. Initial and retained values then use `None`.
Counts include actual calls only. Gradient, Hessian, and subproblem counts are zero.

Budget exhaustion returns `MaxEvaluations`, including a partially evaluated poll.
An unsuccessful incomplete poll preserves its previous mesh.
Accepted evaluated observations survive an interrupted complete poll.
Model errors propagate through `Result`; work failures do not become numerical merit values.
No independent final callback pair is implied. `final_constraints` stores the actual retained observation, as in Python pattern search.
`reuse_poll_values=true` keeps every evaluated objective/residual pair by its exact coordinates.
A repeated candidate reuses its pair without callbacks, and `n_reused_values` counts it.
A nondeterministic model is then not sampled again at a repeated design.
Applications requiring a fresh final model call must perform it through their own physical work ledger.

## Results and optional evidence

`ConstrainedPatternSearchResult` contains retained and initial designs/scalars, initial and retained residuals,
comparison violation, status, success, physical feasibility, message, attempted polls, counts, rejected-pair count,
final mesh, elapsed seconds, and optional history.
Unknown values use `None`. Under `with_rejection`, positive infinity marks raw model rejection.

`ConstrainedPatternSearchIteration` stores before/after designs, retained scalar/residuals/violation/feasibility,
old and new mesh, poll completeness, evaluated-pair count, optional poll observations, acceptance, counts, and elapsed time.
`ConstrainedPollEvaluation` stores each actual candidate and its original scalar/residuals, violation, feasibility, and selected flag.
`ConstrainedPatternSearchOptions::skip_ruled_out_constraints` (default false) skips the constraint row of a candidate that its objective rules out.
While the incumbent is feasible, a candidate replaces it only when the candidate is feasible and its objective is below `incumbent - objective_tolerance`.
A candidate whose objective fails this test cannot be selected, so its residuals add no information to the selection.
Its record then has no residuals, violation, or feasibility, and it still counts toward a complete poll.
The selected designs stay the same while no budget binds. Constraint rows fall by up to about half near convergence.
`rejected_evaluations` then misses residual rejections of skipped candidates, and a constraint error at a skipped candidate is not seen.

With `complete_poll` and a callback that accepts row batches, the candidates of one poll that need a callback form one batch.
The unconstrained search sends them in one objective call. The constrained search sends all objective rows, then all constraint rows.
The admitted prefix fits the remaining budget, so a poll under a budget evaluates the same leading candidates as the row-by-row poll.
The first-improvement poll stays row by row, because it stops at the first qualifying candidate by design.
`ConstrainedPatternSearchProgressCallback` observes every attempted poll and can request `Stopped`.
Progress observation works with retained history disabled. History thinning does not change counts or solver decisions.

Randomized polling uses the existing explicit ChaCha8 seed. It does not reproduce NumPy's random sequence.
Native geometric convergence requires a complete unsuccessful poll even when the initial mesh is already small.
These are documented native execution choices, not missing constraint handling or a claim of identical trajectories.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
