# Native mirrored Nelder-Mead optimization

`nelder_mead` minimizes a finite scalar over a finite box without derivatives.
It searches with a geometric simplex, which has one more vertex than free coordinates.
This simplex is distinct from the linear-programming simplex method in the programming module.

## Native API

```rust,ignore
use designopt_point::nelder_mead::{nelder_mead, NelderMeadOptions};

let result = nelder_mead(
    objective,    // &mut dyn Objective
    initial_view, // ArrayView1<'_, f64>
    bounds,       // &PointBounds
    constraints,  // Option<&mut NonlinearConstraints<'_>>
    &NelderMeadOptions::default(),
    progress,     // Option<&mut NelderMeadProgressCallback<'_>>
)?;
```

The result type is `NelderMeadResult`, wrapped in `designopt_core::Result`.
`NelderMeadProgressCallback` is `dyn FnMut(&NelderMeadIteration) -> bool`.
Returning true requests the non-successful status `Stopped`.
Mutable objective and progress callbacks can borrow local state.

The starting vector must be finite and inside the supplied box.
Every box width must be finite and representable.
Fixed coordinates remain fixed and do not increase the simplex dimension.
An optional `NonlinearConstraints` supplies one combined residual callback and tolerance vectors.
The callback returns physical inequalities `c <= tolerance` and equalities `abs(h) <= tolerance`.
Every nonfinite residual is an error by default.
Under `NonlinearConstraints::with_rejection`, positive-infinite inequalities and either equality infinity reject feasibility.
Negative-infinite inequalities are then inactive. NaN residuals are always errors.

Search comparisons use the raw finite objective.
Constraint residuals qualify the returned vertex without changing the search merit.
The implementation does not add a penalty-merit option.
No gradients are evaluated.

## Geometry and decisions

Each free physical coordinate is normalized to `[0,1]` using its box width.
The initial simplex starts at the supplied design and adds one inward coordinate vertex per free variable.
The default step is `0.05` of the free bound width.
Near an endpoint, initialization chooses the side with more available distance.
The original starting design is evaluated directly, preserving its actual coordinates.

Each update sorts finite scalar values stably, preserving exact ties.
The centroid is the mean of all vertices except the worst.
The method then uses these decisions:

1. Reflect the worst vertex through the centroid.
2. Expand a reflection that improves the best vertex.
3. Keep a reflection that improves the second-worst vertex.
4. Otherwise try outside or inside contraction.
5. Shrink non-best vertices toward the best when contraction fails.

Every trial is repeatedly mirrored into the normalized box before evaluation.
The mirror map is mathematically `1-abs(mod(u,2)-1)`.
The implementation uses an absolute signed remainder and a branch at one.
This equivalent calculation preserves tiny coordinates near zero without subtractive cancellation.
Decoded physical points are clipped only to remove last-bit endpoint excursions.

Before an update, singular values test whether vertex differences span every free direction.
Losing this span means the simplex has lost numerical rank.
If it loses rank before convergence, the method rebuilds inward coordinate vertices around the best.
The rebuild scale is the larger of current normalized diameter and point tolerance, capped at `0.5`.
A complete coordinate rebuild must fit the remaining physical row budget before it starts.
It evaluates its objective batch before its constraint batch.
Rank checks use dense singular-value decompositions, which cost cubic work in the free-variable count.
`rank_check_interval`, default one, runs the check only on every k-th update. A larger interval saves
that cubic work but can delay the rebuild of a collapsed simplex by up to `k - 1` updates.
Dense simplex geometry requires quadratic storage.

Mirroring, bounds, and rebuilding change the classical unconstrained Nelder-Mead trajectory.
No method choice here guarantees a global optimum.

## Options and defaults

- `max_iterations=500`: maximum recorded geometric updates; zero still initializes the simplex.
- `max_evaluations=Some(10_000)`: optional shared objective and constraint row cap, including initialization.
- `initial_step=0.05`: initial free-coordinate fraction in `(0,1]`.
- `point_tolerance=1e-7`: finite nonnegative normalized maximum distance from the best vertex.
- `objective_tolerance=1e-10`: finite nonnegative scalar spread.
- `reflection=1`, `expansion=2`, `contraction=0.5`, and `shrink=0.5`.
- `retain_history=true`, `retain_simplex=true`, `retain_trials=true`, and `retain_evaluations=false`.
- `history_stride=1` and `history_limit=None`.

Reflection must be positive and finite.
Expansion must be finite and exceed both one and reflection.
Contraction and shrink must lie strictly between zero and one.
History spacing and any supplied cap must be positive.

## Convergence and budget evidence

`Converged` requires both small normalized vertex diameter and small scalar spread.
An all-fixed box converges after its sole initial scalar is available.
These geometric conditions do not certify gradient stationarity or a global minimum.
`success` requires geometric convergence and observed bound/nonlinear feasibility.
`feasible` covers the accepted vertex's observed bound and nonlinear feasibility.
It is `None` before a complete observation.
Each vertex stores its own residual witness and moves that witness with its scalar and coordinates.
The final `final_constraints` field reuses the selected vertex's residuals without another callback.
`defer_constraints=true` evaluates no trial residuals, because the search reads only objective values.
It reserves one constraint row and observes the returned vertex once at the end.
Constraint counts and budget stops then change, and a constraint error at a trial is not seen.
Equal coordinates can have conflicting observations. The selected vertex identifies the accepted observation.
A geometrically converged but infeasible observation returns `status=Infeasible` and `success=false`.
`solver_status` is also `Infeasible` after that completed physical verdict.
Budget denial preserves the nominal solver status.

One design uses one objective row plus one row when the combined constraint callback is present.
Initialize `min(free_dimension+1, floor(remaining_rows/rows_per_design))` vertices.
Evaluate the complete initial objective batch first, then the complete constraint batch.
A late constraint denial keeps actual objective rows charged but supplies no complete vertex.
A smaller complete initial simplex returns its best observed vertex with `MaxEvaluations` and zero updates.
A zero budget prevents all scalar calls and leaves both initial and retained scalar values as `None`.
The optional empty physical simplex then has shape `(0, full_design_dimension)`.

Budget checks occur before each trial call.
Single trials admit the objective first and optional constraints second.
No denied callback contributes a row or a fabricated feasibility value.
An improving reflection is retained before a later expansion request.
If expansion is denied, that accepted reflection remains available.
An interrupted shrink retains every evaluated replacement and records `PartialShrink`.
After a completed update, the progress callback runs before geometric and capacity checks.
A requested stop returns `Stopped`.
Geometric convergence can be established from the completed observed simplex without another callback.
No rejected or prevented callback contributes invented model work.

Nonfinite objective outputs and callback failures return explicit errors.
Constraint infinities are errors, unless `with_rejection` gives them their inactive or rejecting meaning.
Nonfinite simplex measures return `NumericalError` with `success=false`.
A rank-deficient simplex with no positive repair scale returns `NoRepresentableProgress`.

## Results and optional diagnostics

`NelderMeadResult` contains the retained point/scalar, original point/scalar, status, success, observed feasibility,
recorded-update count, actual work counts, accepted residuals, free-coordinate indices, final diameter/spread, elapsed time, and history.
`simplex` and `simplex_objectives` are optional final physical rows and their aligned scalar values.
They include a partial initialization when the budget prevents a full simplex.
They use `None` when `retain_simplex=false`.

`NelderMeadIteration` stores the selected best vertex, optional starting and retained physical simplexes,
optional aligned scalars, evaluated trial records, operation, diameter, spread, counts, and elapsed time.
`NelderMeadOperation::as_str()` returns stable operation names.
Rejected reflections, expansions, and contractions remain in trial evidence when requested.
Record arrays own their data and cannot change when later vertices move.

`retain_evaluations` (default false, as DesignOptPy `retain_evaluations`) keeps one decomposition record
(`ObjectiveEvaluation` of the `merit` module) per evaluated design: `NelderMeadTrial::evaluation` for each kept trial
and `NelderMeadIteration::evaluation` for the best vertex of each update.
Nelder-Mead minimizes the raw objective, so a record uses the policy without a term, `EvaluationOptions::default()`:
the objective is the base, unconstrained, and merit value, `constraints` holds the residuals of the same observation,
and the penalty sums are the default `sum(max(c, 0)^2)` and `sum(h^2)` (barrier 0), nonzero at a violated constraint.
Under `defer_constraints` no vertex has residuals, so a record holds `constraints: None` and zero sums.
`record.objective` equals the compared value, except for a vertex that a rejecting residual (`with_rejection`) rejects:
its record holds the merit `+inf` and zero sums, while the simplex compares the raw objective.
The records change no row count, design, or status.

The same switch keeps the initial simplex in the result, as DesignOptPy `NelderMeadResult` does:
`initial_simplex` (physical vertices), `initial_simplex_objectives` (their compared values), and
`initial_simplex_evaluations` (their records). The rows follow the construction order, not the sorted order of the
first update: row 0 is the start, and row `k + 1` steps the `k`-th free coordinate toward its farther face.
Only completely observed vertices appear, so a budget that truncates the initialization keeps fewer rows, and a budget
that admits no design, or a late constraint denial, gives zero rows. `None` means "not retained".
Entry 0 of the values equals `initial_objective_value`. The best initial vertex is the row of their first minimum.
`retain_history`, `retain_simplex`, and history thinning do not affect these fields.

History thinning does not change work counts or progress callback visibility.
Disable simplex and trial retention when only endpoint, counts, and termination evidence are needed.
This saves diagnostic copies but leaves the numerical search policy unchanged.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
