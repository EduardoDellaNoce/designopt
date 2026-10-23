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
    bounds,       // &DesignBox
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
No general constraints or gradients are evaluated by this method.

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
A complete coordinate rebuild must fit the remaining objective budget before it starts.
Rank checks use dense singular-value decompositions, which cost cubic work in the free-variable count.
Dense simplex geometry requires quadratic storage.

Mirroring, bounds, and rebuilding change the classical unconstrained Nelder-Mead trajectory.
No method choice here guarantees a global optimum.

## Options and defaults

- `max_iterations=500`: maximum recorded geometric updates; zero still initializes the simplex.
- `max_evaluations=Some(10_000)`: optional hard scalar-call cap, including initialization.
- `initial_step=0.05`: initial free-coordinate fraction in `(0,1]`.
- `point_tolerance=1e-7`: finite nonnegative normalized maximum distance from the best vertex.
- `objective_tolerance=1e-10`: finite nonnegative scalar spread.
- `reflection=1`, `expansion=2`, `contraction=0.5`, and `shrink=0.5`.
- `retain_history=true`, `retain_simplex=true`, and `retain_trials=true`.
- `history_stride=1` and `history_limit=None`.

Reflection must be positive and finite.
Expansion must be finite and exceed both one and reflection.
Contraction and shrink must lie strictly between zero and one.
History spacing and any supplied cap must be positive.

## Convergence and budget evidence

`Converged` requires both small normalized vertex diameter and small scalar spread.
An all-fixed box converges after its sole initial scalar is available.
These geometric conditions do not certify gradient stationarity or a global minimum.
`success` requires this geometric convergence and verified inclusive box feasibility.
`feasible` covers the supplied box only.

Initialization requires `free_dimension+1` scalar calls.
If its budget is smaller, the result returns the best evaluated vertex with `MaxEvaluations` and zero updates.
A zero budget prevents all scalar calls and leaves both initial and retained scalar values as `None`.
The optional empty physical simplex then has shape `(0, full_design_dimension)`.

Budget checks occur before each trial call.
An interrupted shrink retains every evaluated replacement and records `PartialShrink`.
Reaching the hard cap during an update returns `MaxEvaluations` before geometric certification.
This is a conservative precedence rule, including an update whose resulting geometry happens to meet tolerance.
No rejected or prevented callback contributes invented model work.

Nonfinite scalar outputs and callback failures return explicit errors.
Nonfinite simplex measures return `NumericalError` with `success=false`.
A rank-deficient simplex with no positive repair scale returns `NoRepresentableProgress`.

## Results and optional diagnostics

`NelderMeadResult` contains the retained point/scalar, original point/scalar, status, success, box feasibility,
recorded-update count, actual work counts, free-coordinate indices, final diameter/spread, elapsed time, and history.
`simplex` and `simplex_objectives` are optional final physical rows and their aligned scalar values.
They include a partial initialization when the budget prevents a full simplex.
They use `None` when `retain_simplex=false`.

`NelderMeadIteration` stores the selected best vertex, optional starting and retained physical simplexes,
optional aligned scalars, evaluated trial records, operation, diameter, spread, counts, and elapsed time.
`NelderMeadOperation::as_str()` returns stable operation names.
Rejected reflections, expansions, and contractions remain in trial evidence when requested.
Record arrays own their data and cannot change when later vertices move.

History thinning does not change work counts or progress callback visibility.
Disable simplex and trial retention when only endpoint, counts, and termination evidence are needed.
This saves diagnostic copies but leaves the numerical search policy unchanged.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
