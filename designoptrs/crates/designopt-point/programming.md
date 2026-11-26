# Native coefficient programs and residual methods

`programming` solves linear and convex quadratic coefficient models.
`coefficients` recovers those models from bounded batched callbacks.
`least_squares` solves unconstrained nonlinear residual models.
These modules use native Rust arithmetic, `ndarray` 0.17, and `nalgebra` 0.35.
They do not invoke foreign numerical solvers.
The lesson `programming_solver_demos` of `designopt-examples` solves a worked linear program and a worked quadratic
program (by the callback route and the coefficient route) and checks both against hand-derived references.

## Linear and quadratic program inputs

`LinearProgram` minimizes `linearᵀx + constant`.
`QuadraticProgram` minimizes `xᵀquadratic x + linearᵀx + constant`.
The quadratic Hessian is `quadratic + quadraticᵀ`.
This convention matches the maintained Python coefficient models.
Pass half a Hessian when constructing a quadratic model from a Hessian approximation.

`LinearConstraints` stores `inequality_matrix x <= inequality_rhs` and
`equality_matrix x = equality_rhs`.
Each matrix row describes one constraint.
Use `LinearConstraints::empty(n)` when no affine constraints are present.
All coefficients and right-hand sides must be finite.
The variable count must be positive.

`ProgramBounds` accepts finite endpoints and outward infinities.
Negative infinity removes a lower bound. Positive infinity removes an upper bound.
Equal finite endpoints fix a coordinate.
`ProgramBounds::from_design_box` copies finite core bounds.
`ProgramBounds::from_point_bounds` copies validated shared point bounds, including infinite endpoints.
Each public solver validates the complete model again.
Public coefficient fields can therefore be set after construction without bypassing validation.

Run this example inside a function returning `designopt_core::Result<()>`.

```rust
use designopt_point::programming::{
    LinearConstraints, LinearProgram, ProgramBounds, SimplexOptions,
    solve_linear_program,
};
use ndarray::{Array1, Array2, array};

let mut program = LinearProgram::new(
    array![-3.0, -2.0],
    ProgramBounds::new(array![0.0, 0.0], array![f64::INFINITY, f64::INFINITY])?,
)?;
program.constraints = LinearConstraints::new(
    array![[1.0, 1.0], [1.0, 0.0]], array![4.0, 2.0],
    Array2::zeros((0, 2)), Array1::zeros(0),
)?;
let result = solve_linear_program(&program, &SimplexOptions::default())?;
// The optimum is [2, 2], with objective -10 and inequality multipliers [2, 1].
```

## Callback coefficient recovery and validation

`CoefficientFunction::evaluate` receives a finite matrix with one design per row.
It returns `FunctionEvaluation` with one finite output matrix per group.
Each group must keep its width. Every group must have one row per submitted design.
Empty groups use matrices with zero columns. Group counts must also stay fixed.
Mutable closures implement the trait. Captures can hold callback options or evaluation adapters.
`FunctionEvaluation::single` wraps a single output matrix.
The optional textual metadata map records application evidence separately from numerical values.

`extract_affine_coefficients` returns one `AffineCoefficients` model per group.
Its coefficients use `linear * x + constant`, with one coefficient row per output column.
`extract_quadratic_coefficients` returns one `QuadraticCoefficients` model per group.
Each model uses `xᵀquadratic[o]x + linear[o]x + constant[o]`, without a one-half factor.
An absent low-level callback returns one typed zero-width model without callback work.

`CoefficientProbeOptions` controls the callback domain, center, scale, batch size, row cap, and retained samples.
Finite intervals default to a represented midpoint and an in-bound symmetric radius.
The radius comes from distances to the represented center, rather than independently rounded endpoint halves.
An automatic radius rounds inward when its final coordinate additions would leave the bounds.
This supports ordinary rounded intervals such as `[1,1.3]` and movable subnormal intervals such as `[s,3s]`.
Here `s` is the smallest positive floating-point value.
An interval without distinct symmetric represented probes still fails instead of becoming a constant model.
Fixed coordinates remain at their literal endpoint.
A single finite bound defaults to a center one unit inside it and a unit scale.
Unbounded coordinates default to center zero and scale one.
An explicit center with bounds uses the largest symmetric in-bound scale unless a scale is supplied.
Every scale must be finite and nonnegative. The nominal probe offset must survive rounding within a relative allowance of 1e-6.
Affine recovery checks its positive probe. Quadratic recovery checks both signs before any callback.
An explicit center on a movable bound needs an explicit usable scale.
A four-spacing boundary allowance permits rounding correction; submitted probes are clipped into the bounds.
Low-level zero scales restrict coordinates to their center. Their independent coefficients cannot be identified.
They receive zero coefficient rows and columns; their effects enter the restricted model's constant and remaining terms.

Affine recovery probes the center and each positive coordinate displacement.
Quadratic recovery adds negative coordinate probes and one positive probe for each coordinate pair.
Odd coordinate differences determine the centered linear terms.
Second differences determine diagonal quadratic terms. Paired differences determine symmetric cross terms.
The implementation uses actual represented offsets, then transforms coefficients back to physical coordinates.
Nonfinite coefficient arithmetic returns a numerical error.
A finite constant whose value spacing exceeds the largest probe scale remains a valid model.
`unresolved_outputs` identifies zero-coefficient outputs that might hide dependence below that spacing, separately for every output group.
The Python binding emits `RuntimeWarning`; Rust callers inspect the retained diagnostic.
`batch_size` caps rows per callback call. It does not cap total temporary coefficient or sample storage.

`max_evaluations` caps the design rows of one operation: the probe rows of one recovery, or the four designs of one validation.
Let `n_free` count the coordinates with a positive scale.
Affine recovery needs `n_free + 1` rows. Quadratic recovery needs `(n_free + 1) * (n_free + 2) / 2` rows.
Fixed coordinates add no rows. Batching and output columns do not change the count.
The default `None` sets no cap. `Some(0)` rejects every operation with a callback, because the center row is always needed.
An absent recovery callback returns its empty model before the check.
The operation compares its planned rows with the cap after the probe geometry checks and before any callback.
A cap below the planned rows returns `InvalidInput` with the text
`coefficient recovery needs {required} probe rows, which exceeds max_evaluations ({maximum})`,
or `coefficient validation needs 4 rows, which exceeds max_evaluations ({maximum})`.
A partial probe set cannot determine the interpolation equations, so no incomplete model is returned.
To recover a model with fewer rows, fix coordinates with a zero scale or use the affine model.

Coefficient products and quotients keep powers of two separate from their finite normalized factors.
The normalized factor is the mantissa; the integer power is the binary exponent.
The combined exponent is restored after multiplication and division.
This prevents an intermediate underflow from erasing a representable mixed coefficient or quadratic contribution.
Both symmetric terms remain present in `xᵀQx`, even when physical coordinate scales differ severely.
Coordinate transformations, model evaluation, and validation changes use the same scaled arithmetic.
A nonzero complete product that overflows or rounds to zero returns `NumericalError`.
This conservative limit can reject a sum whose individual terms cannot be retained, even if cancellation would make the sum finite.
Scaled arithmetic adds per-term work. It does not provide exact polynomial arithmetic or an exact summation guarantee.

`CoefficientRecovery` retains models and `CoefficientRecoveryEvidence` separately from validation.
The evidence always includes physical geometry, actual row/call counts, and elapsed time.
The geometry is the probe `center`, the half-steps `scale`, the `free_coordinates`, and the declared probe domain `bounds`.
Absent probe bounds appear as negative and positive infinity in every coordinate.
Every probe `center ± scale` lies inside `bounds` up to rounding, so a caller can place independent designs in the same domain.
Probe options with the reported `bounds`, `center`, and `scale` reproduce the same probe rows.
An explicit center and scale take precedence over the derived defaults, and infinite bounds clamp nothing.
`retain_probes` additionally retains points, grouped outputs, and per-batch application metadata.

Call `validate_affine_coefficients` or `validate_quadratic_coefficients` for independent sampled checks.
Four deterministic designs use the center and three off-center patterns within the physical bounds.
Their normalized offsets are 0, base, -0.41*base+0.19, and 0.67*base-0.23.
The batch cap applies to these validation calls.
`max_evaluations` below 4 rejects the validation after its tolerance and geometry checks and before any callback.
Validation checks output schemas, model levels, and changes from the first validation point.
The change check excludes the model constant and allows floating-point rounding of callback differences.
A large constant therefore cannot alone hide resolved nonlinear variation.
The result retains normalized discrepancies, actual callback work, and optional observations and predictions.
A sampled mismatch returns `passed = false`. Invalid schemas or callback failures return an error.
Finite agreement cannot prove global polynomial degree. It supplies sampled consistency evidence only.

## Callback linear and quadratic workflows

`recover_linear_program` recovers an affine scalar objective and affine constraint residuals.
`recover_quadratic_program` recovers a quadratic objective with the same affine constraints.
The objective callback must return exactly one group with one column.
The optional constraint callback returns two groups: inequality residuals, then equality residuals.
Inequalities use residual `<= 0`. Equalities use residual `= 0`.
Both groups share one constraint recovery evaluation route. No duplicate callback call is needed per group.
Residual constants become negative right-hand sides in the native coefficient program.

`CallbackProgramOptions` enables independent validation by default, with tolerance `1e-8`.
The tolerance must be finite and positive, including when validation is disabled.
The standalone native validation functions also permit zero for an exact sampled comparison.
Missing probe bounds inherit the program bounds. Explicit probe bounds must stay inside those bounds.
The recovery evidence then reports the inherited or explicit probe bounds as its `bounds`.
Every physically movable program coordinate needs a positive probe scale.
A zero-scale restriction is valid for low-level recovery but cannot define a program on a larger domain.
`probes.max_evaluations` caps each recovery and each validation operation.
With validation enabled, the route checks the 4 validation rows against the cap before its first callback.
It checks them after the program bounds, the tolerance, and the probe bounds.
The objective recovery runs first and needs at least as many rows as the affine constraint recovery.
So once the validation check passes, a cap rejection can only come from the objective recovery, still before any callback.
The final constraint check row after a solve is not capped. Any cap that admits a recovery is at least 1, so it admits that row.

`solve_linear_program_callbacks` and `solve_quadratic_program_callbacks` complete the recovery and solve workflow.
The initial design must be finite, dimensionally correct, and inside the variable bounds.
Simplex checks that contract but does not use the point as a search seed.
The active-set solver uses the point and can repair its affine infeasibility.
Both wrappers then call the existing native coefficient solvers without changing their numerical certificates.

`CallbackProgramResult` retains `recovery` and an optional `solver_result`.
`ProgramRecovery` stores the coefficient program, separate objective/constraint recovery evidence, and optional validation evidence.
When validation fails, `solver_result` is absent. The failed validation record and recovered model remain inspectable.
When validation is disabled, the solver operates on an unchecked interpolating coefficient model.
Solver statuses and certificates concern that recovered model. They do not establish the original callback's polynomial identity.
Recovery counts and validation counts remain separate, with both actual design rows and callback batch calls.
The coefficient solver itself performs no original callback calls.
After a solve, the wrapper observes the real constraint callback once at the returned candidate.
Linear callback qualification uses the same coordinate-scale row allowance as native simplex.
Its allowance is `tolerance * (abs(rhs) + abs(matrix) * (abs(point) + coordinate_scale))`.
Quadratic callback qualification retains `tolerance * (1 + abs(rhs) + abs(matrix) * abs(point))`.
The linear check normalizes row and coordinate terms before summation, as the native simplex check does.
Changed output widths, row counts, or NaN residuals remain callback errors.
A violated callback withdraws feasibility and success. An `Optimal` candidate becomes `Infeasible`.
`final_qualification` retains those actual residuals and its one-row, one-batch work count.
Top-level `objective_counts` and `constraint_counts` include all callback phases.
The phase-local recovery and validation counts keep their original meanings.

This example solves an objective restricted to `[10,20]`, with the affine constraint `x <= 18`.
Run it inside a function returning `designopt_core::Result<()>`.

```rust
use std::collections::BTreeMap;
use designopt_core::Result;
use designopt_point::coefficients::FunctionEvaluation;
use designopt_point::programming::{
    ActiveSetOptions, CallbackProgramOptions, ProgramBounds, solve_quadratic_program_callbacks,
};
use ndarray::{Array2, ArrayView2, array};

let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
    Ok(FunctionEvaluation::single(points.mapv(|x| (x - 20.0).powi(2))))
};
let mut constraints = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
    Ok(FunctionEvaluation {
        values: vec![points.to_owned() - 18.0, Array2::zeros((points.nrows(), 0))],
        metadata: BTreeMap::new(),
    })
};
let result = solve_quadratic_program_callbacks(
    &mut objective, Some(&mut constraints), array![15.0].view(),
    &ProgramBounds::new(array![10.0], array![20.0])?,
    &CallbackProgramOptions::default(), &ActiveSetOptions::default(),
)?;
let solution = result.solver_result.expect("sampled model validation passed");
// The recovered quadratic model has optimum x = 18 and objective 4.
```

## Native two-phase simplex

`solve_linear_program(&program, &options)` needs no initial design.
It constructs a feasible nonnegative basis before optimizing the objective.
A basis identifies the variables determined by the current constraint equations.

The algorithm follows these steps:

1. Scale each coordinate by its finite positive bound width `s`, and shift it by its scaled lower bound: `z = x / s - lower / s >= 0`.
   A coordinate without a finite positive width keeps the scale one.
2. Split only a coordinate with lower bound negative infinity: `x = x_plus - x_minus`. It has no lower bound to shift by.
3. Write finite upper bounds as rows after the caller inequalities. Free-coordinate upper bounds come first. A finite lower bound needs no row.
   In the guarded tableau, a finite upper bound that one caller row already implies needs no row either.
4. Divide each row by its largest coefficient. The right-hand side is excluded.
5. Add slack variables. Add artificial variables to equalities and to rows with a negative shifted right-hand side.
6. Minimize the artificial-variable sum during Phase I.
7. Remove artificial variables from the basis. Remove redundant transformed equations when necessary.
8. Minimize the original linear objective during Phase II.
9. Check the returned candidate and numerical certificates in original coefficient units.

The solver first runs the guarded tableau. It runs the plain tableau only as the fallback described below.
DesignOptPy `simplex` uses the formulation of the plain tableau. The guarded tableau differs in the implied-bound rows and in the two guards described below.
The same pivot rule therefore follows the same pivots on the same problem, until one of these differences or rounding separates them.
Scaling gives each bounded coordinate a unit range, so Dantzig compares objective change per full range instead of per caller unit.
The shift makes the lower bound the tableau origin, so a nonzero finite lower bound needs no row and no Phase I.
Splitting only free coordinates and writing no lower-bound rows gives `n` fewer rows and up to `n` fewer columns than a full split.

An implied upper bound is a bound that every point of one caller row and the finite lower bounds already meets.
A row `a' x <= b` implies `x[k] <= upper[k]` when every nonzero `a[j]` is positive, every such coordinate has a finite lower bound,
and `a[k] * upper[k] + sum(a[j] * lower[j], j != k) - b >= 0`.
An equality row counts as an inequality in the direction that makes its coefficients positive.
For example, the weights of a convex combination, `w >= 0` with `sum(w) = 1`, meet `w[k] <= 1` without bound rows.
The test uses the exact sign of this sum of products, so rounding never removes a bound that the rows do not imply.
The bound stays part of the program: the dual-bound limits, the final feasibility check, and the infeasibility certificate still use it.
Each removed bound saves one tableau row and one slack column, so every pivot updates fewer entries.
Tradeoff: pivots and the optimal vertex among equal optima can change.
The multiplier of an active implied bound then appears on the implying row, because the bound has no row of its own.
`initial_point` is this origin: the lower bound, or zero clipped to the upper bound of a free coordinate.
Multipliers remain in caller units, whichever tableau coordinates produced them.

A slack variable measures unused inequality allowance.
An artificial variable provides a temporary initial basis for an equality or reversed inequality.
A pivot exchanges one basic variable while preserving the constraint equations.
A reduced cost is material when it exceeds `optimality_tolerance` times the largest reduced-cost magnitude.
A smaller positive cost is material when its largest ratio-test step changes the objective by more than `optimality_tolerance * max(1 objective unit, abs(objective))`.
A positive cost on an unblocked column is always material. The first test ignores rounding-level costs. The second keeps small slopes over wide ranges.
`pivot_rule` defaults to `PivotRule::Dantzig`, which enters the largest material reduced cost.
Leaving ratios within `feasibility_tolerance * abs(minimum)` of the minimum are ties. Dantzig keeps the lowest tied row.
`PivotRule::Bland` enters the first material column and prefers the smallest basic-variable index on a leaving tie.
Bland prevents exact-arithmetic cycling at degenerate vertices. Dantzig can use fewer pivots on other models.
A pivot cap can therefore return a different partial candidate under these two policies.
Pivots use plain Gauss-Jordan elimination, without a refactorization. This makes each pivot cheaper, and rounding can accumulate over many pivots.
Split-variable columns stay exact negatives under these row operations, so both parts of one coordinate cannot be basic together.
In Phase I, a column without a blocking row has a rounding-level cost, because the artificial sum cannot decrease without limit. Phase I skips that column.
Two guards of the guarded tableau keep this rounding out of the pivot decisions.
The first guard is the pivot tolerance: a tableau entry at or below `1e-11` times the largest magnitude of its column counts as zero.
It cannot block the entering column or become a pivot, and it does not enter a recession ray.
A division by such an entry would fill the tableau with values near `1 / eps`, which hide the true costs and right-hand sides.
The second guard: a leaving row whose right-hand side rounding moved below zero leaves at zero, so the entering variable never starts at a magnified negative value.
DesignOptPy accepts any positive entering coefficient, so its pivots differ where a column holds such an entry.
The guards remove most `NumericalError` results of degenerate programs, such as the barycentric distance programs of region geometry.
The endpoint checks still decide every status, so a damaged tableau returns `NumericalError`, not a false optimum.

The pivot tolerance can also hide a true small entry.
In `min -x` with `x, y >= 0`, `2^-40 x + y <= 1`, and `-x + y <= 0`, the column of `x` is `[2^-40, -1]`.
The floor `1e-11` hides its only blocking row, so the guarded tableau proposes the ray `x = t`.
The caller row `2^-40 x + y <= 1` refuses that ray, and the guarded run returns `NumericalError`. The optimum is `x = 2^40`, `y = 0`.
Therefore, when the guarded run returns `NumericalError`, the solver runs the plain tableau once.
The plain tableau is the textbook tableau: every positive entry can block or become a pivot, no right-hand side is reset, and every finite upper bound has a row.
Explicit bound rows act as clean blocking rows when no floor guards the pivots.
The plain result replaces the guarded result only when it is `Optimal`, `Unbounded`, or `Infeasible`, with the same certificates as in the guarded run.
Only a guarded `Optimal` also needs the own-scale row check described under the final finite-point feasibility below.
A program that the plain tableau certifies thus keeps a certified result, unless the guarded run exhausts the pivot budget first.
The plain run has its own full pivot budget. With a plain result, `n_iterations` counts the pivots of both runs.
`phase_one_iterations`, `phase_one_objective`, the history, the multipliers, and the evidence describe the plain run, and the message names both runs.
Tradeoff: a program that both runs fail costs about two solves.
Multipliers come from a separate least-squares solve with the unmodified rows of the final basis, so pivot rounding does not enter them.
The solve drops singular values below `rows * eps` of the largest one, as DesignOptPy does. Below that size, a singular value is indistinguishable from rounding.
An exact solve of a basis that a rounding-level pivot made nearly singular gives multipliers near `1 / eps`, and their rounding hides any stationarity residual.
This solve costs more than one LU factorization, once per solve. It does not change the pivots.
Pivots and shifts stay in the tableau formulation. The shift of each row uses one compensated sum, so a small product survives when large products cancel.

`Optimal` also requires a finite weak-duality lower bound, as in DesignOptPy.
With nonnegative `z`, sign-corrected row weights `y`, and residual costs `r = cost - y' A`, the bound is `y' rhs + sum(r[j] * limit[j])` over the negative `r[j]`.
`limit[j]` is the bound width of the column, or the smallest limit from a row with only nonnegative coefficients.
A negative residual on a column without a finite limit gives no finite bound.
A residual within its rounding, `8 * (rows + 1) * eps * (abs(cost[j]) + abs(A[j])' abs(y))`, counts as zero, because an exact zero residual would otherwise fail at random.
The tableau objective must match the bound within `optimality_tolerance * max(1, abs(primal), abs(dual))`, in normalized cost units.
Otherwise the result is `NumericalError`, because a stopped basis does not prove that no improving direction exists.
`evidence.dual_lower_bound` and `evidence.duality_gap` retain this bound in caller units.

`SimplexOptions::max_iterations` limits pivots across both phases and artificial-basis cleanup.
A zero limit is valid. It can return an already qualified basis without taking a pivot.
Otherwise, it returns `MaxIterations` when another pivot is required.
`phase_one_iterations` includes artificial-basis cleanup.
`phase_one_objective` stores the final artificial-variable sum when Phase I was required.

Three independent controls decide which pivot records `history` keeps. None of them changes the pivots,
`n_iterations`, the shared pivot budget, the phase results, or the result, because the records only read the tableau.

| Control | Default | Effect |
| --- | --- | --- |
| `retain_history` | `true` | `false` keeps no pivot record. |
| `retain_tableau` | `true` | `false` keeps each record with `tableau: None`. |
| `history_limit` | `None` | `Some(k)` keeps only the newest `k` records with their absolute iteration numbers; `Some(0)` keeps none. |

A record holds the absolute pivot count, the phase (cleanup pivots are phase 1), the candidate in caller coordinates,
its caller objective, the basis, the ratio-test step, and the post-pivot tableau when `retain_tableau` keeps it.
The tableau holds the remaining constraint rows and the reduced-cost row, with the right-hand side as the last column,
so it has `basis.len() + 1` rows. Its layout is the native tableau of the run (scaled, shifted, and split coordinates,
guarded or plain rules), so its values are comparable only within DesignOptRs.
Memory: one tableau holds `(rows + 1) * (columns + 1)` numbers, so the default records grow with the model size.
The cap applies while the solve runs, so the run never holds more than `history_limit` records, and `Some(0)` builds no snapshot.
After the plain fallback, the history is the history of the plain run.
DesignOptPy `SimplexOptions` has `retain_tableau` and `history_limit` with the same meanings; it spells "no record" as `history_limit=0`.

Final finite-point feasibility includes a coordinate scale `s[j]` for each variable.
Use the positive finite bound width. If finite endpoint subtraction overflows, use the maximum endpoint magnitude.
Use one for fixed or unbounded coordinates.
Each affine row uses the allowance `t * (abs(rhs) + sum(abs(A[j]) * (abs(x[j]) + s[j])))`.
Each finite bound uses `t * (s[j] + abs(bound[j]) + abs(x[j]))`.
Here `t` is `feasibility_tolerance`. Equality residuals use absolute values; inequalities use positive violations.
These scales are the same coordinate scales that the tableau uses, so a rounding error in `z` is proportional to `s[j]` in caller units.
Wide intervals make final qualification more permissive. Narrow intervals make it stricter than the previous unit-floor rule.
A wide interval can therefore accept a physical residual larger than native rounding error.
The guarded tableau caps this row allowance for its `Optimal` decision.
A guarded optimum also needs each caller row within the row's own scale, `t * (abs(rhs) + sum(abs(A[j]) * abs(x[j])))`.
This is the same allowance without the width term, so it is never larger.
The width term covers the rounding of a correct tableau. It cannot separate that rounding from the violation of a wrong basis.
A wrong basis occurs when the pivot tolerance hides a true small entry, and a wide `s[j]` then hides the violation of its point.
For example, in `min y` with `x, y >= 0`, `2 x + 2^-38 y <= 0`, and `5 y = 5`, no point meets both rows.
After row scaling, the column of `y` is `[2^-39, 1]`, so the floor `1e-11` hides the first row, and the guarded tableau stops at `[0, 1]`.
That point violates the first row by `2^-38`. This is inside the width-scaled allowance `t * (2 * 1 + 2^-38 * 2)`, about `2e-10`.
It is far above the own-scale allowance `t * 2^-38`, so the guarded run returns `NumericalError`, and the plain fallback certifies `Infeasible`.
The own-scale check divides each row by its largest own term, `abs(rhs)` or `abs(A[j] * x[j])`, before it compares the residual with the own scale.
No coordinate width enters this division, so a wide coordinate cannot round a violation to zero.
For example, with `x <= 2^1022` and the row `x + 2^-100 y <= 0`, the point `[0, 1]` has the own terms `0`, `2^-100`, and `0`.
A division by the width `2^1022` rounds both the violation `2^-100` and the own scale to zero. A division by the largest term `2^-100` keeps their ratio one.
Some rows cannot be measured in binary64 (64-bit floating point): a product `A[j] * x[j]` overflows, or every own term is below the normal range while a product of two nonzero factors exists.
Such a row counts as violated. A positive residual that rounds to zero after the division also counts as violated.
These rules are conservative. They can reject a true optimum, but they never accept a violation that the arithmetic cannot represent.
The plain result keeps the width-scaled allowance, because the plain tableau hides no entry.
In the example with `x <= 2^1022`, the plain tableau still returns `Optimal` at `[0, 1]`: its row scaling rounds the scaled coefficient `2^-100 / 2^1022` to zero, and the width-scaled allowance accepts the point.
`feasible` and `evidence.primal_residual` keep the width-scaled allowance in both runs, and each finite bound keeps its allowance.
Tradeoff: a correct guarded optimum whose row rounding exceeds the own-scale allowance, or whose row terms leave the floating-point range, costs one plain run.
The native linear solver and its linear callback check share the same allowance calculation.
They normalize row coefficients and coordinate terms before multiplying and summing them.
This keeps the comparison finite when an unnormalized allowance or row value would overflow.
For example, the origin `[-1e308, -1e308]` of `x1 + x2 <= 1` passes, although its raw row value overflows.
An infinite allowance never acts as proof of feasibility. Nonfinite candidates remain unqualified.

Downstream linear consumers inherit this tolerance agreement.
These include sequential linear programming elastic subproblems, feasible-direction stationarity subproblems, and region geometry and cut lifecycle solves.
Quadratic feasibility preparation also uses the linear solver, so its preparation success gate changes indirectly.
The restored quadratic candidate still passes the unchanged quadratic endpoint checks.

Positive artificial mass alone does not trigger an infeasible result.
The solver also checks a separating certificate against the caller coefficients and right-hand sides.
Its multipliers combine the caller rows into `g' x <= R`, which holds for every feasible `x`. The minimum of `g' x` over the box exceeds `R`, and simultaneous feasibility would contradict that.
`InfeasibilityCertificate` retains these multipliers and the positive contradiction magnitude.
`inequality_multipliers` holds one nonnegative multiplier per caller inequality row. `equality_multipliers` holds one unrestricted multiplier per caller equality row. The multipliers use caller units.
The certificate has no bound multipliers. Adding the bound row `x[j] <= u[j]` with a multiplier `v >= 0` subtracts `v * (u[j] - x[j]) >= 0` from the contradiction at each box point, so a bound multiplier cannot strengthen a proof that already minimizes over the box.

The rows of the tableau are rounded, so the tableau value of the contradiction proves nothing by itself.
For example, `x1+x2=2^21`, `x1+2*x2=3*2^20`, `2*x1+3*x2=5*2^20` has the exact solution `[2^20, 2^20]`.
Phase I rounding leaves a positive artificial sum there, but in caller units the coefficient remainder is `[0, 2^-54]` and the combined right-hand side is `+2^-34`.
Combining all rows gives `g' x <= R` for every feasible `x`. Compensated sums evaluate `g` and `R`, because their terms cancel by design.
The exact sign of each `g[j]` selects its descending direction. A term `g[j] * x[j]` has the minimum `g[j]` times the finite bound in that direction.
A nonzero `g[j]` without such a bound has no minimum, so the proof fails. A small remainder is not harmless: `8*x1 + (8+2^-49)*x2 = 8`, `5*x1 + (5+2^-50)*x2 = 4` admit the distant point `[-2^52, 2^52]` exactly.
Each minimum term has the coefficient-evaluation error `8 * (rows + 1) * eps * sum(abs(terms))` times the bound magnitude.
The contradiction `min(g' x) - R` must exceed these errors and the same relative bound on `R`. An unsafe product rejects the proof. An uncertain certificate gives `NumericalError`, not `Infeasible`.
Two multiplier candidates reach this check. Short multipliers cancel exactly when the true multipliers are small rational numbers. Multipliers with a small coefficient margin give a basic coordinate with only a lower bound a sign that points to that bound.
Tradeoff: rounded multipliers of general real rows rarely cancel exactly on a free coordinate, so a truly infeasible problem with such rows and a free coordinate in the Phase-I basis can give `NumericalError`.

`ProgramResult::infeasibility_candidates` lists the candidates that the solver built, in build order, as
`InfeasibilityCandidate` records with `separation`, `inequality_multipliers`, `equality_multipliers`, `contradiction`,
and `stationarity_residual`. The list has zero to two entries, and it is empty unless Phase I ended stationary with a
positive artificial sum. Listing rule, as in DesignOptPy:

- A candidate whose basis solve fails, or whose dual has a nonfinite weight, is not listed, and the loop stops.
- A listed candidate holds the multipliers that the verifier tested: the short-grid form for the plain candidate,
  the unrounded form for the margin candidate. So its verdict can be recomputed from the listed multipliers alone.
  The short-grid form divides the unrounded multipliers by one positive scalar (the smallest significant magnitude),
  rounds each ratio to a multiple of `2^-20`, and sets each entry of magnitude at most `2^-30` of the largest one to
  zero. It is therefore close to a positive multiple of the unrounded multipliers, but in general not exactly one,
  and its contradiction is in those rescaled units.
- A listed candidate whose separation `rhs' y` is not above `optimality_tolerance` has no verdict
  (`contradiction` and `stationarity_residual` are `None`), and the loop stops.
- The loop stops after the first verified candidate. `infeasibility_certificate` then equals that last candidate.

`separation` is in native tableau units. `stationarity_residual` is the largest `abs(g[j]) / sum_i(abs(A[i, j]) * abs(y[i]))`
over the coordinates without a finite bound in the descending direction of the rounded combined coefficient `g[j]`.
Such a coordinate must cancel exactly for a proof, so a positive value shows how far a failed candidate was from a proof.
It is zero when no such coordinate exists, and `None` when the verifier stopped before it, for an unsafe right-hand-side
product or a nonfinite combined value. A verified candidate has zero. The residual never changes a verdict.
After the plain fallback, the candidates describe the plain run. Quadratic results keep an empty list.
DesignOptPy `LinearProgrammingResult` also returns a `SimplexDualCertificate` in the internal units of its tableau.
DesignOptRs has no such record: its native equivalents are `evidence.dual_lower_bound`, `evidence.duality_gap`, and the
caller-unit multipliers, which the endpoint checks of every status already use.

An unblocked descending variable defines a candidate recession direction.
The solver checks both its origin and direction against original constraints and bounds before returning `Unbounded`.
`unbounded_ray` retains the improving direction.
The returned point must meet each row and bound within rounding, so a rounded solution of `3*x = 1` passes.
The direction checks use the actual returned coordinates, without normalization that could erase a small component.
Each equality slope must be exactly zero and each inequality slope must be exactly nonpositive. The objective slope must be strictly negative. Bound directions must preserve every finite endpoint.
The row slopes use exact signs because a ray goes to any distance, so a rounding-level slope grows without limit. Free coordinates, `c = [-1, 0]`, `E = [[1, 1 + 2^-52], [1, 1]]`, and `d = [0, 0]` force `x = 0`, although a computed direction near `[1, -1]` has only a rounding-level slope.
The origin and the objective slope use the cancellation error bound `8 * (n + 2) * eps * sum(abs(terms))`. An origin row passes within this bound. The objective slope must lie below minus its bound, because a zero slope gives no descent. A sum beyond the floating-point range fails, because an infinite bound accepts any residual.
The bound is relative to the terms, so the tolerances of finite-point feasibility do not apply: the rows `x1 = 0`, `x1 = 1e-14` fail at `x1 = 0`.
A failed check or an unsafe product returns `NumericalError` with no retained ray. A false `Unbounded` is worse than this refusal.
Phase I never proposes a ray, because its artificial sum has the lower limit zero.
Tradeoff: a computed direction rarely has an exact zero slope on a binding row with general real coefficients, so a truly unbounded problem with such a row can return `NumericalError`.
Limit: the origin check stays relative, because an origin stays at one point and the solver defines feasible by a relative tolerance. A ray from a rounded origin can therefore pass on rows that are inconsistent only at a rounding level: `c = [0, -1]`, `E = [[3, 0], [3, 0]]`, `d = [1, 1 + 2^-51]` reports `Unbounded`, although no exact point meets both rows.
The quadratic solver keeps a stricter origin rule: an exactly feasible origin. Its direction signs follow the same exact rule.

## Native convex active-set quadratic programming

Call `solve_quadratic_program(&program, initial_point.view(), &options)`.
The starting vector must be finite and have the model dimension.
It can violate affine rows or variable bounds.
The solver repairs an infeasible start with the native linear feasibility solver.
`feasibility_max_iterations` limits this separate repair budget.
The quadratic iteration budget counts completed working-set changes and accepted steps, including constraint releases.

Only the symmetric part of the quadratic coefficient matrix affects the objective.
The solver checks its diagonal and balances diagonal units before checking eigenvalues.
A positive semidefinite matrix has nonnegative curvature in every direction.
Materially negative balanced curvature, negative diagonals, and nonzero coupling to zero diagonals are invalid.
Tiny negative eigenvalues within the roundoff guard receive numerical convexity qualification only.
`minimum_scaled_eigenvalue` exposes the balanced check result.
The solver does not silently replace the objective with a projected positive matrix.

The algorithm follows these steps:

1. Keep independent equality rows and tight independent inequality rows as the working set.
2. Construct directions perpendicular to working rows. These tangent directions preserve active constraints.
3. Diagonalize the tangent quadratic model. Independently check that positive curvature is resolved despite cancellation.
4. Move toward its finite minimum, or follow an independently certified flat descending component.
5. Stop at the first inactive blocking inequality. Add an independent blocker to the working set.
6. At each iterate, solve `W' lambda = -(g + H p)` for working-set multipliers, where `p` is the tangent step.
   These multipliers belong to the corrected point `x + p`.
7. At a small tangent step, release an inequality with a material negative multiplier.
   Otherwise apply the final small correction and check original-model optimality evidence at `x + p`.

`ActiveSetOptions::lagrange_tolerance` (default `1e-10`) decides when a negative multiplier is material in step 7.
For an active inequality `k` and a coordinate `j`, the solver compares the contribution `max(0, -lambda_k) |W_kj|`
with the gradient-balance terms `s_j = (|H| |x|)_j + |c_j| + (|W'| |lambda|)_j` of that coordinate.
Here `H` is the Hessian, `c` the linear coefficients, and `W` the normalized working rows.
Row `k` is material when some coordinate has `contribution_kj > lagrange_tolerance * s_j`.
The solver releases the row with the largest severity `max_j contribution_kj / s_j` and repeats the iteration
with a zero step.
The test compares contributions, not raw multipliers, so it keeps its meaning when the objective or a row is rescaled.
`optimality_tolerance` stays the tolerance of the KKT residuals and the gap of the final certificate.
The two tolerances are independent. A larger `lagrange_tolerance` keeps rows whose negative multipliers are small
against the gradient balance. If such a multiplier still fails the final certificate, the result reports the failure.
In `min x^2 - 2 x` on `[0, 4]` from `x = 0`, the lower bound has severity `0.5`.
A tolerance below `0.5` releases it and reaches the optimum `x = 1`.
A tolerance of `1` keeps it, and the certificate of `x = 0` fails with `NumericalError`.

`ActiveSetOptions::tangent_basis` selects how step 2 builds the orthonormal tangent basis `Z` with `W Z = 0`.
The default `TangentBasis::GramSchmidt` projects each coordinate axis against the Gram-Schmidt row basis and the
accepted tangent columns, twice. This costs about `4 n^3` operations per iteration for `n` coordinates.
`TangentBasis::Householder` factors `W' = Q R` once by Householder QR. The last `n - k` columns of the orthogonal `Q`
are orthogonal to the `k` working rows, so they are the tangent basis, and the same factor gives the multipliers of step 6.
This costs about `4 n^2 k` operations per iteration.
Both choices keep the Gram-Schmidt independence test of step 1 and step 5, so `rank_tolerance` keeps its meaning.
Tradeoff: the Householder basis is another orthonormal basis of the same tangent space. The reduced quadratic,
the steps, and the multipliers then change by rounding, so the history, the iteration count, and the status of a
near-degenerate model can differ from the default.
For an active bound row, Gram-Schmidt keeps the other coordinate axes exactly, but the Householder columns have
rounding-level components across the row. In `min x0^2 + x1^2 - 2 x0 - 2 x1` with `x0 + x1 <= 1` on `[0, 3]^2` from
`[0, 0]`, a Householder step leaves `x1 >= 0` by `2.2e-16`, so the solve takes 6 iterations instead of 5.
Both reach the optimum `[0.5, 0.5]` with multiplier one.
On random convex models with `n` box-bounded coordinates and `n / 2` rows, both choices gave the same statuses and
iteration counts, and objectives within `1e-15`. The Householder choice took about 0.75 of the time at `n = 10`,
0.5 at `n = 20`, 0.25 at `n = 50`, and 0.2 at `n = 100` (medians of 9 solves of 5 models per size).

Dependent equalities are allowed: the solver keeps an independent subset. Rank-deficient quadratic curvature is allowed.
A flat objective direction can leave several optimal solutions.
A flat descending direction can establish unboundedness when no inequality blocks it.
An unreliable rank calculation, inconsistent blocker, or failed certificate returns a numerical failure.
Small step magnitude only requests a KKT check. A failed check returns `NumericalError`, as in Python.
This status reports the failed certificate, and the result retains the corrected point and its evidence.

If a trial rounds back to the accepted point, the solver checks complete original-model KKT evidence before stopping.
The check requires primal feasibility, a finite objective, stationarity, multiplier signs, complementarity, and the dual gap when available.
A passing check returns `Optimal` only when the direction is not a proposed recession ray.
The full tangent step `x + direction` must also round back to `x` in every coordinate.
Rounding of only the shortened step `x + alpha * direction` does not establish stationarity.
The coordinate-scale multiplier test of step 7, with `lagrange_tolerance`, must find no active inequality that requires release.
A failed guard or complete evidence check still returns `NoRepresentableProgress`.
This endpoint qualification adds no completed step or history record.
A full-rank working set can leave no tangent freedom while its computed multipliers retain rounding residuals.
The complete evidence check can qualify that endpoint without discarding a representable step.

The solver does not infer a recession direction from small relative curvature.
Any strictly positive curvature eventually makes the quadratic increase along a sufficiently long ray.
Cancellation can obscure the signs of tiny eigenvalues in a nearly singular positive-definite model.
The solver checks each proposed tangent curvature against the magnitudes of its contributing terms.
Tiny positive diagonal curvature remains resolved when those terms do not cancel.
Unresolved nonzero gradient components return `NumericalError` instead of being divided by uncertain eigenvalues.
This can leave a valid but ill-conditioned problem unclassified.

A quadratic recession certificate requires exact cancellation of every Hessian-row product with the returned direction.
If the entire projected gradient has certified zero curvature, its negative supplies a direct descending ray.
This avoids dividing by roundoff eigenvalues for exactly rank-deficient models.
Fused multiply-add recovers product rounding remainders. Error-free sum expansions retain addition remainders.
These expansions represent the exact arithmetic result for the supplied floating-point coefficients and direction.
Unsafe extreme products or intermediate overflow leave that certificate unavailable.
An unavailable flatness certificate returns numerical failure; a small rounded residual cannot substitute for it.
The same certificate also requires exact affine equality slopes and reliable nonpositive inequality slopes.
A quadratic certificate requires the same exactly feasible origin as the linear certificate.
A nearly dependent equality can still prohibit all movement, even when numerical rank selection drops its row.
Such a direction now fails certification instead of reporting unboundedness from its small residual.

## Supplied-start quadratic preparation and checked steps

The QP solver clips the supplied design into its bounds before preparation.
If the affine constraints still fail, preparation solves for a scaled displacement from that design.
An unconstrained free coordinate starts with zero displacement, so repair preserves its supplied value.
`feasibility_max_iterations` defaults to 100 preparation pivots.
`phase_one_iterations` counts this preparation independently from QP steps.
`preparation_result` retains the displacement solver result and its numerical certificates.
`preparation_program` retains the complete displacement model so those certificates can be checked independently.
The retained preparation point uses displacement coordinates, rather than original design coordinates.
A failed preparation keeps the clipped supplied design. `initial_point` stores the accepted prepared start on success.

QP stationarity and multiplier-release checks use each coordinate's defining term magnitudes.
A large derivative normal to an equality cannot hide a material negative multiplier in another coordinate.
The stationarity check also allows a rounding floor of `8*n*eps` times the largest coordinate scale.
The multiplier and tangent solves have errors relative to the whole vector.
Without the floor, a coordinate with a tiny scale or a value near zero can never pass.
The solver then never reads the multiplier signs. It stops at the iteration limit or with `NoRepresentableProgress`.
The floor only requests the multiplier and original-model checks, so it weakens no certificate.
Working-set multipliers use Householder QR, because the working set has independent rows.
The singular-value decomposition of `nalgebra` lost accuracy on nearly dependent rows and gave a wrong multiplier sign.
A projection-rounding allowance removes unresolved cancellation in the tangent gradient.
It does not weaken the separate exact recession certificate.
Before committing a trial, the solver checks finite coordinates and scaled original-model primal feasibility.
A failed trial keeps the accepted design and working set, with no completed QP iteration added.

## Configurable benchmark coefficients

`ackley_with_parameters` takes `AckleyParameters { a, b, c }`.
`branin_with_parameters` takes `BraninParameters { a, b, c, r, s, t }`.
All coefficients must be finite. Negative finite values are permitted.
Their `Default` implementations use the published coefficients.
The `ackley` and `branin` registry functions retain those defaults and the existing reference limits.
Changing coefficients changes the landscape; the registry's minimum metadata then does not apply.
Python exposes these coefficients as keyword arguments on `ackley` and `branin`.

## Program results and multiplier units

Both solvers return `ProgramResult`.
`Optimal` and `success = true` require original-model feasibility and passing endpoint checks.
`Infeasible`, `Unbounded`, `MaxIterations`, and numerical stops never report success.
An objective can be absent after arithmetic overflow.
A failed candidate can violate constraints. Read `feasible` and `evidence` independently from the status.
`feasible` is `None` when simplex stops during Phase I. Phase-II results and QP candidates use `Some(bool)`.
This keeps unavailable qualification separate from a verified violation.
`feasible` describes numerical finite-point feasibility under the selected tolerance.
It can remain true after an unboundedness check returns `NumericalError` for an uncertified exact origin.

`inequality_multipliers` contains only caller inequality rows.
`equality_multipliers` contains only caller equality rows.
`lower_bound_multipliers` and `upper_bound_multipliers` each contain one entry per variable.
The multiplier sign convention is

```text
gradient + Aᵀ inequality_multipliers + Eᵀ equality_multipliers
         - lower_bound_multipliers + upper_bound_multipliers = 0.
```

Inequality and bound multipliers must be nonnegative.
Equality multipliers have no sign restriction.
Simplex converts each tableau row weight `w` to caller units with `-w * sign * objective_scale / row_scale`, and a bound
multiplier also divides by the coordinate scale. These conversions multiply the binary mantissas and add the exponents,
so a representable multiplier stays finite also when one intermediate product would leave the floating-point range:
`2 * 1e308 / 1e308` gives `2`, not infinity. A multiplier beyond the floating-point range stays an infinity in these
`Array1<f64>` fields. The KKT residuals of the result are then unavailable, so the status is `NumericalError`, not
`Optimal`. DesignOptPy reports such a multiplier family as `None` instead.
Limit: the KKT residuals multiply caller coefficients by multipliers, so coefficients near `1e308` with a multiplier
above one can still overflow there and give `NumericalError` where DesignOptPy reports `optimal`.
`active_inequalities` marks tight rows within the feasibility tolerance.
Its layout is caller inequalities, all upper coordinates, then all lower coordinates.
An infinite bound has a false entry. A tight row can have a zero multiplier.
Retained working-set history uses the compact finite-bound layout instead.

`KktEvidence` stores Karush-Kuhn-Tucker residuals.
These combine primal feasibility, gradient balance, multiplier signs, and complementary slackness.
Complementary slackness requires each multiplier times its unused inequality allowance to vanish.
Quadratic primal residuals and all optimality residuals divide by one plus their defining term magnitudes.
Simplex primal residuals use the coordinate-scale allowances described under Native two-phase simplex.
The feasibility and optimality tolerances therefore qualify relative original-model evidence.
Bound residuals scale both finite operands before subtraction and addition.
This prevents large finite violations from disappearing through an infinite denominator or a discarded NaN.
Simplex restores a finite endpoint when a returned coordinate exceeds that endpoint only within the feasibility tolerance.
This restores fixed coordinates exactly after quadratic feasibility repair.
Independent original-model checks apply after restoration, including all affine constraints and the objective.

The solver also constructs a convex tangent lower bound when it is finite.
It minimizes the residual Lagrangian gradient over the variable intervals.
Any negative inequality multiplier is clipped to zero for this independent bound.
The candidate objective minus this lower bound is the duality gap.
A finite gap must pass the relative objective tolerance before optimality is reported.
An unavailable finite lower bound remains `None`; numerical KKT checks still apply.
These floating-point checks provide numerical evidence, rather than exact arithmetic proofs.

`retain_history` controls diagnostic storage independently from counts and certificates.
Simplex records completed pivots. `SimplexOptions::retain_tableau` and `history_limit` also decide whether each pivot record
keeps its tableau and how many of the newest records stay (see Native two-phase simplex).
Quadratic history records completed working-set changes and accepted steps, without a tableau.
Both results include elapsed wall-clock time.

## Residual-based least squares

`Residual::evaluate` accepts one design vector and returns one residual vector.
Residual count must remain fixed and positive.
`Jacobian::evaluate` accepts the same design vector.
It returns a finite matrix with residual derivatives in rows and design variables in columns.
Mutable closures implement both traits. No thread-safety bound is imposed.

Both methods minimize `F(x) = 0.5 * residual(x)ᵀ residual(x)`.
The methods are unconstrained. They do not apply boxes or general affine constraints.

```rust
use designopt_core::Result;
use designopt_point::least_squares::{GaussNewtonOptions, gauss_newton};
use ndarray::{Array1, ArrayView1, array};

let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
    Ok(array![x[0] - 1.0, 2.0 * (x[0] - 1.0)])
};
let result = gauss_newton(
    &mut residual, array![3.0].view(), &GaussNewtonOptions::default(), None, None,
)?;
// The result is stationary near x = 1. Numerical Jacobian probes count as residual calls.
```

`gauss_newton` linearizes residuals as `r(x + p) ≈ r(x) + Jp`.
It solves `min ||Jp + r||` with singular-value decomposition.
Singular values measure resolved independent response directions.
`rank_tolerance` controls which singular values contribute to the minimum-norm step.
Dependent columns and underdetermined systems are allowed.
Truncating small singular values improves stability but can change the path and final solution quality.
Armijo backtracking accepts only strict decrease and sufficient first-order predicted decrease.

`levenberg_marquardt` solves the augmented model

```text
[J; sqrt(damping) I] p ≈ [-r; 0].
```

The identity rows penalize step length without forming the less stable normal matrix `JᵀJ`.
The solver compares actual objective reduction with reduction predicted by the undamped residual model.
Poor agreement increases damping. Strong agreement decreases damping.
`acceptance_threshold` must lie in `[0,0.25)`, matching the maintained Python method.
This limit keeps every ordinary rejected trial in the damping-increase regime.
Each rejected trial counts as an attempted step.
The Jacobian is reused after rejection because the retained design has not changed.

Use `GaussNewtonOptions::common` or `LevenbergMarquardtOptions::common` for shared controls.
Without an analytic Jacobian, central differences require two residual probes per variable.
`jacobian_step` controls the relative probe spacing.
Unrepresentable probes stop with numerical failure.
Invalid residual or Jacobian callback values return an evaluation error.
Callback errors propagate without being converted to solver success.

## Least-squares result signals and diagnostics

`LeastSquaresResult` stores the retained design, residuals, cost, status, and residual-gradient norm.
Success requires finite endpoint `max(abs(Jᵀr)) <= gradient_tolerance`.
The final permitted accepted step receives an endpoint Jacobian and stationarity check.
A small displacement without stationarity returns `Stalled`.
A stationary result can retain nonzero residuals.
Stationarity alone does not establish a local minimum or a global minimum.

`max_evaluations` caps all residual calls, including numerical derivative probes and rejected trials.
The solver checks the cap before each callback invocation.
An interrupted Jacobian cannot supply endpoint stationarity evidence.
A zero residual-call budget returns absent residuals and objective values.
A zero iteration budget evaluates the initial residual only.

`counts.objective` counts residual calls. `counts.gradient` counts attempted Jacobian calculations.
`counts.subproblems` counts attempted singular-value residual-model solves, including final endpoint rank evaluation.
Constraint and Hessian callback counts remain zero.
Optional history includes residuals, Jacobians, gradients, rank, direction, trials, and acceptance evidence.
Levenberg-Marquardt records damping and model-agreement evidence.
The progress callback observes every attempt independently from history storage.
It returns true to request `Stopped`.
`history_stride` selects first, latest, and stride-aligned records.
`history_limit` keeps the most recent selected records.

## Numerical scope and qualification

These dense methods target small and moderate, reasonably scaled engineering models.
They do not provide sparse factorization, presolve, exact arithmetic, or commercial-solver robustness.
Extreme coefficient magnitudes can overflow or make rank decisions unreliable.
Such cases can return numerical failure instead of a mathematical classification.
Constraint row scaling does not eliminate the need for meaningful variable units.

Focused behavioral tests reside in `tests/programming_behavior.rs` and `tests/least_squares_behavior.rs`.
They cover analytic optima, multiplier signs, dependent equations, phase-I infeasibility, and recession rays.
Simplex cases also reject material narrow-interval violations and accept row rounding within a wide coordinate allowance.
A guarded optimum must also meet each caller row within the row's own scale, also next to a coordinate width of `2^1022`.
They retain feasible finite candidates when coordinate allowance sums exceed the floating-point range.
Callback cases check that native and observed linear residuals use the same coordinate-scale allowance.
They also cover degeneracy, tiny positive curvature, rank-deficient residuals, hard budgets, and false-success prevention.
Audit regressions cover fixed bounds near 1e308, unresolved positive curvature, and represented small Newton steps.
They also cover nearly dependent equality/inequality rows and valid exact affine recession directions in both solvers.
Contradictory affine rows test that approximate feasible origins never establish unboundedness in either solver.

## Change record — 22 October 2026

- Add native two-phase simplex with phase-I separating evidence and original-model recession checks.
- Add native convex active-set quadratic programming with feasibility repair and original-unit multipliers.
- Add explicit program KKT evidence, finite lower-bound gaps, optional histories, counts, and elapsed time.
- Add native Gauss-Newton and Levenberg-Marquardt methods with singular-value residual solves.
- Add analytic or central numerical Jacobians, hard residual budgets, progress callbacks, and stationarity-only success.
- Repair overflowing bound-feasibility ratios and prevent uncertain curvature from certifying quadratic unboundedness.
- Attempt represented nonstationary quadratic steps even when their magnitudes are below the small-step heuristic.
- Require exact affine direction signs for linear and quadratic unbounded certificates, independently from finite-point feasibility tolerances.
- Require an exactly feasible returned origin before either solver reports unboundedness; retain numerical feasibility as a separate field.
- Add bounded callback coefficient recovery, grouped schema checks, separate sampled validation, and native LP/QP workflow wrappers.
- Align the Levenberg-Marquardt acceptance threshold with the source domain `[0,0.25)` so rejection can increase damping.
- Derive automatic probe radii from represented centers and endpoints to preserve valid rounded and subnormal intervals.
- Scale coefficient products and quotients by binary exponents to retain representable mixed coefficients and both symmetric quadratic contributions.
- Return numerical failure when a nonzero complete product cannot remain finite and nonzero, instead of silently discarding it.

The component changelog records continuation changes. The parent integration owns the workspace changelog.

## Alignment change record - 24 October 2026

- Add explicit Dantzig/Bland selection with Dantzig default.
- Retain supplied-start QP displacement preparation and count only completed steps.
- Check coordinate-local multiplier signs and accepted trial feasibility.
- Retain per-output resolution diagnostics without rejecting finite constant models.
- Reject materially rounded probes before callback work and use four validation designs.
- Qualify callback-program candidates with actual residuals and report every callback phase count.
- Expose finite Ackley and Branin coefficients while retaining registered defaults.
- Preserve scaled coefficient products and independent mathematical certificates.

Qualification is held for root integration. This source change record does not claim passing tests or numerical parity.
