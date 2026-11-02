# Native coefficient programs and residual methods

`programming` solves linear and convex quadratic coefficient models.
`coefficients` recovers those models from bounded batched callbacks.
`least_squares` solves unconstrained nonlinear residual models.
These modules use native Rust arithmetic, `ndarray` 0.17, and `nalgebra` 0.35.
They do not invoke foreign numerical solvers.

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

`CoefficientProbeOptions` controls the callback domain, center, scale, batch size, and retained samples.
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
`retain_probes` additionally retains points, grouped outputs, and per-batch application metadata.

Call `validate_affine_coefficients` or `validate_quadratic_coefficients` for independent sampled checks.
Four deterministic designs use the center and three off-center patterns within the physical bounds.
Their normalized offsets are 0, base, -0.41*base+0.19, and 0.67*base-0.23.
The batch cap applies to these validation calls.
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
Every physically movable program coordinate needs a positive probe scale.
A zero-scale restriction is valid for low-level recovery but cannot define a program on a larger domain.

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

1. Replace each unrestricted variable by the difference of two nonnegative variables.
2. Append finite upper and lower bounds as inequality rows.
3. Normalize constraint rows and add slack or artificial variables.
4. Minimize the artificial-variable sum during Phase I.
5. Remove artificial variables from the basis. Remove redundant transformed equations when necessary.
6. Minimize the original linear objective during Phase II.
7. Check the returned candidate and numerical certificates in original coefficient units.

A slack variable measures unused inequality allowance.
An artificial variable provides a temporary initial basis for an equality or reversed inequality.
A pivot exchanges one basic variable while preserving the constraint equations.
`pivot_rule` defaults to `PivotRule::Dantzig`, which enters the largest improving reduced cost.
It keeps the first leaving row on an exact ratio tie.
`PivotRule::Bland` enters the first improving column and prefers the smallest basic-variable index on a leaving tie.
Bland prevents exact-arithmetic cycling at degenerate vertices. Dantzig can use fewer pivots on other models.
A pivot cap can therefore return a different partial candidate under these two policies.
Full-rank bases are rebuilt from the original equations after each pivot.
This extra dense factorization limits accumulated pivot error.
Split-variable columns retain their exact opposite signs.
Cancellation-aware pivot checks avoid treating rounded zero coefficients as valid limiting rows.

`SimplexOptions::max_iterations` limits pivots across both phases and artificial-basis cleanup.
A zero limit is valid. It can return an already qualified basis without taking a pivot.
Otherwise, it returns `MaxIterations` when another pivot is required.
`phase_one_iterations` includes artificial-basis cleanup.
`phase_one_objective` stores the final artificial-variable sum when Phase I was required.

Final finite-point feasibility includes a coordinate scale `s[j]` for each variable.
Use the positive finite bound width. If finite endpoint subtraction overflows, use the maximum endpoint magnitude.
Use one for fixed or unbounded coordinates.
Each affine row uses the allowance `t * (abs(rhs) + sum(abs(A[j]) * (abs(x[j]) + s[j])))`.
Each finite bound uses `t * (s[j] + abs(bound[j]) + abs(x[j]))`.
Here `t` is `feasibility_tolerance`. Equality residuals use absolute values; inequalities use positive violations.
These scales define a unit-consistent tolerance agreement with the Python simplex.
They do not bound native tableau rounding error.
Native split-variable columns remain in caller units. Only constraint rows receive maximum-magnitude normalization.
Wide intervals make final qualification more permissive. Narrow intervals make it stricter than the previous unit-floor rule.
A wide interval can therefore accept a physical residual larger than native rounding error.
This agreement changes finite-point qualification without changing pivot decisions or endpoint restoration.
The native linear solver and its linear callback check share the same allowance calculation.
They normalize row coefficients and coordinate terms before multiplying and summing them.
This keeps the comparison finite when an unnormalized allowance would overflow.
An infinite allowance never acts as proof of feasibility. Nonfinite candidates and row values remain unqualified.

Downstream linear consumers inherit this tolerance agreement.
These include sequential linear programming elastic subproblems, feasible-direction stationarity subproblems, and region geometry and cut lifecycle solves.
Quadratic feasibility preparation also uses the linear solver, so its preparation success gate changes indirectly.
The restored quadratic candidate still passes the unchanged quadratic endpoint checks.

Positive artificial mass alone does not trigger an infeasible result.
The solver also checks a numerical separating certificate.
Its nonnegative inequality multipliers cancel variable coefficients with unrestricted equality multipliers.
The combined right-hand side is negative. Simultaneous feasibility would contradict that inequality.
`InfeasibilityCertificate` retains these multipliers and the positive contradiction magnitude.
Its inequality layout includes caller inequalities, finite upper bounds, and finite lower bounds.

An unblocked descending variable defines a candidate recession direction.
The solver checks both its origin and direction against original constraints and bounds before returning `Unbounded`.
`unbounded_ray` retains the improving direction.
The returned point must satisfy every original affine equality exactly and every inequality without a positive residual.
It must also satisfy each literal finite bound. Relative finite-point feasibility alone cannot establish this origin.
Error-free expansions evaluate each affine residual, including its original right-hand side.
The direction checks use the actual returned coordinates, without normalization that could erase a small component.
Each equality slope must be exactly zero. Each inequality slope must be nonpositive.
The objective slope must be strictly negative. Bound directions must preserve every finite endpoint.
Error-free product/sum expansions establish these signs; an unavailable sign returns numerical failure.
Finite-point feasibility tolerances do not establish infinite recession directions.
They also do not prove that a feasible origin exists when nearly contradictory rows pass those tolerances.
An unavailable exact origin or direction certificate returns `NumericalError` with no retained ray.
This conservative policy can leave a truly unbounded model unclassified when no exactly feasible floating-point witness is returned.
For example, a rounded solution of `3*x = 1` cannot establish an exact origin, although the real equation is feasible.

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
7. At a small tangent step, release an inequality with a negative multiplier.
   Otherwise apply the final small correction and check original-model optimality evidence at `x + p`.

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
The existing coordinate-scale multiplier test must find no active inequality that requires release.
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
Simplex records completed pivots. Quadratic history records completed working-set changes and accepted steps.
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
They retain feasible finite candidates when coordinate allowance sums exceed the floating-point range.
Callback cases check that native and observed linear residuals use the same coordinate-scale allowance.
They also cover degeneracy, tiny positive curvature, rank-deficient residuals, hard budgets, and false-success prevention.
Audit regressions cover fixed bounds near 1e308, unresolved positive curvature, and represented small Newton steps.
They also cover nearly dependent equality/inequality rows and valid exact affine recession directions in both solvers.
Contradictory affine rows test that approximate feasible origins never establish unboundedness in either solver.
Local qualification logs reside under `.artifacts/2026-10-22_rust-port/programming` at the repository root.
Continuation callback recovery checks reside under `.artifacts/2026-10-22_rust-parity-continuation/programming`.
Reviewed geometry and severe-scale arithmetic repairs use `.artifacts/2026-10-22_rust-parity-continuation/programming-p2-repairs`.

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
