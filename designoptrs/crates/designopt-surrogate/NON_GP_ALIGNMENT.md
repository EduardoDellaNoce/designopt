# Non-Gaussian regression contracts

This guide describes target-aligned behavior introduced after the Python/Rust split.
All arrays use finite float64 values unless a result signal explicitly permits infinity or NaN.
A design or response occupies one row. Fits filter nonfinite paired rows.
Updates must add at least one finite paired row. Failed fits preserve the previous fitted state.
The retained training data include accepted finite zero-weight rows, even when a learner excludes them internally.

## Linear and polynomial models

Generalized linear fitting minimizes `r^T W r`. The supplied matrix is a direct residual weight, not an inverse covariance.
After finite-row filtering, divide W by its largest absolute entry.
Accept symmetry when `||W-W^T||_F <= 1e-12 * max(1, ||W||_F)`.
Fit the symmetric part `(W+W^T)/2`, because the antisymmetric part contributes zero to the quadratic form.
Eigenvalues below `-n*eps*max(abs(eigenvalues))` indicate an invalid negative weight direction.
Clip only negative values inside that roundoff tolerance. Minimum-norm singular-value decomposition handles deficient rank.
Existing native ridge penalties keep their absolute observation-weight meaning.

`PolynomialOptions.maximum_feature_bytes` defaults to 536870912 bytes (512 MiB).
The estimate for each fit or prediction is:

`8 * ((2*rows + 3*dimensions + 2)*(terms-1) + rows)`.

Count all total-degree terms first. Check the term budget, then the byte budget, before enumeration and feature allocation.
Fits count retained finite rows. Updates count all combined retained rows.
Predictions run in blocks of at most 16,384 rows and count the rows of one block, so large pools stay within the budget.
Split large queries into explicit row batches or raise the byte budget.
Degree zero is a constant mean model and still checks its row-dependent byte estimate.
The estimate excludes the solver workspace, coefficients, and final predictions. It is not a process memory limit.
Features that overflow raise an owned scaling error before the least-squares solve.
A nonfinite mean raises an owned float64 overflow/nonfinite-coefficient error with a scaling or nearer-query remedy.

## Extreme-unit regression metrics

Normalize observation weights by their largest value before summing them.
This accepts finite weights whose raw sum would overflow.
Compute residual, centered-residual, and centered-observation root mean squares after scaling each column by its largest magnitude.
The scale cancels mathematically and prevents intermediate squares from overflowing or underflowing.

MSE is RMSE squared. MSE may be positive infinity or zero from the documented floating-point range limit.
RMSE and quality ratios can remain valid in both cases.
R-squared and explained variance use squared ratios of scaled roots. These ratios can be negative infinity.
Constant-target quality ratios remain unavailable NaN values.
Unrepresentable residuals, maximum errors, centered values, and SMAPE denominators raise errors naming their quantities.
Zero-weight rows still affect maximum error, but no other weighted metric or logarithmic-domain decision.

## Custom nonlinear formulas

`NonlinearSurrogate::with_response` returns `Result<Self>`.
Custom callbacks require explicit nonempty finite initial parameters at construction:
`NonlinearInitialParameters::Shared` (one vector for every output) or `PerOutput` (one vector per output, in output order).
The automatic parameter seed (`Automatic`) has meaning only for the built-in independent-quadratic formula.
Fit validates mutable options again. It also requires one `PerOutput` vector per measure column, before any callback call.
Each output fit starts from its own vector, as DesignOptPy does with a sequence of start arrays.
Solver, bound, loss, and recovery semantics otherwise remain unchanged.

## Hierarchical stepwise regression

`StepwiseLinearOptions` contains `p_enter`, `p_remove`, `upper`, `retain_history`, `workers`, and `screening`.
Defaults are 0.05, 0.10, interactions, false, one worker, and `StepwiseScreening::Refit`.
Require `0 < p_enter < p_remove < 1`.
The former feature-count, direction, cross-validation, and tolerance controls are removed.

Start from an intercept-only fit on raw design coordinates.
For each eligible addition, fit the expanded weighted least-squares model.
Add the first term with the smallest finite p-value strictly below `p_enter`.
Repeat additions before considering removals.
When no addition qualifies, remove the first eligible term with the largest finite p-value strictly above `p_remove`.
Stop when neither step qualifies. Reject a repeated unordered term set instead of cycling.

An interaction can enter only after both main effects.
A main effect cannot leave while an included interaction uses it.
For nested models, use
`F = ((SSE_small-SSE_large)/q)/(SSE_large/(n-rank_large))`.
Here q is the rank increase and n counts positive-weight observations.
Skip tests without positive q or residual degrees of freedom. Undefined tests do not change the term set.
The F survival probability uses the regularized incomplete beta function with a converged continued fraction.
A numerical probability failure raises an error rather than changing the selection decision.

With `StepwiseScreening::Projection`, a step does not fit every trial model.
It factors the current weighted design `X = QR` once and keeps the residual `e` of the current fit.
An addition of column `c` scores the reduction `(q'e)^2`, where `q` is the normalized part of `c` orthogonal to `Q`.
A removal of column `j` scores the increase `beta_j^2 / [(X'X)^-1]_jj`.
For a full-rank design, these are the exact squared-error changes, and the screening assumes a rank change of one.
The best scored candidate is then fit by SVD, and that fit's p-value decides the move and enters the history.
The SVD rank counts only singular values above `EPSILON * max(rows, columns)` times the largest one.
A much larger new column raises that cutoff and can discard a small direction of the current design.
The rank then does not grow, and the refit is untestable, as the same trial is with `StepwiseScreening::Refit`.
An untestable refit passes the decision to the next ranked candidate, which is fit by SVD in turn.
Apart from such a rank change, only rounding separates the screened p-values from the refit ones.
A candidate whose orthogonal part is at most `sqrt(EPSILON)` times its column norm is fit by SVD instead.

`selected_terms(output)` lists zero-based coordinate indices per selected term.
`coefficients(output)` gives the intercept followed by coefficients in selected-term order.
`term_names(output)` supplies names such as x1 and x1:x2.
Diagnostics retain actual least-squares counts and optional accepted-step p-values.
`screening_projections` counts the candidates that projection screening scored without an SVD fit.
Greedy F-tests do not guarantee a globally best subset. Noise-free data can admit roundoff-level coefficients.

## Random-feature epsilon-insensitive regression

`RandomFeatureKernelSurrogate` is distinct from `KernelRidgeSurrogate`.
KRR retains its optimized exact squared-loss and absolute-weight contract.
The new learner uses normalized relative weights and an epsilon-insensitive loss.

Remove zero-weight rows before resolving defaults.
Standardize each coordinate with weighted mean and variance denominator `1-sum(w^2)` for normalized weights.
Exactly constant columns keep their exact constant center and scale one.
This avoids amplifying rounding noise in a constant column.

Map standardized rows to `sqrt(2/D)*cos(W^T*u+phase)`.
Independent Gaussian frequencies have deviation `sqrt(2)/kernel_scale`.
Uniform phases lie in `[0,2*pi)`.
The map approximates `exp(-||u-v||^2/kernel_scale^2)`.
Default D is the next power of two at or above `32*dimensions`, capped at 32768.
Default regularization lambda is `1/n` for positive-weight rows.
Default epsilon is the Hazen interquartile range of each response divided by 13.49, or 0.1 for zero spread.
Subtract the response median before fitting and add it back during prediction.

The objective is `lambda/2*||parameters||^2 + sum(w_i*max(0,abs(residual_i)-epsilon))`.
The residual intercept is included in the penalized parameters, matching the centered LinearSVR construction.
Exact bounded dual coordinate steps use soft thresholding for the absolute-value term.
The stopping signal tests the maximum projected subgradient residual after a complete sweep.
An iteration limit retains a finite usable iterate and explicitly reports `converged=false`.
The default is 1000 sweeps and tolerance 1e-4.
Optional history stores primal objectives. Actual iterations and coordinate updates always remain available.
The native ChaCha generator differs from sklearn's generator. Equal seeds reproduce native fits, not identical sklearn features.
Random-feature approximation changes accuracy and work. It is not an optimization of exact KRR.

## Automatic regression factory

`RegressionFactorySurrogate` owns independent selected scalar models for each output.
Supported families are tree, ensemble, random-feature kernel, feed-forward network, and `Svm` (standardized support-vector regression).
Automatic search is the default. It runs 50 trials, five contiguous balanced folds, and one final fit per output.
Validation scores average the original-unit MSE of each fold with equal fold weights. Observation weights affect fitting.
The first exact minimum wins. Candidate errors abort the attempt and preserve the prior complete fitted state.

`RegressionFactorySearch::OneFit` keeps explicit base settings and performs one fit per output.
`Candidates` evaluates an ordered list of complete native configurations.
Direct native model constructors also remain explicit one-fit entry points.
Changing from automatic search to one fit can reduce work and change prediction quality.

Automatic ranges follow the target policy:

- Tree leaf size: integer log-uniform 1 through max(2,n/2).
- Ensemble tree count: integer log-uniform 10 through 500. Leaf size uses the tree range.
- Kernel scale: log-uniform 1e-3 through 1e3. Lambda: 1e-3/n through 1e3/n.
- Kernel epsilon: 1e-3*r through 1e2*r, with r equal to positive Hazen IQR/1.349 or 1/1.349.
- Network: one through three layers, widths integer log-uniform 1 through 300, regularization 1e-5 through 1e5.
- Network activations: relu, tanh, logistic, or identity.
- Svm: C log-uniform 1e-3 through 1e3, gamma 1e-6 through 1e6 (`1/KernelScale^2` for KernelScale 1e-3 through 1e3), and epsilon 1e-3*r through 1e2*r.

Base estimator controls outside these tunable fields remain explicit, including configured native resource limits.
Native estimator algorithms and random draws differ from sklearn. This policy does not claim matching optimization trajectories.
Diagnostics retain selected settings and actual fit counts. Optional history records every trial and score.

The Python native entry point is `Surrogate("regression-factory", options=...)`.
Options are `family`, `estimator_options`, `search` (auto or none), `trials`, `folds`, `seed`, `retain_history`, and `candidates`.
Candidate entries are complete option dictionaries for the selected family.
They are not sklearn pipeline parameter aliases.
The kernel kind is `random_feature_kernel`; `kernel_ridge` retains its original meaning.

## Uncertainty calibration

Use unique rounded endpoint ranks `round(linspace(1,n,m))-1`, with half-away-from-zero rounding.
Here m is the smaller of candidate count and physical evaluation budget.
Six candidates and three checks select zero-based indices 0, 3, 5. One check selects index zero.
Validate the explicit sampling-region width before sampling, prediction, or physical evaluation.
The result retains that sampling box, including regions beyond the training range.
A missing threshold still means no observed error; it does not certify unchecked designs.
