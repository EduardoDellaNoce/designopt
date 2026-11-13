# Changelog

## Unreleased

- `sample_exploration_line_search` returns a numerical error for a chord point that is not finite, before it clips the
  point to the box. The clip turned an infinite point into a box face. The weighted sum `(1 - t) * first + t * second`
  has no overflowing difference, and no case near the largest double overflowed in 2,000,000 trials, so seeded results
  do not change. DesignOptPy raises for such a point too.

- Make `BayesianUncertaintyStrategy` evaluate the novel refined maximum of each output, in output order,
  as DesignOptPy `train_bayesian_uncertainty` and `train_bayesian_workflow` do. It ranked the per-output maxima
  by raw deviation across outputs, which can have different scales, and kept only `batch_size` of them (default 1).
  Add `CandidateStrategy::evaluates_all_proposals`. When it returns true, only the evaluation budget caps a round.
  Runs with several outputs now evaluate up to one row per output in each round.

- `BayesianWorkflowOptions::learning_options` no longer copies `starts_per_output` into `run.batch_size`.
  The start count is not a physical batch, and all-proposal batching does not read `batch_size`.
  The reported `run.batch_size` is now the default, 1.

- Start network weights and biases from the Glorot uniform rule, as scikit-learn `MLPRegressor` does:
  uniform on `[-b, b]` with `b = initial_weight_scale * sqrt(6 / (fan_in + fan_out))`. The output layer then
  starts at its least-squares solution, as before. `initial_weight_scale` now multiplies this bound (default 1).
  It was the standard deviation of a Gaussian start with zero biases (default 0.1).
  Reason: that start made every unit an almost linear, odd function, and 1000 L-BFGS iterations did not leave it.
  The optimizer was not the cause: with the old start, SciPy L-BFGS-B was as poor. Fitted networks change.
  On the benchmark `network_fit_base` (200 rows, 8 variables), the 5-seed median test RMSE fell from 0.198 to 0.076.
  The 10-seed median on two 4-variable responses fell 3 to 9 times. Tradeoff: on 40 rows with 4 variables,
  the median rose from about 0.094 to 0.11.
  The cascade-forward network uses the same start. On five 4- and 8-variable responses (40 to 200 rows),
  its 10-seed median test RMSE fell 1.7 to 5 times. On a 20-row sine, the old start failed the line search on 9 of 10 seeds.

- Solve support-vector regression with LIBSVM's algorithm: sequential minimal optimization with second-order
  working-set selection (Fan, Chen, and Lin 2005) and an incremental gradient. Each update costs O(n), not O(n^2).
  It stops when the maximal violating pair gap is at most `SupportVectorRegressionOptions.tolerance`, default 1e-6.
  This replaces `objective_tolerance`, the bound on the largest exhaustive pair improvement.
  Diagnostics rename `maximum_pair_improvement` to `maximum_violation` and `improvement_history` to `violation_history`.
  The default `maximum_iterations` rises from 10000 to 10 million updates, as in LIBSVM, because one update is cheaper.
  On 54 random problems, the 1e-6 default never left a larger dual objective than the old rule.
  The old solver hit its limit on 6 of 60 problems (C = 100), which the default made an error. The new solver converged on all.
  Fitted coefficients change within the stopping tolerances. On `svr_fit_500`, test RMSE moved from 0.15173497 to 0.15173469.
  The release benchmark became about 2000 to 4000 times faster.
  The gradient update uses the stored coefficient changes, as LIBSVM does, not the requested step.
  Before it stops, the solver recomputes the gradient from the stored coefficients and selects again.
  `converged` then requires the certificate of the next entry.
  Reason: with C = 1e16 and two designs 1e-8 apart, rounded updates certified a gap of 4.3e-7 while the
  equality residual was 0.89 and the fit missed its data by 1.2. That fit now reports nonconvergence.
  On 61 problems, the median objective gap to scikit-learn at tolerance 1e-10 stayed 4.6e-12 and all converged.
  Iteration counts changed on 24 problems, by rounding, for a 0.2% larger total. `svr_fit_500` keeps 2247 updates,
  its test RMSE moved by 4e-16, and its release time did not change measurably.

- Certify the convergence of the support-vector duals (`SupportVectorSurrogate`, two-class and one-class
  `SvmClassifier`) with one shared check. A review found four inputs with false convergence certificates:
  1. SVR, three zero designs, linear kernel, weights `[1e16, 1e16, 1]`: converged with intercept 0 and residual 1;
     the unique optimal constant response is -1. The allowance `2 K_max r` was zero, because `K_max = 0`.
  2. SVR, zero designs, radial kernel, weights `[1e16, 1, 1e16]`: coefficients `[1e16, -1, -1e16]` with exact sum -1
     reported residual 0, because ordinary summation erased it.
  3. Two-class, zero designs, weights `[1e16, 1, 1e16, 2]`, `C = 5e15`: converged with offset 0 and a reported residual
     of 2 (exact 1); the unique optimal offset is +1.
  4. One-class, three equal designs, `nu = 1`, tolerance 1e-20: converged with residual 0, although the gradient
     rounds at about 1e-16 and three bounds of `fl(1/3)` cannot meet `sum(alpha) = 1`.
  5. One-class, linear kernel, fifteen rows `sqrt(7 eta)` and one zero row (`eta = 2^-1074`), `nu = 0.5`, tolerance `eta`:
     every kernel product underflowed to zero, so the allowance was zero, and the solver converged after zero updates.
     The exact gap is `6.5625 eta`.

  The check now uses an exact equality residual (error-free partials, correctly rounded as Python `math.fsum` does),
  a gradient recomputed with compensated row sums, and a rounding allowance `2 E_G + 2 K_max r` with
  `E_G = u (max|score| + 4 K_max sum(alpha)) + (n + 2) eta` for `n` dual variables and `K_max` the largest kernel entry.
  The term `(n + 2) eta` bounds the absolute error of products that underflow, where the relative bound `u` fails. The residual must be absorbable: free coefficients with enough room keep the
  stored point. Otherwise a bounded coefficient whose score keeps the gap moves off its bound for real (a feasibility
  repair), and the intercept follows the repaired point. A repair must reduce the residual, so repairs cannot cycle.
  A failed certificate reports nonconvergence; the error reports the gap, the residual, the allowance, and the
  tolerance. Inputs 1 and 3 now converge with intercept -1 and offset +1; inputs 2, 4, and 5 report nonconvergence.
  The classifier updates use the stored coefficient changes, as the regression updates do, and the classifier solvers
  now recompute and continue at each candidate stop instead of once after the loop.
  The one-class equality now requires the exact sum of the prior weights, which the start `alpha = weights` meets.
  Results: on the 61 SVR problems, iteration counts are identical, and predictions moved by at most 8.9e-16.
  On 40 fixed two-class fits, 26 iteration counts changed, decisions moved by at most 5.7e-6, and no label changed.
  On 40 one-class fits, 11 iteration counts changed, and decisions moved by at most 1.1e-6.
  The offset (and the one-class `rho`, and the SVR intercept) follows one rule. Free coefficients, strictly inside their
  boxes as in LIBSVM and in the certificate, give the mean of their scores. The classifiers used a `1e-10` margin before.
  Without free coefficients, the variable that the certificate names gives the offset. The middle of the interval that the
  bounded coefficients allow, as in LIBSVM, is used only when the equality residual is exactly zero; then every offset in
  that interval is optimal. A failed certificate reports nonconvergence.
  Tradeoff: when every coefficient ends at a bound with a nonzero residual, the offset is now the exact optimum's, often
  one end of that interval, chosen by the sign of a residual that can be pure rounding. Before, it was the middle of that
  interval, or an end when rounding left one coefficient a unit below its bound. Such fits arise in search trials with
  small `C` or wide kernels. On 39 searches with 8 trials, against the previous release, 7 selected pairs and 5 search
  scores changed, and the test accuracy changed on 4 problems (0.56 to 0.035, 0.985 to 0.015, 0.15 to 0.85, 0.065 to
  0.935); the mean moved from 0.696 to 0.698. The strict free set, the underflow term, and the correct rounding left
  all 120 sweep fits bit-identical.
  `svr_fit_500` keeps 2247 updates and converged status, its RMSE moved by 1e-16, and its release median time changed by
  a factor of 1.02 (120 interleaved runs each), within noise. The compensated gradient runs only at candidate stops.

- Compute the radial-basis distance of `kernel_matrix` as a direct sum of squared differences when every square is a
  normal float. Subnormal or huge differences keep the scaled `hypot` norm. Kernel values change by rounding only.
  The 500-row kernel now takes about a quarter of its former time (ratio 0.23).

- Condition Gaussian-process queries one row at a time with one forward substitution: `prior - ||L^-1 k||^2`.
  Built-in kernels sum squared scaled differences directly when every square is a normal float.
  Remove the guarded blocked predictor. Its mean-roundoff admission bound rejected `gp_predict_4096` (bound 1.1e-10
  against a budget of 4.4e-11), and when it was admitted it was not faster than this loop.
  A query now gets the same bits alone or in a batch, so acquisition ties need no runtime ordering check.
  Predictions change by rounding only: on `gp_predict_4096`, the RMSE moved by 1e-16 and the mean deviation by 4e-16.
  The release benchmark `gp_predict_4096` now takes about a third of its former time (ratio 0.34).
  The removed bound limited only the roundoff of the blocked sums against `k'alpha` with the stored `alpha`.
  The error of the fitted `alpha` dominates on ill-conditioned fits, and both predictors share it.
  Against a 50-digit reference on 30 rows with noise deviations 1e-2 to 1e-8, the largest mean errors of both
  predictors agreed (for example 5.3e-10 at 1e-4). The squared norm `||L^-1 k||^2` uses compensated summation.
  On the 192-row `gp_predict_4096` fit, a plain sum had a median variance error of 3.0e-16, three times
  the 1.0e-16 of the old scalar predictor. Compensated summation reduces it to 5.4e-17 (largest 5.5e-16, old 7.3e-16).
  On `gp_predict_4096`, it moved the mean latent deviation by 3e-16 and did not change the release time measurably.

- Skip the rational-quadratic logarithm terms of the likelihood gradient for other kernels. They were computed and not used.
  Results are bit-identical. The release benchmark `gp_fit_optimized` now takes 0.77 times its former time.

- Raise the `NeuralNetworkOptions` default iteration limit to 1000. The base stays 10 hidden hyperbolic-tangent units, zero L2,
  L-BFGS, and standardized inputs and outputs, now in DesignOptPy and DesignOptRs, because a comparison on smooth responses favored it.
  The cascade network keeps its limit of 500 iterations.

- Add the `Svm` family to `RegressionFactoryFamily`, with the `svm` search space of DesignOptPy.
  `RegressionFactoryParameters::Svm` reports the drawn C, gamma, and epsilon. Automatic search draws them in that order.
  The base `SupportVectorRegressionOptions` keep all other controls, including the iteration limit.

### Audit remediation (surrogate)

- Default `UncertaintyScoreSearchOptions` to 100000 candidates, 500 checked rows, and batches of 64, as DesignOptPy does.
  The previous defaults (1000, 100, 10) gave a weaker `NoErrorsObserved` statement.
- Freeze `reject_positive_infinity` in the uncertainty-validation conversion policy instead of overwriting deficit column 0.
  The returned `frozen_conversion_policy` now reproduces every reported score.
- Merge the validation weight routes. `CrossValidationOptions` carries `training_weights` and `diagnostic_weights`.
  Remove `ValidationWeightOptions`, `cross_validate_with_weights`, `select_model_with_weights`, `select_model_with_policy`,
  `CrossValidationOptions.sample_weights`, and `fit_with_sample_weights`.
  `select_model(candidates, samples, measures, options, loss)` takes the explicit fold plan from `ModelSelectionOptions.plan`.
  A fold without diagnostic weight reports no metrics on every route.
- Reject `output_weights` or `diagnostic_weights` beside a custom selection loss, because the loss owns its weighting.
- Remove the Rust-only limits `maximum_model_fits`, `maximum_matrix_entries`, and `NeuralNetworkOptions.maximum_parameters`.
  DesignOptPy sets no such caps. A quadratic matrix is already allocated by the caller.
- Default `NeuralNetworkOptions.l2_regularization` to zero, as DesignOptPy does. The objective is then the unpenalized mean squared error.
- Draw the automatic network penalty from `[1e-5, 1e5] / n`, with `n` the row count, as DesignOptPy draws `alpha`.
  The previous range was `n` times too strong.
- Default support-vector regression `gamma` to scikit-learn's `"scale"` rule.
- Accept a zero-decrease tree split when `minimum_impurity_decrease` is zero, and call a node pure at machine-epsilon error, as scikit-learn does.
- Replace the quadratic scan in `novel_rows` with a hash set of coordinate bit patterns.
- Select the first largest value in Bayesian uncertainty ties.
- Validate `initial_evaluations` only in entry points that sample the initial batch.
- Change `OptimalSamplingOptions.exploration_factor` to `Option<f64>`. Exploration rejects `Some`.
- Remove `StepwiseTermination` and the `termination` field, which never varied.
- Return `Numerical` errors instead of panics for missing Gaussian process deviations.
- Remove a stale README sentence about retried initial sampling.

- Rename `gaussian_misclassification_acquisition` to `gaussian_straddle_acquisition` without an alias.
  Keep the same response-unit margin, uncertainty checks, and acquisition defaults.

### Gaussian processes

- Fit independent outputs with default five-kernel/four-trend, five-fold family selection and a 256-fit cap per output.
  Profile trend coefficients for each covariance candidate.
- Replace variance and log-bound controls with original-unit signal/noise standard deviations and unconstrained log coordinates.
  Use native BFGS and complete reduced-family recovery. Remove retired interfaces without aliases.
- Retain per-output provenance, rank, primary failures, recovery, actual likelihood work, and independent optimizer validation.
  Keep nonunit signal amplitudes on the checked scalar prediction route.
- Require strict likelihood decrease in native BFGS line searches.
  Only a full accepted step can satisfy step convergence; backtracking alone cannot establish convergence.
- Check the likelihood gradient at every accepted iterate, including the last permitted iterate.
- Use a posterior-variance roundoff allowance in squared response units without an absolute unit floor.
- Score Gaussian-process families from conditional means without unused posterior-variance work or variance errors.
- Reuse observed start likelihoods for line-search acceptance without duplicate start history entries.
- Classify returned optimizer settings outside the positive finite range as convergence failure.
  Preserve numerical factorization failures as a separate failure kind.
- Restore readable ASCII likelihood formulas and document native iteration limits and the dual gradient/full-step tolerance.
- Count zero likelihood reevaluations for an undecodable provider result.
  Recovery work and attempted candidate validation retain separate counts.
- A stalled strict-decrease search can request up to 60 backtracking likelihood trials.
  Uncached representable trials factor covariance and solve the profiled trend. This runtime cost is unmeasured.
- Keep the amplitude-aware prediction extension disabled. Nonunit signals retain checked scalar prediction.

### Other regression models

- Replace feature-count cross-validation selection with hierarchical weighted partial F-tests and selected-term evidence.
- Add Gaussian random-feature epsilon-insensitive regression and automatic per-output regression factories.
  Keep squared-loss kernel ridge as a separate model.
- Add polynomial feature-byte admission and immediate initial-parameter validation for custom nonlinear responses.
- Admit generalized-weight roundoff asymmetry through the symmetric part.
  Preserve representable scaled metrics and documented infinite error signals.
- Round uncertainty-search rank endpoints half away from zero and retain the actual sampling box.
  Default omitted cascade-forward L2 regularization to zero.

### Classification and sequential learning

- Default SVM classification to 50 stratified search trials with fold-local weighted preprocessing and actual internal-fit counts.
  Require matching classification predicates when resuming fitted models.
- Remove obsolete fit/no-progress caps and mutable acquisition-state controls.
  Separate productive updates from proposal rounds; preserve route-specific empty-round behavior and accepted-row ownership.
- Default snapshots to independent pre-update full models.
  Use dimension-derived omitted regional counts while preserving explicit 1,000-row classifier defaults and bounded retry work.
- Remove Gaussian misclassification probability. Keep the signed margin and post-check strict one-sided optimized exploration.

## Performance continuation

- Reuse symmetric Gaussian training work and the existing solve. Admit bounded radial fits through an ideal-Gaussian perturbation bound, retaining original rank, residual, and fallback checks.

## 0.1.0 — 2026-10-22

- Add native sample-major prediction, fitting, and update traits.
- Add object-safe generalized training weights with boxed-model forwarding and the existing linear quadratic-weight solver.
  Apply the supplied matrix directly in `r^T W r`. Unsupported models return an explicit error and preserve their fitted state.
- Add named mutable native Gaussian covariance optimizers with controlled logarithmic objectives, typed coordinates/bounds/starts,
  recomputed accepted likelihoods, actual versus reported work, complete trial evidence, and explicit optimizer termination signals.
  Preserve the native default pattern search and distinguish callback errors from policy-controlled nonconvergence and numerical recovery.
- Add per-output Bayesian start/optimizer collaborators, source run-policy builders, grown initial regions,
  recomputed uncertainty ranking, and typed optional optimizer evidence without silent start replacement.
- Add complete optional physical response channels and typed metadata to native learning, including enriched live events,
  missing-history-aware aggregates, and empty-final checkpoint evidence without invented physical evaluations.
- Add shared-runner classifier snapshot controls, explicit fitted-model reuse, bounded sampler callbacks,
  source tenfold duplicate retry, and one-class bootstrap while retaining signed-infinite raw responses.
- Preserve final pre-update checkpoints independently of empty-round history and trace retention, including after an earlier productive snapshot.
- Add validated explicit model-selection fold plans and mutable scalar loss callbacks while preserving grouped weighted-MSE defaults.
  Reconstruct held-out predictions in original observation order and preserve candidate fit-failure evidence.
- Add independent fitting and diagnostic weights for cross-validation and model selection, with observation-vector or direct quadratic-matrix fitting.
  Filter both matrix axes, retain exact fold training rows, bound matrix entries and planned fits, and count actual attempted fits.
  Reject ambiguous legacy options and unsupported matrix fitting. Preserve ordinary defaults, custom-loss errors, and numerical candidate-failure evidence.
- Expose the existing three-attempt uniform initialization trainer for caller-supplied and dynamically dispatched candidate strategies.
- Preserve finite historical observations and evaluation-ledger coordinates outside narrowed learning proposal bounds.
- Add an additive native learning workflow with fitted-model reuse, supplied observations, and custom three-attempt initialization.
  Preserve separate physical, fit, proposal, sampling, and request-model prediction counts.
- Add typed acquisition-state updates and per-output top-down scheduling with combined limits, upper-first split limits,
  interval exploration, strict exterior exploration, source-order requests, and the full 1000-candidate default.
- Add explicit fresh-fit/append-update and batch policies, native sampling evidence, live traces, and independent snapshot providers.
  Support parameter, checkpoint, and full-model modes with cadence and final pre-update retention without universal Clone or Send bounds.
- Reject finite regional response-margin overflow before fallback ranking in ray, pool, and constrained sampling.
  Preserve legitimate infinite margins caused by explicitly configured infinite limits.
- Add native two-ray limit sampling and regional chord exploration with mutable start/direction callbacks,
  exact prediction counts, novelty filtering, checked distance metrics, optional ray/query evidence, and explicit fallback signals.
- Add source regional random-pool samplers with grown observed boxes, mutable bounded samplers,
  cutoff/maximin and strict regional ranking, effective-option evidence, and actual proposal/prediction counts.
- Add multistart limit and constrained uncertainty sampling with native coordinate pattern search,
  replaceable acquisition/optimizer callbacks, novel-start recovery, closed regional constraints,
  optional search histories, actual predictor counts, and preserved unknown callback convergence/work.
- Preserve exact constant positive-weight targets in stepwise fitting and validation R-squared scoring.
  Ignore zero-weight rows when detecting constants. Apply exact perfect/imperfect finite scores without an epsilon threshold.
- Add named native Gaussian covariance and trend callbacks, fitted/configured provenance, custom prior diagonals,
  explicit callback serialization limits, strict validation, and transactional replacement-fit behavior.
- Add independent per-output raw-feature stepwise linear regression with forward/backward cross-validation selection,
  count/fraction/automatic targets, weighted R-squared scoring, bounded fit work, and optional candidate histories.
- Add weighted linear and polynomial least squares with finite-row filtering and fit diagnostics.
- Add Gaussian-process regression with five covariance kernels, fixed trends, bounded likelihood search,
  response/latent uncertainty, and explicit numerical recovery evidence.
- Add six radial basis families with polynomial tails and weighted smoothing.
- Add weighted regression metrics, grouped cross-validation, and heterogeneous native model selection.
- Add Gaussian boundary acquisitions, improvement acquisitions, and bounded acquisition optimization.
- Add active, top-down, and Bayesian uncertainty learning with exact evaluation ledgers,
  scientific budgets, optional round histories, and optional training snapshots.
- Add inclusive response classification and native weighted logistic classification.
- Preserve prior successful model state after failed replacement fitting.
- Add custom nonlinear response callbacks, analytic or finite-difference Jacobians,
  bounded damped least squares, and per-output linear recovery evidence.
- Add weighted kernel ridge regression, independent regression trees, and bootstrap forests.
- Add native two-class and one-class support-vector classifiers with dual optimality diagnostics.
- Add epsilon-insensitive support-vector regression with exact pairwise dual minimization.
- Add native feed-forward and cascade-forward neural networks with analytic gradients,
  regularized output initialization, and limited-memory quasi-Newton training.
- Add finite-sample classification-error thresholds and score-stratified physical validation budgets.
- Count Gaussian-process likelihood work across primary and reduced fitting attempts.
- Exclude model-selection candidates after numerical prediction-validation or scoring failures, with retained failure evidence.
- Preserve the rational-quadratic large-alpha covariance limit and scaled distances for extreme finite coordinates.
- Preserve the stated absolute weighted ridge objective when normalizing vector or generalized observation weights.
- Freeze direct uncertainty-validation normalization from observed responses, matching the Python contract.
- Recompute final classifier optimality gaps and neural/logistic gradients at the accepted final parameters.
- Add classifier active learning with native one-class SVM initialization, novelty filtering before margin ranking,
  bounded candidate validation, resumed observations, independent scientific budgets, and actual work counts.
- Leave adjusted R-squared unavailable for model families without a declared finite linear-basis predictor count.

- Add checked radial kernel-ridge Cholesky fitting and guarded native radial prediction products, with original SVD/kernel fallbacks.
  Retain numerical-rank checks, absolute observation-weight scale, failed-fit state, and the shared support-vector kernel.
- Add bounded squared-exponential Gaussian prediction panels and blocked forward solves.
  Preserve scalar/custom prediction paths and check covariance roundoff in uncertainty admission.
  Floating-point values can differ within validated numerical tolerances; search policies remain unchanged.
