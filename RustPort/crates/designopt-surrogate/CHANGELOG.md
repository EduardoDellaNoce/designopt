# Changelog

## Unreleased

- Raise the `NeuralNetworkOptions` default iteration limit to 1000. The base stays 10 hidden hyperbolic-tangent units, zero L2,
  L-BFGS, and standardized inputs and outputs, now in the Python package and the Rust implementation, because a comparison on smooth responses favored it.
  The cascade network keeps its limit of 500 iterations.

- Add the `Svm` family to `RegressionFactoryFamily`, with the `svm` search space of the Python package.
  `RegressionFactoryParameters::Svm` reports the drawn C, gamma, and epsilon. Automatic search draws them in that order.
  The base `SupportVectorRegressionOptions` keep all other controls, including the iteration limit.

### Audit remediation (surrogate)

- Default `UncertaintyScoreSearchOptions` to 100000 candidates, 500 checked rows, and batches of 64, as the Python package does.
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
  Python sets no such caps. A quadratic matrix is already allocated by the caller.
- Default `NeuralNetworkOptions.l2_regularization` to zero, as the Python cascade network does. The objective is then the unpenalized mean squared error.
- Draw the automatic network penalty from `[1e-5, 1e5] / n`, with `n` the number of training rows.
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
