# Changelog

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
