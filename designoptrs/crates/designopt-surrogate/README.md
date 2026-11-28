# designopt-surrogate

This crate fits native response models and selects new expensive evaluations.
It depends on `designopt-core`, `ndarray` 0.17, and Rust numerical libraries.
It calls no Python or other external runtime.
Each matrix stores one design or response per row. Numerical values use `f64`.

## Fit and predict

```rust
use designopt_surrogate::{LinearSurrogate, PredictionModel, SurrogateModel, TrainableModel};
use ndarray::array;

let mut model = LinearSurrogate::default();
model.fit(array![[0.0], [1.0], [2.0]].view(), array![[1.0], [3.0], [5.0]].view())?;
model.update(array![[3.0]].view(), array![[7.0]].view())?;
let prediction = model.predict(array![[0.5]].view())?;
assert!((prediction.mean[[0, 0]] - 2.0).abs() < 1e-12);
assert!(prediction.standard_deviation.is_none());
# Ok::<(), designopt_surrogate::DesignOptError>(())
```

`PredictionModel` supplies prediction and optional latent prediction.
`predict_mean` and the selected-output methods let a caller skip deviation work and unrequested outputs.
A model overrides them only when the returned means keep their values; the Gaussian process does.
`TrainableModel` adds fitting. `SurrogateModel` adds retained observations and append-and-refit updates.
`SurrogateModel::carry_selection_from` lets a learning loop pass a hyperparameter selection to its fresh model.
`RegressionFactoryOptions::search_interval` (default 1) uses it to search only in every `k`-th fit of a sequence.
The traits support boxed heterogeneous models and mutable callbacks without thread-safety requirements.

`TrainableModel::fit_generalized` accepts a finite square observation weight matrix through the same boxed interfaces.
`LinearSurrogate` uses the matrix directly in each quadratic residual loss `r^T W r`, plus configured ridge regularization.
The matrix has one row and column per raw observation. Finite-row filtering selects both axes.
The retained matrix must be positive semidefinite and nonzero.
A Frobenius-norm roundoff tolerance admits nearly symmetric input. Fitting uses its symmetric part.
The supplied matrix is a weight matrix. Fitting does not invert it as an observation covariance.
Other models reject this method with `InvalidInput` unless they explicitly support matrix weights.
Failed and unsupported replacement fits preserve the previous fitted model.

Fits discard paired rows containing NaN or infinity.
`TrainingData::accepted_rows` lists the kept rows and `discarded_rows` counts the dropped rows, in the coordinates of the rows passed to the fit.
An append `update` fits `[retained rows; new rows as passed]`, so its record uses the coordinates of that combined matrix:
the retained rows come first and are always accepted, and the dropped rows are the nonfinite new rows.
Weights and grouping labels follow the same row mask.
Queries must be finite and match the fitted input width.
Empty queries preserve output width.
Prediction rejects nonfinite means and negative or nonfinite standard deviations.
Unavailable uncertainty is `None`. Available zero deviation represents a deterministic prediction.
Failed replacement fits preserve the preceding successful fit.
Changing public options affects the next fit. It does not change an existing fitted model.

## Native response models

- `LinearSurrogate` fits optional intercepts and weighted minimum-norm coefficients using singular-value decomposition.
  Observation weights can be nonnegative vectors or positive-semidefinite quadratic matrices.
- `PolynomialSurrogate` enumerates total-degree monomials and solves weighted minimum-norm least squares.
  Term and feature-byte limits run before basis enumeration, fitting, and prediction allocation.
  `maximum_feature_bytes` defaults to 536,870,912 bytes.
  The estimate is `8*((2*rows+3*dimensions+2)*(terms-1)+rows)`.
- `RadialBasisSurrogate` fits interpolation or smoothing with optional polynomial side conditions.
  Singular interpolation systems remain failures.
- `NonlinearSurrogate` fits independent scalar callbacks by damped nonlinear least squares.
  Its default response includes an intercept, linear terms, and independent squares.
  Custom response construction returns `Result` and requires initial parameters immediately.
  `NonlinearOptions::initial_parameters` is a `NonlinearInitialParameters`: `Automatic` (zero coefficients, default
  response only), `Shared` (one vector for every output), or `PerOutput` (one vector per output, so each output can
  start in the basin of its own solution). A `PerOutput` count that differs from the output count fails before any call.
  Analytic Jacobians, finite parameter bounds shared by every output, and one reported linear recovery remain available.
- `KernelRidgeSurrogate` fits a regularized squared-error kernel model.
  Its observation weights retain their absolute scale relative to regularization.
- `RegressionTreeSurrogate` and `EnsembleTreeSurrogate` fit weighted squared-error trees.
  The explicit ensemble constructor defaults to 100 bootstrap trees.
  `EnsembleTreeOptions::workers` (default one) builds the trees of each output on several threads.
  The forest does not depend on the worker count. The default `ForestStreams::Shared` keeps one random stream.
  Several workers then draw all bootstrap weights first, so they need `maximum_features = None`.
  `ForestStreams::PerTree` gives each tree its own stream. It allows feature subsampling on several workers,
  but it gives another forest than the shared stream with the same seed.
- `SupportVectorSurrogate` solves epsilon-insensitive regression with LIBSVM's algorithm: sequential minimal
  optimization with second-order working-set selection (Fan, Chen, and Lin 2005) and an incremental gradient.
  It stops when the maximal violating pair gap is at most `tolerance`, which is LIBSVM's optimality tolerance.
  The default 1e-6 is tighter than the LIBSVM and scikit-learn default of 1e-3. LIBSVM's shrinking heuristic is omitted.
  Before it stops, it recomputes the gradient from the stored coefficients with compensated sums and certifies the gap.
  The certificate widens the gap by the rounding of that gradient and by `2 * K_max * equality_residual`, with `K_max`
  the largest kernel entry, and it requires variables that can absorb the residual without widening the gap.
  The residual is an exact sum, rounded once. When only a bounded variable can absorb it, the solver moves that
  variable off its bound (a feasibility repair), because it then fixes the intercept of the exact optimum.
  Coefficients so large that their rounding exceeds the tolerance, for example with C = 1e16, report nonconvergence.
- `NeuralNetworkSurrogate` uses native limited-memory BFGS with analytic chain-rule gradients.
  The default base has 10 hidden hyperbolic-tangent units, zero L2, 1000 iterations, and standardized inputs and outputs, so L2 acts in standardized output units.
  An untuned comparison on four smooth responses favored this base in 10 of 12 cases, often by a factor of 3 to 10 in holdout error against ReLU units on raw outputs. Automatic factory search still draws its own activation and sizes.
  Weights and biases start from the Glorot uniform rule, as in scikit-learn, and the output layer then starts at its least-squares solution.
  `NeuralNetworkOptions::cascade_forward` keeps its own limit of 500 iterations.
  Feed-forward and cascade-forward connections remain distinct choices.
  `cascade_forward` defaults omitted L2 regularization to zero. Explicit values remain authoritative.
  By default every accepted row trains the network. A positive `validation_fraction` (in `[0, 1)`, default 0) holds out
  `max(1, floor(f n + 0.5))` of the `n` accepted rows, drawn from the seeded generator before the start. Training then
  records the validation loss of the start and of each accepted step, stops after `validation_patience` (default 6)
  iterates in a row without a new lowest validation loss, and returns the parameters of the lowest validation loss.
  `NeuralFitDiagnostics` reports `validation_rows`, `validation_losses`, `best_validation_iteration`,
  `best_validation_loss`, and `validation_stopped`, and a patience stop has the termination `ValidationPatience`.
  This is validation early stopping: the held-out rows do not train the weights, and the result depends on the division.

### Gaussian-process models

`GaussianProcessSurrogate` fits every response output independently.
The default searches five kernels and four trends using five deterministic modulo folds.
Kernels are exponential, Matérn 3/2, Matérn 5/2, rational quadratic, and squared exponential.
Trends are zero, constant, linear, and quadratic; quadratic adds pure squares without interactions.
Set either candidate list to `None` to fix that family axis.
The per-output selection cap is 256 fits, with capacity reserved for the final fit.
Default selection minimizes original-unit held-out mean squared error.
A validated `ValidationPlan` or mutable single-output selection loss can replace these choices.
Custom losses receive predictions in original observation order.

Only design coordinates are standardized, using sample deviations.
Near-constant coordinates remain unchanged. Responses and deviation settings retain original response units.
Empty `length_scales` resolve from data with a `1e-3` floor; a singleton broadcasts.
Unset signal and noise standard deviations resolve to `max(1e-3, std(y)/sqrt(2))`.
The noise lower bound defaults to `max(1e-3, 0.01*std(y))`.
These options are standard deviations. The removed variance option has no alias.

Every covariance candidate profiles its trend coefficients by whitened minimum-norm least squares.
This differs from fitting a trend once and optimizing only its residual covariance.
The built-in optimizer uses unconstrained logarithmic coordinates and native BFGS.
Noise is represented as its lower bound plus an exponential coordinate.
Length, signal, noise, and rational-quadratic shape optimization are enabled by default.
Defaults use one start, seed zero, 1,000 search iterations, and tolerance `1e-6`.
Built-in covariance gradients are analytic. Custom covariance gradients are numerical.
Native BFGS and ChaCha draws differ from SciPy L-BFGS-B and NumPy trajectories.

For covariance `C = K + sigma_noise^2 I`, factor `C = L L^T`.
Fit `beta` by minimum-norm least squares on `L^-1 H` and `L^-1 y`.
Here `H` is the trend design matrix. Let `r = y-H beta` and `alpha = C^-1 r`.
The profiled negative log likelihood is `0.5*r^T C^-1 r + sum(log(diag(L))) + 0.5*n*log(2*pi)`.
Its covariance derivative is `0.5*trace((C^-1-alpha alpha^T)*dC/dtheta)` where the profiled model is differentiable.
Whitening and singular-value decomposition retain minimum-norm trend fits when trend columns are dependent.
They avoid normal equations. Trend rank changes can affect objective smoothness.

`maximum_search_iterations` is a positive per-start limit, default 1,000. Providers receive the same requested limit.
`search_step_tolerance` is positive and finite, default `1e-6`.
It bounds the absolute maximum-coordinate likelihood gradient in log parameters.
It also tests an accepted full-step norm against `tolerance*(1+norm(current_log_parameters))`.
Native backtracking requires strict likelihood decrease and the Armijo inequality.
A shortened displacement alone cannot establish convergence. The last accepted iterate still receives its gradient check.
A stalled search can request up to 60 trial likelihood calls per iteration.
Uncached representable trials factor covariance and solve the profiled trend. Their runtime cost is unmeasured.

`with_covariance_optimizer(name, provider)` supplies a mutable optimizer over controlled log-coordinate objectives.
The problem has no coordinate bounds. Each accepted candidate receives an independent likelihood check.
Converged finite candidates can win. A line-search stop requires independently verified strict improvement over its start.
Other nonconverged candidates cannot win.
Actual controlled-objective calls remain separate from provider-reported counts.
An undecodable returned log vector counts an attempted candidate validation without adding a likelihood evaluation.
If the provider requested no likelihood, its primary likelihood count remains zero.
Unrepresentable decoded settings report convergence failure. Valid settings with failed factorization retain a numerical failure kind.
An observed start likelihood is reused for independent improvement checks without adding duplicate start history.
`use_builtin_covariance_optimizer()` restores native BFGS for the next fit.
See [GAUSSIAN_OPTIMIZERS.md](GAUSSIAN_OPTIMIZERS.md) for the provider and diagnostic contract.

Configured recovery performs one complete reduced-family fit per failed output.
`GaussianFallbackOptions` defaults to squared-exponential covariance, constant trend, data-based starts, and enabled optimization.
Recovery uses primary standardization, uncertainty, optimizer, and numerical controls.
It can replace both covariance and trend. It neither repeats family selection nor recursively recovers.
Fallback settings validate before primary work. Invalid input and callback failures do not become successful recovery.
Per-output diagnostics retain selected and fitted provenance, primary failures, actual fits, likelihood calls, rank, and optional history.
Replacement fitting commits only after every output succeeds.

Response uncertainty includes independent observation noise. Latent uncertainty excludes that noise.
Both exclude uncertainty in fitted trend coefficients and hyperparameters.
The predictor checks `variance = prior - projection` in squared response units.
Its negative-roundoff allowance is `256*EPSILON*max(abs(prior),abs(projection))`, without an absolute unit floor.
It clamps only accepted roundoff-sized negative values to zero. Larger negative or nonfinite variances raise errors.
This subtraction allowance does not certify an ill-conditioned covariance solve.
Family selection uses finite conditional means without calculating unused posterior variances.
Public uncertainty prediction retains its variance checks, even when that mean can be computed.
Custom covariance owns its signal amplitude and supplies its actual self-covariance diagonal.
Custom trend and covariance callbacks receive standardized designs when enabled.
Self-covariance shape, finiteness, symmetry, and diagonal checks do not prove positive semidefiniteness.
Callbacks need no universal thread-safety bound. Their captured state is not serialized or rolled back.
Changing options or callbacks affects the next fit; fitted provenance describes the retained successful model.

Several named callbacks can compete per output. `with_kernel_candidates` and `with_basis_candidates` take lists of
`GaussianKernelCandidate` and `GaussianBasisCandidate`. An entry is a built-in family (`Builtin`) or a named callback
(`Callback`, built with `callback(name, function)`). A list replaces `options.kernel_candidates` and `options.kernel`
(or the basis pair) for the next fits. Each output scores every kernel and basis pair, kernel then basis, by its
held-out loss and keeps the first pair with the lowest loss. Its fit, predictions, and diagnostics then use that
winner; scores and provenance name a callback as `NativeCallback { name }`. A name identifies a callback, so the
names of one list must be nonempty and unique. `with_covariance` and `with_trend` act as one-entry callback lists
of their axis. Of a fixed callback and a list of the same axis, the later call wins, and `use_builtin_covariance` or
`use_builtin_trend` removes both. A callback candidate keeps the family search on the calling thread.
An append update that reuses the family (`GaussianRefitPolicy::family_search_interval`) fits the selected candidate
again, also a callback.

### Hierarchical stepwise regression

`StepwiseLinearSurrogate` starts with an intercept and tests nested weighted least-squares models on raw coordinates.
Partial F-tests use positive-weight observation counts and numerical rank differences for degrees of freedom.
The defaults are `p_enter=0.05`, `p_remove=0.10`, and `StepwiseUpper::Interactions`.
An interaction requires both main effects. Additions precede permitted removals.
Strict probability thresholds govern changes; untestable or rank-deficient additions do not enter.
Selected terms retain their ordered coordinate lists, coefficients, names, and actual least-squares fit counts.
Optional history records accepted changes and their p-values.
`StepwiseScreening::Refit` (default) fits every trial model by singular value decomposition (SVD).
`StepwiseScreening::Projection` scores the candidates of a step from a thin QR basis of the current design:
additions by the squared projection of the residual on the new orthogonal direction, removals by the downdate
`beta_j^2 / [(X'X)^-1]_jj`. It refits the best candidate by SVD, and that refit decides the move.
An untestable refit passes the decision to the next ranked candidate. This happens when a much larger new column
raises the SVD rank cutoff `EPSILON * max(rows, columns) * largest singular value`, so the rank does not grow.
Nearly dependent candidates, with an orthogonal part at most `sqrt(EPSILON)` times their norm, are fit by SVD.
`least_squares_fits` counts SVD fits, and `screening_projections` counts the scored candidates.
Tradeoff: screened p-values differ by rounding, so a near tie at a threshold can select other terms.
The removed feature-count, search-direction, cross-validation, and selected-feature interfaces have no aliases.
Greedy significance selection does not establish the globally best model or predictive accuracy.

### Random features and regression factories

`RandomFeatureKernelSurrogate` approximates a Gaussian kernel with random Fourier features.
Its epsilon-insensitive loss differs from kernel ridge's squared loss.
It normalizes relative positive observation weights and uses unbiased weighted design spread.
Default feature count is the next power of two at or above `32*dimensions`, capped at 32,768.
Regularization defaults to `1/positive_weight_rows`.
Epsilon defaults to active-response Hazen interquartile range divided by 13.49, or 0.1 for zero spread.
Defaults use 1,000 iterations, tolerance `1e-4`, seed zero, and no history.
A finite iteration-limited fit remains available with `converged=false`.
Native random features and dual optimization can differ from scikit-learn's approximation.

`RegressionFactorySurrogate` selects tree, ensemble, random-feature kernel, or network settings independently per output.
Automatic search defaults to 50 trials and five balanced contiguous folds.
It minimizes the equal-fold mean of original-unit, unweighted mean squared errors; the first exact tie wins.
The default cost is `outputs*(50*5+1)` scalar estimator fits.
`OneFit` preserves explicit settings and performs one fit per output.
Candidate failures abort replacement and preserve the prior model.
Selected settings and actual counts remain available without trial history.
The native base estimators differ from scikit-learn algorithms.
`RegressionFactoryOptions::workers` (default one) fits the validation folds of several candidates at the same time.
The selection, the counts, and the first error do not depend on the worker count. Set workers at one level only.

Linear, polynomial, generalized linear, kernel-ridge, and support-vector penalties retain absolute observation-weight scale.
Unregularized linear, polynomial, and nonlinear least-squares fits are invariant to common positive weight scaling.
Neural training normalizes weights to sum one and leaves biases unpenalized.
Network size, starts, regularization, and iteration limits can change prediction quality.

## Two-ray regional sampling

`sample_limit_line_search` and `sample_exploration_line_search` accept a `CandidateRequest`, `SamplingTarget`, positive ray count,
`LineSearchSamplingOptions`, optional borrowed `RaySamplingCallbacks`, and a mutable random source.
An omitted ray count uses `default_ray_count`: `max(1, floor(default_candidate_count(d) / r))`.
The divisor `r` is 85 rows per ray for limit sampling and 84 for exploration.
This gives 11,764 limit rays and 11,904 exploration rays for up to 15 design variables.
A default call then predicts about as many rows as one default random pool.
More rays give more boundary or chord points for the maximin choice, but no ray count guarantees a found crossing.
The default does not grow with `maximum_line_search_iterations`. Pass an explicit count for another budget.
They return `LineSearchSamplingResult`, which contains the existing `CandidateSelection` and independent sampling evidence.
`CandidateSelection` retains its existing fields and semantics.
These samplers need finite predicted means and retained training observations. Predictive uncertainty is optional.

Both methods prefer observed starts in the requested response region. They use all observations if that region has no observation.
They project selected starts into the proposal domain without changing historical observations.
Default selection samples starts with replacement and draws each direction component uniformly from minus one to one.
Directions are normalized after division by their largest absolute component. This preserves finite extreme direction scales.
Mutable `RayStartSelector` and `RayDirectionSampler` collaborators can replace these choices without Send or Sync requirements.
Capture collaborator settings in typed closures. Malformed indices, zero directions, and nonfinite matrices are input errors.

Each method searches both directions from each start. The default probes progressively doubled steps toward the box boundary.
Each direction permits 20 probing iterations, then 20 binary refinements of a detected membership change.
The returned endpoint retains the initial membership state, which can be true or false.
Optional linear or box-boundary probing and positive absolute step tolerance provide explicit alternative search controls.
The recorded stop distinguishes a refinement limit, step tolerance, floating-point resolution, and no sampled state change.
Multiple crossings and narrow regions can fall between probes. No sampled change does not prove constant membership along a ray.

Limit sampling collects the two ray endpoints per start. It filters known and duplicate coordinates before final prediction and ranking.
It divides response-boundary distances by the positive finite limit span, absolute upper limit, absolute lower limit, or one, in that order.
The cutoff expands tenfold from `1e-6` to `1e-1` until an endpoint qualifies.
It then maximizes distance from the nearest training observation under the selected core distance metric.
If the maximum cutoff finds no endpoint, it keeps the closest finite endpoint and records `used_closest_boundary_fallback`.
This fallback can exceed the maximum cutoff. Boundary sampling reports no requested-region membership or acquisition score.

Exploration interpolates one random point across each two-endpoint chord.
The point is the weighted sum `(1 - t) * first + t * second`, which cannot overflow before its final rounding.
A chord point that is still not finite returns a numerical error; a finite point is clipped to the box against rounding.
Two supplied limits define an inclusive interval. Only an upper limit selects its strict upper exterior.
Only a lower limit selects its strict lower exterior. Boundary points do not belong to a one-sided region.
After novelty filtering, exploration maximizes nearest-training distance among predicted regional candidates.
If none belongs, it selects the largest signed response margin and reports outside-region membership and a regional fallback.
The membership label describes a prediction; a later physical evaluation can disagree.
Finite response subtraction that overflows the selected regional margin returns a numerical error before ranking.
Configured infinite limits can still produce legitimate infinite margins. They do not trigger this arithmetic-overflow error.
An exhausted novel pool returns zero rows and no selected membership labels.

Both directions start at the same rows, and starts drawn with replacement repeat training observations.
Equal training rows, and training rows that clamp to the same point of the box, also give equal start rows.
The search therefore predicts each distinct start row (equal bit for bit) once and gives its membership to every ray from that start.
Diagnostics count actual predictor calls and rows: the shared start query, both ray searches, and final candidate classification.
A repeated start counts once, and final candidate classification excludes suppressed repeats.
With the default 20 iterations, one ray predicts at most 85 rows in limit sampling and 84 in exploration.
Optional ray evidence retains normalized directions, both brackets, and interpolation fractions.
Optional histories retain each queried step, design, membership, and original ray index.
The shared start query is the first entry of the positive history. Its rows name the first ray of each start.
The negative history starts with its first probe.
Optional candidate evidence retains the final novel pool, predicted responses, and margins without calling distances acquisition scores.
`LimitLineSearchStrategy` and `ExplorationLineSearchStrategy` implement `CandidateStrategy` and propose at most one design per call.
Their `last_diagnostics` retain successful selection evidence. Exploration also retains `last_membership`.
The default maximin distance uses original design coordinates and Euclidean distance, matching the Python sampler.
Coordinate units and distance choices can change the selected design.

## Regional random-pool sampling

`sample_limit_random` and `sample_exploration_random` use the same request and target as the two-ray samplers.
They accept a positive candidate count, `RegionalPoolOptions`, an optional mutable `BoxSamplingFunction`, and the random source.
`RegionalSamplingResult` keeps the existing selection separate from selected membership and actual sampling diagnostics.

Both routes bound observations from the requested response region, or all observations when none belongs.
They project that bounding box into the proposal domain, then grow it by the configured fraction of domain side lengths.
Growth defaults to `0.1`. The optional sampler receives this resulting box and must return exactly the requested finite bounded rows.
Known and duplicate rows are removed before prediction when repeats are disabled.
The limit route applies the same normalized cutoff, maximin selection, and explicit closest-boundary fallback as the ray route.
The exploration route applies the same inclusive interval and strict one-sided membership rules.
It selects the maximin regional candidate, or explicitly reports the closest-region fallback.

`RegionalPoolStrategy` exposes both routes through `RegionalSamplingMode` and the existing candidate-strategy trait.
Diagnostics retain effective controls and the actual sampling box even when candidate retention is disabled.
Optional pool evidence retains raw proposals, novel candidates, predicted measures, margins, and membership.
An exhausted novel pool performs no predictor query. Counts state actual predictor calls and rows.
The core distance settings support explicit metric scales and covariance information without an implicit metric fallback.

## Multistart optimal-acquisition sampling

`sample_limit_optimal_acquisition` and `sample_exploration_optimal_acquisition` accept the existing request and scalar target,
`OptimalSamplingOptions`, optional `OptimalSamplingCallbacks`, and the caller's mutable random source.
The result keeps selected membership and `OptimalSamplingDiagnostics` separate from the unchanged `CandidateSelection`.
The default optimizes all ten trial starts. Reducing that count reduces search coverage and can change the selected design.

Limit sampling maximizes a selected-output acquisition. The default uses the Gaussian boundary margin and configured exploration factor.
Exploration maximizes pure latent uncertainty under the predicted-region constraint.
The optimizer uses closed constraints. Final regional classification rechecks the requested strict one-sided rule.
Exploration rejects two absent limits before optimizer work.
An optimizer endpoint on an excluded one-sided boundary does not become an admitted regional design.

Native coordinate pattern search honors the constraint directly.
Infeasible starts first reduce positive constraint residuals. Feasible states accept only feasible gain improvements.
An unsuccessful step is halved. Step tolerance means local search completion; it does not establish global optimality.
An infeasible final state reports nonconvergence even if the step tolerance was reached.
The native default differs from SciPy SLSQP and does not claim identical paths or optima.

`BoxSamplingFunction`, `LimitSamplingAcquisition`, and `SamplingAcquisitionOptimizer` replace starts, gains, and local optimization.
The optimizer receives `SamplingAcquisitionProblem` with the actual gain and optional nonpositive constraint callbacks.
Each trial returns `SamplingOptimizationTrial`, whose objective is negative acquisition.
`SamplingOptimizationTrial::coordinates` supplies coordinates and objective without inventing work or convergence evidence.
Unknown convergence remains `None`. `SamplingNonconvergence::Error` rejects explicit nonconvergence only.
All callback and configuration errors propagate under either nonconvergence policy.
Callbacks can capture typed settings without thread-safety bounds. Captured callback code and external state are not serialized or rolled back.

A refinement that repeats a ledger design or an earlier refinement of the same call falls back to its start when that start is neither in the ledger nor a repeat of an earlier start. Its gain is then recomputed.
Novelty filtering follows this recovery. Original optimizer trial reports remain unchanged in the diagnostics.
Exploration ranks only feasible eligible results if any exist. Otherwise it selects the largest eligible gain and labels the fallback.
Diagnostics count actual model calls and rows through gain, constraint, final regional classification, and recovered-start scoring.
Separately reported optimizer counts and iterations remain optional. Combined convergence is false if any trial reports failure,
true only when all trials report success, and unavailable otherwise.
`CandidateSelection.optimizer_result` remains unavailable for this route because its fixed Boolean schema cannot express unknown callback convergence.
The complete per-trial evidence is in `OptimalSamplingDiagnostics.trial_results`.
Optional native search histories and candidate pools keep the defining optimizer and selection decisions inspectable.
`OptimalRegionalStrategy` exposes these routes through the existing candidate-strategy trait.

## Validation and selection

`regression_metrics` computes weighted errors, bias, logarithmic errors, and explained variation per output.
Zero-weight observations affect maximum error only.
Undefined constant-response R-squared remains NaN.
Linear and polynomial models supply their declared finite-basis predictor counts for adjusted R-squared.
Adaptive, nonlinear, kernel, tree, and neural models leave that count unavailable.
Their adjusted R-squared therefore remains NaN instead of using input width as a model-complexity estimate.
Negative effective responses make logarithmic metrics unavailable and identify affected outputs.
Scaled reductions accept representable roots and relative weights even when raw sums overflow.
Mean squared error can be positive infinity. R-squared and explained variance can be negative infinity.
These signals remain distinct from undefined NaN metrics and invalid-input failures.

`cross_validate` predicts each accepted observation from a fresh model fitted without its held-out fold.
It reconstructs original row order and fits a final model to all observations.
`CrossValidationOptions::refit_all_rows = false` skips that final fit and returns no model.
Default folds are balanced and shuffled with seed zero.
Explicit group labels keep related observations in the same held-out fold.
Scoring weights and training weights are separate choices.
Requesting training weights for an unsupported model returns an error.
`cross_validate_parallel` and `select_model_parallel` take factories that several threads can call
(`Fn + Sync`, and `ParallelModelCandidate`) and fit on `CrossValidationOptions::workers` threads.
Their results, counts, and first errors equal those of the serial forms, which reject more than one worker.

`select_model` compares heterogeneous model factories on identical validation partitions.
It minimizes weighted mean squared error in original response units.
Its default partition is deterministic modulo folds.
Observation and output weights remain aligned with original accepted rows.
Numerical candidate failures remain visible. Configuration failures propagate.

`ModelSelectionOptions.plan` adds validated explicit training/validation plans. `select_model` also accepts a mutable scalar loss callback.
Grouped folds and weighted mean squared error remain the default when no plan and no callback are given.
Explicit plans preserve original observation order and can omit additional rows from fold training.
A custom loss owns its weighting, so `output_weights` or `diagnostic_weights` beside it returns an input error.

`CrossValidationOptions.training_weights` and `diagnostic_weights` separate fitting weights from diagnostic weights.
`ValidationTrainingWeights` selects an observation vector or a quadratic residual matrix `W`.
Both forms address raw observation rows. Filtering and fold selection apply to both matrix axes.
Matrix fitting uses `r^T W r` directly through `TrainableModel::fit_generalized`; unsupported models return an explicit error.
The diagnostic vector controls reported metrics and default selection loss. A fold without diagnostic weight has no metrics.
Rust sets no cap on fits or matrix entries. Results count actual attempted fits, including the final fit.
Explicit plans, custom-loss preflight, and numerical candidate-failure evidence keep their contracts.
See [VALIDATION.md](VALIDATION.md) for independent weight roles, matrix semantics, split rules, and callback failures.

`validate_uncertainty_threshold` compares requirement labels from predictions and observed responses.
It reports the largest absolute predicted score among observed classification errors.
No observed error leaves the threshold `None` with `NoErrorsObserved`.
`find_uncertainty_score` spends a bounded physical-row budget across predicted-score ranks.
The defaults match DesignOptPy: 100000 candidates, 500 checked rows, and batches of 64.
`evaluation_budget: None` sets no budget, so every candidate is checked.
`find_uncertainty_score_with` is the full form. Its evaluator returns both measure groups and optional metadata
(`LearningEvaluation`), and `measure_choice` selects the compared group. `region: None` samples the relaxed bounding box
of the training designs labeled good. `UncertaintyScoreSearchCallbacks` holds an optional candidate sampler and optional
custom good and bad scorers. `deficit_weight` weights the scores. Weights and scorers change the scores, never the labels.
Unchecked candidates retain missing observed labels and NaN observed scores.
The result reports the checked ranks (`checked_indices`), the error band `[nearest_error_score, threshold]`,
and `score_strata`: the absolute predicted-score range of the sorted candidates that each check represents.
The strata partition the pool and are not certified regions.
The result also records the requested settings and `initial_rng_state`, a copy of a `ChaCha8Rng` generator before the first draw.
Passing a clone of it as the generator, with the same inputs and a deterministic evaluator and sampler, repeats the search.
Both routes use one frozen normalization scale for observations and predictions.
Direct validation uses observed validation responses as its normalization reference.
Score search uses retained training responses as its reference.
Rank endpoints use half-away-from-zero rounding. Region-width validation occurs before search work.
Search results retain the actual sampling box.
These finite-sample error envelopes do not certify unchecked designs.

## Sequential learning

`train_active` evaluates supplied initial designs. `train_from_observations` reuses observed rows.
Top-down and Bayesian uncertainty routes can sample initial designs uniformly.
The configurable workflow samples initialization once and rejects an empty distinct result.
Historical finite designs can lie outside narrowed proposal bounds. New physical designs must satisfy current bounds.
The evaluation ledger records every physical design, including responses later discarded by fitting.
Exact coordinate equality defines repeats. Nearby points remain distinct.
Initialization consumes the physical evaluation budget; supplied observations do not consume new evaluations.

`LearningRunOptions` defaults to 30 proposal iterations, ten initial evaluations, one response per batch,
unlimited physical evaluations, no repeated evaluations, retained history, and no training-array snapshots.
The removed model-fit and consecutive-empty-round caps have no aliases.
Termination distinguishes completed iterations, evaluation-budget exhaustion, and no novel designs.
Actual physical calls/rows, trainer calls, proposal rounds, and prediction work remain separate counts.
`completed_rounds` counts productive physical updates; `proposal_rounds` also counts empty requested rounds.
`ClassifierActiveLearningResult::proposal_rounds` (the SVM and classifier trainers) has the same meaning: each round
that passed the budget check counts once, its retry pool included, also without a retained history.

Candidate strategies expose random acquisitions, boundary margins, regional uncertainty, and top-down combinations.
Boundary and exploration quotas rank independently; their scores can have different units.
`BayesianUncertaintyStrategy` evaluates the novel maximum of each output in output order, within the evaluation budget.
It ignores `batch_size` and does not rank deviations across outputs, because the outputs can have different scales.
Both Bayesian routes keep per-start optimizer evidence: `AcquisitionOptimizationResult::trials` of the basic route
(one `SamplingOptimizationTrial` per start and output, output-major, also in the final empty round) and
`BayesianOptimizationBatch::trials` of the configurable workflow route. The basic records sum to the combined
`predictor_rows` and `optimizer_iterations`.
`gaussian_straddle_acquisition` is a response-unit margin, not a probability.
The removed Gaussian misclassification-probability interface has no alias.
General binding calls default its exploration factor to zero; optimal limit sampling defaults to 0.5.
Expected improvement and probability of improvement retain their Gaussian distribution assumptions.
Native bounded coordinate pattern search differs from SciPy SLSQP and does not certify a global optimum.

Random-pool entry points that accept an omitted count use
`min(1_000_000, floor(53_687_091/(3*dimensions+8)))`.
Two-ray entry points divide that count by their per-ray row bound (`default_ray_count`), with a minimum of one ray.
Zero dimensions and a resolved zero count are invalid. Positive explicit counts remain authoritative.
Standalone `ClassifierActiveLearningOptions`, `ClassifierBoundaryOptions`, and explicit strategy records retain their own count fields.
Their current defaults remain 1,000 where specified; the dimension rule does not replace every native strategy default.
Classifier retry count is `max(C, min(10*C, 2_000_000, floor(67_108_864/(3*d+8))))`.
Prediction work counts full initial and retry pools, including known rows.
Novelty filtering precedes ranking and physical evaluation, rather than erasing already completed prediction work.

## Configurable learning workflows

`train_learning_workflow` accepts designs, observations, a fitted model, or sampled initialization.
Fitted-model initialization reuses retained observations without another initial fit or physical call.
Fresh-fit mode creates a model from all raw observations.
Append-update mode uses the model's accepted training rows and its update behavior.
Typed custom fitters receive the stage and paired arrays. Callback settings remain caller-owned.
Basic fresh workflows default `retain_accepted_training_rows=false`.
Bayesian and top-down append workflows retain accepted rows.
Basic, Bayesian, and classifier routes stop at an empty requested round.
Top-down defaults `stop_without_progress=false`, allowing later scheduled proposals.
Setting it true stops after a scheduled round that yields no novel design; an unscheduled round never triggers the stop.
It saves later acquisition work but can miss designs that a later round would find.
DesignOptPy `stop_without_progress` of the top-down trainers has the same meaning.

Snapshots default to `FullModels`, cadence one, and final retention.
Each snapshot occurs before physical evaluation and model update.
Sparse cadence follows productive update counts and retains update one.
The final checkpoint keeps the last productive model without rewriting streamed records.
Full models require an independent native snapshot provider; bindings install a deep-copy provider.
Metrics, parameters, and periodic checkpoints remain explicit alternatives.
Final checkpoints remain available even when an empty final round is omitted from history.
Captured state must remain independent of later updates.
Immutable `strategy_diagnostics` records retain each round's strategy evidence.
The removed acquisition-state updater/settings interfaces have no aliases.
Trace sinks can stream records without retained history.
The learning loops also write progress records with stage times through the `log` facade.
See the section "Progress records" of [LEARNING_WORKFLOWS.md](LEARNING_WORKFLOWS.md) for the texts, levels, and targets.
Snapshot failure prevents that round's physical work; earlier physical work cannot be undone.

`ScheduledTopDownStrategy` owns its selector settings and defaults exploration to 0.5.
It has no generic mutable acquisition-state object.
`BayesianWorkflowStrategy` retains ten uncertainty starts per output and rechecks refined predictor values.
Coordinate-only collaborators keep unknown convergence and work as `None`.
`train_mapping_workflow` retains optional full response channels and typed metadata.
Aggregates remain unavailable if historical batches lack a requested channel.
Available zero-column channels remain distinct from missing channels.

`TopDownModelType` selects a matched default model and regional selector for `ScheduledTopDownStrategy`.
Its names are `"gaussian"` (the default) and `"point-prediction"`, the DesignOptPy `train_top_down_mapping(model_type=...)` values.
`from_name` matches these names under the choice-name rule of `designopt_core::choice_names`, so `"Point_Prediction"` names `"point-prediction"`; short forms are not accepted.

| Model type | `default_model()` | Limit requests of `default_selector()` | Exploration requests of `default_selector()` |
| --- | --- | --- | --- |
| `gaussian` | `GaussianProcessSurrogate::default()` | `sample_limit_optimal_acquisition`: 10 starts, exploration factor 0.5 | `sample_exploration_optimal_acquisition`: 10 starts, pure uncertainty |
| `point-prediction` | `NeuralNetworkSurrogate::cascade_forward(None)` | `sample_limit_random`: random pool, maximin selection | `sample_exploration_random`: random pool, maximin selection |

The Gaussian process predicts a deviation, which the optimal acquisition weights.
The network predicts only a mean, so its samplers rank random pools by predicted means and by distance to the training designs.
The caller installs the preset, so each defining choice stays visible:

```rust
use designopt_surrogate::*;

let model_type = TopDownModelType::PointPrediction;
let mut limit = model_type.default_selector();
let mut exploration = model_type.default_selector();
let mut strategy = ScheduledTopDownStrategy::new(ResponseLimits::broadcast(0.2, 0.6, 1)?);
strategy.limit_selector = Some(&mut limit);
strategy.exploration_selector = Some(&mut exploration);
// This closure is the model factory of `train_learning_workflow`.
let factory = || -> Result<TopDownModel> { Ok(model_type.default_model()) };
assert!(matches!(factory()?, TopDownModel::PointPrediction(_)));
# Ok::<(), DesignOptError>(())
```

An installed selector owns its sampler settings. The strategy fields `candidate_count`, `exploration_factor`,
`retain_candidates`, and `share_round_pool` then do not apply. `TopDownSelector::regional_pool(Some(n))` sets the pool size.
`TopDownSelector` returns the complete sampler diagnostics as `LearningSamplingEvidence`.
`TopDownModel` forwards every model method to its variant. It is `Clone`, so a cloning snapshot provider gives full models.
The native optimizers and random generators differ from SciPy and NumPy, so seeded runs propose other designs than DesignOptPy.
A preset is a starting choice. It does not certify the accuracy of the trained model.

`TrainingWeightFitter` recomputes the observation weights of every row at every fit (training weights).
It is the native form of the DesignOptPy `training_weight_function` of `train_top_down`.
Install it in the fitter slot of `train_learning_workflow` with the limits of the `ScheduledTopDownStrategy`.
Before each fit, it calls its `TrainingWeightFunction` with the selected responses of the fit rows and the limits.
The initial fit passes the evaluated rows in evaluation order. An append stage refits the retained rows, then the new batch.
A row with a nonfinite response (a rejected design) gets the weight zero; the model checks the other weights.
The runner creates each new model before its evaluation and calls `validate_model`, so a model whose
`supports_sample_weights` is false fails before any expensive evaluation. A resumed model is checked before any work.
With this fitter, the `gaussian` preset model fails that check, and the `point-prediction` preset model fits with the weights.
DesignOptPy rejects weights for both default models, so a point-prediction preset run with weights works only in DesignOptRs.
Large weights near a limit make the rows near the limit dominate the fit, a local weighted least-squares fit.
Weights cannot repair a model that is too simple near the limits, and a narrow weight profile can make the fit rank deficient.
The basic `train_top_down` has no fitter slot and fits without weights. `LEARNING_WORKFLOWS.md` has an example.

`select_boundary_band(deficits, &BoundaryBandOptions { band, minimum_count })` selects the training designs near a
requirement limit for a boundary-band refit (default band 0.1 and at least 20 designs). It is the native form of the
DesignOptPy `select_boundary_band` and returns a `BoundaryBandSelection` with the same fields: `band`, `minimum_count`,
`absolute_deficit`, `is_selected`, `design_count`, `largest_deficit`, and `is_widened`.
The absolute deficit of a row is the absolute value of its largest deficit. For the limits `L <= y <= U` it is
`min(|y - L|, |y - U|) / (U - L)` inside the limits: the normalized distance from the nearest limit.
The band is inclusive. When fewer than `minimum_count` designs lie in the band, the selection widens to the
`min(minimum_count, n)` designs with the smallest absolute deficits, in a stable order, and `is_widened` reports it.
`largest_deficit` exceeds `band` only when the selection is widened, but a widened selection does not always exceed it.
With at least `minimum_count` designs, a widened selection holds a design outside the band.
With fewer designs, every design is selected, and `largest_deficit` exceeds `band` only when a design lies outside the band.
Zero designs give an empty selection with `largest_deficit: None`. NaN or a signed infinite deficit is an input error,
because a rejected design has no distance from a limit.

```rust
use designopt_surrogate::*;
use ndarray::array;

// One design inside the band, fewer than the 20 designs of the minimum: every design is selected.
let selection = select_boundary_band(array![[-0.01]].view(), &BoundaryBandOptions::default())?;
assert!(selection.is_widened);
assert_eq!(selection.largest_deficit, Some(0.01));
# Ok::<(), DesignOptError>(())
```

A two-stage refit uses the selection between two top-down stages of `train_learning_workflow`.
Stage 1 starts from `LearningWorkflowInitialization::Sample`. Convert its measures with
`designopt_core::measure_to_deficit` (both limits set), select with `select_boundary_band`, and fit a fresh model of the
same class to the selected rows of `design_samples` and `measures`. Stage 2 resumes from that model with
`LearningWorkflowInitialization::Model`, so each append update fits the selected designs and the new designs together.
The refit is a weighted least-squares fit with weight one inside the band and zero outside it, a local fit near the limits.
A model that cannot follow the response everywhere, such as a quadratic of a distance, then places its predicted
boundaries closer to the limits, because the far designs no longer pull the fit.
The minimum count keeps the refit well determined: a quadratic in three variables has 10 coefficients.
Limits: a wide band admits far designs again, and the refit cannot repair a model class that is too simple near the limits.
`TrainingWeightFitter` (above) is the one-call alternative that weights the rows near a limit at every fit.
The lesson `tutorial_03_surrogate_model` of `designopt-examples` teaches the two stages on a hollow sphere.

## Classification and scope

`ClassificationPredicate` retains the selected response group and normalized limit arrays.
A resumed fitted classifier requires a matching predicate before new work.
Results retain the predicate so Boolean training labels keep their physical meaning.
Signed-infinite responses remain raw observations and become exact Boolean labels before fitting.

`LogisticClassifier` uses weighted damped Newton fitting.
`SvmClassifier` uses native two-class dual fitting and one-class occupied-region bootstrap.
Both dual solvers certify convergence as support-vector regression does: recomputed scores, a rounding allowance,
an exact equality residual, and a feasibility repair when only a bounded coefficient can absorb that residual.
The one-class equality requires the exact sum of the prior weights, which the starting coefficients meet.
When every coefficient ends at a bound, the bounded coefficients allow an interval of offsets, and two cases set
the offset. The offset is optimal within the convergence tolerance, not exactly.
With a nonzero equality residual, the certificate names the bounded variable that absorbs it at the nearby feasible
point. That variable is free there, so its score is the offset of the nearby feasible point, often one end of the
interval.
Without a named variable, the solver takes the middle of the interval, as LIBSVM does. When the interval is unbounded
on one side, for example with identical labels and `nu=1`, it takes the finite end. A loose tolerance can also leave
no valid interval, for example a gap of 2 accepted with tolerance 3; the result is then only as good as that tolerance.
An unconverged solve without a named variable also takes the middle, without a certificate.
Two-class defaults include balanced class priors and 50 hyperparameter trials with search seed zero.
Fixed `C` or gamma requires `hyperparameter_trials=None`; defaults are `C=1` and `gamma=1/dimensions`.
Minority classes with fewer than two rows bypass search. Each represented class needs positive total weight.
Each search fold owns its preprocessing. Diagnostics retain selected settings, pooled score, folds, and actual estimator fits.
`SvmClassifierOptions::search_validation` selects the validation partition of the search, with the DesignOptPy rules.
The default `KFold { fold_count: 5, repartition: false }` deals `min(5, rows)` stratified folds once for all trials.
`KFold` with another `fold_count` deals `min(fold_count, rows)` folds the same way.
`Holdout { fraction, .. }` validates `min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)` shuffled rows of each label `k`
with `n_k` rows and trains each trial on the others; only these rows score.
`Partition { folds }` takes the zero-based fold of each row and draws nothing. A search checks it before any fit.
`repartition: true` draws a new partition for every trial. The selection is then more robust to the luck of one
partition, but each score is noisier, so a reliable choice needs more trials.
A search performs at most `F*trials+1` internal fits, where `F` is the fold count of one partition (one for holdout).
The default 50-trial search performs at most `min(5, rows)*50+1`; the early stops can fit fewer.
Before any fit, the training part of every fold and the validated rows must give both labels positive weight.
`train_svm_active` rejects a supplied partition before any evaluation, because each update changes the row count.
`SvmClassifierOptions::workers` (default one) runs several trials at the same time. The selected pair, the score,
and the counts do not depend on the worker count. Running trials cannot use each other's scores to skip folds,
so a parallel search can fit more folds than `estimator_fits` reports.
A workflow trainer call and its internal estimator fits are different counts.
Centers, scales, and support vectors remain available in original-coordinate context.
Decision margins are not calibrated probabilities or accuracy certificates.

Native algorithms and random generators differ from Python implementations.
Source integration remains under coordinated qualification; these descriptions do not establish runtime parity.
Python plotting adapters and arbitrary scikit-learn delegation are outside this native numerical crate.

## Local qualification

Use the toolchain environment in `../../PORTING.md`.
Run `cargo test -p designopt-surrogate` from the Rust workspace.
Keep behavior output, static checks, and package qualification in separate artifact logs.
Format only this crate's files while parallel work is active.

## Dense numerical execution

Regularized kernel ridge fits can use a checked Cholesky solve instead of singular value decomposition (SVD).
Cholesky factors a positive-definite matrix into a lower triangular factor and its transpose.
The radial-basis kernel, the linear kernel, and polynomial kernels with a nonnegative coefficient can use this route,
with alpha in `[1e-50, 1e50]`. These kernels are positive semidefinite. The sigmoid kernel keeps the SVD.
The faster route must establish full numerical rank above the existing SVD cutoff and check the solve residual.
Linear and polynomial systems use the checked-inverse certificate: a computed inverse bounds the inverse norm.
Its Cholesky solve costs about 3.3 n^3 operations, against 10 to 20 n^3 for the SVD with both factors.
Coefficients from the two routes differ by rounding.
Uncertain, singular, unregularized, or unsupported systems retain the SVD route.

Radial-basis interpolation with a Gaussian or inverse multiquadric basis and no tail solves a symmetric positive-definite system.
It tries the same checked-inverse Cholesky route first. An admitted system reports rank `n`, as the SVD would.
The factor pivots first screen the condition number, so a hopeless system skips the inverse and pays only one factorization.
Ill-conditioned systems, such as dense Gaussian centers in two variables, then use the SVD and its rank decision.
Systems with a polynomial tail are indefinite saddle-point systems and always use the SVD.
The weight scale, regularization, numerical-rank cutoff, and success-only fit commitment remain unchanged.
Private radial training can reuse one symmetric triangle.
The stable fallback keeps the original pair formula and coordinate order.

An ordinary bounded radial system can first use direct squared differences for its training kernel.
The rounded weighted matrix is compared with the ideal Gaussian kernel on the actual stored centers.
That ideal kernel is positive semidefinite.
Adding positive regularization makes its smallest eigenvalue at least alpha.
Entrywise arithmetic bounds include both weight orders and the rounded regularized diagonal.
Their row sums bound the matrix perturbation and give a lower singular-value bound for the original rounded system.
The original rank cutoff, wide admission margin, response-range checks, and original-system residual budget remain authoritative.
This argument assumes round-to-nearest arithmetic and ordinary-library relative errors within eight machine epsilons.
The admitted domain excludes subnormal products, overflow, and uncertified exponent ranges.
This is a platform-qualified assumption, not a universal Rust precision guarantee.
Translated coordinates can qualify without the polynomial witness's origin-dependent limits.
An uncertain comparison retains the stable matrix and its existing certificates or SVD solve.
No approximate system is silently passed to the original SVD fallback.

For stable ordinary systems, the rank certificate compares the rounded weighted matrix with a positive-semidefinite polynomial Gram matrix.
A Gram matrix contains pairwise dot products. Positive polynomial coefficients preserve positive semidefiniteness through entrywise matrix products.
This property is the Schur product theorem. Diagonal row weights preserve the same property.
A bound on the matrix difference then gives a lower singular-value bound.
A wide margin must separate that bound from the original rank cutoff.
A checked approximate inverse provides a second certificate before the original SVD fallback.
The solve residual bounds error relative to the exact rounded regularized system.
That bound does not claim bit equality with the old SVD solution. Tests compare complete fits separately.
Admitted radial predictions can construct kernel values with native matrix products.
Kernel-ridge, radial-basis, and polynomial predictions run in blocks of at most 16,384 query rows.
Each row keeps its value; the batch decisions of the kernel-ridge radial path still cover the whole query batch.
Cancellation and extreme-value guards use direct differences or the original stable kernel when required.
The shared kernel used by support-vector models retains its existing arithmetic.

Built-in Gaussian fitting evaluates each symmetric training pair once with independent stable norm lanes.
Every pair keeps its coordinate order and the original half-plus-half averaging.
The objective reads the fitted factor diagonal directly and reuses its existing coefficient solve.
Custom covariance callbacks retain their full matrix calls and evaluation order.
The symmetric route retains the current likelihood formula and its fitted-factor checks.
The covariance factorization keeps a 4 by 4 tile of entries in registers while it subtracts the earlier columns.
Each entry still receives its subtractions in the order of the nalgebra column algorithm, so the factor,
its failures, and every fit keep their bits. Kernel ridge uses the same factorization.
In a release measurement it was about 1.4 to 2.3 times as fast as `Cholesky::new` from 40 to 1200 rows.

`GaussianProcessOptions::workers` (default one worker) runs three native loops on scoped threads:
the kernel and trend candidates of the family search, the optimizer starts of one hyperparameter search,
and the query rows of a built-in-covariance prediction. The items of each loop are independent,
and their outputs are merged in the serial order, so every value, score, counter, history, and error stays the same.
A custom covariance, trend, or optimizer keeps the fits serial. A selection loss runs on the calling thread.

Gaussian prediction conditions each query row alone, with one reused covariance buffer per chunk of rows.
It computes the posterior projection as `||L^-1 k||^2`, where `L L^T` is the fitted covariance matrix.
This identity needs one forward substitution instead of a forward and a backward solve.
Every row uses the same operations whatever the other rows are. A query gets the same bits alone or in a batch,
and identical queries tie exactly. Acquisition searches that evaluate one row therefore agree with batch scores.
Built-in kernels sum squared scaled coordinate differences directly when every square is a normal float.
Subnormal or huge differences use the stable `hypot` distance. Custom covariance callbacks receive one query row per call,
in row order, on the calling thread.
`GaussianProcessOptions::covariance_callback_rows` (default 1) can send a block of query rows per callback call.
Tradeoff: a blocked solve with matrix products is faster for large batches, but its result depends on the batch.
The squared norm uses compensated summation, because `prior - ||L^-1 k||^2` cancels most digits when the variance is small.
No admission bound guards this path. The error of the fitted `alpha` dominates the mean error on ill-conditioned fits.
Against a 50-digit reference, its means and variances were at least as accurate as the earlier scalar predictor.

These routes change floating-point formulas within validated numerical tolerances.
Their admission checks preserve the stated mathematical objectives and explicit numerical-error signals.
Historical numerical checks do not qualify the changed fitting defaults or newly integrated source.
