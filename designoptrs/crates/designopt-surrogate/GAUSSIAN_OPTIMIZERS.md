# Gaussian-process fitting and optimizer boundary

Each response output owns its covariance, profiled trend, selected family, and fitting evidence.
Only design coordinates are standardized. Responses keep their original units and location.
Signal and noise standard deviations use original response units.

## Inputs and defaults

`GaussianProcessOptions::default()` resolves data-based starts during fitting.
Empty lengths use `max(1e-3, sample_std(fitting_X))` per coordinate.
Unset signal and noise deviations use `max(1e-3, sample_std(y) / sqrt(2))`.
The unset noise lower bound uses `max(1e-3, 0.01 * sample_std(y))`.
A fixed noise deviation rises to its lower bound.
One row has zero sample spread and disables continuous optimization.

Design standardization uses sample deviation with divisor `n - 1`.
Columns below `sqrt(epsilon)` deviation remain unchanged, including their location.
Exactly constant columns also remain unchanged.
Other models retain the shared population-standardization helper.

Default selection searches exponential, Matern 3/2, Matern 5/2, rational quadratic, and squared exponential, in that order.
Bases are zero, constant, linear, and pure quadratic, in that order.
Pure quadratic means `[1, x, x^2]`, without cross products.
Each output uses five modulo folds by default.
Its 256-fit budget reserves one final all-data fit.
This default intentionally costs more because it compares predictive quality across families.
Set both candidate lists to `None` to skip family scoring.
For an algorithm comparison, supply explicit lengths, signal deviation, noise deviation, and noise lower bound.
Set `optimize_hyperparameters=false` to fix those values.
Custom covariance and trend callbacks fix their respective family axes.
Custom covariance owns its amplitude and has no fitted signal-deviation value.

## Profiled likelihood

Factor observation covariance as `C = K + sigma^2 I = L L^T`.
Whiten the basis and response: `A = L^(-1) H`, `b = L^(-1) y`.
Solve `min_beta ||A beta - b||^2` by minimum-norm singular value decomposition.
This preserves the shared numerical-rank threshold and handles duplicate basis columns.
No normal equations are formed.

For `r = b - A beta`, solve `L^T alpha = r`.
The negative profiled log marginal likelihood is
`0.5 ||r||^2 + sum(log(diag(L))) + 0.5 n log(2 pi)`.
Every covariance candidate gets its own trend coefficients.
The chosen factor, coefficients, and residual weights are retained together.
Prediction uses `H_query beta + K_query,train alpha`.
Trend-coefficient estimation uncertainty is excluded, as in the target exact fit.

## Continuous optimization

`GaussianCovarianceOptimizer::optimize` receives a `GaussianCovarianceProblem` per meaningful start.
Mutable closures implement this trait and can capture typed solver settings.
Clones share callback state through `Rc`. External callback side effects cannot be rolled back.
No `Send` or `Sync` requirement applies.

Unconstrained coordinates use natural logarithms in this order:
enabled lengths, rational-quadratic shape, built-in signal deviation, and noise offset.
Noise decodes as `sigma = lower_bound + exp(gamma)`.
Its first offset is at least `1e-3`.
There are no artificial length or noise bounds.
Malformed vectors return input errors.
Unrepresentable decoded settings and numerical covariance failures return an infinite objective.

`GaussianLogLikelihood::gradient` supplies analytic built-in derivatives and returns `None` for custom covariance.
The likelihood caches the last value and derivative to reuse its factorization.
The derivative is `0.5 sum((C^(-1) - alpha alpha^T) * dC)`.
Cholesky linear solves supply its trace weights.
The envelope theorem removes derivatives of already-profiled trend coefficients.
A custom covariance can use numerical differences.

Native fitting uses Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates and Armijo backtracking.
This native solver differs from SciPy L-BFGS-B.
Convergence describes its stopping rule, not a global optimum or predictive accuracy.
A custom provider can supply another solver through the same boundary.

`maximum_search_iterations` is a positive per-start native BFGS iteration limit. Its default is 1000.
Custom providers receive the same requested limit.
`search_step_tolerance` is positive and finite. Its default is `1e-6`.
It bounds the absolute maximum-coordinate likelihood gradient in logarithmic parameters.
It also tests an accepted full step with `||step||_2 <= tolerance * (1 + ||log_parameters||_2)`.
A backtracked displacement alone does not establish convergence.

A stalled strict-decrease search can request up to 60 backtracking likelihood trials.
Each uncached representable trial profiles the likelihood using Cholesky factorization and a minimum-norm trend solve.
The runtime cost of these trials is unmeasured.

The default start count is one.
Extra starts draw log lengths uniformly from `log(1e-3)` to `log(1e3)`.
Noise draws range from `1e-4` to `max(1e-3, 10 sample_std(y))` before offset encoding.
Shape and signal retain their first-start values.
Only shape or signal optimization therefore uses one start.
The seed uses native ChaCha8 and does not reproduce NumPy's random sequence.
The driver draws all start points before the first start. The draws do not depend on any optimizer result,
so the points are the same as when each start draws its own point.
With `GaussianProcessOptions::workers` above one, the native optimizer, and a built-in covariance and trend,
the starts run on scoped threads. Each start has its own objective, likelihood cache, and work record.
The driver merges the starts in start order, so the trials, counters, history, and winner stay the same.
A custom optimizer always receives its starts one after the other on the calling thread.

## Decisions and recovery

`Converged` candidates need finite likelihoods and gradients at their returned point, with representable decoded settings.
A custom optimizer's candidate is always recomputed, so the check stays independent of the provider's own calls.
For the native optimizer, the driver first looks in the cache of the last evaluated point. When that point has the
same coordinate values as the returned point (numeric equality, so `+0.0` equals `-0.0`) and holds a profiled fit,
the driver reuses the fit, which is the same deterministic
computation, and `likelihood_evaluations` does not count it twice. Otherwise it recomputes and counts the fit, as
for a custom optimizer. This happens, for example, when the last evaluation was a finite-difference perturbation of
a custom covariance or a rejected line-search trial.
`LineSearchStopped` additionally needs strict improvement over its own start.
`Nonconverged` candidates never win, even with a lower objective.
The first minimum checked objective wins. Reported objectives cannot reverse this ranking.
Input errors and optimizer callback errors propagate unchanged.
Numerical rejection and reported nonconvergence permit configured recovery.

Recovery retries only the failed output through the same profiled pipeline.
Its default is squared exponential with constant trend, data-based settings, optimization enabled, and one start.
Typed recovery settings disable family search and recursive recovery.
They are validated before primary fitting.
A failed replacement fit preserves previous predictions, training data, and diagnostics.

Scoring fits disable recovery so another family's fit cannot be scored under the candidate name.
Numerical scoring-fit failures score infinity and skip the pair's remaining folds.
Attempted failed fits remain counted.
Ties and all-infinite scores keep the first pair for final fitting.
Prediction errors and nonfinite losses propagate instead of becoming candidate-fit failures.
Custom losses receive complete single-output arrays in accepted input order.
Optional scoring weights use safe normalization and never weight covariance fitting.
With `workers` above one and no custom covariance, trend, or optimizer, the kernel and trend pairs fit their folds
on scoped threads, and their fits run their starts serially. The scores, the custom loss calls, the fit count,
and the first error then follow in pair order on the calling thread.

## Diagnostics and Python callbacks

`GaussianProcessFitDiagnostics.outputs` contains one record per output.
Selected families and actual fitted recovery provenance remain separate.
Records retain trend coefficients, rank, response spread, failure kinds, fit counts, and optional history.
`likelihood_evaluations` covers only the successful primary or recovery continuous fit.
On recovery, add `primary_likelihood_evaluations` for total final-fitting work.
`model_selection_fit_count` separately counts scoring attempts.
Scoring likelihood work is outside final continuous-fit counts.
Actual scalar calls, gradient calls, likelihood evaluations, and provider reports remain separate.
A returned provider vector that cannot decode performs no likelihood reevaluation and adds zero to its evaluation count.

Python optimizer generators yield parameter arrays for scalar values.
They can yield `{'parameters': array, 'gradient': True}` for a value/optional-gradient dictionary.
No borrowed objective escapes into Python. Controls and arrays are copied.
Reports accept `converged`, `line_search_stopped`, and `nonconverged`.
`with_gaussian_selection_loss` attaches a synchronous loss and preserves original Python exceptions.

## Preserved numerical paths and limits

Training retains symmetric eight-lane stable-distance evaluation and half-plus-half averaging.
Signal variance multiplies correlation before the symmetry average.
Noise variance is added directly to the diagonal before factorization.
The final backward solve reuses the whitened residual.
Custom symmetry uses absolute tolerance `1e-12 * max(abs(K))` and relative tolerance `1e-10`, before noise.
Both directional relative tests must pass. Accepted triangles retain native symmetry averaging.

Unit-signal squared-exponential prediction retains the reviewed blocked helper and checked scalar fallback.
Profiling changes coefficients but not posterior conditioning identities.
Actual coefficient norms and trend additions remain inside its error checks.
Response transformation is the identity. Absolute budgets therefore cover zero and tiny responses directly.
Other signal amplitudes use checked scalar conditioning until amplitude-aware sensitivity bounds receive review.
The separate amplitude integration proposal remains disabled.
Its local bounds do not certify cross-call, cross-output, or acquisition decisions.
Negative posterior variance beyond roundoff still raises a numerical error.

Review the profiled derivatives, solver acceptance, and restricted acceleration assumptions before qualification.
Keep compilation, behavior tests, package checks, and performance measurements separate.

## Review repairs

Every accepted BFGS line-search step must strictly lower the finite objective.
Rounded equality is a line-search stop, never progress.
Only a full accepted step can satisfy the small-step convergence rule.
The derivative at every accepted iterate, including the final permitted iterate, is checked for convergence.
An observed start value is retained for the driver's line-search acceptance comparison.
That comparison does not append a duplicate start to objective history.
A provider vector that decodes outside the positive finite range is a convergence failure.

The scalar variance roundoff allowance is `256 epsilon max(abs(prior), abs(projection))`.
Both terms use squared response units. There is no absolute unit floor.
This allowance preserves the existing relative subtraction policy; it does not certify ill-conditioned covariance solves.
Family scoring calculates conditional means only, so unused variance errors do not abort selection.
Public uncertainty prediction keeps its checked variance errors.
