# Native Gaussian-process covariance optimizers

`with_covariance_optimizer` replaces continuous covariance fitting through a typed native provider.
It keeps the existing covariance, mean-basis, standardization, uncertainty, and failure policies.
No optimizer provider is selected by default.
The default remains the established deterministic multistart coordinate pattern search.

## Inputs, output, and numerical domain

`GaussianCovarianceOptimizer::optimize` receives one `GaussianCovarianceProblem` per configured start.
The problem exposes a scalar objective, initial vector, inclusive bounds, coordinate meanings, and native search controls.
It also reports the zero-based start index and configured start count.
Mutable closures implement the trait.
Capture implementation-specific settings in the closure instead of untyped keyword maps.
No Python runtime, `Send`, or `Sync` bound is required.

All optimization coordinates use natural logarithms of positive covariance settings.
The coordinate list contains one `LengthScale { coordinate }` per input dimension.
It then contains `NoiseVariance` when noise optimization is enabled.
Fixed noise does not occupy a coordinate.
Disabling hyperparameter optimization skips every optimizer callback and keeps the configured settings.
The native starting-point and bound policies remain unchanged.

The controlled objective accepts finite in-bounds vectors with exactly the enabled width.
Malformed queries return typed input errors.
Unrepresentable positive parameters or numerical covariance failures return positive infinity to the provider.
Other covariance callback errors propagate through the objective.

The objective is negative log marginal likelihood.
It first factors the covariance matrix with observation noise.
For residual matrix `R`, shared covariance `K`, noise variance `v`, and `m` outputs, let
`K + v I = L Lᵀ`.
The objective is

`0.5 trace(Rᵀ (K + v I)⁻¹ R) + m sum(log(diag(L))) + 0.5 n m log(2π)`.

The first term measures residual mismatch relative to the modeled covariance.
The second term penalizes covariance volume through its determinant.
The last term normalizes the Gaussian density.
The mean-basis coefficients stay fixed during this optimization, as in the native default.
Estimated mean coefficients and covariance parameters contribute no extra predictive uncertainty.

## Accepted parameters and evidence

`GaussianCovarianceSolution` reports `Converged` or `Nonconverged` explicitly.
Every supplied parameter vector must be finite, bounded, and correctly sized.
A converged result must supply such a vector.
Reported objective values, call counts, iterations, and messages remain optional.
Missing work is not replaced with zero.

The fitter invokes every configured start.
It independently recomputes the likelihood at each converged candidate.
It selects the smallest valid recomputed objective.
A provider's inaccurate reported objective cannot change that ranking.
Convergence describes the provider's stopping rule, not a certified global optimum or prediction accuracy.

`GaussianCovarianceOptimizerDiagnostics` retains all provider reports and numerical rejection messages.
It separates actual optimizer calls, actual controlled-objective calls, independently validated candidates, and reported work.
`likelihood_evaluations` also includes the independent candidate validations and any explicit reduced fallback.
Optional objective history stores finite native objective values.
Its sampling pattern depends on the chosen backend.

Configured and fitted provenance identify the optimizer provider.
Names describe intent; they do not prove callback identity.
Callback code and captured state are not serializable here.
Cloning a model shares its mutable optimizer handle.
External callback side effects cannot be rolled back.
Failed replacement fitting preserves the last successful data, predictions, parameters, and diagnostics.

## Failure policy

A returned optimizer error propagates unchanged, including `DesignOptError::Numerical`.
Such an error does not become ordinary nonconvergence and does not trigger fallback.
Invalid callback result shapes, nonfinite reported objectives, and invalid parameter coordinates are explicit input errors.

Reported nonconvergence is different.
If every start reports nonconvergence, `fit_failure_action` decides whether fitting fails or runs its reduced fallback.
If converged candidates fail numerical likelihood validation, diagnostics record numerical rejection.
The same configured failure policy applies to that numerical case.
An accepted candidate from another start prevents unnecessary fallback.

Fallback preserves observations, standardization, and the selected mean basis.
It uses squared-exponential covariance, fixed initial scales, and noise of at least `1e-8`.
It does not invoke the failed optimizer again.
Fallback retains primary provider evidence and does not certify accuracy.

## A complete grid-search provider

This example evaluates five logarithmic length scales.
Its stopping rule is completion of that finite grid.
It finds the best grid value, not a continuous or global optimum.
A denser grid costs more likelihood evaluations and can select a better fit.
This explicit example policy does not change the native default.

```rust
use designopt_surrogate::*;
use ndarray::{array, Array1};
# fn main() -> Result<()> {
let provider = |problem: &mut GaussianCovarianceProblem<'_>| {
    let mut best: Option<(Array1<f64>, f64)> = None;
    let (lower, upper) = problem.log_bounds[0];
    for weight in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let parameters = array![(1.0 - weight) * lower + weight * upper];
        let value = problem.objective.evaluate(parameters.view())?;
        if value.is_finite() && best.as_ref().is_none_or(|(_, old)| value < *old) {
            best = Some((parameters, value));
        }
    }
    let Some((parameters, value)) = best else {
        return Ok(GaussianCovarianceSolution::nonconverged("no finite grid candidate"));
    };
    let mut result = GaussianCovarianceSolution::converged(parameters);
    result.reported_objective = Some(value);
    result.reported_objective_calls = Some(5);
    result.message = Some(String::from("five logarithmic grid points evaluated"));
    Ok(result)
};
let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
    standardize: false,
    optimize_noise: false,
    noise: 0.05,
    length_scale_bounds: (0.02, 2.0),
    optimizer_starts: 1,
    fit_failure_action: FitFailureAction::Error,
    ..Default::default()
}).with_covariance_optimizer("five-point logarithmic grid", provider)?;
model.fit(array![[0.0], [0.5], [1.0]].view(), array![[0.0], [1.0], [0.0]].view())?;
let diagnostics = model.diagnostics.as_ref().unwrap();
assert!(!diagnostics.used_fallback);
assert_eq!(diagnostics.covariance_optimizer.as_ref().unwrap().actual_objective_calls, 5);
assert!(model.predict(array![[0.25]].view())?.mean[[0, 0]].is_finite());
# Ok(()) }
```

Use `use_builtin_covariance_optimizer()` to restore the default provider selection for the next fit.
Changing a builder does not alter predictions from the last successful fit before another fit occurs.
