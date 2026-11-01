# Native model-selection policies

Model selection compares complete held-out predictions and returns a final model fitted to all accepted observations.
A held-out prediction comes from a model fitted without that observation's validation set.
The scalar loss ranks candidates. Smaller finite values receive priority. Exact ties retain the first candidate.

## Existing defaults

`select_model(candidates, samples, measures, options)` retains grouped folds and weighted mean squared error (MSE).
Matrices use one observation per row and one response per column. Values use `f64` and ndarray 0.17.
Paired rows with nonfinite designs or responses are removed once before validation.
The remaining observations keep their original relative row order.

`CrossValidationOptions.partition` supplies one label per raw input row.
Filtering applies the same row mask to labels and observation weights.
Every accepted group becomes one validation set. Its training set contains all other accepted groups.
Without explicit labels, fold count, seed, and shuffle settings keep their existing behavior.
Default model selection uses deterministic unshuffled folds.
The separate `cross_validate` API keeps its existing behavior and diagnostics.

MSE measures squared prediction error in original response units.
Observation and output weights are each normalized to sum to one.
Zero-weight observations and outputs do not contribute to the score.
`fit_with_sample_weights` remains an independent opt-in for weighted model fitting.
Unsupported model weighting is rejected instead of silently ignored.

## Explicit train/validation plans

Use `ValidationSplit` to supply both row sets for each fold:

```rust
use designopt_surrogate::{ValidationPlan, ValidationSplit};

let plan = ValidationPlan::new(4, vec![
    ValidationSplit {
        training_indices: vec![2],
        validation_indices: vec![0, 1],
    },
    ValidationSplit {
        training_indices: vec![0],
        validation_indices: vec![2, 3],
    },
])?;
assert_eq!(plan.observation_count(), 4);
assert_eq!(plan.folds().len(), 2);
# Ok::<(), designopt_surrogate::DesignOptError>(())
```

These indices refer to accepted finite observations, starting at zero.
They do not refer to raw rows that include discarded observations.
Use `TrainingData::accepted_rows` when preparing the corresponding accepted-row mapping externally.
The plan's observation count must match the accepted count supplied to model selection.
Reuse a plan only when its row interpretation remains valid.

Every training set and validation set must be nonempty and contain unique in-range indices.
Training and validation sets must be disjoint within each fold.
Across the full plan, validation indices must cover every accepted observation exactly once.
At least two folds are required. Invalid plans return `DesignOptError::InvalidInput`.
`ValidationPlan` owns its checked row sets and exposes immutable getters.
No candidate can change the plan used by another candidate.

Training sets need not contain every observation outside their validation set.
The example deliberately excludes row 3 from the first fit and row 1 from the second fit.
This can exclude nearby or correlated observations to limit information leakage.
It also reduces fitting data and can change selection quality. It is an explicit caller choice.
The implementation uses exactly the supplied rows, including their order.

Pass the plan to `select_model_with_policy` with `Some(&plan)`.
An explicit plan cannot accompany `options.validation.partition`.
When a plan is present, fold count, shuffle, and seed do not change it.
The selector reconstructs every prediction at its original accepted-row position before scoring.
Fold order and validation index order do not reorder the scoring arrays.

## Caller-defined scalar loss

`ModelSelectionLoss<'a>` is a mutable callback:

```text
FnMut(truth: ArrayView2<f64>, predicted: ArrayView2<f64>) -> Result<f64>
```

Both arrays are finite, complete, sample-major, and aligned in original accepted-row order.
The callback can borrow or capture observation weights, output weights, and application settings.
It does not require `Send`, `Sync`, a Python object, or a separate numerical runtime.
The callback must return one finite scalar. Negative finite losses are allowed.

```rust
use designopt_surrogate::{
    CrossValidationOptions, LinearSurrogate, ModelCandidate, ModelSelectionOptions,
    PolynomialSurrogate, Result, select_model_with_policy,
};
use ndarray::{ArrayView2, array};

let samples = array![[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]];
let measures = samples.mapv(|x| x * x);
let mut candidates = vec![
    ModelCandidate::new("linear", || Box::new(LinearSurrogate::default())),
    ModelCandidate::new("quadratic", || Box::new(PolynomialSurrogate::default())),
];
let options = ModelSelectionOptions {
    validation: CrossValidationOptions { folds: 2, ..Default::default() },
    ..Default::default()
};
let mut mean_absolute_error = |truth: ArrayView2<'_, f64>, predicted: ArrayView2<'_, f64>| -> Result<f64> {
    Ok(truth.iter().zip(predicted.iter())
        .map(|(actual, estimated)| (actual - estimated).abs()).sum::<f64>() / truth.len() as f64)
};
let selected = select_model_with_policy(
    &mut candidates, samples.view(), measures.view(), &options,
    None, Some(&mut mean_absolute_error),
)?;
assert_eq!(selected.selected_index, 1);
# Ok::<(), designopt_surrogate::DesignOptError>(())
```

The callback first runs on `(truth, truth)` before any model factory or fit.
This preflight checks its error contract and finite scalar result.
It then runs once for each candidate that completes all held-out predictions.
It does not run for a candidate whose fit or prediction fails numerically.
Account for the preflight call when retaining callback diagnostics.
Use a consistent loss across candidates to make their scores comparable.

A custom callback owns its complete scoring formula.
`options.output_weights` does not apply to custom loss and is ignored in this route.
Observation weights in `options.validation.sample_weights` still undergo ordinary data validation and filtering.
They still affect fitting when `fit_with_sample_weights` is enabled.
They affect custom scoring only when the callback explicitly uses aligned weights.

The choice of loss can change the winner:

| Truth and predictions | MSE | Mean absolute error |
| --- | --- | --- |
| Truth `[0,0,0,0]`; A `[0,0,0,4]` | 4 | 1 |
| Truth `[0,0,0,0]`; B `[1.5,1.5,1.5,1.5]` | 2.25 | 1.5 |

Default MSE selects B. Mean absolute error selects A.
Neither score proves model validity or guarantees performance outside the observed data.

## Budgets, failures, and final fitting

One validated plan is built or borrowed before candidate fitting and reused for every candidate.
The upper fit budget is `candidate_count * fold_count + 1`.
The final `+1` is the selected model's all-data fit.
Checked arithmetic and `maximum_model_fits` reject excess work before any factory or model fit.
For default complement folds, this check also precedes materialization of every training index set.
Custom loss preflight also occurs before any model fit.

A numerical model-fit or prediction failure excludes that candidate and retains its failure text.
Numerical overflow in default MSE similarly excludes that candidate with evidence.
Other model errors propagate immediately.
All custom callback errors propagate unchanged, including an explicit `DesignOptError::Numerical`.
A NaN or signed-infinite callback result returns `DesignOptError::InvalidInput`.
These failures do not become successful scores or get hidden as failed model candidates.
If every candidate fails numerically, selection returns a numerical error.

Successful results retain each candidate's score or numerical failure.
`model_fits` counts attempted fits, including failed candidate fits and the final all-data fit.
It does not count loss callbacks, factories, or prediction calls as additional fits.
A candidate can fail before completing all folds, so actual fits can be below the preflight bound.
The final model uses every accepted finite observation, independently of training omissions during validation.
Final fitting preserves the existing optional observation-weight behavior.
Final-fit errors propagate. No replacement success result is fabricated.

## Independent fitting and diagnostic weights

The additive `cross_validate_with_weights` and `select_model_with_weights` routes accept `ValidationWeightOptions`.
They separate fitting weights from the weights used to report or compare held-out predictions.
The ordinary `cross_validate`, `select_model`, and `select_model_with_policy` routes retain their established defaults.

`ValidationTrainingWeights::Observation` contains one nonnegative finite fitting multiplier per raw input row.
It must retain positive finite mass after paired finite-row filtering.
`ValidationTrainingWeights::QuadraticMatrix` contains one row and column per raw observation.
Every supplied matrix entry must be finite, including entries associated with discarded rows.
Filtering selects the accepted observation indices on both matrix axes.
Each fold then selects its exact training indices on both accepted matrix axes.
The final fit receives the complete accepted principal block.

The matrix is `W` in the quadratic residual objective `r^T W r`.
It is not inverted. The source Python validation docs call this matrix covariance.
The source Python linear fit and native `LinearSurrogate::fit_generalized` both use the direct quadratic form.
If observation covariance is `Sigma`, a generalized least-squares precision matrix is usually `Sigma^-1`.
The caller must choose the intended matrix. This API never guesses or performs that inversion.
Correlated off-diagonal entries can change fitting beyond any equivalent-looking diagonal observation vector.

The fitting model must support `TrainableModel::fit_generalized` for matrix inputs.
Its default implementation explicitly rejects that capability. Boxed models forward the call.
`LinearSurrogate` forwards to its existing native generalized least-squares implementation.
That native fitter checks nonzero positive-semidefinite matrix weights and rejects invalid eigenvalues beyond roundoff.
The validation layer checks shape, finite values, accepted symmetry, and nonzero accepted matrices before fitting.
It does not duplicate the numerical fit or replace unsupported matrices with diagonal weights.

`ValidationWeightOptions.diagnostic_weights` is a separate nonnegative reporting vector.
It uses raw row alignment and receives the same finite-row mask as the designs and measures.
New weighted routes require positive diagnostic mass in every validation fold, before creating a model.
The ordinary routes retain their previous unavailable-fold-metric signal when a fold has no diagnostic mass.
No fitting weight is inferred from a diagnostic weight, or vice versa.
For model selection, diagnostic weights feed default weighted MSE.
A custom scalar loss continues to own its complete scoring formula and its captured scoring weights.

Leave `CrossValidationOptions.sample_weights` unset and `fit_with_sample_weights` false in the new routes.
Supplying those legacy fields with an independent policy returns an input error.
This avoids ambiguous precedence and makes each weighting role explicit.

```rust
use designopt_surrogate::{
    CrossValidationOptions, LinearSurrogate, PredictionModel,
    ValidationTrainingWeights, ValidationWeightOptions, cross_validate_with_weights,
};
use ndarray::{Array2, array};

let samples = Array2::zeros((4, 1));
let measures = array![[0.0], [2.0], [4.0], [8.0]];
let options = CrossValidationOptions {
    partition: Some(vec![0, 0, 1, 1]),
    ..Default::default()
};
let weights = ValidationWeightOptions {
    training_weights: Some(ValidationTrainingWeights::Observation(array![1.0, 3.0, 2.0, 1.0])),
    diagnostic_weights: Some(array![1.0, 0.0, 2.0, 1.0]),
    ..Default::default()
};
let result = cross_validate_with_weights(
    LinearSurrogate::default, samples.view(), measures.view(), &options, &weights,
)?;
assert!((result.predictions[[0, 0]] - 16.0 / 3.0).abs() < 1e-10);
assert!((result.metrics.mse[0] - 2995.0 / 144.0).abs() < 1e-10);
assert!((result.model.predict(array![[0.0]].view())?.mean[[0, 0]] - 22.0 / 7.0).abs() < 1e-10);
assert_eq!(result.model_fits, 3);
# Ok::<(), designopt_surrogate::DesignOptError>(())
```

Changing only the diagnostic vector leaves these held-out predictions and the final fitted model unchanged.
Changing the fitting vector changes the fitted constants, even when diagnostics remain fixed.

Default independent-policy bounds allow one million raw matrix entries and 256 planned model fits.
Both bounds must be positive. Matrix size is checked before filtering allocates principal blocks.
Cross-validation preflights `fold_count + 1` fits.
Model selection preflights `candidate_count * fold_count + 1` fits against both available fit bounds.
This preflight still occurs before any factory or fit.

Explicit selection plans retain their original accepted-row interpretation and exact training order.
Custom scalar loss retains its `(truth, truth)` preflight and original-order out-of-fold arrays.
Callback errors propagate unchanged. Nonfinite scalar results remain input errors.
Native numerical matrix-fit failures exclude candidates with failure evidence and count their attempted fits.
Unsupported matrix capability and malformed matrix configurations are explicit input errors, not poor scores.
The selected final all-data fit is still counted and must succeed before a result is returned.

## Focused local checks

Run `cargo test -p designopt-surrogate --test model_selection_policies --offline` for the policy behavior fixtures.
They check loss-dependent selection, exact training omissions, row reconstruction, validation, and failure counts.
Run existing model-selection behavior fixtures separately when changing shared default behavior.
Static and documentation checks remain separate from behavior checks.
