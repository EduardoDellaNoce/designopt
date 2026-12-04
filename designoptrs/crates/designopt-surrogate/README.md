# designopt-surrogate

`designopt-surrogate` replaces an expensive model with a cheap response model, a surrogate,
and chooses which expensive evaluations to run next.
Use it when each model evaluation takes seconds or more, so a solution space or point optimization
cannot call the model directly thousands of times.
It fits regression and classification models, validates them, and runs active learning loops
that spend new evaluations near the requirement limits.

## Install

```shell
cargo add designopt-surrogate designopt-core ndarray@0.17
```

## Fit and predict with uncertainty

A Gaussian process predicts a mean and a standard deviation. The deviation grows away from the data:

```rust
use designopt_surrogate::{GaussianProcessSurrogate, PredictionModel, TrainableModel};
use ndarray::array;

let designs = array![[0.0], [0.5], [1.0], [1.5], [2.0], [2.5]];
let responses = designs.mapv(f64::sin);
let mut model = GaussianProcessSurrogate::default();
model.fit(designs.view(), responses.view())?;
let prediction = model.predict(array![[0.75], [6.0]].view())?;
let deviation = prediction.standard_deviation.expect("a Gaussian process predicts a deviation");
assert!((prediction.mean[[0, 0]] - 0.75_f64.sin()).abs() < 0.05);
assert!(deviation[[1, 0]] > deviation[[0, 0]]); // far from the data, less certain
# Ok::<(), designopt_surrogate::DesignOptError>(())
```

`PredictionModel` predicts, `TrainableModel` fits, and `SurrogateModel` adds append-and-refit updates.
A model whose uncertainty is unknown returns `standard_deviation: None`; zero means a known, exact prediction.

## Choose a model

| Model | Type | When to use it |
| --- | --- | --- |
| Linear and polynomial | `LinearSurrogate`, `PolynomialSurrogate` | Smooth trends with few variables. Fast and interpretable. |
| Stepwise linear | `StepwiseLinearSurrogate` | A linear model with only the statistically significant terms and interactions. |
| Gaussian process | `GaussianProcessSurrogate` | Up to a few hundred rows, when you need uncertainty, for example in active learning. Fitting costs cubic time in the rows. |
| Radial basis functions | `RadialBasisSurrogate` | Interpolation of smooth deterministic data, or smoothing with regularization. |
| Kernel ridge, random features | `KernelRidgeSurrogate`, `RandomFeatureKernelSurrogate` | Smooth nonlinear responses. Random features approximate a kernel for larger data sets. |
| Support vector regression | `SupportVectorSurrogate` | An epsilon-insensitive fit that ignores small residuals. |
| Neural network | `NeuralNetworkSurrogate` | Nonlinear responses with many rows. Predicts a mean only. |
| Regression trees and forests | `RegressionTreeSurrogate`, `EnsembleTreeSurrogate` | Nonsmooth or discontinuous responses. Piecewise constant predictions. |
| Custom formula | `NonlinearSurrogate` | A parametric formula that you know, fitted by nonlinear least squares. |
| Automatic choice | `RegressionFactorySurrogate`, `select_model` | Search model settings, or compare model types on the same validation folds. |

Matrices hold one design or response per row, as `f64`. Fits drop rows with nonfinite values,
and prediction requires finite inputs. A failed replacement fit keeps the previous model.

## Validate and learn

| Capability | Entry points | When to use it |
| --- | --- | --- |
| Validation | `cross_validate`, `regression_metrics` | Estimate the prediction error on held-out rows before you trust a model. |
| Classification | `LogisticClassifier`, `SvmClassifier` | Predict good or bad labels directly, when responses are not available or not smooth. |
| Choose new designs | `sample_limit_*`, `sample_exploration_*` | Propose designs near a requirement limit (limit sampling) or inside a response region (exploration). |
| Active learning | `train_active`, `train_learning_workflow`, `train_classifier_active` | Repeat: fit, propose, evaluate the expensive model, update. |
| Top-down presets | `TopDownModelType`, `ScheduledTopDownStrategy` | A matched model and sampler pair for a top-down run. |
| Prediction error bands | `validate_uncertainty_threshold`, `find_uncertainty_score` | Find the score band where predicted labels can be wrong. |
| Boundary refits | `select_boundary_band`, `TrainingWeightFitter` | Fit the model near the requirement limits, where labels change. |

Three sampler families choose new designs. The two-ray samplers (`*_line_search`) search lines from observed
designs for a predicted limit crossing. The random-pool samplers (`*_random`) rank a random pool by predicted
responses and by distance from the training designs. The optimal-acquisition samplers (`*_optimal_acquisition`)
maximize an acquisition that weights the predicted deviation, so they need a model that predicts one.
Every sampler and learning loop reports its actual model calls and rows, and the learning loops can keep a history
and snapshots of each round.

## Learn more

- [DesignOptRs examples](../../examples/README.md): `tutorial_03_surrogate_model`, `surrogate_regression`,
  `surrogate_cross_validation_plots`, `surrogate_line_search_samplers`, `learning_response_boundary`,
  and `surrogate_svm_classifier_views`.
- [CONTRIBUTING.md](../../CONTRIBUTING.md) explains the local tests.
