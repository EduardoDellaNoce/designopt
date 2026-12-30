# designoptpy-surrogate

A surrogate is a cheap model fitted to the results of an expensive one, such as a crash simulation.
This package fits surrogates and chooses which designs to evaluate next.
Active learning spends the expensive evaluations where they matter most: near the requirement limits,
where a design changes from good to bad, or where the model is most uncertain.

## Install

```shell
python -m pip install designoptpy-surrogate
```

Import it as `designoptpy.surrogate`. It requires scikit-learn.

## Fit a model and read its uncertainty

Arrays have one row per design. A Gaussian process (GP) also predicts a standard deviation.

```python
import numpy as np
from designoptpy.surrogate import GaussianProcessSurrogate

x = np.linspace(0.0, 6.0, 7)[:, None]
model = GaussianProcessSurrogate().fit(x, np.sin(x))
prediction = model.predict([[1.5], [9.0]])
print(np.round(prediction.standard_deviation, 2))  # [[0.01] [0.89]]
```

The deviation is small between the training designs and large far from them.
A model without an uncertainty estimate, such as `LinearSurrogate`, returns `standard_deviation=None`.

## Learn a requirement boundary

After 10 random initial designs, `train_top_down_mapping` evaluates the expensive model only near the limit crossings that the surrogate predicts.
Here the requirement is `x1**2 + x2**2 <= 1`, and 30 evaluations train the surrogate.

```python
import numpy as np
from designoptpy.surrogate import train_top_down_mapping


def squared_radius(x):  # stands for an expensive model
    return np.sum(x**2, axis=1, keepdims=True)


result = train_top_down_mapping(
    squared_radius,
    [-2.0, -2.0],  # design space, lower bounds
    [2.0, 2.0],  # design space, upper bounds
    upper_limits=1.0,
    model_type="point-prediction",  # a neural network: faster than the default GP
    point_candidate_count=2000,  # candidates per round
    iterations=20,
    rng=0,
)
test = np.random.default_rng(1).uniform(-2.0, 2.0, (10_000, 2))
predicted_good = result.model.predict(test).mean[:, 0] <= 1.0
print(result.evaluated_rows, result.stop_reason)  # 30 iterations-completed
print(np.mean(predicted_good == (squared_radius(test)[:, 0] <= 1.0)))  # about 0.99
```

Check `result.stop_reason` before you use the model.
`LearningStopReason` states what each value means, for example that the evaluation budget (`max_evaluations`) ran out.

## What you can do

| Task | Entry point | When to use it |
| --- | --- | --- |
| Fit a trend | `LinearSurrogate`, `PolynomialSurrogate` | Smooth responses and few rows. Cheap, but no uncertainty. |
| Fit with uncertainty | `GaussianProcessSurrogate` | Few, expensive rows. The deviation drives the uncertainty-based routes. By default, each fit compares 20 kernel and basis pairs, about 100 fits per output. Pass `kernel_candidates=None, basis_candidates=None` for one fit. |
| Fit a known formula | `NonlinearSurrogate` | You know the form of the response and need its parameters. |
| Fit a neural network | `CascadeForwardSurrogate` | Many rows or strongly nonlinear responses. No uncertainty. |
| Use scikit-learn learners | `kernel_surrogate`, `regression_tree_surrogate`, `ensemble_tree_surrogate`, `svm_regression_surrogate`, `neural_network_surrogate`, `stepwise_linear_surrogate`, `SklearnRegressorSurrogate` | Compare model families. Except `stepwise_linear_surrogate`, the factories tune their estimator by randomized search, about 251 fits per output. Pass `parameter_space=None` for one fit. |
| Learn requirement boundaries | `train_top_down_mapping`, `train_top_down` | You need good and bad labels. Evaluations go near the limits. |
| Reduce uncertainty everywhere | `train_bayesian_uncertainty` | You need an accurate GP over the whole design space. |
| Use your own acquisition score | `train_active` | Score a random candidate pool with your own function. |
| Learn good and bad labels directly | `classify_designs`, `train_svm_classifier`, `train_svm_active` | Only the label matters, or the responses are hard to fit. A support-vector machine (SVM) learns the boundary from labels. |
| Refit near the limits | `select_boundary_band`, the `training_weight_function` option of the top-down trainers | A simple model must place its boundaries accurately, not fit far-away rows. |
| Estimate prediction error | `cross_validate`, `regression_metrics` | Compare models on rows that their fit did not see. |
| Decide which labels to check | `find_uncertainty_score`, `validate_uncertainty_threshold` | Find the score band in which observed classification errors lie. |
| Plot | `designoptpy.surrogate.plotting`, `.classifier_plotting`, `.boundary_plotting` | Show data, held-out predictions, predicted boundaries, and learning progress. |

A custom model works when it has the methods that a workflow uses.
The module docstring of `designoptpy.surrogate.model_protocols` lists them.

## Things to know

- **Unavailable is not zero.** `None` marks data that a model does not supply, such as a standard deviation.
- **Fits drop nonfinite rows.** A row with NaN or infinity does not enter the fit. `accepted_rows` names the rows that did.
- **Infinity is a rejection.** In the regression trainers, an infinite measure marks a design that the expensive model rejected,
  for example after a failed analysis. The run records it, but the fit leaves it out. NaN raises an error.
- **No repeated evaluations.** By default, a run does not evaluate a known design again.
  Set `allow_repeated_evaluations=True` for noisy models.
- **History costs memory.** By default, the Bayesian, top-down, and SVM trainers keep a copy of the model before every update, so you can plot the progress later.
  For long runs or large models, pass `snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.METRICS_ONLY)`.
- **Progress is logged.** The trainers write progress records for each round to the `designoptpy.surrogate` loggers.
  Call `logging.basicConfig(level=logging.INFO)` to see them.
- **Samples are evidence, not proof.** A validated model or threshold describes the checked designs only.

## Learn more

- [Tutorial 03](../../examples/tutorials/tutorial_03_surrogate_model.py) trains a surrogate of a hollow sphere in two stages.
- The [surrogate examples](../../examples/surrogate_models/README.md) compare models, samplers, and classifiers.
- Each function and class documents its options, defaults, and limits. Use `help()`, for example `help(designoptpy.surrogate.GaussianProcessSurrogate)`.
