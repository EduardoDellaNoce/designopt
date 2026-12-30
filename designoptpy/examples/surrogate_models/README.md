# Surrogate models

[All examples](../README.md) · [Run a script](../README.md#run-a-script)

A surrogate model approximates an expensive response from evaluated designs.
[Tutorial 03](../tutorials/tutorial_03_surrogate_model.py) introduces active learning.

## Fit a model

| Script | What it shows |
| --- | --- |
| [surrogate_linear_model.py](surrogate_linear_model.py) | Which coefficients of a linear model the data fix when the design variables move together. |
| [surrogate_workbook_layouts.py](surrogate_workbook_layouts.py) | How to read designs and measures from a one-sheet or a two-sheet workbook, and find rows with missing values. |
| [surrogate_regression.py](surrogate_regression.py) | Polynomial and Gaussian-process regression of one oscillating response. |
| [surrogate_formula_versus_network.py](surrogate_formula_versus_network.py) | When a fixed regression formula fails, and whether a neural network does better. |

Inspect the fitted coefficients in Python from `designoptpy`.

```python
from examples.surrogate_models.surrogate_linear_model import run

result = run(results_folder=None)
print(result.model.coefficients, result.slope_sums)
```

## Check predictions and use the model

| Script | What it shows |
| --- | --- |
| [surrogate_weighted_cross_validation.py](surrogate_weighted_cross_validation.py) | Whether observation weights help when the noise size changes along the data. |
| [surrogate_cross_validation_plots.py](surrogate_cross_validation_plots.py) | Figures of the data, the held-out predictions, and the fitted model. |
| [surrogate_line_search_samplers.py](surrogate_line_search_samplers.py) | How line-search samplers propose designs on and inside a predicted requirement region. |
| [surrogate_svm_classifier_views.py](surrogate_svm_classifier_views.py) | How a support vector machine (SVM) classifier separates a circle or a sphere. |
| [surrogate_mapping_equivalence.py](surrogate_mapping_equivalence.py) | That a fitted surrogate used as a mapping returns exactly the model's own predictions. |
| [data_to_model_to_solution_space.py](data_to_model_to_solution_space.py) | The whole path from workbook data to a fitted model to a box solution space, or to the X-Ray window. Read tutorials 02 and 03 first. |

Compare training methods on a [hollow sphere](../solution_spaces/hollow_sphere_surrogate_comparison.py)
or [across benchmark functions](../research_studies/benchmarking_surrogate.py).
See the [workbook layouts](data/model_data_workbooks/README.md) and [noisy linear data](data/noisy_linear_data/README.md) for input formats.
