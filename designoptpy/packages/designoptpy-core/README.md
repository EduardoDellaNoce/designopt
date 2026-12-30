# designoptpy-core

`designoptpy-core` is the shared base of DesignOptPy.
It defines how a model reports its responses and how requirements turn them into good and bad designs.
It also holds the sampling, geometry, finite-difference, plotting, and file tools that the other packages use.
Use it directly when you write a model, or when you build your own method on the same contract.

## Install

```shell
python -m pip install designoptpy-core         # import it as designoptpy.core
python -m pip install "designoptpy-core[all]"  # also workbook input (io) and cmocean colors (colors)
```

## Label sampled designs

Sample a box, compute two responses, and check them against two requirements.

```python
import numpy as np
from designoptpy.core.evaluation import deficit_to_label_score, measure_to_deficit
from designoptpy.core.geometry import Box
from designoptpy.core.sampling import latin_hypercube_sample

designs = latin_hypercube_sample(Box([0.0, 0.0], [2.0, 2.0]), 5, rng=1)
# Requirements: x1 * x2 >= 0.5 and x1**2 + x2**2 <= 3.
measures = np.column_stack((designs[:, 0] * designs[:, 1], np.sum(designs**2, axis=1)))
deficits, _ = measure_to_deficit(measures, lower_limit=[0.5, -np.inf], upper_limit=[np.inf, 3.0])
good, score = deficit_to_label_score(deficits)
print(good)  # [ True False False False False]
print(np.round(score, 2))  # [-0.43  0.39  0.75  0.91  0.38]
```

The first design meets both requirements, so it is good and its score is negative.
Each bad design scores the size of its violations, so a smaller positive score is closer to good.

## Evaluator and mapping results

Every DesignOptPy package uses one evaluation contract:

1. A mapping turns design rows into measures, such as a stress or a mass.
   It is a plain function or an object with `response(samples)`.
   It returns two groups: performance measures and physical feasibility measures.
2. A requirement limits one measure. `measure_to_deficit` turns each measure into a deficit:
   a positive deficit violates the limit, and a nonpositive deficit satisfies it.
3. An evaluator returns the deficits of both groups from `evaluate(samples)`.
4. A design is good when every performance deficit is nonpositive.
   It is physically feasible when every physical feasibility deficit is nonpositive.
   A valid design is both.

A model returns `+inf` to reject a design that it cannot evaluate, for example after a failed solve.
With `reject_positive_infinity=True`, every `+inf` measure gives a `+inf` deficit, whatever the limits.
The design is then bad or physically infeasible, by the group of that measure, and `DesignEvaluation.model_rejected` reports it.
The `designoptpy.sso` mapping evaluator sets this option. NaN is never a signal: it raises `ValueError`.

`coerce_mapping_result` and `coerce_evaluation` convert every returned result with one rule.

- A mapping returns a `MappingResult`, a tuple `(performance[, physical_feasibility[, metadata]])`, or a bare performance array.
- An evaluator returns a `DesignEvaluation` or a tuple `(performance_deficit[, physical_feasibility_deficit[, metadata]])`.
  A bare array is rejected, because it does not state which deficit group it holds.
- Each group keeps one row per design. For `n` designs, a vector of `n` entries is one column, and `[]` is a group with no columns.

The docstrings of these two functions give the complete shape rule.

## Capabilities

| Capability | Entry points | When to use it |
| --- | --- | --- |
| Deficits, labels, and scores | `evaluation.measure_to_deficit`, `deficit_to_label_score`, `DeficitConversionPolicy`, `DeficitScoringPolicy` | Rank designs. The default good score is the negative weighted geometric mean of the margins; `"worst-case"` ranks by the largest weighted deficit of a row. Keep the normalization factors of one reference batch in a policy to compare later batches on one scale. |
| Mapping adapters | `mapping.CallableMapping`, `FixedVariableMapping`, `SurrogateMapping`, `ContinuousVariableMapping` | Add a separate feasibility function, fix some variables, serve fitted surrogates, optionally only inside a trusted range, or describe a profile along a part with interpolation nodes. |
| Batch calls | `functions.evaluate_samples` | Call a one-row function on a batch, serially or through a `concurrent.futures` executor. |
| Sampling | `sampling.random_sample`, `latin_hypercube_sample`, `full_factorial_sample`, `point_hit_and_run_sample` | Uniform sampling gives unbiased estimates. Latin-hypercube sampling covers each variable evenly with few samples. Hit-and-run sampling stays inside a small region that rejection sampling rarely hits, but its rows are correlated. |
| Low-discrepancy sequences | [`sampling.halton_sample`, `sobol_sample`](src/designoptpy/core/sampling.py) | Extend a design in a box without moving its existing points. For Sobol, double the sample count to preserve balance. |
| Boxes, ellipsoids, and convex hulls | `geometry.Box`, `ellipse_2d`, `ellipsoid_3d`, `convex_hull`, `is_in_convex_hull_linear_programming` | Classify points and measure regions. The facet test of `convex_hull` needs points that span every coordinate direction. The linear-programming test solves one program per query and also handles flat point sets, such as a segment. |
| Region search | `regions.boundary_samples`, `select_max_distance`, `sort_min_distance`, `region_limit_line_search` | Find samples near a label change, pick spread-out samples, or find where membership changes along rays from a point. |
| Finite differences | `numdiff.gradient`, `hessian`, `signal_derivative` | Differentiate a black-box model. Relative steps, domain bounds, and an evaluation budget are options. |
| Ordinary differential equations | `integrate.integrate_runge_kutta` | Integrate on given time points with a fixed-step Runge-Kutta method. It has no error control, so choose the time points. |
| Signals | `signal.low_pass_filter_first_order`, `derivative_with_low_pass_filter`, `spencer_smoothing` | Smooth a measured signal or differentiate a noisy one. A filter state continues over later chunks. |
| Grid slices | `grid.compute_design_space_grid_value` | Evaluate a function on a one- to three-dimensional slice of the design space for contour and surface plots. |
| Figures and colors | `plotting.figure_style`, `figure_size`, `save_figure`, `load_figure`, `color_palette_tol`, `colormap_viridis` | Draw with one look in which green means good and red means bad. Save images and an editable figure file. |
| Files | `io.read_workbook_model_data`, `RunArchive`, `write_run_results`, `staged_output_files` | Read design and measure tables from `.xlsx` and `.ods` workbooks, archive a run, write its results as strict JSON, and replace output files only when all of them succeed. |

Each module docstring explains its method, assumptions, and limits.
Each function docstring gives the input domains, defaults, and errors.

## Untrusted files

Workbook readers, the spreadsheet literal parser, and the run-results reader take one `InputLimits` object.
Each limit rejects oversized input, such as a decompression bomb, before the reader builds the data.
The limits validate input. They do not sandbox code. The literal parser reads values only and never calls `eval`.
Editable figure files (`load_figure`) are pickles. Loading a pickle can run code, so load only files that you trust.

## Examples

- [performance_score_contour.py](../../examples/numerical_tools/performance_score_contour.py): deficits, labels, and scores on a grid of two measures.
- [sampling_methods.py](../../examples/numerical_tools/sampling_methods.py): the samplers side by side.
- [bounding_box_samples.py](../../examples/numerical_tools/bounding_box_samples.py), [ellipse_classification.py](../../examples/numerical_tools/ellipse_classification.py), and [convex_hull_membership.py](../../examples/numerical_tools/convex_hull_membership.py): the geometry classes.
- [surrogate_mapping_equivalence.py](../../examples/surrogate_models/surrogate_mapping_equivalence.py): a fitted surrogate as a mapping.
- [runge_kutta_oscillator.py](../../examples/numerical_tools/runge_kutta_oscillator.py) and [signal_filtering.py](../../examples/numerical_tools/signal_filtering.py): integration and filters.
- [color_gallery.py](../../examples/numerical_tools/color_gallery.py): every palette and colormap.

The [examples index](../../examples/README.md) lists the other lessons.
